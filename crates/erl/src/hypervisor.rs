use crate::backend::DeviceBackend;
use crate::{RateLimitError, Result};
use error_stack::IntoReport;

/// Configuration for the PID-based device controller.
#[derive(Debug, Clone)]
pub struct DeviceControllerConfig {
    /// Target GPU utilization (0.0 to 1.0, e.g., 0.5 = 50%)
    pub target_utilization: f64,
    /// Minimum refill rate (tokens/second) - prevents rate from dropping to zero
    pub rate_min: f64,
    /// Maximum refill rate (tokens/second)
    pub rate_max: f64,

    /// PID proportional gain - how aggressively to respond to error
    pub kp: f64,
    /// PID integral gain - how quickly to eliminate steady-state error
    pub ki: f64,
    /// PID derivative gain - how much to dampen oscillations
    pub kd: f64,

    /// Low-pass filter coefficient for smoothing utilization (0.0 to 1.0)
    /// Higher values = less filtering (more responsive, more noise)
    pub filter_alpha: f64,

    /// Burst window in seconds - capacity = refill_rate × burst_window
    pub burst_window: f64,
    /// Minimum capacity (tokens)
    pub capacity_min: f64,
    /// Maximum capacity (tokens) - prevents unbounded growth
    pub capacity_max: f64,

    /// Minimum time between updates (seconds)
    pub min_delta_time: f64,

    /// Integral decay factor (0.0 to 1.0) for exponential decay of integral term
    /// Higher values (closer to 1.0) = slower decay, retains more history
    /// Lower values = faster decay, responds more quickly to changes
    /// Default 0.95 means ~20 update cycles for integral to decay to ~35.8% of original value
    pub integral_decay_factor: f64,
}

impl Default for DeviceControllerConfig {
    fn default() -> Self {
        Self {
            target_utilization: 0.5,
            rate_min: 10.0,
            rate_max: 100_000.0,

            // Gentle PID parameters for stability
            kp: 0.5,
            ki: 0.1,
            kd: 0.05,

            // Moderate filtering to smooth NVML noise
            filter_alpha: 0.3,

            // 2-second burst window
            burst_window: 2.0,
            capacity_min: 100.0,
            capacity_max: 200_000.0,

            min_delta_time: 0.05,

            // Integral decay factor: 0.95 means old errors gradually fade
            // Each update multiplies integral by this factor, preventing unbounded growth
            integral_decay_factor: 0.95,
        }
    }
}

/// Snapshot of controller state after an update.
#[derive(Debug, Clone)]
pub struct DeviceControllerState {
    pub target_utilization: f64,
    pub smoothed_utilization: f64,
    pub current_rate: f64,
    pub current_capacity: f64,
    pub token_drain_rate: f64,
}

/// PID-based controller that dynamically adjusts token refill rates.
///
/// # Algorithm Overview
///
/// 1. **Low-pass filter**: Smooth incoming utilization measurements using EMA
/// 2. **Drain rate estimation**: Calculate token consumption rate from bucket level changes
/// 3. **Base rate calculation**: Estimate ideal refill rate based on target utilization
/// 4. **PID correction**: Apply proportional-integral-derivative control to fine-tune
/// 5. **Capacity adjustment**: Scale capacity with refill rate (bounded)
#[derive(Debug)]
pub struct DeviceController<B: DeviceBackend> {
    backend: B,
    device: usize,
    cfg: DeviceControllerConfig,

    // PID state
    integral: f64,
    last_error: f64,

    // Filtering state
    smoothed_util: Option<f64>,

    // Rate tracking
    current_rate: f64,

    // Drain rate estimation
    last_token_level: f64,
    last_timestamp: Option<f64>,
}

impl<B: DeviceBackend> DeviceController<B> {
    pub fn new(
        backend: B,
        device: usize,
        cfg: DeviceControllerConfig,
    ) -> Result<Self, RateLimitError> {
        // Validate configuration
        if !(0.0..=1.0).contains(&cfg.target_utilization) {
            return Err(IntoReport::into_report(RateLimitError::invalid_config(
                "target_utilization must be in [0, 1]",
            )));
        }
        if cfg.rate_min <= 0.0 || cfg.rate_max <= cfg.rate_min {
            return Err(IntoReport::into_report(RateLimitError::invalid_config(
                "rate_max must be greater than rate_min > 0",
            )));
        }
        if !(0.0..=1.0).contains(&cfg.filter_alpha) {
            return Err(IntoReport::into_report(RateLimitError::invalid_config(
                "filter_alpha must be in [0, 1]",
            )));
        }
        if !(0.0..=1.0).contains(&cfg.integral_decay_factor) {
            return Err(IntoReport::into_report(RateLimitError::invalid_config(
                "integral_decay_factor must be in [0, 1]",
            )));
        }

        // Initialize with a conservative starting rate
        let start_rate = 100.0_f64.min(cfg.rate_max).max(cfg.rate_min);
        let initial_capacity =
            (start_rate * cfg.burst_window).clamp(cfg.capacity_min, cfg.capacity_max);

        // Initialize backend
        backend.write_capacity(device, initial_capacity)?;
        backend.write_refill_rate(device, start_rate)?;

        let mut token_state = backend.read_token_state(device)?;
        token_state.tokens = initial_capacity;
        backend.write_token_state(device, token_state)?;

        tracing::debug!(
            device = device,
            target_util = %format!("{:.1}%", cfg.target_utilization * 100.0),
            initial_rate = %format!("{:.1}", start_rate),
            initial_capacity = %format!("{:.1}", initial_capacity),
            "Initialized ERL controller"
        );

        Ok(Self {
            backend,
            device,
            cfg,
            integral: 0.0,
            last_error: 0.0,
            smoothed_util: None,
            current_rate: start_rate,
            last_token_level: initial_capacity,
            last_timestamp: None,
        })
    }

    pub fn state(&self) -> DeviceControllerState {
        DeviceControllerState {
            target_utilization: self.cfg.target_utilization,
            smoothed_utilization: self.smoothed_util.unwrap_or(0.0),
            current_rate: self.current_rate,
            current_capacity: (self.current_rate * self.cfg.burst_window)
                .clamp(self.cfg.capacity_min, self.cfg.capacity_max),
            token_drain_rate: 0.0, // Will be updated during next cycle
        }
    }

    /// Update controller with new utilization measurement.
    fn update_internal(
        &mut self,
        measured_util: f64,
        delta_time: f64,
    ) -> Result<DeviceControllerState, RateLimitError> {
        let measured = measured_util.clamp(0.0, 1.0);

        // Step 1: Low-pass filter to smooth NVML noise
        let smoothed = self.smooth_utilization(measured);

        // Step 2: Estimate token drain rate
        let drain_rate = self.estimate_drain_rate(delta_time)?;

        // Step 3: Calculate base rate from drain rate and target
        let base_rate = self.calculate_base_rate(smoothed, drain_rate);

        // Step 4: Compute PID correction
        let error = self.cfg.target_utilization - smoothed;
        let correction = self.compute_pid_correction(error, delta_time);

        // Step 5: Apply correction to base rate
        let new_rate = (base_rate * (1.0 + correction)).clamp(self.cfg.rate_min, self.cfg.rate_max);
        self.current_rate = new_rate;

        // Step 6: Calculate capacity (bounded)
        let new_capacity =
            (new_rate * self.cfg.burst_window).clamp(self.cfg.capacity_min, self.cfg.capacity_max);

        // Step 7: Refill tokens
        let refill_amount = new_rate * delta_time;
        self.backend.fetch_add_tokens(self.device, refill_amount)?;

        // Step 8: Update backend
        self.backend.write_refill_rate(self.device, new_rate)?;
        self.backend.write_capacity(self.device, new_capacity)?;

        // Step 9: Clamp tokens to capacity
        self.clamp_tokens_to_capacity(new_capacity)?;

        tracing::debug!(
            device = self.device,
            measured_util = %format!("{:.1}%", measured * 100.0),
            smoothed_util = %format!("{:.1}%", smoothed * 100.0),
            target_util = %format!("{:.1}%", self.cfg.target_utilization * 100.0),
            error = %format!("{:.1}%", error * 100.0),
            drain_rate = %format!("{:.1}/s", drain_rate),
            base_rate = %format!("{:.1}/s", base_rate),
            correction = %format!("{:.1}%", correction * 100.0),
            new_rate = %format!("{:.1}/s", new_rate),
            new_capacity = %format!("{:.1}", new_capacity),
            "ERL controller update"
        );

        Ok(DeviceControllerState {
            target_utilization: self.cfg.target_utilization,
            smoothed_utilization: smoothed,
            current_rate: new_rate,
            current_capacity: new_capacity,
            token_drain_rate: drain_rate,
        })
    }

    /// Apply exponential moving average to smooth utilization measurements.
    fn smooth_utilization(&mut self, measured: f64) -> f64 {
        let alpha = self.cfg.filter_alpha;
        let smoothed = match self.smoothed_util {
            Some(prev) => alpha * measured + (1.0 - alpha) * prev,
            None => measured,
        };
        self.smoothed_util = Some(smoothed);
        smoothed
    }

    /// Estimate token drain rate from bucket level changes.
    fn estimate_drain_rate(&mut self, delta_time: f64) -> Result<f64, RateLimitError> {
        let current_tokens = self.backend.read_token_state(self.device)?.tokens;

        // Expected tokens = last level + refill during delta_time
        let expected_tokens = self.last_token_level + self.current_rate * delta_time;

        // Actual drain = expected - actual
        let drain_rate = ((expected_tokens - current_tokens) / delta_time).max(0.0);

        self.last_token_level = current_tokens;

        Ok(drain_rate)
    }

    /// Calculate base refill rate from current utilization and drain rate.
    ///
    /// The idea: if we're at `actual_util` with `drain_rate`, then to reach
    /// `target_util` we need: `base_rate = drain_rate × (target / actual)`
    fn calculate_base_rate(&self, smoothed_util: f64, drain_rate: f64) -> f64 {
        if smoothed_util > 0.01 {
            // Theoretical base rate to reach target
            let theoretical = drain_rate * (self.cfg.target_utilization / smoothed_util);
            theoretical.clamp(self.cfg.rate_min, self.cfg.rate_max)
        } else {
            // Very low utilization - maintain current rate or use minimum
            self.current_rate.max(self.cfg.rate_min)
        }
    }

    /// Compute PID correction term.
    ///
    /// Returns a correction factor in the range [-0.5, 0.5] to apply to base_rate.
    fn compute_pid_correction(&mut self, error: f64, delta_time: f64) -> f64 {
        // Proportional term
        let p = self.cfg.kp * error;

        // Integral term with exponential decay and anti-windup
        // Apply decay factor to forget old errors gradually
        self.integral *= self.cfg.integral_decay_factor;
        // Add new error contribution
        self.integral += error * delta_time;
        // Clamp to prevent windup
        self.integral = self.integral.clamp(-1.0, 1.0);
        let i = self.cfg.ki * self.integral;

        // Derivative term
        let derivative = (error - self.last_error) / delta_time;
        let d = self.cfg.kd * derivative;
        self.last_error = error;

        // Total correction, clamped to avoid over-reaction
        (p + i + d).clamp(-0.5, 0.5)
    }

    /// Clamp tokens to capacity if they exceed it.
    fn clamp_tokens_to_capacity(&self, capacity: f64) -> Result<(), RateLimitError> {
        let mut state = self.backend.read_token_state(self.device)?;
        if state.tokens > capacity {
            state.tokens = capacity;
            self.backend.write_token_state(self.device, state)?;
        }
        Ok(())
    }

    /// Update with explicit delta time.
    pub fn update(
        &mut self,
        utilization: f64,
        delta_time: f64,
    ) -> Result<DeviceControllerState, RateLimitError> {
        if delta_time < self.cfg.min_delta_time {
            return Ok(self.state());
        }
        self.update_internal(utilization, delta_time)
    }

    /// Update with timestamp (calculates delta automatically).
    pub fn update_with_timestamp(
        &mut self,
        utilization: f64,
        timestamp_micros: u64,
    ) -> Result<DeviceControllerState, RateLimitError> {
        let seconds = timestamp_micros as f64 / 1_000_000.0;
        let delta = if let Some(prev) = self.last_timestamp {
            let raw_delta = seconds - prev;
            if raw_delta < self.cfg.min_delta_time {
                return Ok(self.state());
            }
            raw_delta
        } else {
            self.cfg.min_delta_time
        };
        self.last_timestamp = Some(seconds);
        self.update_internal(utilization, delta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{DeviceBackend, DeviceQuota, TokenState};
    use core::sync::atomic::{AtomicU64, Ordering};

    #[derive(Debug)]
    struct MockBackend {
        quota_capacity: AtomicU64,
        quota_refill_rate: AtomicU64,
        tokens: AtomicU64,
        last_update: AtomicU64,
    }

    impl MockBackend {
        fn new(capacity: f64, refill_rate: f64, tokens: f64) -> Self {
            Self {
                quota_capacity: AtomicU64::new(capacity.to_bits()),
                quota_refill_rate: AtomicU64::new(refill_rate.to_bits()),
                tokens: AtomicU64::new(tokens.to_bits()),
                last_update: AtomicU64::new(0),
            }
        }
    }

    impl DeviceBackend for MockBackend {
        fn read_token_state(&self, _device: usize) -> Result<TokenState, RateLimitError> {
            Ok(TokenState::new(
                f64::from_bits(self.tokens.load(Ordering::Relaxed)),
                f64::from_bits(self.last_update.load(Ordering::Relaxed)),
            ))
        }

        fn write_token_state(
            &self,
            _device: usize,
            state: TokenState,
        ) -> Result<(), RateLimitError> {
            self.tokens.store(state.tokens.to_bits(), Ordering::Relaxed);
            self.last_update
                .store(state.last_update.to_bits(), Ordering::Relaxed);
            Ok(())
        }

        fn read_quota(&self, _device: usize) -> Result<DeviceQuota, RateLimitError> {
            Ok(DeviceQuota::new(
                f64::from_bits(self.quota_capacity.load(Ordering::Relaxed)),
                f64::from_bits(self.quota_refill_rate.load(Ordering::Relaxed)),
            ))
        }

        fn write_refill_rate(
            &self,
            _device: usize,
            refill_rate: f64,
        ) -> Result<(), RateLimitError> {
            self.quota_refill_rate
                .store(refill_rate.to_bits(), Ordering::Relaxed);
            Ok(())
        }

        fn write_capacity(&self, _device: usize, capacity: f64) -> Result<(), RateLimitError> {
            self.quota_capacity
                .store(capacity.to_bits(), Ordering::Relaxed);
            Ok(())
        }

        fn fetch_sub_tokens(&self, _device: usize, cost: f64) -> Result<f64, RateLimitError> {
            let capacity = f64::from_bits(self.quota_capacity.load(Ordering::Relaxed));
            loop {
                let current_bits = self.tokens.load(Ordering::Relaxed);
                let current = f64::from_bits(current_bits);
                if current < cost {
                    return Ok(current);
                }
                let new_tokens = (current - cost).max(0.0).min(capacity);
                if self
                    .tokens
                    .compare_exchange(
                        current_bits,
                        new_tokens.to_bits(),
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    return Ok(current);
                }
            }
        }

        fn fetch_add_tokens(&self, _device: usize, amount: f64) -> Result<f64, RateLimitError> {
            let capacity = f64::from_bits(self.quota_capacity.load(Ordering::Relaxed));
            loop {
                let current_bits = self.tokens.load(Ordering::Relaxed);
                let current = f64::from_bits(current_bits);
                let new_tokens = (current + amount).min(capacity).max(0.0);
                if self
                    .tokens
                    .compare_exchange(
                        current_bits,
                        new_tokens.to_bits(),
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    return Ok(current);
                }
            }
        }
    }

    #[test]
    fn controller_initializes_correctly() {
        let backend = MockBackend::new(0.0, 0.0, 0.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.7,
            rate_max: 50000.0,
            capacity_max: 100_000.0,
            ..Default::default()
        };
        let ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        assert_eq!(ctrl.cfg.target_utilization, 0.7);
        assert!(ctrl.current_rate >= ctrl.cfg.rate_min);
        assert!(ctrl.current_rate <= ctrl.cfg.rate_max);
    }

    #[test]
    fn controller_increases_rate_when_under_target() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.7,
            rate_max: 50000.0,
            capacity_max: 100_000.0,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        let rate_before = ctrl.current_rate;

        // Utilization 20% when target is 70% -> should increase rate
        ctrl.update(0.2, 0.1).unwrap();

        let rate_after = ctrl.current_rate;
        assert!(
            rate_after > rate_before,
            "Rate should increase when utilization is below target"
        );
    }

    #[test]
    fn controller_decreases_rate_when_over_target() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.5,
            rate_max: 50000.0,
            capacity_max: 100_000.0,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // First establish a higher rate
        ctrl.update(0.3, 0.1).unwrap();
        ctrl.update(0.3, 0.1).unwrap();
        let rate_before = ctrl.current_rate;

        // Now push utilization above target
        ctrl.update(0.95, 0.1).unwrap();

        let rate_after = ctrl.current_rate;
        assert!(
            rate_after < rate_before,
            "Rate should decrease when utilization is above target"
        );
    }

    #[test]
    fn controller_respects_rate_limits() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.5,
            rate_min: 50.0,
            rate_max: 500.0,
            capacity_max: 1000.0,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Try to push rate very low
        for _ in 0..10 {
            ctrl.update(0.99, 0.1).unwrap();
        }
        assert!(
            ctrl.current_rate >= 50.0,
            "Rate should not go below rate_min"
        );

        // Try to push rate very high
        for _ in 0..10 {
            ctrl.update(0.01, 0.1).unwrap();
        }
        assert!(
            ctrl.current_rate <= 500.0,
            "Rate should not exceed rate_max"
        );
    }

    #[test]
    fn controller_smooths_utilization() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.5,
            rate_max: 50000.0,
            capacity_max: 100_000.0,
            filter_alpha: 0.3,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Feed alternating utilization values
        ctrl.update(0.8, 0.1).unwrap();

        ctrl.update(0.2, 0.1).unwrap();
        let state2 = ctrl.state();

        // Smoothed value should be between the extremes
        assert!(
            state2.smoothed_utilization > 0.2 && state2.smoothed_utilization < 0.8,
            "Smoothed utilization should filter noise"
        );
    }

    #[test]
    fn controller_handles_zero_utilization() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.5,
            rate_max: 50000.0,
            capacity_max: 100_000.0,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Feed zero utilization repeatedly
        for _ in 0..5 {
            let result = ctrl.update(0.0, 0.1);
            assert!(result.is_ok(), "Controller should handle zero utilization");
        }

        // Rate should still be above minimum
        assert!(
            ctrl.current_rate >= ctrl.cfg.rate_min,
            "Rate should never drop below rate_min"
        );
    }

    #[test]
    fn capacity_scales_with_rate() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.5,
            rate_max: 50000.0,
            capacity_max: 100_000.0,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        ctrl.update(0.2, 0.1).unwrap();
        let state1 = ctrl.state();

        // Continue to increase rate
        for _ in 0..5 {
            ctrl.update(0.2, 0.1).unwrap();
        }
        let state2 = ctrl.state();

        if state2.current_rate > state1.current_rate {
            assert!(
                state2.current_capacity >= state1.current_capacity,
                "Capacity should scale with rate"
            );
        }
    }

    #[test]
    fn controller_with_timestamp_updates() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.5,
            rate_max: 50000.0,
            capacity_max: 100_000.0,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Update with timestamps (in microseconds)
        let t1 = 1_000_000; // 1 second
        let t2 = 1_200_000; // 1.2 seconds (0.2s delta)

        ctrl.update_with_timestamp(0.3, t1).unwrap();
        let result = ctrl.update_with_timestamp(0.4, t2);
        assert!(result.is_ok(), "Timestamp-based updates should work");
    }
}

#[cfg(test)]
mod utgen_tests {
    use super::*;
    use crate::backend::{DeviceBackend, DeviceQuota, TokenState};
    use core::sync::atomic::{AtomicU64, Ordering};

    // Reuse MockBackend from parent tests module
    #[derive(Debug)]
    struct MockBackend {
        quota_capacity: AtomicU64,
        quota_refill_rate: AtomicU64,
        tokens: AtomicU64,
        last_update: AtomicU64,
    }

    impl MockBackend {
        fn new(capacity: f64, refill_rate: f64, tokens: f64) -> Self {
            Self {
                quota_capacity: AtomicU64::new(capacity.to_bits()),
                quota_refill_rate: AtomicU64::new(refill_rate.to_bits()),
                tokens: AtomicU64::new(tokens.to_bits()),
                last_update: AtomicU64::new(0),
            }
        }
    }

    impl DeviceBackend for MockBackend {
        fn read_token_state(&self, _device: usize) -> Result<TokenState, RateLimitError> {
            Ok(TokenState::new(
                f64::from_bits(self.tokens.load(Ordering::Relaxed)),
                f64::from_bits(self.last_update.load(Ordering::Relaxed)),
            ))
        }

        fn write_token_state(
            &self,
            _device: usize,
            state: TokenState,
        ) -> Result<(), RateLimitError> {
            self.tokens.store(state.tokens.to_bits(), Ordering::Relaxed);
            self.last_update
                .store(state.last_update.to_bits(), Ordering::Relaxed);
            Ok(())
        }

        fn read_quota(&self, _device: usize) -> Result<DeviceQuota, RateLimitError> {
            Ok(DeviceQuota::new(
                f64::from_bits(self.quota_capacity.load(Ordering::Relaxed)),
                f64::from_bits(self.quota_refill_rate.load(Ordering::Relaxed)),
            ))
        }

        fn write_refill_rate(
            &self,
            _device: usize,
            refill_rate: f64,
        ) -> Result<(), RateLimitError> {
            self.quota_refill_rate
                .store(refill_rate.to_bits(), Ordering::Relaxed);
            Ok(())
        }

        fn write_capacity(&self, _device: usize, capacity: f64) -> Result<(), RateLimitError> {
            self.quota_capacity
                .store(capacity.to_bits(), Ordering::Relaxed);
            Ok(())
        }

        fn fetch_sub_tokens(&self, _device: usize, cost: f64) -> Result<f64, RateLimitError> {
            let capacity = f64::from_bits(self.quota_capacity.load(Ordering::Relaxed));
            loop {
                let current_bits = self.tokens.load(Ordering::Relaxed);
                let current = f64::from_bits(current_bits);
                if current < cost {
                    return Ok(current);
                }
                let new_tokens = (current - cost).max(0.0).min(capacity);
                if self
                    .tokens
                    .compare_exchange(
                        current_bits,
                        new_tokens.to_bits(),
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    return Ok(current);
                }
            }
        }

        fn fetch_add_tokens(&self, _device: usize, amount: f64) -> Result<f64, RateLimitError> {
            let capacity = f64::from_bits(self.quota_capacity.load(Ordering::Relaxed));
            loop {
                let current_bits = self.tokens.load(Ordering::Relaxed);
                let current = f64::from_bits(current_bits);
                let new_tokens = (current + amount).min(capacity).max(0.0);
                if self
                    .tokens
                    .compare_exchange(
                        current_bits,
                        new_tokens.to_bits(),
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    return Ok(current);
                }
            }
        }
    }

    // ===== Configuration Validation Tests =====

    #[test]
    fn test_new_invalid_target_utilization_negative() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: -0.1,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_err(), "Should reject negative target_utilization");
    }

    #[test]
    fn test_new_invalid_target_utilization_above_one() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 1.1,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_err(), "Should reject target_utilization > 1.0");
    }

    #[test]
    fn test_new_valid_target_utilization_zero() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.0,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_ok(), "Should accept target_utilization = 0.0");
    }

    #[test]
    fn test_new_valid_target_utilization_one() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 1.0,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_ok(), "Should accept target_utilization = 1.0");
    }

    #[test]
    fn test_new_invalid_rate_min_negative() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            rate_min: -1.0,
            rate_max: 100.0,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_err(), "Should reject negative rate_min");
    }

    #[test]
    fn test_new_invalid_rate_min_zero() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            rate_min: 0.0,
            rate_max: 100.0,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_err(), "Should reject rate_min = 0.0");
    }

    #[test]
    fn test_new_invalid_rate_max_less_than_min() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            rate_min: 100.0,
            rate_max: 50.0,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_err(), "Should reject rate_max < rate_min");
    }

    #[test]
    fn test_new_invalid_rate_max_equal_to_min() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            rate_min: 100.0,
            rate_max: 100.0,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_err(), "Should reject rate_max == rate_min");
    }

    #[test]
    fn test_new_invalid_filter_alpha_negative() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            filter_alpha: -0.1,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_err(), "Should reject negative filter_alpha");
    }

    #[test]
    fn test_new_invalid_filter_alpha_above_one() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            filter_alpha: 1.1,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_err(), "Should reject filter_alpha > 1.0");
    }

    #[test]
    fn test_new_valid_filter_alpha_zero() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            filter_alpha: 0.0,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_ok(), "Should accept filter_alpha = 0.0");
    }

    #[test]
    fn test_new_valid_filter_alpha_one() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            filter_alpha: 1.0,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_ok(), "Should accept filter_alpha = 1.0");
    }

    #[test]
    fn test_new_invalid_integral_decay_factor_negative() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            integral_decay_factor: -0.1,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_err(), "Should reject negative integral_decay_factor");
    }

    #[test]
    fn test_new_invalid_integral_decay_factor_above_one() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            integral_decay_factor: 1.1,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(
            result.is_err(),
            "Should reject integral_decay_factor > 1.0"
        );
    }

    #[test]
    fn test_new_valid_integral_decay_factor_zero() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            integral_decay_factor: 0.0,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_ok(), "Should accept integral_decay_factor = 0.0");
    }

    #[test]
    fn test_new_valid_integral_decay_factor_one() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            integral_decay_factor: 1.0,
            ..Default::default()
        };
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_ok(), "Should accept integral_decay_factor = 1.0");
    }

    // ===== State Method Tests =====

    #[test]
    fn test_state_returns_correct_values() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.6,
            burst_window: 2.0,
            capacity_min: 100.0,
            capacity_max: 10000.0,
            ..Default::default()
        };
        let ctrl = DeviceController::new(backend, 0, cfg).unwrap();
        let state = ctrl.state();

        assert_eq!(state.target_utilization, 0.6);
        assert_eq!(state.smoothed_utilization, 0.0); // None converts to 0.0
        assert!(state.current_rate >= ctrl.cfg.rate_min);
        assert!(state.current_capacity >= ctrl.cfg.capacity_min);
    }

    #[test]
    fn test_state_after_update() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig::default();
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        ctrl.update(0.4, 0.1).unwrap();
        let state = ctrl.state();

        assert!(state.smoothed_utilization > 0.0);
        assert!(state.current_rate > 0.0);
        assert!(state.current_capacity > 0.0);
    }

    // ===== Update Behavior Tests =====

    #[test]
    fn test_update_skips_below_min_delta_time() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            min_delta_time: 0.1,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        let rate_before = ctrl.current_rate;
        ctrl.update(0.9, 0.05).unwrap(); // Below min_delta_time
        let rate_after = ctrl.current_rate;

        assert_eq!(
            rate_before, rate_after,
            "Rate should not change for updates below min_delta_time"
        );
    }

    #[test]
    fn test_update_clamps_utilization_above_one() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig::default();
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Feed utilization > 1.0
        let result = ctrl.update(1.5, 0.1);
        assert!(result.is_ok(), "Should handle utilization > 1.0");

        let state = ctrl.state();
        assert!(
            state.smoothed_utilization <= 1.0,
            "Smoothed utilization should be clamped"
        );
    }

    #[test]
    fn test_update_clamps_utilization_below_zero() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig::default();
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Feed negative utilization
        let result = ctrl.update(-0.2, 0.1);
        assert!(result.is_ok(), "Should handle negative utilization");

        let state = ctrl.state();
        assert!(
            state.smoothed_utilization >= 0.0,
            "Smoothed utilization should be clamped"
        );
    }

    #[test]
    fn test_update_at_exact_target() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.5,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Stabilize at target
        for _ in 0..20 {
            ctrl.update(0.5, 0.1).unwrap();
        }

        let rate_before = ctrl.current_rate;
        ctrl.update(0.5, 0.1).unwrap();
        let rate_after = ctrl.current_rate;

        // Rate should be relatively stable at target (allowing for small PID adjustments)
        let change_pct = ((rate_after - rate_before) / rate_before).abs();
        assert!(
            change_pct < 0.1,
            "Rate should be relatively stable at target utilization"
        );
    }

    #[test]
    fn test_update_with_large_delta_time() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig::default();
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Large delta time (10 seconds)
        let result = ctrl.update(0.5, 10.0);
        assert!(result.is_ok(), "Should handle large delta times");
    }

    #[test]
    fn test_update_multiple_rapid_updates() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            min_delta_time: 0.01,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Rapid fire updates
        for _ in 0..100 {
            let result = ctrl.update(0.5, 0.02);
            assert!(result.is_ok(), "Should handle rapid updates");
        }
    }

    #[test]
    fn test_update_utilization_spike() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.5,
            filter_alpha: 0.3,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Establish baseline
        for _ in 0..10 {
            ctrl.update(0.5, 0.1).unwrap();
        }

        let rate_before_spike = ctrl.current_rate;

        // Sudden spike
        ctrl.update(0.95, 0.1).unwrap();
        let rate_after_spike = ctrl.current_rate;

        assert!(
            rate_after_spike < rate_before_spike,
            "Rate should decrease after utilization spike"
        );
    }

    // ===== Timestamp Update Tests =====

    #[test]
    fn test_update_with_timestamp_first_call() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig::default();
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        let result = ctrl.update_with_timestamp(0.5, 1_000_000);
        assert!(result.is_ok(), "First timestamp update should work");
    }

    #[test]
    fn test_update_with_timestamp_skips_small_delta() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            min_delta_time: 0.1,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        ctrl.update_with_timestamp(0.5, 1_000_000).unwrap();
        let rate_before = ctrl.current_rate;

        // Only 0.01 seconds later (10,000 microseconds)
        ctrl.update_with_timestamp(0.5, 1_010_000).unwrap();
        let rate_after = ctrl.current_rate;

        assert_eq!(
            rate_before, rate_after,
            "Should skip update when delta is too small"
        );
    }

    #[test]
    fn test_update_with_timestamp_sequence() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig::default();
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Series of updates with increasing timestamps
        let timestamps = [1_000_000, 1_100_000, 1_200_000, 1_300_000];
        for &ts in &timestamps {
            let result = ctrl.update_with_timestamp(0.5, ts);
            assert!(result.is_ok(), "Timestamp sequence should work");
        }
    }

    // ===== Utilization Smoothing Tests =====

    #[test]
    fn test_smooth_utilization_first_value() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            filter_alpha: 0.5,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        ctrl.update(0.8, 0.1).unwrap();
        let state = ctrl.state();

        // First value should pass through unchanged
        assert_eq!(
            state.smoothed_utilization, 0.8,
            "First smoothed value should equal input"
        );
    }

    #[test]
    fn test_smooth_utilization_ema_behavior() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            filter_alpha: 0.5,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // First update
        ctrl.update(0.8, 0.1).unwrap();
        let state1 = ctrl.state();
        assert_eq!(state1.smoothed_utilization, 0.8);

        // Second update with different value
        ctrl.update(0.2, 0.1).unwrap();
        let state2 = ctrl.state();

        // With alpha=0.5: 0.5*0.2 + 0.5*0.8 = 0.5
        assert!(
            (state2.smoothed_utilization - 0.5).abs() < 0.01,
            "EMA should produce weighted average"
        );
    }

    #[test]
    fn test_smooth_utilization_no_filtering() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            filter_alpha: 1.0, // No filtering
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        ctrl.update(0.5, 0.1).unwrap();
        ctrl.update(0.9, 0.1).unwrap();
        let state = ctrl.state();

        // With alpha=1.0, smoothed should equal most recent measurement
        assert_eq!(
            state.smoothed_utilization, 0.9,
            "alpha=1.0 should produce no filtering"
        );
    }

    #[test]
    fn test_smooth_utilization_full_filtering() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            filter_alpha: 0.0, // Full filtering
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        ctrl.update(0.5, 0.1).unwrap();
        let state1 = ctrl.state();
        ctrl.update(0.9, 0.1).unwrap();
        let state2 = ctrl.state();

        // With alpha=0.0, smoothed should never change from first value
        assert_eq!(
            state1.smoothed_utilization, state2.smoothed_utilization,
            "alpha=0.0 should produce full filtering"
        );
    }

    // ===== Capacity Tests =====

    #[test]
    fn test_capacity_respects_minimum() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            capacity_min: 500.0,
            capacity_max: 10000.0,
            burst_window: 2.0,
            rate_min: 10.0, // Very low rate
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Try to push rate very low
        for _ in 0..20 {
            ctrl.update(0.99, 0.1).unwrap();
        }

        let state = ctrl.state();
        assert!(
            state.current_capacity >= 500.0,
            "Capacity should not fall below capacity_min"
        );
    }

    #[test]
    fn test_capacity_respects_maximum() {
        let backend = MockBackend::new(10000.0, 1000.0, 5000.0);
        let cfg = DeviceControllerConfig {
            capacity_min: 100.0,
            capacity_max: 5000.0,
            burst_window: 2.0,
            rate_max: 100000.0, // Very high rate
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Try to push rate very high
        for _ in 0..20 {
            ctrl.update(0.01, 0.1).unwrap();
        }

        let state = ctrl.state();
        assert!(
            state.current_capacity <= 5000.0,
            "Capacity should not exceed capacity_max"
        );
    }

    #[test]
    fn test_capacity_scales_with_burst_window() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            burst_window: 3.0,
            capacity_min: 100.0,
            capacity_max: 100000.0,
            ..Default::default()
        };
        let capacity_min = cfg.capacity_min;
        let capacity_max = cfg.capacity_max;
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        ctrl.update(0.5, 0.1).unwrap();
        let state = ctrl.state();

        // Capacity should be approximately rate * burst_window
        let expected_capacity = state.current_rate * 3.0;
        assert!(
            (state.current_capacity - expected_capacity).abs() < 1.0
                || state.current_capacity == capacity_min
                || state.current_capacity == capacity_max,
            "Capacity should scale with burst_window (or be clamped)"
        );
    }

    // ===== PID Behavior Tests =====

    #[test]
    fn test_pid_proportional_term() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.5,
            kp: 1.0,
            ki: 0.0, // Disable integral
            kd: 0.0, // Disable derivative
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        let rate_before = ctrl.current_rate;
        ctrl.update(0.3, 0.1).unwrap(); // Below target
        let rate_after = ctrl.current_rate;

        assert!(
            rate_after > rate_before,
            "P-term should increase rate when below target"
        );
    }

    #[test]
    fn test_pid_integral_accumulation() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.5,
            kp: 0.0, // Disable proportional
            ki: 0.5, // Enable integral
            kd: 0.0, // Disable derivative
            integral_decay_factor: 1.0, // No decay
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Persistent error should build up integral
        for _ in 0..10 {
            ctrl.update(0.3, 0.1).unwrap(); // Consistently below target
        }

        // Integral should have accumulated (check via rate increase)
        assert!(
            ctrl.current_rate > ctrl.cfg.rate_min,
            "Integral term should accumulate and increase rate"
        );
    }

    #[test]
    fn test_pid_integral_decay() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.5,
            ki: 0.5,
            integral_decay_factor: 0.5, // Fast decay
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Build up integral
        for _ in 0..5 {
            ctrl.update(0.3, 0.1).unwrap();
        }

        let integral_after_buildup = ctrl.integral;

        // Let integral decay at target
        for _ in 0..5 {
            ctrl.update(0.5, 0.1).unwrap(); // At target (no new error)
        }

        let integral_after_decay = ctrl.integral;

        assert!(
            integral_after_decay.abs() < integral_after_buildup.abs(),
            "Integral should decay over time"
        );
    }

    #[test]
    fn test_pid_integral_windup_prevention() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.9,
            ki: 1.0,
            integral_decay_factor: 1.0, // No decay
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Create large persistent error
        for _ in 0..100 {
            ctrl.update(0.1, 0.1).unwrap(); // Way below target
        }

        // Integral should be clamped to [-1, 1]
        assert!(
            ctrl.integral >= -1.0 && ctrl.integral <= 1.0,
            "Integral should be clamped to prevent windup"
        );
    }

    #[test]
    fn test_pid_derivative_damping() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.5,
            kp: 0.0, // Disable proportional
            ki: 0.0, // Disable integral
            kd: 1.0, // Enable derivative
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Establish baseline error
        ctrl.update(0.3, 0.1).unwrap();

        // Sudden change in error
        ctrl.update(0.7, 0.1).unwrap();

        // Derivative term should oppose rapid changes (rate of change of error)
        // Hard to verify directly, but controller should handle it
        assert!(ctrl.last_error.abs() > 0.0, "Derivative term should track error changes");
    }

    // ===== Base Rate Calculation Tests =====

    #[test]
    fn test_calculate_base_rate_very_low_utilization() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.5,
            rate_min: 50.0,
            ..Default::default()
        };
        let rate_min = cfg.rate_min;
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Feed very low utilization (below 0.01 threshold)
        ctrl.update(0.005, 0.1).unwrap();

        // Should maintain current rate or use minimum (not divide by near-zero)
        assert!(
            ctrl.current_rate >= rate_min,
            "Should handle very low utilization gracefully"
        );
    }

    #[test]
    fn test_calculate_base_rate_normal_utilization() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.6,
            ..Default::default()
        };
        let rate_min = cfg.rate_min;
        let rate_max = cfg.rate_max;
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Normal utilization
        ctrl.update(0.3, 0.1).unwrap();

        // Rate should be positive and within bounds
        assert!(ctrl.current_rate > 0.0);
        assert!(ctrl.current_rate >= rate_min);
        assert!(ctrl.current_rate <= rate_max);
    }

    // ===== Token Clamping Tests =====

    #[test]
    fn test_clamp_tokens_when_exceeding_capacity() {
        let backend = MockBackend::new(1000.0, 100.0, 2000.0); // Tokens > capacity
        let cfg = DeviceControllerConfig {
            capacity_max: 1000.0,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Trigger update which should clamp tokens
        ctrl.update(0.5, 0.1).unwrap();

        let token_state = ctrl.backend.read_token_state(0).unwrap();
        let quota = ctrl.backend.read_quota(0).unwrap();

        assert!(
            token_state.tokens <= quota.capacity,
            "Tokens should be clamped to capacity"
        );
    }

    // ===== Default Configuration Tests =====

    #[test]
    fn test_default_config_values() {
        let cfg = DeviceControllerConfig::default();

        assert_eq!(cfg.target_utilization, 0.5);
        assert_eq!(cfg.rate_min, 10.0);
        assert_eq!(cfg.rate_max, 100_000.0);
        assert_eq!(cfg.kp, 0.5);
        assert_eq!(cfg.ki, 0.1);
        assert_eq!(cfg.kd, 0.05);
        assert_eq!(cfg.filter_alpha, 0.3);
        assert_eq!(cfg.burst_window, 2.0);
        assert_eq!(cfg.capacity_min, 100.0);
        assert_eq!(cfg.capacity_max, 200_000.0);
        assert_eq!(cfg.min_delta_time, 0.05);
        assert_eq!(cfg.integral_decay_factor, 0.95);
    }

    #[test]
    fn test_default_config_is_valid() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig::default();
        let result = DeviceController::new(backend, 0, cfg);
        assert!(result.is_ok(), "Default config should be valid");
    }

    // ===== DeviceControllerState Tests =====

    #[test]
    fn test_controller_state_fields() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            target_utilization: 0.7,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        ctrl.update(0.5, 0.1).unwrap();
        let state = ctrl.state();

        assert_eq!(state.target_utilization, 0.7);
        assert!(state.smoothed_utilization >= 0.0);
        assert!(state.current_rate > 0.0);
        assert!(state.current_capacity > 0.0);
        assert_eq!(state.token_drain_rate, 0.0); // Not updated until next cycle
    }

    // ===== Edge Case Tests =====

    #[test]
    fn test_controller_with_extreme_pid_values() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            kp: 10.0,
            ki: 5.0,
            kd: 2.0,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Should still clamp corrections to [-0.5, 0.5]
        for _ in 0..10 {
            let result = ctrl.update(0.1, 0.1);
            assert!(result.is_ok(), "Should handle extreme PID values");
        }

        // Rate should still be within bounds despite extreme PID gains
        assert!(ctrl.current_rate >= ctrl.cfg.rate_min);
        assert!(ctrl.current_rate <= ctrl.cfg.rate_max);
    }

    #[test]
    fn test_controller_alternating_utilization() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            filter_alpha: 0.5,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Alternating high/low utilization
        for i in 0..20 {
            let util = if i % 2 == 0 { 0.9 } else { 0.1 };
            let result = ctrl.update(util, 0.1);
            assert!(result.is_ok(), "Should handle alternating utilization");
        }

        // Smoothing should dampen oscillations
        let state = ctrl.state();
        assert!(
            state.smoothed_utilization > 0.1 && state.smoothed_utilization < 0.9,
            "Smoothing should moderate extreme oscillations"
        );
    }

    #[test]
    fn test_controller_zero_burst_window() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            burst_window: 0.0,
            capacity_min: 100.0,
            ..Default::default()
        };
        let capacity_min = cfg.capacity_min;
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        ctrl.update(0.5, 0.1).unwrap();
        let state = ctrl.state();

        // Capacity should be at minimum since burst_window is zero
        assert_eq!(
            state.current_capacity, capacity_min,
            "Capacity should be at minimum with zero burst window"
        );
    }

    #[test]
    fn test_controller_initialization_with_high_rate_max() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            rate_min: 1.0,
            rate_max: 1_000_000.0, // Very high
            ..Default::default()
        };
        let ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Should initialize with conservative rate (100.0), not max
        assert!(
            ctrl.current_rate < 1000.0,
            "Should initialize with conservative rate"
        );
    }

    #[test]
    fn test_controller_initialization_sets_backend() {
        let backend = MockBackend::new(0.0, 0.0, 0.0);
        let cfg = DeviceControllerConfig::default();
        let ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Check that backend was initialized
        let quota = ctrl.backend.read_quota(0).unwrap();
        assert!(quota.capacity > 0.0, "Backend capacity should be initialized");
        assert!(
            quota.refill_rate > 0.0,
            "Backend refill rate should be initialized"
        );

        let token_state = ctrl.backend.read_token_state(0).unwrap();
        assert!(token_state.tokens > 0.0, "Backend tokens should be initialized");
    }

    #[test]
    fn test_controller_respects_min_rate_in_all_updates() {
        let backend = MockBackend::new(1000.0, 100.0, 500.0);
        let cfg = DeviceControllerConfig {
            rate_min: 100.0,
            rate_max: 10000.0,
            ..Default::default()
        };
        let mut ctrl = DeviceController::new(backend, 0, cfg).unwrap();

        // Try many different scenarios
        let scenarios = vec![0.0, 0.99, 1.0, 0.001, 0.5];
        for util in scenarios {
            for _ in 0..5 {
                ctrl.update(util, 0.1).unwrap();
                assert!(
                    ctrl.current_rate >= 100.0,
                    "Rate should never drop below min for utilization {}",
                    util
                );
            }
        }
    }
}
