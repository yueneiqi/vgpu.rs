use std::time::{SystemTime, UNIX_EPOCH};

use crate::backend::DeviceBackend;
use crate::{RateLimitError, Result};

/// Configuration for estimating kernel cost when updating the bucket.
#[derive(Debug, Clone)]
pub struct KernelLimiterConfig {
    /// Minimum number of tokens any kernel launch will consume.
    pub min_cost: f64,
    /// Maximum number of tokens a kernel launch can consume.
    pub max_cost: f64,
    /// Controls how quickly the sigmoid-style curve approaches `max_cost` as total threads grow.
    pub curve_scale: f64,
}

impl Default for KernelLimiterConfig {
    fn default() -> Self {
        Self {
            min_cost: 0.1,
            max_cost: 10.0,
            // Larger values make the curve flatter; 400k threads gets ~86% of max cost.
            curve_scale: 400_000.0,
        }
    }
}

/// Token-bucket limiter that can be called from the CUDA launch hook.
#[derive(Debug)]
pub struct KernelLimiter<B: DeviceBackend> {
    backend: B,
    cfg: KernelLimiterConfig,
}

impl<B: DeviceBackend> KernelLimiter<B> {
    pub fn new(backend: B) -> Self {
        Self::with_config(backend, KernelLimiterConfig::default())
    }

    pub fn with_config(backend: B, cfg: KernelLimiterConfig) -> Self {
        Self { backend, cfg }
    }

    /// Attempt to consume tokens at the current time.
    pub fn try_acquire(
        &self,
        device: usize,
        grid_count: u32,
        block_count: u32,
    ) -> Result<bool, RateLimitError> {
        let now = Self::now_seconds();
        self.try_acquire_at(device, grid_count, block_count, now)
    }

    /// Deterministic variant useful for testing.
    ///
    /// Note: This method only attempts to consume tokens. Token refilling
    /// is handled by the hypervisor side, which periodically adds tokens
    /// based on the refill_rate adjusted by the PID controller.
    pub fn try_acquire_at(
        &self,
        device: usize,
        grid_count: u32,
        block_count: u32,
        _now: f64,
    ) -> Result<bool, RateLimitError> {
        let cost = self.estimate_kernel_cost(grid_count, block_count);

        // Atomically consume tokens if available
        let tokens_before = self.backend.fetch_sub_tokens(device, cost)?;

        // Check if we had enough tokens before the subtraction
        Ok(tokens_before >= cost)
    }

    /// Inspect the current token count (without refilling).
    pub fn current_tokens(&self, device: usize) -> Result<f64, RateLimitError> {
        let state = self.backend.read_token_state(device)?;
        Ok(state.tokens)
    }

    fn now_seconds() -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64()
    }

    fn estimate_kernel_cost(&self, grid_count: u32, block_count: u32) -> f64 {
        let total_threads = (grid_count.max(1) as f64) * (block_count.max(1) as f64);
        let scale = self.cfg.curve_scale.max(f64::EPSILON);
        let curve = 1.0 - (-(total_threads / scale)).exp();
        let span = (self.cfg.max_cost - self.cfg.min_cost).max(0.0);
        let cost = self.cfg.min_cost + curve * span;
        cost.max(self.cfg.min_cost)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{DeviceBackend, DeviceQuota, TokenState};
    use std::sync::{Arc, Mutex};

    #[derive(Debug, Clone)]
    struct MockBackend {
        quota: Arc<Mutex<DeviceQuota>>,
        state: Arc<Mutex<TokenState>>,
    }

    impl MockBackend {
        fn new(capacity: f64, refill_rate: f64, tokens: f64) -> Self {
            Self {
                quota: Arc::new(Mutex::new(DeviceQuota::new(capacity, refill_rate))),
                state: Arc::new(Mutex::new(TokenState::new(tokens, 0.0))),
            }
        }

        fn tokens(&self) -> f64 {
            self.state.lock().unwrap().tokens
        }
    }

    impl DeviceBackend for MockBackend {
        fn read_token_state(&self, _device: usize) -> Result<TokenState, RateLimitError> {
            Ok(*self.state.lock().unwrap())
        }

        fn write_token_state(
            &self,
            _device: usize,
            state: TokenState,
        ) -> Result<(), RateLimitError> {
            *self.state.lock().unwrap() = state;
            Ok(())
        }

        fn read_quota(&self, _device: usize) -> Result<DeviceQuota, RateLimitError> {
            Ok(*self.quota.lock().unwrap())
        }

        fn write_refill_rate(
            &self,
            _device: usize,
            refill_rate: f64,
        ) -> Result<(), RateLimitError> {
            self.quota.lock().unwrap().refill_rate = refill_rate;
            Ok(())
        }

        fn write_capacity(&self, _device: usize, capacity: f64) -> Result<(), RateLimitError> {
            self.quota.lock().unwrap().capacity = capacity;
            Ok(())
        }

        fn fetch_sub_tokens(&self, _device: usize, cost: f64) -> Result<f64, RateLimitError> {
            let mut state = self.state.lock().unwrap();
            let before = state.tokens;
            if before < cost {
                return Ok(before);
            }
            state.tokens = (state.tokens - cost).max(0.0);
            Ok(before)
        }

        fn fetch_add_tokens(&self, _device: usize, amount: f64) -> Result<f64, RateLimitError> {
            let mut state = self.state.lock().unwrap();
            let capacity = self.quota.lock().unwrap().capacity;
            let before = state.tokens;
            state.tokens = (state.tokens + amount).min(capacity).max(0.0);
            Ok(before)
        }
    }

    #[test]
    fn admits_when_tokens_available() {
        // 5.0 tokens is more than enough when max_cost is capped at 2 tokens.
        let backend = MockBackend::new(10.0, 5.0, 5.0);
        let cfg = KernelLimiterConfig {
            min_cost: 0.1,
            max_cost: 2.0,
            curve_scale: 10_000.0,
        };
        let limiter = KernelLimiter::with_config(backend.clone(), cfg);
        let allowed = limiter.try_acquire_at(0, 16, 256, 1.0).unwrap();
        assert!(allowed, "should allow when tokens are sufficient");
        assert!(
            backend.tokens() > 0.0,
            "should consume a bounded amount of tokens"
        );
    }

    #[test]
    fn denies_when_tokens_insufficient() {
        // Curve-based model still consumes at least min_cost per kernel.
        // So we need very low tokens to trigger denial
        let backend = MockBackend::new(5.0, 0.0, 0.05);
        let limiter = KernelLimiter::new(backend);
        let allowed = limiter.try_acquire_at(0, 32, 256, 1.0).unwrap();
        assert!(!allowed, "should deny when tokens are insufficient");
    }

    #[test]
    fn tokens_remain_low_until_hypervisor_refills() {
        // Without hypervisor refilling, tokens won't automatically increase
        let backend = MockBackend::new(10.0, 2.0, 0.0);
        let limiter = KernelLimiter::new(backend);
        assert!(
            !limiter.try_acquire_at(0, 4, 64, 0.1).unwrap(),
            "should deny when tokens are zero"
        );
        // Time passing doesn't matter - hypervisor must refill
        assert!(
            !limiter.try_acquire_at(0, 4, 64, 10.0).unwrap(),
            "should still deny even after time passes"
        );
    }

    #[test]
    fn curve_cost_respects_bounds() {
        let cfg = KernelLimiterConfig {
            min_cost: 0.5,
            max_cost: 2.0,
            curve_scale: 1_000.0,
        };

        let backend = MockBackend::new(50.0, 5.0, 50.0);
        let limiter = KernelLimiter::with_config(backend.clone(), cfg.clone());
        let allowed = limiter.try_acquire_at(0, 1, 1, 0.0).unwrap();
        assert!(allowed, "should allow with ample tokens");

        let consumed_small = 50.0 - backend.tokens();
        assert!(
            consumed_small >= cfg.min_cost - 1e-6,
            "small kernels should respect min cost"
        );
        assert!(
            consumed_small <= cfg.max_cost + 1e-6,
            "small kernels should remain within bounds"
        );

        let backend_large = MockBackend::new(50.0, 5.0, 50.0);
        let limiter_large = KernelLimiter::with_config(backend_large.clone(), cfg.clone());
        let allowed_large = limiter_large
            .try_acquire_at(0, 1_000_000, 2_048, 0.0)
            .unwrap();
        assert!(
            allowed_large,
            "should allow large kernels when tokens sufficient"
        );
        let consumed_large = 50.0 - backend_large.tokens();
        assert!(
            consumed_large <= cfg.max_cost + 1e-6,
            "large kernels should not exceed max cost"
        );
        assert!(
            consumed_large >= cfg.min_cost - 1e-6,
            "large kernels should still be >= min cost"
        );
    }
}

#[cfg(test)]
mod utgen_tests {
    use super::*;
    use crate::backend::{DeviceBackend, DeviceQuota, TokenState};
    use std::sync::{Arc, Mutex};

    // MockBackend for testing
    #[derive(Debug, Clone)]
    struct MockBackend {
        quota: Arc<Mutex<DeviceQuota>>,
        state: Arc<Mutex<TokenState>>,
        fail_read_token_state: Arc<Mutex<bool>>,
        fail_fetch_sub: Arc<Mutex<bool>>,
    }

    impl MockBackend {
        fn new(capacity: f64, refill_rate: f64, tokens: f64) -> Self {
            Self {
                quota: Arc::new(Mutex::new(DeviceQuota::new(capacity, refill_rate))),
                state: Arc::new(Mutex::new(TokenState::new(tokens, 0.0))),
                fail_read_token_state: Arc::new(Mutex::new(false)),
                fail_fetch_sub: Arc::new(Mutex::new(false)),
            }
        }

        fn tokens(&self) -> f64 {
            self.state.lock().unwrap().tokens
        }

        fn set_fail_read_token_state(&self, fail: bool) {
            *self.fail_read_token_state.lock().unwrap() = fail;
        }

        fn set_fail_fetch_sub(&self, fail: bool) {
            *self.fail_fetch_sub.lock().unwrap() = fail;
        }
    }

    impl DeviceBackend for MockBackend {
        fn read_token_state(&self, _device: usize) -> Result<TokenState, RateLimitError> {
            if *self.fail_read_token_state.lock().unwrap() {
                use error_stack::IntoReport;
                return Err(RateLimitError::storage_failure("simulated read failure")
                    .into_report());
            }
            Ok(*self.state.lock().unwrap())
        }

        fn write_token_state(
            &self,
            _device: usize,
            state: TokenState,
        ) -> Result<(), RateLimitError> {
            *self.state.lock().unwrap() = state;
            Ok(())
        }

        fn read_quota(&self, _device: usize) -> Result<DeviceQuota, RateLimitError> {
            Ok(*self.quota.lock().unwrap())
        }

        fn write_refill_rate(
            &self,
            _device: usize,
            refill_rate: f64,
        ) -> Result<(), RateLimitError> {
            self.quota.lock().unwrap().refill_rate = refill_rate;
            Ok(())
        }

        fn write_capacity(&self, _device: usize, capacity: f64) -> Result<(), RateLimitError> {
            self.quota.lock().unwrap().capacity = capacity;
            Ok(())
        }

        fn fetch_sub_tokens(&self, _device: usize, cost: f64) -> Result<f64, RateLimitError> {
            if *self.fail_fetch_sub.lock().unwrap() {
                use error_stack::IntoReport;
                return Err(
                    RateLimitError::storage_failure("simulated fetch_sub failure").into_report()
                );
            }
            let mut state = self.state.lock().unwrap();
            let before = state.tokens;
            if before < cost {
                return Ok(before);
            }
            state.tokens = (state.tokens - cost).max(0.0);
            Ok(before)
        }

        fn fetch_add_tokens(&self, _device: usize, amount: f64) -> Result<f64, RateLimitError> {
            let mut state = self.state.lock().unwrap();
            let capacity = self.quota.lock().unwrap().capacity;
            let before = state.tokens;
            state.tokens = (state.tokens + amount).min(capacity).max(0.0);
            Ok(before)
        }
    }

    // Tests for KernelLimiterConfig

    #[test]
    fn test_kernel_limiter_config_default() {
        let cfg = KernelLimiterConfig::default();
        assert_eq!(cfg.min_cost, 0.1);
        assert_eq!(cfg.max_cost, 10.0);
        assert_eq!(cfg.curve_scale, 400_000.0);
    }

    #[test]
    fn test_kernel_limiter_config_custom() {
        let cfg = KernelLimiterConfig {
            min_cost: 1.0,
            max_cost: 20.0,
            curve_scale: 500_000.0,
        };
        assert_eq!(cfg.min_cost, 1.0);
        assert_eq!(cfg.max_cost, 20.0);
        assert_eq!(cfg.curve_scale, 500_000.0);
    }

    #[test]
    fn test_kernel_limiter_config_clone() {
        let cfg1 = KernelLimiterConfig {
            min_cost: 0.5,
            max_cost: 5.0,
            curve_scale: 100_000.0,
        };
        let cfg2 = cfg1.clone();
        assert_eq!(cfg1.min_cost, cfg2.min_cost);
        assert_eq!(cfg1.max_cost, cfg2.max_cost);
        assert_eq!(cfg1.curve_scale, cfg2.curve_scale);
    }

    // Tests for KernelLimiter constructors

    #[test]
    fn test_kernel_limiter_new() {
        let backend = MockBackend::new(10.0, 1.0, 5.0);
        let limiter = KernelLimiter::new(backend);
        // Should use default config
        assert_eq!(limiter.cfg.min_cost, 0.1);
        assert_eq!(limiter.cfg.max_cost, 10.0);
        assert_eq!(limiter.cfg.curve_scale, 400_000.0);
    }

    #[test]
    fn test_kernel_limiter_with_config() {
        let backend = MockBackend::new(10.0, 1.0, 5.0);
        let cfg = KernelLimiterConfig {
            min_cost: 2.0,
            max_cost: 15.0,
            curve_scale: 200_000.0,
        };
        let limiter = KernelLimiter::with_config(backend, cfg.clone());
        assert_eq!(limiter.cfg.min_cost, cfg.min_cost);
        assert_eq!(limiter.cfg.max_cost, cfg.max_cost);
        assert_eq!(limiter.cfg.curve_scale, cfg.curve_scale);
    }

    // Tests for try_acquire and try_acquire_at

    #[test]
    fn test_try_acquire_sufficient_tokens() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let limiter = KernelLimiter::new(backend.clone());
        let result = limiter.try_acquire_at(0, 10, 10, 1.0).unwrap();
        assert!(result, "should succeed with sufficient tokens");
        assert!(backend.tokens() < 10.0, "tokens should be consumed");
    }

    #[test]
    fn test_try_acquire_insufficient_tokens() {
        let backend = MockBackend::new(10.0, 1.0, 0.01);
        let limiter = KernelLimiter::new(backend.clone());
        let result = limiter.try_acquire_at(0, 100, 100, 1.0).unwrap();
        assert!(!result, "should fail with insufficient tokens");
    }

    #[test]
    fn test_try_acquire_exact_tokens() {
        let cfg = KernelLimiterConfig {
            min_cost: 1.0,
            max_cost: 1.0,
            curve_scale: 1_000.0,
        };
        let backend = MockBackend::new(10.0, 1.0, 1.0);
        let limiter = KernelLimiter::with_config(backend.clone(), cfg);
        let result = limiter.try_acquire_at(0, 1, 1, 1.0).unwrap();
        assert!(result, "should succeed with exact tokens");
        assert!(backend.tokens() < 1.0, "tokens should be consumed");
    }

    #[test]
    fn test_try_acquire_zero_grid_count() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let limiter = KernelLimiter::new(backend.clone());
        // Zero grid count gets normalized to at least 1
        let result = limiter.try_acquire_at(0, 0, 256, 1.0).unwrap();
        assert!(result, "should handle zero grid count");
        assert!(backend.tokens() < 10.0, "tokens should be consumed");
    }

    #[test]
    fn test_try_acquire_zero_block_count() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let limiter = KernelLimiter::new(backend.clone());
        // Zero block count gets normalized to at least 1
        let result = limiter.try_acquire_at(0, 256, 0, 1.0).unwrap();
        assert!(result, "should handle zero block count");
        assert!(backend.tokens() < 10.0, "tokens should be consumed");
    }

    #[test]
    fn test_try_acquire_both_zero_counts() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let limiter = KernelLimiter::new(backend.clone());
        // Both zero should result in minimum cost
        let result = limiter.try_acquire_at(0, 0, 0, 1.0).unwrap();
        assert!(result, "should handle both zero counts");
        let consumed = 10.0 - backend.tokens();
        assert!(consumed >= 0.1 - 1e-6, "should consume at least min_cost");
    }

    #[test]
    fn test_try_acquire_very_large_kernel() {
        let backend = MockBackend::new(100.0, 1.0, 100.0);
        let limiter = KernelLimiter::new(backend.clone());
        let result = limiter
            .try_acquire_at(0, u32::MAX / 2, u32::MAX / 2, 1.0)
            .unwrap();
        assert!(result, "should handle very large kernel");
        let consumed = 100.0 - backend.tokens();
        // Should approach max_cost (10.0 by default)
        assert!(consumed <= 10.0 + 1e-6, "should not exceed max_cost");
    }

    #[test]
    fn test_try_acquire_multiple_until_exhausted() {
        let cfg = KernelLimiterConfig {
            min_cost: 1.0,
            max_cost: 1.0,
            curve_scale: 1_000.0,
        };
        let backend = MockBackend::new(10.0, 1.0, 5.0);
        let limiter = KernelLimiter::with_config(backend.clone(), cfg);

        // First acquisition should succeed
        assert!(limiter.try_acquire_at(0, 10, 10, 1.0).unwrap());
        // Second acquisition should succeed
        assert!(limiter.try_acquire_at(0, 10, 10, 2.0).unwrap());
        // Third acquisition should succeed
        assert!(limiter.try_acquire_at(0, 10, 10, 3.0).unwrap());
        // Fourth acquisition should succeed
        assert!(limiter.try_acquire_at(0, 10, 10, 4.0).unwrap());
        // Fifth acquisition should succeed
        assert!(limiter.try_acquire_at(0, 10, 10, 5.0).unwrap());

        // Sixth acquisition should fail (no tokens left)
        assert!(!limiter.try_acquire_at(0, 10, 10, 6.0).unwrap());
    }

    #[test]
    fn test_try_acquire_uses_current_time() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let limiter = KernelLimiter::new(backend.clone());
        // try_acquire should work with current system time
        let result = limiter.try_acquire(0, 10, 10).unwrap();
        assert!(result, "should succeed with current time");
        assert!(backend.tokens() < 10.0, "tokens should be consumed");
    }

    #[test]
    fn test_try_acquire_different_devices() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let limiter = KernelLimiter::new(backend.clone());
        // Device ID is passed through but doesn't affect mock behavior
        let result1 = limiter.try_acquire_at(0, 10, 10, 1.0).unwrap();
        assert!(result1);
        let tokens_after_first = backend.tokens();

        let result2 = limiter.try_acquire_at(1, 10, 10, 2.0).unwrap();
        assert!(result2);
        // Both calls consume from the same backend in this test
        assert!(backend.tokens() < tokens_after_first);
    }

    // Tests for current_tokens

    #[test]
    fn test_current_tokens_initial() {
        let backend = MockBackend::new(10.0, 1.0, 5.0);
        let limiter = KernelLimiter::new(backend);
        let tokens = limiter.current_tokens(0).unwrap();
        assert_eq!(tokens, 5.0);
    }

    #[test]
    fn test_current_tokens_after_acquire() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let limiter = KernelLimiter::new(backend.clone());
        let initial = limiter.current_tokens(0).unwrap();
        assert_eq!(initial, 10.0);

        limiter.try_acquire_at(0, 10, 10, 1.0).unwrap();
        let after = limiter.current_tokens(0).unwrap();
        assert!(after < initial, "tokens should decrease after acquire");
    }

    #[test]
    fn test_current_tokens_zero() {
        let backend = MockBackend::new(10.0, 1.0, 0.0);
        let limiter = KernelLimiter::new(backend);
        let tokens = limiter.current_tokens(0).unwrap();
        assert_eq!(tokens, 0.0);
    }

    #[test]
    fn test_current_tokens_backend_error() {
        let backend = MockBackend::new(10.0, 1.0, 5.0);
        backend.set_fail_read_token_state(true);
        let limiter = KernelLimiter::new(backend);
        let result = limiter.current_tokens(0);
        assert!(result.is_err(), "should propagate backend error");
    }

    // Tests for estimate_kernel_cost

    #[test]
    fn test_estimate_kernel_cost_minimum() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let cfg = KernelLimiterConfig {
            min_cost: 0.5,
            max_cost: 10.0,
            curve_scale: 100_000.0,
        };
        let limiter = KernelLimiter::with_config(backend, cfg.clone());
        let cost = limiter.estimate_kernel_cost(1, 1);
        assert!(
            cost >= cfg.min_cost - 1e-6,
            "small kernel should be at least min_cost"
        );
        assert!(
            cost <= cfg.max_cost + 1e-6,
            "cost should not exceed max_cost"
        );
    }

    #[test]
    fn test_estimate_kernel_cost_maximum() {
        let backend = MockBackend::new(100.0, 1.0, 100.0);
        let cfg = KernelLimiterConfig {
            min_cost: 0.1,
            max_cost: 5.0,
            curve_scale: 1_000.0,
        };
        let limiter = KernelLimiter::with_config(backend, cfg.clone());
        // Very large kernel should approach max_cost
        let cost = limiter.estimate_kernel_cost(1_000_000, 1024);
        assert!(
            cost >= cfg.min_cost - 1e-6,
            "cost should be at least min_cost"
        );
        assert!(
            cost <= cfg.max_cost + 1e-6,
            "cost should not exceed max_cost"
        );
        // Should be very close to max_cost
        assert!(
            cost >= cfg.max_cost - 0.5,
            "very large kernel should approach max_cost"
        );
    }

    #[test]
    fn test_estimate_kernel_cost_progressive() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let cfg = KernelLimiterConfig {
            min_cost: 1.0,
            max_cost: 10.0,
            curve_scale: 10_000.0,
        };
        let limiter = KernelLimiter::with_config(backend, cfg);

        let cost1 = limiter.estimate_kernel_cost(1, 1);
        let cost2 = limiter.estimate_kernel_cost(10, 10);
        let cost3 = limiter.estimate_kernel_cost(100, 100);
        let cost4 = limiter.estimate_kernel_cost(1000, 1000);

        // Costs should increase as kernel size increases
        assert!(cost2 > cost1, "larger kernel should cost more");
        assert!(cost3 > cost2, "larger kernel should cost more");
        assert!(cost4 > cost3, "larger kernel should cost more");
    }

    #[test]
    fn test_estimate_kernel_cost_zero_grid() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let limiter = KernelLimiter::new(backend);
        // Zero grid count should be normalized to 1
        let cost = limiter.estimate_kernel_cost(0, 256);
        assert!(cost >= 0.1 - 1e-6, "should be at least min_cost");
    }

    #[test]
    fn test_estimate_kernel_cost_zero_block() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let limiter = KernelLimiter::new(backend);
        // Zero block count should be normalized to 1
        let cost = limiter.estimate_kernel_cost(256, 0);
        assert!(cost >= 0.1 - 1e-6, "should be at least min_cost");
    }

    #[test]
    fn test_estimate_kernel_cost_both_zero() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let cfg = KernelLimiterConfig {
            min_cost: 0.5,
            max_cost: 10.0,
            curve_scale: 100_000.0,
        };
        let limiter = KernelLimiter::with_config(backend, cfg.clone());
        let cost = limiter.estimate_kernel_cost(0, 0);
        // Both zero should result in 1*1 threads, which is very small
        // and should be close to min_cost (but not exactly due to curve)
        assert!(
            cost >= cfg.min_cost - 1e-6,
            "both zero should be at least min_cost"
        );
        assert!(
            cost <= cfg.min_cost + 0.01,
            "both zero should be very close to min_cost"
        );
    }

    #[test]
    fn test_estimate_kernel_cost_inverted_min_max() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        // Test with min_cost > max_cost (span becomes 0)
        let cfg = KernelLimiterConfig {
            min_cost: 10.0,
            max_cost: 1.0,
            curve_scale: 100_000.0,
        };
        let limiter = KernelLimiter::with_config(backend, cfg.clone());
        let cost = limiter.estimate_kernel_cost(1000, 1000);
        // span = max(max - min, 0) = max(1 - 10, 0) = 0
        // cost = min_cost + 0 * curve = min_cost
        assert!(
            (cost - cfg.min_cost).abs() < 1e-6,
            "inverted min/max should clamp to min_cost"
        );
    }

    #[test]
    fn test_estimate_kernel_cost_zero_curve_scale() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        // Zero curve_scale gets normalized to f64::EPSILON
        let cfg = KernelLimiterConfig {
            min_cost: 0.1,
            max_cost: 10.0,
            curve_scale: 0.0,
        };
        let limiter = KernelLimiter::with_config(backend, cfg.clone());
        let cost = limiter.estimate_kernel_cost(1, 1);
        // With very small curve_scale, even 1 thread should max out the curve
        assert!(
            cost >= cfg.max_cost - 0.1,
            "zero curve_scale should quickly approach max_cost"
        );
    }

    #[test]
    fn test_estimate_kernel_cost_large_curve_scale() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let cfg = KernelLimiterConfig {
            min_cost: 1.0,
            max_cost: 10.0,
            curve_scale: 1_000_000_000.0,
        };
        let limiter = KernelLimiter::with_config(backend, cfg.clone());
        let cost = limiter.estimate_kernel_cost(1000, 1000);
        // With very large curve_scale, even large kernels should stay near min_cost
        assert!(
            cost <= cfg.min_cost + 1.0,
            "large curve_scale should keep cost near min_cost"
        );
    }

    // Tests for now_seconds

    #[test]
    fn test_now_seconds_non_zero() {
        let now = KernelLimiter::<MockBackend>::now_seconds();
        assert!(now > 0.0, "current time should be positive");
    }

    #[test]
    fn test_now_seconds_increases() {
        let now1 = KernelLimiter::<MockBackend>::now_seconds();
        std::thread::sleep(std::time::Duration::from_millis(10));
        let now2 = KernelLimiter::<MockBackend>::now_seconds();
        assert!(now2 >= now1, "time should not go backwards");
    }

    // Error handling tests

    #[test]
    fn test_try_acquire_backend_error() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        backend.set_fail_fetch_sub(true);
        let limiter = KernelLimiter::new(backend);
        let result = limiter.try_acquire_at(0, 10, 10, 1.0);
        assert!(result.is_err(), "should propagate backend error");
    }

    // Integration tests with various configurations

    #[test]
    fn test_integration_high_min_cost() {
        let cfg = KernelLimiterConfig {
            min_cost: 5.0,
            max_cost: 6.0,
            curve_scale: 100_000.0,
        };
        let backend = MockBackend::new(50.0, 1.0, 50.0);
        let limiter = KernelLimiter::with_config(backend.clone(), cfg);

        // Even small kernels should cost at least 5.0
        limiter.try_acquire_at(0, 1, 1, 1.0).unwrap();
        let consumed = 50.0 - backend.tokens();
        assert!(
            consumed >= 5.0 - 1e-6,
            "should consume at least min_cost (5.0)"
        );
    }

    #[test]
    fn test_integration_equal_min_max_cost() {
        let cfg = KernelLimiterConfig {
            min_cost: 3.0,
            max_cost: 3.0,
            curve_scale: 100_000.0,
        };
        let backend = MockBackend::new(50.0, 1.0, 50.0);
        let limiter = KernelLimiter::with_config(backend.clone(), cfg.clone());

        // All kernels should cost exactly 3.0 (span = 0)
        limiter.try_acquire_at(0, 1, 1, 1.0).unwrap();
        let consumed1 = 50.0 - backend.tokens();
        assert!((consumed1 - 3.0).abs() < 1e-6, "small kernel should cost 3.0");

        let backend2 = MockBackend::new(50.0, 1.0, 50.0);
        let limiter2 = KernelLimiter::with_config(backend2.clone(), cfg);
        limiter2.try_acquire_at(0, 10000, 10000, 1.0).unwrap();
        let consumed2 = 50.0 - backend2.tokens();
        assert!(
            (consumed2 - 3.0).abs() < 1e-6,
            "large kernel should also cost 3.0"
        );
    }

    #[test]
    fn test_integration_negative_tokens_not_allowed() {
        let cfg = KernelLimiterConfig {
            min_cost: 1.0,
            max_cost: 1.0,
            curve_scale: 100_000.0,
        };
        let backend = MockBackend::new(10.0, 1.0, 0.5);
        let limiter = KernelLimiter::with_config(backend.clone(), cfg);

        // Try to acquire when we don't have enough
        let result = limiter.try_acquire_at(0, 10, 10, 1.0).unwrap();
        assert!(!result, "should deny when insufficient tokens");

        // Tokens should not go negative
        let tokens = backend.tokens();
        assert!(tokens >= 0.0, "tokens should never be negative");
    }

    #[test]
    fn test_integration_fractional_tokens() {
        let cfg = KernelLimiterConfig {
            min_cost: 0.01,
            max_cost: 0.1,
            curve_scale: 1_000.0,
        };
        let backend = MockBackend::new(1.0, 0.1, 0.5);
        let limiter = KernelLimiter::with_config(backend.clone(), cfg);

        // Small fractional costs should work
        let result = limiter.try_acquire_at(0, 1, 1, 1.0).unwrap();
        assert!(result, "should allow with fractional tokens");
        assert!(backend.tokens() < 0.5, "should consume fractional amount");
        assert!(backend.tokens() > 0.0, "should have some tokens left");
    }

    // Tests for Debug trait implementations

    #[test]
    fn test_kernel_limiter_config_debug() {
        let cfg = KernelLimiterConfig {
            min_cost: 1.0,
            max_cost: 5.0,
            curve_scale: 10_000.0,
        };
        let debug_str = format!("{:?}", cfg);
        assert!(debug_str.contains("KernelLimiterConfig"));
        assert!(debug_str.contains("min_cost"));
    }

    #[test]
    fn test_kernel_limiter_debug() {
        let backend = MockBackend::new(10.0, 1.0, 5.0);
        let limiter = KernelLimiter::new(backend);
        let debug_str = format!("{:?}", limiter);
        assert!(debug_str.contains("KernelLimiter"));
    }

    #[test]
    fn test_mock_backend_debug() {
        let backend = MockBackend::new(10.0, 1.0, 5.0);
        let debug_str = format!("{:?}", backend);
        assert!(debug_str.contains("MockBackend"));
    }

    #[test]
    fn test_mock_backend_clone() {
        let backend1 = MockBackend::new(10.0, 1.0, 5.0);
        let backend2 = backend1.clone();
        assert_eq!(backend1.tokens(), backend2.tokens());
    }

    // Edge case tests for cost estimation with extreme values

    #[test]
    fn test_estimate_kernel_cost_negative_curve_scale() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let cfg = KernelLimiterConfig {
            min_cost: 1.0,
            max_cost: 10.0,
            curve_scale: -100.0, // Negative gets normalized to EPSILON
        };
        let limiter = KernelLimiter::with_config(backend, cfg.clone());
        let cost = limiter.estimate_kernel_cost(1, 1);
        // Should still compute a valid cost
        assert!(cost >= cfg.min_cost - 1e-6);
        assert!(cost <= cfg.max_cost + 1e-6);
    }

    #[test]
    fn test_estimate_kernel_cost_very_small_curve_scale() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let cfg = KernelLimiterConfig {
            min_cost: 0.1,
            max_cost: 10.0,
            curve_scale: 1e-100, // Very small, approaches EPSILON
        };
        let limiter = KernelLimiter::with_config(backend, cfg.clone());
        let cost = limiter.estimate_kernel_cost(1, 1);
        // Even tiny kernel should approach max_cost
        assert!(cost >= cfg.max_cost - 1.0);
    }

    #[test]
    fn test_estimate_kernel_cost_infinity_threads() {
        let backend = MockBackend::new(100.0, 1.0, 100.0);
        let cfg = KernelLimiterConfig {
            min_cost: 0.1,
            max_cost: 10.0,
            curve_scale: 1_000.0,
        };
        let limiter = KernelLimiter::with_config(backend, cfg.clone());
        // Use very large values that multiply to huge number
        let cost = limiter.estimate_kernel_cost(u32::MAX, u32::MAX);
        // Should still be bounded by max_cost
        assert!(cost <= cfg.max_cost + 1e-6);
        assert!(cost >= cfg.min_cost - 1e-6);
    }

    #[test]
    fn test_estimate_kernel_cost_negative_span() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let cfg = KernelLimiterConfig {
            min_cost: 100.0,
            max_cost: 1.0, // max < min
            curve_scale: 1_000.0,
        };
        let limiter = KernelLimiter::with_config(backend, cfg.clone());
        let cost_small = limiter.estimate_kernel_cost(1, 1);
        let cost_large = limiter.estimate_kernel_cost(10000, 10000);
        // Both should equal min_cost since span is clamped to 0
        assert!((cost_small - cfg.min_cost).abs() < 1e-6);
        assert!((cost_large - cfg.min_cost).abs() < 1e-6);
    }

    #[test]
    fn test_estimate_kernel_cost_final_clamp() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let cfg = KernelLimiterConfig {
            min_cost: 5.0,
            max_cost: 3.0, // Creates negative span
            curve_scale: 1_000.0,
        };
        let limiter = KernelLimiter::with_config(backend, cfg.clone());
        let cost = limiter.estimate_kernel_cost(1, 1);
        // Final max() ensures result is at least min_cost
        assert!(cost >= cfg.min_cost);
    }

    // Additional boundary tests

    #[test]
    fn test_try_acquire_at_exact_zero_tokens() {
        let backend = MockBackend::new(10.0, 1.0, 0.0);
        let cfg = KernelLimiterConfig {
            min_cost: 0.0,
            max_cost: 0.0,
            curve_scale: 1_000.0,
        };
        let limiter = KernelLimiter::with_config(backend.clone(), cfg);
        // With zero cost, even zero tokens should succeed
        let result = limiter.try_acquire_at(0, 1, 1, 1.0).unwrap();
        assert!(result, "should succeed with zero cost");
        assert_eq!(backend.tokens(), 0.0);
    }

    #[test]
    fn test_try_acquire_at_negative_min_cost() {
        let backend = MockBackend::new(10.0, 1.0, 5.0);
        let cfg = KernelLimiterConfig {
            min_cost: -1.0, // Negative min cost
            max_cost: 10.0,
            curve_scale: 1_000.0,
        };
        let limiter = KernelLimiter::with_config(backend.clone(), cfg);
        let result = limiter.try_acquire_at(0, 10, 10, 1.0).unwrap();
        // Should still work, cost computation handles negative values
        assert!(result);
    }

    #[test]
    fn test_try_acquire_at_huge_tokens() {
        let backend = MockBackend::new(1_000_000.0, 1.0, 100_000.0);
        let limiter = KernelLimiter::new(backend.clone());
        let initial = backend.tokens();
        let result = limiter.try_acquire_at(0, 1000, 1000, 1.0).unwrap();
        assert!(result, "should succeed with huge token count");
        assert!(backend.tokens() < initial, "tokens should be consumed");
    }

    #[test]
    fn test_current_tokens_full_capacity() {
        let backend = MockBackend::new(100.0, 1.0, 100.0);
        let limiter = KernelLimiter::new(backend);
        let tokens = limiter.current_tokens(0).unwrap();
        assert_eq!(tokens, 100.0);
    }

    #[test]
    fn test_estimate_kernel_cost_symmetric_grid_block() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let limiter = KernelLimiter::new(backend);
        // Test that order doesn't matter (multiplication is commutative)
        let cost1 = limiter.estimate_kernel_cost(10, 100);
        let cost2 = limiter.estimate_kernel_cost(100, 10);
        assert!((cost1 - cost2).abs() < 1e-6, "costs should be symmetric");
    }

    #[test]
    fn test_estimate_kernel_cost_one_thread() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let cfg = KernelLimiterConfig {
            min_cost: 0.5,
            max_cost: 10.0,
            curve_scale: 100_000.0,
        };
        let limiter = KernelLimiter::with_config(backend, cfg.clone());
        let cost = limiter.estimate_kernel_cost(1, 1);
        // Single thread should be very close to min_cost
        assert!(cost <= cfg.min_cost + 0.01);
        assert!(cost >= cfg.min_cost);
    }

    #[test]
    fn test_kernel_limiter_config_zero_values() {
        let cfg = KernelLimiterConfig {
            min_cost: 0.0,
            max_cost: 0.0,
            curve_scale: 0.0,
        };
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let limiter = KernelLimiter::with_config(backend.clone(), cfg);
        // Should handle all-zero config without panicking
        let result = limiter.try_acquire_at(0, 100, 100, 1.0);
        assert!(result.is_ok());
    }

    #[test]
    fn test_try_acquire_very_small_tokens_available() {
        let backend = MockBackend::new(10.0, 1.0, 1e-10);
        let limiter = KernelLimiter::new(backend);
        // With default min_cost of 0.1, this should fail
        let result = limiter.try_acquire_at(0, 1, 1, 1.0).unwrap();
        assert!(!result, "should fail with tiny token amount");
    }

    #[test]
    fn test_try_acquire_maximum_device_id() {
        let backend = MockBackend::new(10.0, 1.0, 10.0);
        let limiter = KernelLimiter::new(backend);
        // Device ID is just passed through in mock, but test large value
        let result = limiter.try_acquire_at(usize::MAX, 10, 10, 1.0);
        assert!(result.is_ok());
    }
}
