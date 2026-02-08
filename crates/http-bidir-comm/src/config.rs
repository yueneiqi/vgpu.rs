//! client config
//!
//! This config is shared by blocking SSE client and other implementations.

use std::time::Duration;

/// HTTP/SSE client config.
#[derive(Debug, Clone)]
pub struct ClientConfig {
    /// server base url
    pub server_url: String,
    /// client id
    pub client_id: String,
    /// HTTP request timeout
    pub request_timeout: Duration,
    /// poll/reconnect interval
    pub poll_interval: Duration,
    /// max retries
    pub max_retries: u32,
    /// initial retry delay
    pub retry_delay: Duration,
    /// max retry delay
    pub max_retry_delay: Duration,
}

impl ClientConfig {
    /// create new client config with default parameters.
    pub fn new(server_url: impl Into<String>) -> Self {
        Self {
            server_url: server_url.into(),
            // TODO: FIX THIS ID
            client_id: format!("client_{}", std::process::id()),
            request_timeout: Duration::from_secs(30),
            poll_interval: Duration::from_secs(1),
            max_retries: 3,
            retry_delay: Duration::from_millis(500),
            max_retry_delay: Duration::from_secs(30),
        }
    }

    /// set client id.
    pub fn with_client_id(mut self, client_id: impl Into<String>) -> Self {
        self.client_id = client_id.into();
        self
    }

    /// set request timeout.
    pub fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    /// set poll/reconnect interval.
    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval;
        self
    }

    /// set retry_config
    pub fn with_retry_config(
        mut self,
        max_retries: u32,
        base_delay: Duration,
        max_delay: Duration,
    ) -> Self {
        self.max_retries = max_retries;
        self.retry_delay = base_delay;
        self.max_retry_delay = max_delay;
        self
    }
}

#[cfg(test)]
mod utgen_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn test_new_with_string() {
        let config = ClientConfig::new("http://localhost:8080".to_string());
        assert_eq!(config.server_url, "http://localhost:8080");
        // Check defaults
        assert_eq!(config.request_timeout, Duration::from_secs(30));
        assert_eq!(config.poll_interval, Duration::from_secs(1));
        assert_eq!(config.max_retries, 3);
        assert_eq!(config.retry_delay, Duration::from_millis(500));
        assert_eq!(config.max_retry_delay, Duration::from_secs(30));
        // client_id should start with "client_"
        assert!(config.client_id.starts_with("client_"));
    }

    #[test]
    fn test_new_with_str_ref() {
        let config = ClientConfig::new("http://example.com");
        assert_eq!(config.server_url, "http://example.com");
    }

    #[test]
    fn test_new_with_empty_url() {
        let config = ClientConfig::new("");
        assert_eq!(config.server_url, "");
    }

    #[test]
    fn test_new_with_long_url() {
        let long_url = "http://very-long-subdomain.example.com:8080/path/to/resource";
        let config = ClientConfig::new(long_url);
        assert_eq!(config.server_url, long_url);
    }

    #[test]
    fn test_with_client_id_string() {
        let config = ClientConfig::new("http://localhost")
            .with_client_id("custom_client".to_string());
        assert_eq!(config.client_id, "custom_client");
    }

    #[test]
    fn test_with_client_id_str_ref() {
        let config = ClientConfig::new("http://localhost")
            .with_client_id("test_client");
        assert_eq!(config.client_id, "test_client");
    }

    #[test]
    fn test_with_client_id_empty() {
        let config = ClientConfig::new("http://localhost")
            .with_client_id("");
        assert_eq!(config.client_id, "");
    }

    #[test]
    fn test_with_client_id_special_chars() {
        let config = ClientConfig::new("http://localhost")
            .with_client_id("client-123_test@domain");
        assert_eq!(config.client_id, "client-123_test@domain");
    }

    #[test]
    fn test_with_request_timeout() {
        let timeout = Duration::from_secs(60);
        let config = ClientConfig::new("http://localhost")
            .with_request_timeout(timeout);
        assert_eq!(config.request_timeout, timeout);
    }

    #[test]
    fn test_with_request_timeout_zero() {
        let timeout = Duration::from_secs(0);
        let config = ClientConfig::new("http://localhost")
            .with_request_timeout(timeout);
        assert_eq!(config.request_timeout, timeout);
    }

    #[test]
    fn test_with_request_timeout_large() {
        let timeout = Duration::from_secs(3600);
        let config = ClientConfig::new("http://localhost")
            .with_request_timeout(timeout);
        assert_eq!(config.request_timeout, timeout);
    }

    #[test]
    fn test_with_request_timeout_milliseconds() {
        let timeout = Duration::from_millis(250);
        let config = ClientConfig::new("http://localhost")
            .with_request_timeout(timeout);
        assert_eq!(config.request_timeout, timeout);
    }

    #[test]
    fn test_with_poll_interval() {
        let interval = Duration::from_millis(500);
        let config = ClientConfig::new("http://localhost")
            .with_poll_interval(interval);
        assert_eq!(config.poll_interval, interval);
    }

    #[test]
    fn test_with_poll_interval_zero() {
        let interval = Duration::from_secs(0);
        let config = ClientConfig::new("http://localhost")
            .with_poll_interval(interval);
        assert_eq!(config.poll_interval, interval);
    }

    #[test]
    fn test_with_poll_interval_large() {
        let interval = Duration::from_secs(300);
        let config = ClientConfig::new("http://localhost")
            .with_poll_interval(interval);
        assert_eq!(config.poll_interval, interval);
    }

    #[test]
    fn test_with_poll_interval_microseconds() {
        let interval = Duration::from_micros(100);
        let config = ClientConfig::new("http://localhost")
            .with_poll_interval(interval);
        assert_eq!(config.poll_interval, interval);
    }

    #[test]
    fn test_with_retry_config() {
        let max_retries = 5;
        let base_delay = Duration::from_secs(1);
        let max_delay = Duration::from_secs(60);

        let config = ClientConfig::new("http://localhost")
            .with_retry_config(max_retries, base_delay, max_delay);

        assert_eq!(config.max_retries, max_retries);
        assert_eq!(config.retry_delay, base_delay);
        assert_eq!(config.max_retry_delay, max_delay);
    }

    #[test]
    fn test_with_retry_config_zero_retries() {
        let config = ClientConfig::new("http://localhost")
            .with_retry_config(0, Duration::from_millis(100), Duration::from_secs(10));
        assert_eq!(config.max_retries, 0);
    }

    #[test]
    fn test_with_retry_config_zero_delays() {
        let config = ClientConfig::new("http://localhost")
            .with_retry_config(5, Duration::from_secs(0), Duration::from_secs(0));
        assert_eq!(config.retry_delay, Duration::from_secs(0));
        assert_eq!(config.max_retry_delay, Duration::from_secs(0));
    }

    #[test]
    fn test_with_retry_config_large_retries() {
        let config = ClientConfig::new("http://localhost")
            .with_retry_config(u32::MAX, Duration::from_secs(1), Duration::from_secs(100));
        assert_eq!(config.max_retries, u32::MAX);
    }

    #[test]
    fn test_with_retry_config_millisecond_delays() {
        let base = Duration::from_millis(50);
        let max = Duration::from_millis(5000);
        let config = ClientConfig::new("http://localhost")
            .with_retry_config(3, base, max);
        assert_eq!(config.retry_delay, base);
        assert_eq!(config.max_retry_delay, max);
    }

    #[test]
    fn test_builder_chaining_all_methods() {
        let config = ClientConfig::new("http://localhost:8080")
            .with_client_id("my_client")
            .with_request_timeout(Duration::from_secs(45))
            .with_poll_interval(Duration::from_millis(750))
            .with_retry_config(10, Duration::from_secs(2), Duration::from_secs(120));

        assert_eq!(config.server_url, "http://localhost:8080");
        assert_eq!(config.client_id, "my_client");
        assert_eq!(config.request_timeout, Duration::from_secs(45));
        assert_eq!(config.poll_interval, Duration::from_millis(750));
        assert_eq!(config.max_retries, 10);
        assert_eq!(config.retry_delay, Duration::from_secs(2));
        assert_eq!(config.max_retry_delay, Duration::from_secs(120));
    }

    #[test]
    fn test_builder_partial_chaining() {
        let config = ClientConfig::new("http://test.com")
            .with_client_id("partial")
            .with_request_timeout(Duration::from_secs(15));

        assert_eq!(config.server_url, "http://test.com");
        assert_eq!(config.client_id, "partial");
        assert_eq!(config.request_timeout, Duration::from_secs(15));
        // Other fields should have defaults
        assert_eq!(config.poll_interval, Duration::from_secs(1));
        assert_eq!(config.max_retries, 3);
    }

    #[test]
    fn test_builder_order_independence() {
        // Test that builder methods can be called in any order
        let config1 = ClientConfig::new("http://localhost")
            .with_client_id("test")
            .with_request_timeout(Duration::from_secs(20))
            .with_poll_interval(Duration::from_secs(2));

        let config2 = ClientConfig::new("http://localhost")
            .with_poll_interval(Duration::from_secs(2))
            .with_request_timeout(Duration::from_secs(20))
            .with_client_id("test");

        assert_eq!(config1.server_url, config2.server_url);
        assert_eq!(config1.client_id, config2.client_id);
        assert_eq!(config1.request_timeout, config2.request_timeout);
        assert_eq!(config1.poll_interval, config2.poll_interval);
    }

    #[test]
    fn test_builder_multiple_same_method_calls() {
        // Last call should win
        let config = ClientConfig::new("http://localhost")
            .with_client_id("first")
            .with_client_id("second")
            .with_client_id("third");

        assert_eq!(config.client_id, "third");
    }

    #[test]
    fn test_clone() {
        let config1 = ClientConfig::new("http://localhost")
            .with_client_id("test")
            .with_request_timeout(Duration::from_secs(45));
        let config2 = config1.clone();

        assert_eq!(config1.server_url, config2.server_url);
        assert_eq!(config1.client_id, config2.client_id);
        assert_eq!(config1.request_timeout, config2.request_timeout);
        assert_eq!(config1.poll_interval, config2.poll_interval);
        assert_eq!(config1.max_retries, config2.max_retries);
        assert_eq!(config1.retry_delay, config2.retry_delay);
        assert_eq!(config1.max_retry_delay, config2.max_retry_delay);
    }

    #[test]
    fn test_clone_independence() {
        let config1 = ClientConfig::new("http://localhost");
        let mut config2 = config1.clone();

        // Modify config2
        config2.client_id = "modified".to_string();
        config2.max_retries = 999;

        // config1 should remain unchanged
        assert_ne!(config1.client_id, config2.client_id);
        assert_ne!(config1.max_retries, config2.max_retries);
    }

    #[test]
    fn test_debug_trait() {
        let config = ClientConfig::new("http://localhost");
        let debug_str = format!("{:?}", config);
        assert!(debug_str.contains("ClientConfig"));
        assert!(debug_str.contains("server_url"));
    }

    #[test]
    fn test_debug_trait_shows_all_fields() {
        let config = ClientConfig::new("http://localhost")
            .with_client_id("debug_test");
        let debug_str = format!("{:?}", config);

        // Verify all fields appear in debug output
        assert!(debug_str.contains("server_url"));
        assert!(debug_str.contains("client_id"));
        assert!(debug_str.contains("request_timeout"));
        assert!(debug_str.contains("poll_interval"));
        assert!(debug_str.contains("max_retries"));
        assert!(debug_str.contains("retry_delay"));
        assert!(debug_str.contains("max_retry_delay"));
    }

    #[test]
    fn test_default_client_id_format() {
        let config = ClientConfig::new("http://localhost");
        // The default client_id should be "client_<process_id>"
        let parts: Vec<&str> = config.client_id.split('_').collect();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0], "client");
        // parts[1] should be a number (the process ID)
        assert!(parts[1].parse::<u32>().is_ok());
    }

    #[test]
    fn test_default_values_consistency() {
        let config1 = ClientConfig::new("http://localhost");
        let config2 = ClientConfig::new("http://localhost");

        // Default values should be consistent (except client_id which uses process ID)
        assert_eq!(config1.request_timeout, config2.request_timeout);
        assert_eq!(config1.poll_interval, config2.poll_interval);
        assert_eq!(config1.max_retries, config2.max_retries);
        assert_eq!(config1.retry_delay, config2.retry_delay);
        assert_eq!(config1.max_retry_delay, config2.max_retry_delay);
    }
}
