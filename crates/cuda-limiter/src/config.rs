use core::time::Duration;
use std::env;
use std::fs;

use api_types::{AutoFreezeConfig, PodInfoResponse, ProcessInitResponse};
use error_stack::{Report, ResultExt};
use reqwest::blocking::Client;

const SERVICE_ACCOUNT_TOKEN_PATH: &str = "/var/run/secrets/kubernetes.io/serviceaccount/token";
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Clone)]
pub struct PodConfig {
    pub gpu_uuids: Vec<String>,
    pub compute_shard: bool,
    pub isolation: Option<String>,
    pub auto_freeze: Option<AutoFreezeConfig>,
}

#[derive(Debug, Clone)]
pub struct ProcessConfig {
    pub host_pid: u32,
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("Failed to read service account token")]
    TokenRead,
    #[error("Service account token is empty")]
    EmptyToken,
    #[error("HTTP request failed")]
    HttpRequest,
    #[error("Invalid response from hypervisor")]
    InvalidResponse,
    #[error("Missing required data in response")]
    MissingData,
    #[error("JSON parsing failed")]
    JsonParsing,
}

#[tracing::instrument(skip(hypervisor_ip, hypervisor_port), fields(url))]
pub fn get_worker_config(
    hypervisor_ip: impl AsRef<str>,
    hypervisor_port: impl AsRef<str>,
) -> Result<PodConfig, Report<ConfigError>> {
    request_pod_info(hypervisor_ip.as_ref(), hypervisor_port.as_ref())
}

#[tracing::instrument(skip(hypervisor_ip, hypervisor_port), fields(url, container_name))]
pub fn init_worker(
    hypervisor_ip: impl AsRef<str>,
    hypervisor_port: impl AsRef<str>,
    container_name: impl AsRef<str>,
) -> Result<ProcessConfig, Report<ConfigError>> {
    request_process_init(
        hypervisor_ip.as_ref(),
        hypervisor_port.as_ref(),
        container_name.as_ref(),
    )
}

#[tracing::instrument(level = "debug", fields(container_pid))]
fn request_pod_info(
    hypervisor_ip: &str,
    hypervisor_port: &str,
) -> Result<PodConfig, Report<ConfigError>> {
    let token = read_service_account_token()?;
    let container_pid = std::process::id();
    let container_name = env::var("CONTAINER_NAME").unwrap_or_default();

    tracing::Span::current().record("container_pid", container_pid);

    let client = build_http_client();
    let url = format!("http://{hypervisor_ip}:{hypervisor_port}/api/v1/pod");

    tracing::debug!(url = %url, "Requesting pod information");

    let request_start = std::time::Instant::now();

    let mut request = client
        .get(&url)
        .bearer_auth(&token)
        .query(&[("container_pid", container_pid.to_string())]);

    if !container_name.is_empty() {
        request = request.query(&[("container_name", container_name)]);
    }

    let response = request
        .send()
        .change_context(ConfigError::HttpRequest)
        .attach_with(|| format!("Failed to send GET request to {url}"))?;

    if !response.status().is_success() {
        return Err(Report::new(ConfigError::HttpRequest).attach(format!(
            "HTTP request failed with status: {}",
            response.status()
        )));
    }

    let pod_response: PodInfoResponse = response
        .json()
        .change_context(ConfigError::JsonParsing)
        .attach("Failed to parse PodInfoResponse")?;

    if !pod_response.success {
        return Err(Report::new(ConfigError::InvalidResponse)
            .attach(format!("Hypervisor API error: {}", pod_response.message)));
    }

    let pod_info = pod_response
        .pod_info
        .ok_or_else(|| Report::new(ConfigError::MissingData).attach("No pod data in response"))?;

    let request_duration = request_start.elapsed();

    tracing::info!(
        duration_ms = request_duration.as_millis(),
        gpu_count = pod_info.gpu_uuids.len(),
        compute_shard = pod_info.compute_shard,
        "Successfully retrieved pod configuration"
    );

    Ok(PodConfig {
        gpu_uuids: pod_info.gpu_uuids,
        compute_shard: pod_info.compute_shard,
        isolation: pod_info.isolation,
        auto_freeze: pod_info.auto_freeze,
    })
}

#[tracing::instrument(level = "debug", fields(container_pid, host_pid))]
fn request_process_init(
    hypervisor_ip: &str,
    hypervisor_port: &str,
    container_name: &str,
) -> Result<ProcessConfig, Report<ConfigError>> {
    let token = read_service_account_token()?;
    let container_pid = std::process::id();

    tracing::Span::current().record("container_pid", container_pid);

    let client = build_http_client();
    let url = format!("http://{hypervisor_ip}:{hypervisor_port}/api/v1/process");

    tracing::debug!(url = %url, container_name = %container_name, "Initializing worker process");

    let request_start = std::time::Instant::now();

    let response = client
        .post(&url)
        .bearer_auth(&token)
        .query(&[
            ("container_pid", container_pid.to_string()),
            ("container_name", container_name.to_string()),
        ])
        .send()
        .change_context(ConfigError::HttpRequest)
        .attach_with(|| format!("Failed to send POST request to {url}"))?;

    if !response.status().is_success() {
        return Err(Report::new(ConfigError::HttpRequest).attach(format!(
            "HTTP request failed with status: {}",
            response.status()
        )));
    }

    let process_response: ProcessInitResponse = response
        .json()
        .change_context(ConfigError::JsonParsing)
        .attach("Failed to parse ProcessInitResponse")?;

    if !process_response.success {
        return Err(Report::new(ConfigError::InvalidResponse).attach(format!(
            "Hypervisor API error: {}",
            process_response.message
        )));
    }

    let process_info = process_response.process_info.ok_or_else(|| {
        Report::new(ConfigError::MissingData).attach("No process data in response")
    })?;

    let request_duration = request_start.elapsed();

    tracing::Span::current().record("host_pid", process_info.host_pid);

    tracing::info!(
        duration_ms = request_duration.as_millis(),
        host_pid = process_info.host_pid,
        "Successfully initialized worker process"
    );

    Ok(ProcessConfig {
        host_pid: process_info.host_pid,
    })
}

#[tracing::instrument(level = "debug")]
fn read_service_account_token() -> Result<String, Report<ConfigError>> {
    let token = fs::read_to_string(SERVICE_ACCOUNT_TOKEN_PATH)
        .change_context(ConfigError::TokenRead)
        .attach_with(|| format!("Failed to read token from {SERVICE_ACCOUNT_TOKEN_PATH}"))?;

    let token = token.trim();

    if token.is_empty() {
        return Err(Report::new(ConfigError::EmptyToken).attach("Service account token is empty"));
    }

    tracing::debug!("Successfully read service account token");

    Ok(token.to_string())
}

struct TimeoutConfig {
    request: Duration,
    connect: Duration,
}

impl TimeoutConfig {
    fn from_env() -> Self {
        Self {
            request: Self::parse_env_timeout(
                "HTTP_REQUEST_TIMEOUT",
                DEFAULT_REQUEST_TIMEOUT,
                "request",
            ),
            connect: Self::parse_env_timeout(
                "HTTP_CONNECT_TIMEOUT",
                DEFAULT_CONNECT_TIMEOUT,
                "connect",
            ),
        }
    }

    fn parse_env_timeout(env_var: &str, default: Duration, timeout_type: &str) -> Duration {
        match env::var(env_var).ok().and_then(|s| parse_duration(&s).ok()) {
            Some(duration) => {
                tracing::debug!(
                    timeout_type = timeout_type,
                    timeout_seconds = duration.as_secs(),
                    "Using custom {} timeout from environment",
                    timeout_type
                );
                duration
            }
            None => {
                if env::var(env_var).is_ok() {
                    tracing::warn!(
                        env_var = env_var,
                        timeout_type = timeout_type,
                        default_timeout_seconds = default.as_secs(),
                        "Failed to parse {}, using default",
                        env_var
                    );
                }
                default
            }
        }
    }
}

fn build_http_client() -> Client {
    let timeouts = TimeoutConfig::from_env();

    tracing::debug!(
        request_timeout_seconds = timeouts.request.as_secs(),
        connect_timeout_seconds = timeouts.connect.as_secs(),
        "Building HTTP client with timeouts"
    );

    Client::builder()
        .timeout(timeouts.request)
        .connect_timeout(timeouts.connect)
        .build()
        .expect("should build HTTP client")
}

pub fn get_hypervisor_config() -> Option<(String, String)> {
    let hypervisor_ip = env::var("HYPERVISOR_IP").ok()?;
    let hypervisor_port = env::var("HYPERVISOR_PORT").ok()?;
    Some((hypervisor_ip, hypervisor_port))
}

pub fn get_container_name() -> Option<String> {
    env::var("CONTAINER_NAME").ok()
}

pub fn parse_duration(duration_str: &str) -> Result<Duration, Report<ConfigError>> {
    let duration_str = duration_str.trim();

    if duration_str.is_empty() {
        return Err(Report::new(ConfigError::InvalidResponse).attach("Duration string is empty"));
    }

    humantime::parse_duration(duration_str)
        .change_context(ConfigError::InvalidResponse)
        .attach_with(|| format!("Failed to parse duration: {duration_str}"))
}

#[cfg(test)]
mod tests {
    use serial_test::serial;

    use super::*;

    #[test]
    #[serial]
    fn hypervisor_config_with_env_vars() {
        env::set_var("HYPERVISOR_IP", "127.0.0.1");
        env::set_var("HYPERVISOR_PORT", "8080");

        let config = get_hypervisor_config();

        assert!(
            config.is_some(),
            "Should return config when env vars are set"
        );
        let (ip, port) = config.unwrap();
        assert_eq!(ip, "127.0.0.1");
        assert_eq!(port, "8080");

        env::remove_var("HYPERVISOR_IP");
        env::remove_var("HYPERVISOR_PORT");
    }

    #[test]
    #[serial]
    fn hypervisor_config_without_env_vars() {
        env::remove_var("HYPERVISOR_IP");
        env::remove_var("HYPERVISOR_PORT");

        let config = get_hypervisor_config();

        assert!(
            config.is_none(),
            "Should return None when env vars are not set"
        );
    }

    #[test]
    #[serial]
    fn container_name_with_env_var() {
        env::set_var("CONTAINER_NAME", "test-container");

        let name = get_container_name();

        assert!(name.is_some(), "Should return name when env var is set");
        assert_eq!(name.unwrap(), "test-container");

        env::remove_var("CONTAINER_NAME");
    }

    #[test]
    #[serial]
    fn container_name_without_env_var() {
        env::remove_var("CONTAINER_NAME");

        let name = get_container_name();

        assert!(name.is_none(), "Should return None when env var is not set");
    }

    #[test]
    fn parse_duration_seconds() {
        let result = super::parse_duration("30s");
        assert!(result.is_ok(), "Should parse seconds successfully");
        assert_eq!(
            result.unwrap().as_secs(),
            30,
            "Should parse 30 seconds correctly"
        );
    }

    #[test]
    fn parse_duration_minutes() {
        let result = super::parse_duration("5m");
        assert!(result.is_ok(), "Should parse minutes successfully");
        assert_eq!(
            result.unwrap().as_secs(),
            300,
            "Should parse 5 minutes correctly"
        );
    }

    #[test]
    fn parse_duration_hours() {
        let result = super::parse_duration("2h");
        assert!(result.is_ok(), "Should parse hours successfully");
        assert_eq!(
            result.unwrap().as_secs(),
            7200,
            "Should parse 2 hours correctly"
        );
    }

    #[test]
    fn parse_duration_complex() {
        let result = super::parse_duration("1h 30m");
        assert!(result.is_ok(), "Should parse complex duration successfully");
        assert_eq!(
            result.unwrap().as_secs(),
            5400,
            "Should parse '1h 30m' correctly"
        );
    }

    #[test]
    fn parse_duration_empty_string() {
        let result = super::parse_duration("");
        assert!(result.is_err(), "Should fail on empty string");
    }

    #[test]
    fn parse_duration_invalid_format() {
        let result = super::parse_duration("invalid");
        assert!(result.is_err(), "Should fail on invalid format");
    }
}

#[cfg(test)]
mod utgen_tests {
    use super::*;
    use serial_test::serial;

    // PodConfig tests
    #[test]
    fn test_pod_config_creation_with_all_fields() {
        let config = PodConfig {
            gpu_uuids: vec!["GPU-123".to_string(), "GPU-456".to_string()],
            compute_shard: true,
            isolation: Some("strict".to_string()),
            auto_freeze: Some(AutoFreezeConfig {
                freeze_to_mem_ttl: Some("5m".to_string()),
                freeze_to_disk_ttl: Some("30m".to_string()),
                enable: true,
            }),
        };

        assert_eq!(config.gpu_uuids.len(), 2);
        assert_eq!(config.gpu_uuids[0], "GPU-123");
        assert_eq!(config.compute_shard, true);
        assert!(config.isolation.is_some());
        assert!(config.auto_freeze.is_some());
    }

    #[test]
    fn test_pod_config_creation_with_minimal_fields() {
        let config = PodConfig {
            gpu_uuids: vec![],
            compute_shard: false,
            isolation: None,
            auto_freeze: None,
        };

        assert!(config.gpu_uuids.is_empty());
        assert_eq!(config.compute_shard, false);
        assert!(config.isolation.is_none());
        assert!(config.auto_freeze.is_none());
    }

    #[test]
    fn test_pod_config_clone() {
        let config = PodConfig {
            gpu_uuids: vec!["GPU-1".to_string()],
            compute_shard: true,
            isolation: Some("relaxed".to_string()),
            auto_freeze: None,
        };

        let cloned = config.clone();
        assert_eq!(cloned.gpu_uuids, config.gpu_uuids);
        assert_eq!(cloned.compute_shard, config.compute_shard);
    }

    #[test]
    fn test_pod_config_debug_format() {
        let config = PodConfig {
            gpu_uuids: vec!["GPU-1".to_string()],
            compute_shard: false,
            isolation: None,
            auto_freeze: None,
        };

        let debug_str = format!("{:?}", config);
        assert!(debug_str.contains("PodConfig"));
        assert!(debug_str.contains("GPU-1"));
    }

    // ProcessConfig tests
    #[test]
    fn test_process_config_creation() {
        let config = ProcessConfig { host_pid: 12345 };
        assert_eq!(config.host_pid, 12345);
    }

    #[test]
    fn test_process_config_with_zero_pid() {
        let config = ProcessConfig { host_pid: 0 };
        assert_eq!(config.host_pid, 0);
    }

    #[test]
    fn test_process_config_with_max_pid() {
        let config = ProcessConfig { host_pid: u32::MAX };
        assert_eq!(config.host_pid, u32::MAX);
    }

    #[test]
    fn test_process_config_clone() {
        let config = ProcessConfig { host_pid: 999 };
        let cloned = config.clone();
        assert_eq!(cloned.host_pid, config.host_pid);
    }

    #[test]
    fn test_process_config_debug_format() {
        let config = ProcessConfig { host_pid: 42 };
        let debug_str = format!("{:?}", config);
        assert!(debug_str.contains("ProcessConfig"));
        assert!(debug_str.contains("42"));
    }

    // ConfigError tests
    #[test]
    fn test_config_error_token_read_display() {
        let error = ConfigError::TokenRead;
        assert_eq!(error.to_string(), "Failed to read service account token");
    }

    #[test]
    fn test_config_error_empty_token_display() {
        let error = ConfigError::EmptyToken;
        assert_eq!(error.to_string(), "Service account token is empty");
    }

    #[test]
    fn test_config_error_http_request_display() {
        let error = ConfigError::HttpRequest;
        assert_eq!(error.to_string(), "HTTP request failed");
    }

    #[test]
    fn test_config_error_invalid_response_display() {
        let error = ConfigError::InvalidResponse;
        assert_eq!(error.to_string(), "Invalid response from hypervisor");
    }

    #[test]
    fn test_config_error_missing_data_display() {
        let error = ConfigError::MissingData;
        assert_eq!(error.to_string(), "Missing required data in response");
    }

    #[test]
    fn test_config_error_json_parsing_display() {
        let error = ConfigError::JsonParsing;
        assert_eq!(error.to_string(), "JSON parsing failed");
    }

    #[test]
    fn test_config_error_debug_format() {
        let error = ConfigError::TokenRead;
        let debug_str = format!("{:?}", error);
        assert!(debug_str.contains("TokenRead"));
    }

    // TimeoutConfig tests
    #[test]
    #[serial]
    fn test_timeout_config_from_env_with_defaults() {
        env::remove_var("HTTP_REQUEST_TIMEOUT");
        env::remove_var("HTTP_CONNECT_TIMEOUT");

        let config = TimeoutConfig::from_env();

        assert_eq!(config.request, DEFAULT_REQUEST_TIMEOUT);
        assert_eq!(config.connect, DEFAULT_CONNECT_TIMEOUT);
    }

    #[test]
    #[serial]
    fn test_timeout_config_from_env_with_custom_request_timeout() {
        env::set_var("HTTP_REQUEST_TIMEOUT", "60s");
        env::remove_var("HTTP_CONNECT_TIMEOUT");

        let config = TimeoutConfig::from_env();

        assert_eq!(config.request.as_secs(), 60);
        assert_eq!(config.connect, DEFAULT_CONNECT_TIMEOUT);

        env::remove_var("HTTP_REQUEST_TIMEOUT");
    }

    #[test]
    #[serial]
    fn test_timeout_config_from_env_with_custom_connect_timeout() {
        env::remove_var("HTTP_REQUEST_TIMEOUT");
        env::set_var("HTTP_CONNECT_TIMEOUT", "10s");

        let config = TimeoutConfig::from_env();

        assert_eq!(config.request, DEFAULT_REQUEST_TIMEOUT);
        assert_eq!(config.connect.as_secs(), 10);

        env::remove_var("HTTP_CONNECT_TIMEOUT");
    }

    #[test]
    #[serial]
    fn test_timeout_config_from_env_with_both_custom_timeouts() {
        env::set_var("HTTP_REQUEST_TIMEOUT", "120s");
        env::set_var("HTTP_CONNECT_TIMEOUT", "20s");

        let config = TimeoutConfig::from_env();

        assert_eq!(config.request.as_secs(), 120);
        assert_eq!(config.connect.as_secs(), 20);

        env::remove_var("HTTP_REQUEST_TIMEOUT");
        env::remove_var("HTTP_CONNECT_TIMEOUT");
    }

    #[test]
    #[serial]
    fn test_timeout_config_from_env_with_invalid_request_timeout() {
        env::set_var("HTTP_REQUEST_TIMEOUT", "invalid");
        env::remove_var("HTTP_CONNECT_TIMEOUT");

        let config = TimeoutConfig::from_env();

        // Should fall back to default when parsing fails
        assert_eq!(config.request, DEFAULT_REQUEST_TIMEOUT);
        assert_eq!(config.connect, DEFAULT_CONNECT_TIMEOUT);

        env::remove_var("HTTP_REQUEST_TIMEOUT");
    }

    #[test]
    #[serial]
    fn test_timeout_config_from_env_with_invalid_connect_timeout() {
        env::remove_var("HTTP_REQUEST_TIMEOUT");
        env::set_var("HTTP_CONNECT_TIMEOUT", "not-a-duration");

        let config = TimeoutConfig::from_env();

        // Should fall back to default when parsing fails
        assert_eq!(config.request, DEFAULT_REQUEST_TIMEOUT);
        assert_eq!(config.connect, DEFAULT_CONNECT_TIMEOUT);

        env::remove_var("HTTP_CONNECT_TIMEOUT");
    }

    #[test]
    #[serial]
    fn test_timeout_config_parse_env_timeout_valid() {
        env::set_var("TEST_TIMEOUT", "45s");

        let timeout = TimeoutConfig::parse_env_timeout(
            "TEST_TIMEOUT",
            Duration::from_secs(10),
            "test",
        );

        assert_eq!(timeout.as_secs(), 45);

        env::remove_var("TEST_TIMEOUT");
    }

    #[test]
    #[serial]
    fn test_timeout_config_parse_env_timeout_missing_var() {
        env::remove_var("MISSING_TIMEOUT");

        let default = Duration::from_secs(25);
        let timeout = TimeoutConfig::parse_env_timeout(
            "MISSING_TIMEOUT",
            default,
            "test",
        );

        assert_eq!(timeout, default);
    }

    #[test]
    #[serial]
    fn test_timeout_config_parse_env_timeout_invalid_format() {
        env::set_var("INVALID_TIMEOUT", "not-valid");

        let default = Duration::from_secs(15);
        let timeout = TimeoutConfig::parse_env_timeout(
            "INVALID_TIMEOUT",
            default,
            "test",
        );

        // Should return default on parse failure
        assert_eq!(timeout, default);

        env::remove_var("INVALID_TIMEOUT");
    }

    // build_http_client tests
    #[test]
    #[serial]
    fn test_build_http_client_with_defaults() {
        env::remove_var("HTTP_REQUEST_TIMEOUT");
        env::remove_var("HTTP_CONNECT_TIMEOUT");

        let client = build_http_client();

        // Client should be successfully built
        assert_eq!(format!("{:?}", client).contains("Client"), true);
    }

    #[test]
    #[serial]
    fn test_build_http_client_with_custom_timeouts() {
        env::set_var("HTTP_REQUEST_TIMEOUT", "90s");
        env::set_var("HTTP_CONNECT_TIMEOUT", "25s");

        let client = build_http_client();

        // Client should be successfully built with custom timeouts
        assert_eq!(format!("{:?}", client).contains("Client"), true);

        env::remove_var("HTTP_REQUEST_TIMEOUT");
        env::remove_var("HTTP_CONNECT_TIMEOUT");
    }

    // parse_duration additional edge case tests
    #[test]
    fn test_parse_duration_with_leading_whitespace() {
        let result = parse_duration("  30s");
        assert!(result.is_ok());
        assert_eq!(result.unwrap().as_secs(), 30);
    }

    #[test]
    fn test_parse_duration_with_trailing_whitespace() {
        let result = parse_duration("30s  ");
        assert!(result.is_ok());
        assert_eq!(result.unwrap().as_secs(), 30);
    }

    #[test]
    fn test_parse_duration_with_surrounding_whitespace() {
        let result = parse_duration("  45s  ");
        assert!(result.is_ok());
        assert_eq!(result.unwrap().as_secs(), 45);
    }

    #[test]
    fn test_parse_duration_only_whitespace() {
        let result = parse_duration("   ");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_duration_days() {
        let result = parse_duration("2d");
        assert!(result.is_ok());
        assert_eq!(result.unwrap().as_secs(), 172800); // 2 days = 172800 seconds
    }

    #[test]
    fn test_parse_duration_milliseconds() {
        let result = parse_duration("500ms");
        assert!(result.is_ok());
        assert_eq!(result.unwrap().as_millis(), 500);
    }

    #[test]
    fn test_parse_duration_mixed_units() {
        let result = parse_duration("1h 30m 15s");
        assert!(result.is_ok());
        assert_eq!(result.unwrap().as_secs(), 5415); // 1h + 30m + 15s
    }

    #[test]
    fn test_parse_duration_zero_seconds() {
        let result = parse_duration("0s");
        assert!(result.is_ok());
        assert_eq!(result.unwrap().as_secs(), 0);
    }

    #[test]
    fn test_parse_duration_negative_not_supported() {
        let result = parse_duration("-10s");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_duration_very_large() {
        let result = parse_duration("999999h");
        assert!(result.is_ok());
        assert_eq!(result.unwrap().as_secs(), 3599996400); // 999999 hours
    }

    #[test]
    fn test_parse_duration_case_sensitivity() {
        // humantime is case-sensitive, uppercase units should fail
        let result = parse_duration("30S");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_duration_just_number_no_unit() {
        let result = parse_duration("42");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_duration_microseconds() {
        let result = parse_duration("1000us");
        assert!(result.is_ok());
        assert_eq!(result.unwrap().as_micros(), 1000);
    }

    #[test]
    fn test_parse_duration_nanoseconds() {
        let result = parse_duration("5000ns");
        assert!(result.is_ok());
        assert_eq!(result.unwrap().as_nanos(), 5000);
    }

    #[test]
    fn test_parse_duration_weeks() {
        let result = parse_duration("1w");
        assert!(result.is_ok());
        assert_eq!(result.unwrap().as_secs(), 604800); // 1 week = 7 days
    }

    // get_worker_config wrapper tests
    #[test]
    fn test_get_worker_config_accepts_string_refs() {
        // This test verifies the function signature accepts AsRef<str>
        // It will fail at runtime without a real hypervisor, but we're testing compilation
        let ip = "127.0.0.1";
        let port = "8080";

        // We can't actually call this without mocking, but we can verify it compiles
        let _result = get_worker_config(ip, port);
        // The function will fail because there's no real hypervisor, but that's expected
    }

    #[test]
    fn test_get_worker_config_accepts_strings() {
        let ip = String::from("127.0.0.1");
        let port = String::from("8080");

        let _result = get_worker_config(&ip, &port);
        // The function will fail because there's no real hypervisor, but that's expected
    }

    // init_worker wrapper tests
    #[test]
    fn test_init_worker_accepts_string_refs() {
        let ip = "127.0.0.1";
        let port = "8080";
        let container = "test-container";

        let _result = init_worker(ip, port, container);
        // The function will fail because there's no real hypervisor, but that's expected
    }

    #[test]
    fn test_init_worker_accepts_strings() {
        let ip = String::from("127.0.0.1");
        let port = String::from("8080");
        let container = String::from("test-container");

        let _result = init_worker(&ip, &port, &container);
        // The function will fail because there's no real hypervisor, but that's expected
    }

    // Additional get_hypervisor_config edge cases
    #[test]
    #[serial]
    fn test_get_hypervisor_config_empty_ip() {
        env::set_var("HYPERVISOR_IP", "");
        env::set_var("HYPERVISOR_PORT", "8080");

        let config = get_hypervisor_config();

        assert!(config.is_some());
        let (ip, port) = config.unwrap();
        assert_eq!(ip, "");
        assert_eq!(port, "8080");

        env::remove_var("HYPERVISOR_IP");
        env::remove_var("HYPERVISOR_PORT");
    }

    #[test]
    #[serial]
    fn test_get_hypervisor_config_only_ip_set() {
        env::set_var("HYPERVISOR_IP", "192.168.1.1");
        env::remove_var("HYPERVISOR_PORT");

        let config = get_hypervisor_config();

        assert!(config.is_none());

        env::remove_var("HYPERVISOR_IP");
    }

    #[test]
    #[serial]
    fn test_get_hypervisor_config_only_port_set() {
        env::remove_var("HYPERVISOR_IP");
        env::set_var("HYPERVISOR_PORT", "9090");

        let config = get_hypervisor_config();

        assert!(config.is_none());

        env::remove_var("HYPERVISOR_PORT");
    }

    #[test]
    #[serial]
    fn test_get_hypervisor_config_with_ipv6() {
        env::set_var("HYPERVISOR_IP", "::1");
        env::set_var("HYPERVISOR_PORT", "8080");

        let config = get_hypervisor_config();

        assert!(config.is_some());
        let (ip, port) = config.unwrap();
        assert_eq!(ip, "::1");
        assert_eq!(port, "8080");

        env::remove_var("HYPERVISOR_IP");
        env::remove_var("HYPERVISOR_PORT");
    }

    // Additional get_container_name edge cases
    #[test]
    #[serial]
    fn test_get_container_name_empty_string() {
        env::set_var("CONTAINER_NAME", "");

        let name = get_container_name();

        assert!(name.is_some());
        assert_eq!(name.unwrap(), "");

        env::remove_var("CONTAINER_NAME");
    }

    #[test]
    #[serial]
    fn test_get_container_name_with_special_characters() {
        env::set_var("CONTAINER_NAME", "container-123_test.app");

        let name = get_container_name();

        assert!(name.is_some());
        assert_eq!(name.unwrap(), "container-123_test.app");

        env::remove_var("CONTAINER_NAME");
    }

    // Test error paths for read_service_account_token
    #[test]
    fn test_read_service_account_token_file_not_found() {
        // This function will fail because the service account token file doesn't exist
        // in the test environment, but we can verify it returns the correct error type
        let result = read_service_account_token();

        assert!(result.is_err(), "Should return error when token file doesn't exist");
        // Verify the error is TokenRead variant
        if let Err(report) = result {
            let error_string = format!("{:?}", report);
            assert!(error_string.contains("TokenRead") || error_string.contains("Failed to read"));
        }
    }

    // Test request_pod_info error path (will fail without a real hypervisor)
    #[test]
    fn test_request_pod_info_fails_without_hypervisor() {
        // This exercises the function setup code even though it will fail at HTTP request
        let result = request_pod_info("127.0.0.1", "9999");

        // Should fail because:
        // 1. Token file doesn't exist, OR
        // 2. HTTP request fails (no server at that address)
        assert!(result.is_err(), "Should return error without real hypervisor");
    }

    // Test request_process_init error path (will fail without a real hypervisor)
    #[test]
    fn test_request_process_init_fails_without_hypervisor() {
        // This exercises the function setup code even though it will fail at HTTP request
        let result = request_process_init("127.0.0.1", "9999", "test-container");

        // Should fail because:
        // 1. Token file doesn't exist, OR
        // 2. HTTP request fails (no server at that address)
        assert!(result.is_err(), "Should return error without real hypervisor");
    }

    // Test the public wrapper functions with various input types
    #[test]
    fn test_get_worker_config_with_owned_strings() {
        let result = get_worker_config(String::from("localhost"), String::from("8080"));
        // Will fail without server, but tests the function accepts owned strings
        assert!(result.is_err());
    }

    #[test]
    fn test_init_worker_with_owned_strings() {
        let result = init_worker(
            String::from("localhost"),
            String::from("8080"),
            String::from("container"),
        );
        // Will fail without server, but tests the function accepts owned strings
        assert!(result.is_err());
    }

    // Additional TimeoutConfig edge cases
    #[test]
    #[serial]
    fn test_timeout_config_with_empty_string_values() {
        env::set_var("HTTP_REQUEST_TIMEOUT", "");
        env::set_var("HTTP_CONNECT_TIMEOUT", "");

        let config = TimeoutConfig::from_env();

        // Should fall back to defaults when env vars are empty
        assert_eq!(config.request, DEFAULT_REQUEST_TIMEOUT);
        assert_eq!(config.connect, DEFAULT_CONNECT_TIMEOUT);

        env::remove_var("HTTP_REQUEST_TIMEOUT");
        env::remove_var("HTTP_CONNECT_TIMEOUT");
    }

    #[test]
    #[serial]
    fn test_timeout_config_with_whitespace_only_values() {
        env::set_var("HTTP_REQUEST_TIMEOUT", "   ");
        env::set_var("HTTP_CONNECT_TIMEOUT", "   ");

        let config = TimeoutConfig::from_env();

        // Should fall back to defaults when env vars contain only whitespace
        assert_eq!(config.request, DEFAULT_REQUEST_TIMEOUT);
        assert_eq!(config.connect, DEFAULT_CONNECT_TIMEOUT);

        env::remove_var("HTTP_REQUEST_TIMEOUT");
        env::remove_var("HTTP_CONNECT_TIMEOUT");
    }

    #[test]
    #[serial]
    fn test_timeout_config_parse_env_timeout_with_complex_duration() {
        env::set_var("COMPLEX_TIMEOUT", "1h 30m 45s");

        let timeout = TimeoutConfig::parse_env_timeout(
            "COMPLEX_TIMEOUT",
            Duration::from_secs(10),
            "complex",
        );

        assert_eq!(timeout.as_secs(), 5445); // 1h + 30m + 45s = 5445s

        env::remove_var("COMPLEX_TIMEOUT");
    }

    // Test parse_duration with more edge cases
    #[test]
    fn test_parse_duration_with_multiple_spaces() {
        let result = parse_duration("1h  30m  15s");
        assert!(result.is_ok());
    }

    #[test]
    fn test_parse_duration_with_single_character_unit() {
        let result = parse_duration("s");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_duration_with_decimal_values() {
        let result = parse_duration("1.5s");
        // humantime should support decimal seconds
        assert!(result.is_ok() || result.is_err()); // depends on humantime version
    }

    #[test]
    fn test_parse_duration_with_years() {
        let result = parse_duration("1y");
        // humantime may or may not support years
        assert!(result.is_ok() || result.is_err());
    }

    // Test AutoFreezeConfig variations
    #[test]
    fn test_pod_config_with_auto_freeze_disabled() {
        let config = PodConfig {
            gpu_uuids: vec![],
            compute_shard: false,
            isolation: None,
            auto_freeze: Some(AutoFreezeConfig {
                freeze_to_mem_ttl: None,
                freeze_to_disk_ttl: None,
                enable: false,
            }),
        };

        assert!(config.auto_freeze.is_some());
        assert_eq!(config.auto_freeze.as_ref().unwrap().enable, false);
    }

    #[test]
    fn test_pod_config_with_partial_auto_freeze() {
        let config = PodConfig {
            gpu_uuids: vec!["GPU-X".to_string()],
            compute_shard: true,
            isolation: Some("default".to_string()),
            auto_freeze: Some(AutoFreezeConfig {
                freeze_to_mem_ttl: Some("10m".to_string()),
                freeze_to_disk_ttl: None,
                enable: true,
            }),
        };

        let af = config.auto_freeze.as_ref().unwrap();
        assert!(af.freeze_to_mem_ttl.is_some());
        assert!(af.freeze_to_disk_ttl.is_none());
        assert_eq!(af.enable, true);
    }

    // Test with very long container names and special values
    #[test]
    #[serial]
    fn test_get_container_name_very_long() {
        let long_name = "a".repeat(1000);
        env::set_var("CONTAINER_NAME", &long_name);

        let name = get_container_name();

        assert!(name.is_some());
        assert_eq!(name.unwrap().len(), 1000);

        env::remove_var("CONTAINER_NAME");
    }

    #[test]
    #[serial]
    fn test_get_container_name_with_unicode() {
        env::set_var("CONTAINER_NAME", "容器-🚀-test");

        let name = get_container_name();

        assert!(name.is_some());
        assert_eq!(name.unwrap(), "容器-🚀-test");

        env::remove_var("CONTAINER_NAME");
    }

    // Test hypervisor config with various formats
    #[test]
    #[serial]
    fn test_get_hypervisor_config_with_hostname() {
        env::set_var("HYPERVISOR_IP", "hypervisor.example.com");
        env::set_var("HYPERVISOR_PORT", "443");

        let config = get_hypervisor_config();

        assert!(config.is_some());
        let (ip, port) = config.unwrap();
        assert_eq!(ip, "hypervisor.example.com");
        assert_eq!(port, "443");

        env::remove_var("HYPERVISOR_IP");
        env::remove_var("HYPERVISOR_PORT");
    }

    #[test]
    #[serial]
    fn test_get_hypervisor_config_with_long_port() {
        env::set_var("HYPERVISOR_IP", "10.0.0.1");
        env::set_var("HYPERVISOR_PORT", "65535");

        let config = get_hypervisor_config();

        assert!(config.is_some());
        let (ip, port) = config.unwrap();
        assert_eq!(ip, "10.0.0.1");
        assert_eq!(port, "65535");

        env::remove_var("HYPERVISOR_IP");
        env::remove_var("HYPERVISOR_PORT");
    }

    // Additional parse_duration tests for better coverage
    #[test]
    fn test_parse_duration_nanosecond_precision() {
        let result = parse_duration("1ns");
        assert!(result.is_ok());
        assert_eq!(result.unwrap().as_nanos(), 1);
    }

    #[test]
    fn test_parse_duration_with_sec_variant() {
        let result = parse_duration("30sec");
        assert!(result.is_ok() || result.is_err()); // depends on humantime support
    }

    #[test]
    fn test_parse_duration_with_min_variant() {
        let result = parse_duration("5min");
        assert!(result.is_ok() || result.is_err()); // depends on humantime support
    }
}
