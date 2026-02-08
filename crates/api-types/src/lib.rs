//! Shared API type definitions
//!
//! This crate contains shared API type definitions used across different components
//! in the vgpu project, including Pod resource information, query response formats,
//! and related Kubernetes authentication types.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Copy, Serialize, Deserialize)]
pub enum QosLevelPascalCase {
    Low,
    Medium,
    High,
    Critical,
}

impl From<QosLevel> for QosLevelPascalCase {
    fn from(qos_level: QosLevel) -> Self {
        match qos_level {
            QosLevel::Low => QosLevelPascalCase::Low,
            QosLevel::Medium => QosLevelPascalCase::Medium,
            QosLevel::High => QosLevelPascalCase::High,
            QosLevel::Critical => QosLevelPascalCase::Critical,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum QosLevel {
    Low,
    Medium,
    High,
    Critical,
}

impl std::fmt::Display for QosLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

/// Pod resource information including requests and limits
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct PodResourceInfo {
    /// Pod name
    pub pod_name: String,
    /// Pod namespace
    pub namespace: String,
    /// Node name where the pod is scheduled
    pub node_name: Option<String>,
    /// TFLOPS request value
    pub tflops_request: Option<f64>,
    /// VRAM request value in bytes
    pub vram_request: Option<u64>,
    /// TFLOPS limit value
    pub tflops_limit: Option<f64>,
    /// VRAM limit value in bytes
    pub vram_limit: Option<u64>,
    /// List of GPU UUIDs
    pub gpu_uuids: Option<Vec<String>>,
    /// Container-level GPU mappings: container name -> GPU UUIDs
    pub container_gpu_uuids: Option<BTreeMap<String, Vec<String>>>,
    /// QoS level for the workload
    pub qos_level: Option<QosLevel>,
    /// Container names
    pub containers: Option<Vec<String>>,
    /// Host pid
    pub host_pid: u32,
    /// Workload name
    pub workload_name: Option<String>,
    /// Pod labels
    pub labels: BTreeMap<String, String>,
    // Whether the workload is a compute shard
    pub compute_shard: bool,
    /// Isolation level from annotation
    pub isolation: Option<String>,
}

/// Response format for Worker query API (legacy, use PodInfoResponse for new code)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerResponse {
    /// Whether the request was successful
    pub success: bool,
    /// Pod resource information data (present when successful)
    #[serde(rename = "data")]
    pub pod_info: Option<PodResourceInfo>,
    /// Response message
    pub message: String,
}

/// Response for pod information (GPU and limiter configuration)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PodInfoResponse {
    /// Whether the request was successful
    pub success: bool,
    /// Pod information data (present when successful)
    #[serde(rename = "data")]
    pub pod_info: Option<PodInfo>,
    /// Response message
    pub message: String,
}

/// Auto-freeze configuration information
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AutoFreezeConfig {
    /// Time-to-live for freezing to memory (duration string, e.g., "5m", "1h")
    pub freeze_to_mem_ttl: Option<String>,
    /// Time-to-live for freezing to disk (duration string, e.g., "30m", "2h")
    pub freeze_to_disk_ttl: Option<String>,
    /// Whether auto-freeze is enabled
    pub enable: bool,
}

/// Pod-level information for GPU and limiter setup
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct PodInfo {
    /// Pod name
    pub pod_name: String,
    /// Pod namespace
    pub namespace: String,
    /// List of GPU UUIDs assigned to this pod
    pub gpu_uuids: Vec<String>,
    /// TFLOPS limit for the pod
    pub tflops_limit: Option<f64>,
    /// VRAM limit for the pod in bytes
    pub vram_limit: Option<u64>,
    /// QoS level for the workload
    pub qos_level: Option<QosLevelPascalCase>,
    /// Whether the workload is a compute shard
    pub compute_shard: bool,
    /// Isolation level from annotation
    pub isolation: Option<String>,
    /// Auto-freeze configuration based on QoS level
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_freeze: Option<AutoFreezeConfig>,
}

/// Response for process initialization
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessInitResponse {
    /// Whether the request was successful
    pub success: bool,
    /// Process information data (present when successful)
    #[serde(rename = "data")]
    pub process_info: Option<ProcessInfo>,
    /// Response message
    pub message: String,
}

/// Process-level information after successful initialization
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessInfo {
    /// Host PID of the process
    pub host_pid: u32,
    /// Container PID of the process
    pub container_pid: u32,
    /// Container name
    pub container_name: String,
    /// Pod name
    pub pod_name: String,
    /// Namespace
    pub namespace: String,
}

/// Kubernetes information from JWT token
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KubernetesInfo {
    pub namespace: String,

    pub node: Option<KubernetesNode>,

    pub pod: KubernetesPod,

    pub serviceaccount: KubernetesServiceAccount,
}

/// Kubernetes node information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KubernetesNode {
    pub name: String,
    pub uid: String,
}

/// Kubernetes Pod information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KubernetesPod {
    pub name: String,
    pub uid: String,
}

/// Kubernetes service account information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KubernetesServiceAccount {
    pub name: String,
    pub uid: String,
}

/// JWT payload structure
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JwtPayload {
    #[serde(rename = "kubernetes.io")]
    pub kubernetes: KubernetesInfo,
    pub nbf: i64,
    pub sub: String,
}

/// JWT authentication configuration
#[derive(Debug, Clone)]
pub struct JwtAuthConfig {
    pub public_key: String,
}

/// command type, sent by Hypervisor to Limiter
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum LimiterCommandType {
    /// TensorFusion health check
    HealthCheck,
    /// suspend TensorFusion
    Suspend,
    /// resume TensorFusion
    Resume,
    /// reclaim VRAM
    VramReclaim,
}

/// command sent by Hypervisor to Limiter
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LimiterCommand {
    /// command unique ID
    pub id: u64,
    /// command type
    pub kind: LimiterCommandType,
}

/// result of command execution by Limiter
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LimiterCommandResponse {
    /// command ID
    pub id: u64,
    /// whether the command was successful
    pub success: bool,
    /// optional description
    pub message: Option<String>,
}

#[cfg(test)]
mod utgen_tests {
    use super::*;

    // QosLevelPascalCase tests
    #[test]
    fn test_qos_level_pascal_case_variants() {
        let low = QosLevelPascalCase::Low;
        let medium = QosLevelPascalCase::Medium;
        let high = QosLevelPascalCase::High;
        let critical = QosLevelPascalCase::Critical;

        assert_eq!(low, QosLevelPascalCase::Low);
        assert_eq!(medium, QosLevelPascalCase::Medium);
        assert_eq!(high, QosLevelPascalCase::High);
        assert_eq!(critical, QosLevelPascalCase::Critical);
    }

    #[test]
    fn test_qos_level_pascal_case_clone() {
        let low = QosLevelPascalCase::Low;
        let cloned = low.clone();
        assert_eq!(low, cloned);
    }

    #[test]
    fn test_qos_level_pascal_case_copy() {
        let low = QosLevelPascalCase::Low;
        let copied = low;
        assert_eq!(low, copied);
    }

    #[test]
    fn test_qos_level_pascal_case_serialize() {
        let low = QosLevelPascalCase::Low;
        let json = serde_json::to_string(&low).unwrap();
        assert_eq!(json, "\"Low\"");

        let medium = QosLevelPascalCase::Medium;
        let json = serde_json::to_string(&medium).unwrap();
        assert_eq!(json, "\"Medium\"");

        let high = QosLevelPascalCase::High;
        let json = serde_json::to_string(&high).unwrap();
        assert_eq!(json, "\"High\"");

        let critical = QosLevelPascalCase::Critical;
        let json = serde_json::to_string(&critical).unwrap();
        assert_eq!(json, "\"Critical\"");
    }

    #[test]
    fn test_qos_level_pascal_case_deserialize() {
        let low: QosLevelPascalCase = serde_json::from_str("\"Low\"").unwrap();
        assert_eq!(low, QosLevelPascalCase::Low);

        let medium: QosLevelPascalCase = serde_json::from_str("\"Medium\"").unwrap();
        assert_eq!(medium, QosLevelPascalCase::Medium);

        let high: QosLevelPascalCase = serde_json::from_str("\"High\"").unwrap();
        assert_eq!(high, QosLevelPascalCase::High);

        let critical: QosLevelPascalCase = serde_json::from_str("\"Critical\"").unwrap();
        assert_eq!(critical, QosLevelPascalCase::Critical);
    }

    #[test]
    fn test_qos_level_pascal_case_deserialize_invalid() {
        let result: Result<QosLevelPascalCase, _> = serde_json::from_str("\"Invalid\"");
        assert!(result.is_err());
    }

    // QosLevel tests
    #[test]
    fn test_qos_level_variants() {
        let low = QosLevel::Low;
        let medium = QosLevel::Medium;
        let high = QosLevel::High;
        let critical = QosLevel::Critical;

        assert_eq!(low, QosLevel::Low);
        assert_eq!(medium, QosLevel::Medium);
        assert_eq!(high, QosLevel::High);
        assert_eq!(critical, QosLevel::Critical);
    }

    #[test]
    fn test_qos_level_display() {
        assert_eq!(format!("{}", QosLevel::Low), "Low");
        assert_eq!(format!("{}", QosLevel::Medium), "Medium");
        assert_eq!(format!("{}", QosLevel::High), "High");
        assert_eq!(format!("{}", QosLevel::Critical), "Critical");
    }

    #[test]
    fn test_qos_level_serialize_camel_case() {
        let low = QosLevel::Low;
        let json = serde_json::to_string(&low).unwrap();
        assert_eq!(json, "\"low\"");

        let medium = QosLevel::Medium;
        let json = serde_json::to_string(&medium).unwrap();
        assert_eq!(json, "\"medium\"");

        let high = QosLevel::High;
        let json = serde_json::to_string(&high).unwrap();
        assert_eq!(json, "\"high\"");

        let critical = QosLevel::Critical;
        let json = serde_json::to_string(&critical).unwrap();
        assert_eq!(json, "\"critical\"");
    }

    #[test]
    fn test_qos_level_deserialize_camel_case() {
        let low: QosLevel = serde_json::from_str("\"low\"").unwrap();
        assert_eq!(low, QosLevel::Low);

        let medium: QosLevel = serde_json::from_str("\"medium\"").unwrap();
        assert_eq!(medium, QosLevel::Medium);

        let high: QosLevel = serde_json::from_str("\"high\"").unwrap();
        assert_eq!(high, QosLevel::High);

        let critical: QosLevel = serde_json::from_str("\"critical\"").unwrap();
        assert_eq!(critical, QosLevel::Critical);
    }

    #[test]
    fn test_qos_level_from_conversion() {
        let low = QosLevel::Low;
        let pascal: QosLevelPascalCase = low.into();
        assert_eq!(pascal, QosLevelPascalCase::Low);

        let medium = QosLevel::Medium;
        let pascal: QosLevelPascalCase = medium.into();
        assert_eq!(pascal, QosLevelPascalCase::Medium);

        let high = QosLevel::High;
        let pascal: QosLevelPascalCase = high.into();
        assert_eq!(pascal, QosLevelPascalCase::High);

        let critical = QosLevel::Critical;
        let pascal: QosLevelPascalCase = critical.into();
        assert_eq!(pascal, QosLevelPascalCase::Critical);
    }

    // PodResourceInfo tests
    #[test]
    fn test_pod_resource_info_default() {
        let info = PodResourceInfo::default();
        assert_eq!(info.pod_name, "");
        assert_eq!(info.namespace, "");
        assert_eq!(info.node_name, None);
        assert_eq!(info.tflops_request, None);
        assert_eq!(info.vram_request, None);
        assert_eq!(info.tflops_limit, None);
        assert_eq!(info.vram_limit, None);
        assert_eq!(info.gpu_uuids, None);
        assert_eq!(info.container_gpu_uuids, None);
        assert_eq!(info.qos_level, None);
        assert_eq!(info.containers, None);
        assert_eq!(info.host_pid, 0);
        assert_eq!(info.workload_name, None);
        assert!(info.labels.is_empty());
        assert_eq!(info.compute_shard, false);
        assert_eq!(info.isolation, None);
    }

    #[test]
    fn test_pod_resource_info_creation() {
        let mut labels = BTreeMap::new();
        labels.insert("app".to_string(), "test".to_string());

        let info = PodResourceInfo {
            pod_name: "test-pod".to_string(),
            namespace: "default".to_string(),
            node_name: Some("node-1".to_string()),
            tflops_request: Some(1.5),
            vram_request: Some(1024 * 1024 * 1024),
            tflops_limit: Some(2.0),
            vram_limit: Some(2 * 1024 * 1024 * 1024),
            gpu_uuids: Some(vec!["uuid-1".to_string(), "uuid-2".to_string()]),
            container_gpu_uuids: None,
            qos_level: Some(QosLevel::High),
            containers: Some(vec!["container-1".to_string()]),
            host_pid: 12345,
            workload_name: Some("workload-1".to_string()),
            labels,
            compute_shard: true,
            isolation: Some("strict".to_string()),
        };

        assert_eq!(info.pod_name, "test-pod");
        assert_eq!(info.namespace, "default");
        assert_eq!(info.node_name, Some("node-1".to_string()));
        assert_eq!(info.tflops_request, Some(1.5));
        assert_eq!(info.vram_request, Some(1024 * 1024 * 1024));
        assert_eq!(info.tflops_limit, Some(2.0));
        assert_eq!(info.vram_limit, Some(2 * 1024 * 1024 * 1024));
        assert_eq!(info.host_pid, 12345);
        assert_eq!(info.compute_shard, true);
    }

    #[test]
    fn test_pod_resource_info_serialize_deserialize() {
        let info = PodResourceInfo {
            pod_name: "test-pod".to_string(),
            namespace: "default".to_string(),
            node_name: Some("node-1".to_string()),
            tflops_request: Some(1.5),
            vram_request: Some(1073741824),
            tflops_limit: Some(2.0),
            vram_limit: Some(2147483648),
            gpu_uuids: Some(vec!["uuid-1".to_string()]),
            container_gpu_uuids: None,
            qos_level: Some(QosLevel::High),
            containers: Some(vec!["container-1".to_string()]),
            host_pid: 12345,
            workload_name: Some("workload-1".to_string()),
            labels: BTreeMap::new(),
            compute_shard: false,
            isolation: Some("strict".to_string()),
        };

        let json = serde_json::to_string(&info).unwrap();
        let deserialized: PodResourceInfo = serde_json::from_str(&json).unwrap();
        assert_eq!(info, deserialized);
    }

    #[test]
    fn test_pod_resource_info_clone() {
        let info = PodResourceInfo::default();
        let cloned = info.clone();
        assert_eq!(info, cloned);
    }

    #[test]
    fn test_pod_resource_info_with_empty_collections() {
        let info = PodResourceInfo {
            pod_name: "pod".to_string(),
            namespace: "ns".to_string(),
            node_name: None,
            tflops_request: None,
            vram_request: None,
            tflops_limit: None,
            vram_limit: None,
            gpu_uuids: Some(vec![]),
            container_gpu_uuids: Some(BTreeMap::new()),
            qos_level: None,
            containers: Some(vec![]),
            host_pid: 0,
            workload_name: None,
            labels: BTreeMap::new(),
            compute_shard: false,
            isolation: None,
        };

        assert_eq!(info.gpu_uuids, Some(vec![]));
        assert_eq!(info.container_gpu_uuids, Some(BTreeMap::new()));
        assert_eq!(info.containers, Some(vec![]));
    }

    #[test]
    fn test_pod_resource_info_with_max_values() {
        let info = PodResourceInfo {
            pod_name: "pod".to_string(),
            namespace: "ns".to_string(),
            node_name: Some("node".to_string()),
            tflops_request: Some(f64::MAX),
            vram_request: Some(u64::MAX),
            tflops_limit: Some(f64::MAX),
            vram_limit: Some(u64::MAX),
            gpu_uuids: None,
            container_gpu_uuids: None,
            qos_level: None,
            containers: None,
            host_pid: u32::MAX,
            workload_name: None,
            labels: BTreeMap::new(),
            compute_shard: false,
            isolation: None,
        };

        assert_eq!(info.tflops_request, Some(f64::MAX));
        assert_eq!(info.vram_request, Some(u64::MAX));
        assert_eq!(info.host_pid, u32::MAX);
    }

    // WorkerResponse tests
    #[test]
    fn test_worker_response_success() {
        let response = WorkerResponse {
            success: true,
            pod_info: Some(PodResourceInfo::default()),
            message: "Success".to_string(),
        };

        assert_eq!(response.success, true);
        assert!(response.pod_info.is_some());
        assert_eq!(response.message, "Success");
    }

    #[test]
    fn test_worker_response_failure() {
        let response = WorkerResponse {
            success: false,
            pod_info: None,
            message: "Error occurred".to_string(),
        };

        assert_eq!(response.success, false);
        assert!(response.pod_info.is_none());
        assert_eq!(response.message, "Error occurred");
    }

    #[test]
    fn test_worker_response_serialize_deserialize() {
        let response = WorkerResponse {
            success: true,
            pod_info: Some(PodResourceInfo::default()),
            message: "OK".to_string(),
        };

        let json = serde_json::to_string(&response).unwrap();
        let deserialized: WorkerResponse = serde_json::from_str(&json).unwrap();
        assert_eq!(response.success, deserialized.success);
        assert_eq!(response.message, deserialized.message);
    }

    #[test]
    fn test_worker_response_clone() {
        let response = WorkerResponse {
            success: true,
            pod_info: None,
            message: "Test".to_string(),
        };
        let cloned = response.clone();
        assert_eq!(response.success, cloned.success);
        assert_eq!(response.message, cloned.message);
    }

    // PodInfoResponse tests
    #[test]
    fn test_pod_info_response_success() {
        let response = PodInfoResponse {
            success: true,
            pod_info: Some(PodInfo::default()),
            message: "Success".to_string(),
        };

        assert_eq!(response.success, true);
        assert!(response.pod_info.is_some());
        assert_eq!(response.message, "Success");
    }

    #[test]
    fn test_pod_info_response_failure() {
        let response = PodInfoResponse {
            success: false,
            pod_info: None,
            message: "Not found".to_string(),
        };

        assert_eq!(response.success, false);
        assert!(response.pod_info.is_none());
        assert_eq!(response.message, "Not found");
    }

    #[test]
    fn test_pod_info_response_serialize_deserialize() {
        let response = PodInfoResponse {
            success: true,
            pod_info: Some(PodInfo::default()),
            message: "OK".to_string(),
        };

        let json = serde_json::to_string(&response).unwrap();
        let deserialized: PodInfoResponse = serde_json::from_str(&json).unwrap();
        assert_eq!(response.success, deserialized.success);
        assert_eq!(response.message, deserialized.message);
    }

    // AutoFreezeConfig tests
    #[test]
    fn test_auto_freeze_config_creation() {
        let config = AutoFreezeConfig {
            freeze_to_mem_ttl: Some("5m".to_string()),
            freeze_to_disk_ttl: Some("30m".to_string()),
            enable: true,
        };

        assert_eq!(config.freeze_to_mem_ttl, Some("5m".to_string()));
        assert_eq!(config.freeze_to_disk_ttl, Some("30m".to_string()));
        assert_eq!(config.enable, true);
    }

    #[test]
    fn test_auto_freeze_config_disabled() {
        let config = AutoFreezeConfig {
            freeze_to_mem_ttl: None,
            freeze_to_disk_ttl: None,
            enable: false,
        };

        assert_eq!(config.freeze_to_mem_ttl, None);
        assert_eq!(config.freeze_to_disk_ttl, None);
        assert_eq!(config.enable, false);
    }

    #[test]
    fn test_auto_freeze_config_serialize_deserialize() {
        let config = AutoFreezeConfig {
            freeze_to_mem_ttl: Some("5m".to_string()),
            freeze_to_disk_ttl: Some("1h".to_string()),
            enable: true,
        };

        let json = serde_json::to_string(&config).unwrap();
        let deserialized: AutoFreezeConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(config, deserialized);
    }

    #[test]
    fn test_auto_freeze_config_partial_ttl() {
        let config = AutoFreezeConfig {
            freeze_to_mem_ttl: Some("5m".to_string()),
            freeze_to_disk_ttl: None,
            enable: true,
        };

        assert_eq!(config.freeze_to_mem_ttl, Some("5m".to_string()));
        assert_eq!(config.freeze_to_disk_ttl, None);
    }

    // PodInfo tests
    #[test]
    fn test_pod_info_default() {
        let info = PodInfo::default();
        assert_eq!(info.pod_name, "");
        assert_eq!(info.namespace, "");
        assert!(info.gpu_uuids.is_empty());
        assert_eq!(info.tflops_limit, None);
        assert_eq!(info.vram_limit, None);
        assert_eq!(info.qos_level, None);
        assert_eq!(info.compute_shard, false);
        assert_eq!(info.isolation, None);
        assert_eq!(info.auto_freeze, None);
    }

    #[test]
    fn test_pod_info_creation() {
        let info = PodInfo {
            pod_name: "test-pod".to_string(),
            namespace: "default".to_string(),
            gpu_uuids: vec!["uuid-1".to_string(), "uuid-2".to_string()],
            tflops_limit: Some(2.0),
            vram_limit: Some(1073741824),
            qos_level: Some(QosLevelPascalCase::High),
            compute_shard: true,
            isolation: Some("strict".to_string()),
            auto_freeze: Some(AutoFreezeConfig {
                freeze_to_mem_ttl: Some("5m".to_string()),
                freeze_to_disk_ttl: Some("30m".to_string()),
                enable: true,
            }),
        };

        assert_eq!(info.pod_name, "test-pod");
        assert_eq!(info.namespace, "default");
        assert_eq!(info.gpu_uuids.len(), 2);
        assert_eq!(info.tflops_limit, Some(2.0));
        assert_eq!(info.compute_shard, true);
        assert!(info.auto_freeze.is_some());
    }

    #[test]
    fn test_pod_info_serialize_deserialize() {
        let info = PodInfo {
            pod_name: "pod".to_string(),
            namespace: "ns".to_string(),
            gpu_uuids: vec!["uuid".to_string()],
            tflops_limit: Some(1.5),
            vram_limit: Some(1024),
            qos_level: Some(QosLevelPascalCase::Medium),
            compute_shard: false,
            isolation: None,
            auto_freeze: None,
        };

        let json = serde_json::to_string(&info).unwrap();
        let deserialized: PodInfo = serde_json::from_str(&json).unwrap();
        assert_eq!(info, deserialized);
    }

    #[test]
    fn test_pod_info_with_auto_freeze() {
        let auto_freeze = AutoFreezeConfig {
            freeze_to_mem_ttl: Some("10m".to_string()),
            freeze_to_disk_ttl: Some("1h".to_string()),
            enable: true,
        };

        let info = PodInfo {
            pod_name: "pod".to_string(),
            namespace: "ns".to_string(),
            gpu_uuids: vec![],
            tflops_limit: None,
            vram_limit: None,
            qos_level: None,
            compute_shard: false,
            isolation: None,
            auto_freeze: Some(auto_freeze.clone()),
        };

        assert!(info.auto_freeze.is_some());
        assert_eq!(info.auto_freeze.unwrap(), auto_freeze);
    }

    #[test]
    fn test_pod_info_serialize_skip_none_auto_freeze() {
        let info = PodInfo {
            pod_name: "pod".to_string(),
            namespace: "ns".to_string(),
            gpu_uuids: vec![],
            tflops_limit: None,
            vram_limit: None,
            qos_level: None,
            compute_shard: false,
            isolation: None,
            auto_freeze: None,
        };

        let json = serde_json::to_value(&info).unwrap();
        assert!(!json.as_object().unwrap().contains_key("auto_freeze"));
    }

    // ProcessInitResponse tests
    #[test]
    fn test_process_init_response_success() {
        let process_info = ProcessInfo {
            host_pid: 1234,
            container_pid: 5678,
            container_name: "container-1".to_string(),
            pod_name: "pod-1".to_string(),
            namespace: "default".to_string(),
        };

        let response = ProcessInitResponse {
            success: true,
            process_info: Some(process_info),
            message: "Initialized".to_string(),
        };

        assert_eq!(response.success, true);
        assert!(response.process_info.is_some());
        assert_eq!(response.message, "Initialized");
    }

    #[test]
    fn test_process_init_response_failure() {
        let response = ProcessInitResponse {
            success: false,
            process_info: None,
            message: "Failed to initialize".to_string(),
        };

        assert_eq!(response.success, false);
        assert!(response.process_info.is_none());
        assert_eq!(response.message, "Failed to initialize");
    }

    #[test]
    fn test_process_init_response_serialize_deserialize() {
        let response = ProcessInitResponse {
            success: true,
            process_info: None,
            message: "OK".to_string(),
        };

        let json = serde_json::to_string(&response).unwrap();
        let deserialized: ProcessInitResponse = serde_json::from_str(&json).unwrap();
        assert_eq!(response.success, deserialized.success);
        assert_eq!(response.message, deserialized.message);
    }

    // ProcessInfo tests
    #[test]
    fn test_process_info_creation() {
        let info = ProcessInfo {
            host_pid: 1234,
            container_pid: 5678,
            container_name: "container-1".to_string(),
            pod_name: "pod-1".to_string(),
            namespace: "default".to_string(),
        };

        assert_eq!(info.host_pid, 1234);
        assert_eq!(info.container_pid, 5678);
        assert_eq!(info.container_name, "container-1");
        assert_eq!(info.pod_name, "pod-1");
        assert_eq!(info.namespace, "default");
    }

    #[test]
    fn test_process_info_serialize_deserialize() {
        let info = ProcessInfo {
            host_pid: 9999,
            container_pid: 8888,
            container_name: "test-container".to_string(),
            pod_name: "test-pod".to_string(),
            namespace: "test-ns".to_string(),
        };

        let json = serde_json::to_string(&info).unwrap();
        let deserialized: ProcessInfo = serde_json::from_str(&json).unwrap();
        assert_eq!(info.host_pid, deserialized.host_pid);
        assert_eq!(info.container_pid, deserialized.container_pid);
        assert_eq!(info.container_name, deserialized.container_name);
        assert_eq!(info.pod_name, deserialized.pod_name);
        assert_eq!(info.namespace, deserialized.namespace);
    }

    #[test]
    fn test_process_info_with_zero_pids() {
        let info = ProcessInfo {
            host_pid: 0,
            container_pid: 0,
            container_name: "container".to_string(),
            pod_name: "pod".to_string(),
            namespace: "ns".to_string(),
        };

        assert_eq!(info.host_pid, 0);
        assert_eq!(info.container_pid, 0);
    }

    #[test]
    fn test_process_info_with_max_pids() {
        let info = ProcessInfo {
            host_pid: u32::MAX,
            container_pid: u32::MAX,
            container_name: "container".to_string(),
            pod_name: "pod".to_string(),
            namespace: "ns".to_string(),
        };

        assert_eq!(info.host_pid, u32::MAX);
        assert_eq!(info.container_pid, u32::MAX);
    }

    // KubernetesNode tests
    #[test]
    fn test_kubernetes_node_creation() {
        let node = KubernetesNode {
            name: "node-1".to_string(),
            uid: "uid-123".to_string(),
        };

        assert_eq!(node.name, "node-1");
        assert_eq!(node.uid, "uid-123");
    }

    #[test]
    fn test_kubernetes_node_serialize_deserialize() {
        let node = KubernetesNode {
            name: "node-1".to_string(),
            uid: "uid-123".to_string(),
        };

        let json = serde_json::to_string(&node).unwrap();
        let deserialized: KubernetesNode = serde_json::from_str(&json).unwrap();
        assert_eq!(node.name, deserialized.name);
        assert_eq!(node.uid, deserialized.uid);
    }

    // KubernetesPod tests
    #[test]
    fn test_kubernetes_pod_creation() {
        let pod = KubernetesPod {
            name: "pod-1".to_string(),
            uid: "uid-456".to_string(),
        };

        assert_eq!(pod.name, "pod-1");
        assert_eq!(pod.uid, "uid-456");
    }

    #[test]
    fn test_kubernetes_pod_serialize_deserialize() {
        let pod = KubernetesPod {
            name: "test-pod".to_string(),
            uid: "test-uid".to_string(),
        };

        let json = serde_json::to_string(&pod).unwrap();
        let deserialized: KubernetesPod = serde_json::from_str(&json).unwrap();
        assert_eq!(pod.name, deserialized.name);
        assert_eq!(pod.uid, deserialized.uid);
    }

    // KubernetesServiceAccount tests
    #[test]
    fn test_kubernetes_service_account_creation() {
        let sa = KubernetesServiceAccount {
            name: "default".to_string(),
            uid: "uid-789".to_string(),
        };

        assert_eq!(sa.name, "default");
        assert_eq!(sa.uid, "uid-789");
    }

    #[test]
    fn test_kubernetes_service_account_serialize_deserialize() {
        let sa = KubernetesServiceAccount {
            name: "sa-1".to_string(),
            uid: "sa-uid-1".to_string(),
        };

        let json = serde_json::to_string(&sa).unwrap();
        let deserialized: KubernetesServiceAccount = serde_json::from_str(&json).unwrap();
        assert_eq!(sa.name, deserialized.name);
        assert_eq!(sa.uid, deserialized.uid);
    }

    // KubernetesInfo tests
    #[test]
    fn test_kubernetes_info_creation() {
        let node = KubernetesNode {
            name: "node-1".to_string(),
            uid: "node-uid-1".to_string(),
        };

        let pod = KubernetesPod {
            name: "pod-1".to_string(),
            uid: "pod-uid-1".to_string(),
        };

        let sa = KubernetesServiceAccount {
            name: "default".to_string(),
            uid: "sa-uid-1".to_string(),
        };

        let info = KubernetesInfo {
            namespace: "default".to_string(),
            node: Some(node),
            pod,
            serviceaccount: sa,
        };

        assert_eq!(info.namespace, "default");
        assert!(info.node.is_some());
        assert_eq!(info.pod.name, "pod-1");
        assert_eq!(info.serviceaccount.name, "default");
    }

    #[test]
    fn test_kubernetes_info_without_node() {
        let pod = KubernetesPod {
            name: "pod-1".to_string(),
            uid: "pod-uid-1".to_string(),
        };

        let sa = KubernetesServiceAccount {
            name: "default".to_string(),
            uid: "sa-uid-1".to_string(),
        };

        let info = KubernetesInfo {
            namespace: "default".to_string(),
            node: None,
            pod,
            serviceaccount: sa,
        };

        assert_eq!(info.namespace, "default");
        assert!(info.node.is_none());
    }

    #[test]
    fn test_kubernetes_info_serialize_deserialize() {
        let pod = KubernetesPod {
            name: "pod".to_string(),
            uid: "pod-uid".to_string(),
        };

        let sa = KubernetesServiceAccount {
            name: "sa".to_string(),
            uid: "sa-uid".to_string(),
        };

        let info = KubernetesInfo {
            namespace: "ns".to_string(),
            node: None,
            pod,
            serviceaccount: sa,
        };

        let json = serde_json::to_string(&info).unwrap();
        let deserialized: KubernetesInfo = serde_json::from_str(&json).unwrap();
        assert_eq!(info.namespace, deserialized.namespace);
        assert_eq!(info.pod.name, deserialized.pod.name);
        assert_eq!(info.serviceaccount.name, deserialized.serviceaccount.name);
    }

    // JwtPayload tests
    #[test]
    fn test_jwt_payload_creation() {
        let pod = KubernetesPod {
            name: "pod".to_string(),
            uid: "pod-uid".to_string(),
        };

        let sa = KubernetesServiceAccount {
            name: "sa".to_string(),
            uid: "sa-uid".to_string(),
        };

        let k8s_info = KubernetesInfo {
            namespace: "default".to_string(),
            node: None,
            pod,
            serviceaccount: sa,
        };

        let payload = JwtPayload {
            kubernetes: k8s_info,
            nbf: 1234567890,
            sub: "system:serviceaccount:default:sa".to_string(),
        };

        assert_eq!(payload.nbf, 1234567890);
        assert_eq!(payload.sub, "system:serviceaccount:default:sa");
        assert_eq!(payload.kubernetes.namespace, "default");
    }

    #[test]
    fn test_jwt_payload_serialize_deserialize() {
        let pod = KubernetesPod {
            name: "pod".to_string(),
            uid: "uid".to_string(),
        };

        let sa = KubernetesServiceAccount {
            name: "sa".to_string(),
            uid: "uid".to_string(),
        };

        let k8s_info = KubernetesInfo {
            namespace: "ns".to_string(),
            node: None,
            pod,
            serviceaccount: sa,
        };

        let payload = JwtPayload {
            kubernetes: k8s_info,
            nbf: 9999999999,
            sub: "sub".to_string(),
        };

        let json = serde_json::to_string(&payload).unwrap();
        let deserialized: JwtPayload = serde_json::from_str(&json).unwrap();
        assert_eq!(payload.nbf, deserialized.nbf);
        assert_eq!(payload.sub, deserialized.sub);
    }

    #[test]
    fn test_jwt_payload_with_negative_nbf() {
        let pod = KubernetesPod {
            name: "pod".to_string(),
            uid: "uid".to_string(),
        };

        let sa = KubernetesServiceAccount {
            name: "sa".to_string(),
            uid: "uid".to_string(),
        };

        let k8s_info = KubernetesInfo {
            namespace: "ns".to_string(),
            node: None,
            pod,
            serviceaccount: sa,
        };

        let payload = JwtPayload {
            kubernetes: k8s_info,
            nbf: -1,
            sub: "sub".to_string(),
        };

        assert_eq!(payload.nbf, -1);
    }

    // JwtAuthConfig tests
    #[test]
    fn test_jwt_auth_config_creation() {
        let config = JwtAuthConfig {
            public_key: "-----BEGIN PUBLIC KEY-----".to_string(),
        };

        assert_eq!(config.public_key, "-----BEGIN PUBLIC KEY-----");
    }

    #[test]
    fn test_jwt_auth_config_clone() {
        let config = JwtAuthConfig {
            public_key: "key".to_string(),
        };

        let cloned = config.clone();
        assert_eq!(config.public_key, cloned.public_key);
    }

    #[test]
    fn test_jwt_auth_config_with_empty_key() {
        let config = JwtAuthConfig {
            public_key: "".to_string(),
        };

        assert_eq!(config.public_key, "");
    }

    // LimiterCommandType tests
    #[test]
    fn test_limiter_command_type_variants() {
        let health_check = LimiterCommandType::HealthCheck;
        let suspend = LimiterCommandType::Suspend;
        let resume = LimiterCommandType::Resume;
        let vram_reclaim = LimiterCommandType::VramReclaim;

        assert_eq!(health_check, LimiterCommandType::HealthCheck);
        assert_eq!(suspend, LimiterCommandType::Suspend);
        assert_eq!(resume, LimiterCommandType::Resume);
        assert_eq!(vram_reclaim, LimiterCommandType::VramReclaim);
    }

    #[test]
    fn test_limiter_command_type_serialize() {
        let health_check = LimiterCommandType::HealthCheck;
        let json = serde_json::to_string(&health_check).unwrap();
        assert_eq!(json, "\"HealthCheck\"");

        let suspend = LimiterCommandType::Suspend;
        let json = serde_json::to_string(&suspend).unwrap();
        assert_eq!(json, "\"Suspend\"");

        let resume = LimiterCommandType::Resume;
        let json = serde_json::to_string(&resume).unwrap();
        assert_eq!(json, "\"Resume\"");

        let vram_reclaim = LimiterCommandType::VramReclaim;
        let json = serde_json::to_string(&vram_reclaim).unwrap();
        assert_eq!(json, "\"VramReclaim\"");
    }

    #[test]
    fn test_limiter_command_type_deserialize() {
        let health_check: LimiterCommandType = serde_json::from_str("\"HealthCheck\"").unwrap();
        assert_eq!(health_check, LimiterCommandType::HealthCheck);

        let suspend: LimiterCommandType = serde_json::from_str("\"Suspend\"").unwrap();
        assert_eq!(suspend, LimiterCommandType::Suspend);

        let resume: LimiterCommandType = serde_json::from_str("\"Resume\"").unwrap();
        assert_eq!(resume, LimiterCommandType::Resume);

        let vram_reclaim: LimiterCommandType = serde_json::from_str("\"VramReclaim\"").unwrap();
        assert_eq!(vram_reclaim, LimiterCommandType::VramReclaim);
    }

    #[test]
    fn test_limiter_command_type_clone() {
        let cmd = LimiterCommandType::HealthCheck;
        let cloned = cmd.clone();
        assert_eq!(cmd, cloned);
    }

    // LimiterCommand tests
    #[test]
    fn test_limiter_command_creation() {
        let command = LimiterCommand {
            id: 12345,
            kind: LimiterCommandType::HealthCheck,
        };

        assert_eq!(command.id, 12345);
        assert_eq!(command.kind, LimiterCommandType::HealthCheck);
    }

    #[test]
    fn test_limiter_command_all_types() {
        let commands = vec![
            LimiterCommand {
                id: 1,
                kind: LimiterCommandType::HealthCheck,
            },
            LimiterCommand {
                id: 2,
                kind: LimiterCommandType::Suspend,
            },
            LimiterCommand {
                id: 3,
                kind: LimiterCommandType::Resume,
            },
            LimiterCommand {
                id: 4,
                kind: LimiterCommandType::VramReclaim,
            },
        ];

        assert_eq!(commands.len(), 4);
        assert_eq!(commands[0].kind, LimiterCommandType::HealthCheck);
        assert_eq!(commands[1].kind, LimiterCommandType::Suspend);
        assert_eq!(commands[2].kind, LimiterCommandType::Resume);
        assert_eq!(commands[3].kind, LimiterCommandType::VramReclaim);
    }

    #[test]
    fn test_limiter_command_serialize_deserialize() {
        let command = LimiterCommand {
            id: 999,
            kind: LimiterCommandType::Suspend,
        };

        let json = serde_json::to_string(&command).unwrap();
        let deserialized: LimiterCommand = serde_json::from_str(&json).unwrap();
        assert_eq!(command.id, deserialized.id);
        assert_eq!(command.kind, deserialized.kind);
    }

    #[test]
    fn test_limiter_command_with_zero_id() {
        let command = LimiterCommand {
            id: 0,
            kind: LimiterCommandType::Resume,
        };

        assert_eq!(command.id, 0);
    }

    #[test]
    fn test_limiter_command_with_max_id() {
        let command = LimiterCommand {
            id: u64::MAX,
            kind: LimiterCommandType::VramReclaim,
        };

        assert_eq!(command.id, u64::MAX);
    }

    // LimiterCommandResponse tests
    #[test]
    fn test_limiter_command_response_success() {
        let response = LimiterCommandResponse {
            id: 12345,
            success: true,
            message: Some("Command executed successfully".to_string()),
        };

        assert_eq!(response.id, 12345);
        assert_eq!(response.success, true);
        assert_eq!(
            response.message,
            Some("Command executed successfully".to_string())
        );
    }

    #[test]
    fn test_limiter_command_response_failure() {
        let response = LimiterCommandResponse {
            id: 12345,
            success: false,
            message: Some("Command failed".to_string()),
        };

        assert_eq!(response.id, 12345);
        assert_eq!(response.success, false);
        assert_eq!(response.message, Some("Command failed".to_string()));
    }

    #[test]
    fn test_limiter_command_response_without_message() {
        let response = LimiterCommandResponse {
            id: 99,
            success: true,
            message: None,
        };

        assert_eq!(response.id, 99);
        assert_eq!(response.success, true);
        assert_eq!(response.message, None);
    }

    #[test]
    fn test_limiter_command_response_serialize_deserialize() {
        let response = LimiterCommandResponse {
            id: 777,
            success: true,
            message: Some("OK".to_string()),
        };

        let json = serde_json::to_string(&response).unwrap();
        let deserialized: LimiterCommandResponse = serde_json::from_str(&json).unwrap();
        assert_eq!(response.id, deserialized.id);
        assert_eq!(response.success, deserialized.success);
        assert_eq!(response.message, deserialized.message);
    }

    #[test]
    fn test_limiter_command_response_clone() {
        let response = LimiterCommandResponse {
            id: 1,
            success: false,
            message: None,
        };

        let cloned = response.clone();
        assert_eq!(response.id, cloned.id);
        assert_eq!(response.success, cloned.success);
        assert_eq!(response.message, cloned.message);
    }

    #[test]
    fn test_limiter_command_response_with_empty_message() {
        let response = LimiterCommandResponse {
            id: 42,
            success: true,
            message: Some("".to_string()),
        };

        assert_eq!(response.message, Some("".to_string()));
    }

    #[test]
    fn test_limiter_command_response_with_zero_id() {
        let response = LimiterCommandResponse {
            id: 0,
            success: true,
            message: None,
        };

        assert_eq!(response.id, 0);
    }

    #[test]
    fn test_limiter_command_response_with_max_id() {
        let response = LimiterCommandResponse {
            id: u64::MAX,
            success: false,
            message: Some("Max ID test".to_string()),
        };

        assert_eq!(response.id, u64::MAX);
    }
}
