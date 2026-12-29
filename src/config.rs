use serde::Deserialize;
use std::{fs, path::Path};

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    /// Address to listen on, e.g. "0.0.0.0:8080"
    pub listen: String,
    /// How often to poll backends for health/models (seconds)
    #[serde(default = "default_health_interval")]
    pub health_check_interval_secs: u64,
    /// Request timeout when talking to backends (seconds)
    #[serde(default = "default_request_timeout")]
    pub request_timeout_secs: u64,
    /// Add stream_options.include_usage=true to streaming JSON requests so backends
    /// return token usage (needed for tg/s metrics on streamed responses).
    #[serde(default)]
    pub include_stream_usage: bool,
    /// How long to wait for a backend slot when all backends are at capacity (seconds).
    #[serde(default = "default_queue_timeout")]
    pub queue_timeout_secs: u64,
    /// Prefer routing consecutive requests of the same session to the same backend
    /// (improves prompt/KV cache reuse). Set to false for plain round-robin.
    #[serde(default = "default_true")]
    pub sticky_sessions: bool,
    /// How long an idle session stays pinned to a backend (seconds).
    #[serde(default = "default_sticky_ttl")]
    pub sticky_ttl_secs: u64,
    /// Maximum number of tracked sessions before the oldest are evicted.
    #[serde(default = "default_sticky_max_entries")]
    pub sticky_max_entries: usize,
    /// Backends to balance across
    #[serde(default)]
    pub backends: Vec<BackendConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BackendConfig {
    /// Human-friendly name (used in logs/status)
    pub name: String,
    /// Base URL, e.g. "http://localhost:11434" (no trailing slash required)
    pub base_url: String,
    /// Optional API key to use when talking to this backend
    #[serde(default)]
    pub api_key: Option<String>,
    /// Optional static list of models. If omitted, the balancer discovers models via GET /v1/models.
    #[serde(default)]
    pub models: Option<Vec<String>>,
    /// Optional cap on concurrent in-flight requests for this backend.
    /// Overrides any concurrency reported by the backend API.
    #[serde(default)]
    pub max_concurrent_requests: Option<usize>,
}

fn default_health_interval() -> u64 {
    10
}
fn default_request_timeout() -> u64 {
    120
}
fn default_queue_timeout() -> u64 {
    60
}
fn default_true() -> bool {
    true
}
fn default_sticky_ttl() -> u64 {
    1800
}
fn default_sticky_max_entries() -> usize {
    10_000
}

impl Config {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let path = path.as_ref();
        let content = fs::read_to_string(path)
            .map_err(|e| format!("failed to read config '{}': {e}", path.display()))?;
        let cfg: Config = toml::from_str(&content)
            .map_err(|e| format!("failed to parse config '{}': {e}", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), String> {
        if self.listen.trim().is_empty() {
            return Err("config.listen must not be empty".into());
        }
        if self.backends.is_empty() {
            return Err("config.backends must contain at least one backend".into());
        }
        if self.sticky_sessions && self.sticky_ttl_secs == 0 {
            return Err(
                "config.sticky_ttl_secs must be > 0 when sticky_sessions is enabled".into(),
            );
        }
        if self.sticky_sessions && self.sticky_max_entries == 0 {
            return Err(
                "config.sticky_max_entries must be > 0 when sticky_sessions is enabled".into(),
            );
        }
        for b in &self.backends {
            if b.name.trim().is_empty() {
                return Err("backend.name must not be empty".into());
            }
            if b.base_url.trim().is_empty() {
                return Err(format!("backend '{}': base_url must not be empty", b.name));
            }
            // Basic URL sanity check
            let url = url::Url::parse(&b.base_url).map_err(|e| {
                format!(
                    "backend '{}': invalid base_url '{}': {e}",
                    b.name, b.base_url
                )
            })?;
            if url.scheme() != "http" && url.scheme() != "https" {
                return Err(format!(
                    "backend '{}': base_url must be http or https",
                    b.name
                ));
            }
            if b.max_concurrent_requests == Some(0) {
                return Err(format!(
                    "backend '{}': max_concurrent_requests must be > 0",
                    b.name
                ));
            }
        }
        Ok(())
    }
}
