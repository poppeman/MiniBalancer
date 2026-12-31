use crate::{config::Config, metrics::Metrics};
use serde::Serialize;
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

/// Atomically takes a slot against `cap` if one is available.
/// Returns true when the slot was claimed.
fn try_claim_slot(inflight: &AtomicUsize, cap: Option<usize>) -> bool {
    let mut current = inflight.load(Ordering::Acquire);
    loop {
        if let Some(c) = cap
            && current >= c
        {
            return false;
        }
        match inflight.compare_exchange_weak(
            current,
            current + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return true,
            Err(actual) => current = actual,
        }
    }
}
use tokio::sync::{Notify, RwLock};
use tracing::{debug, info, warn};

/// Live state reported by a backend's `GET /status` endpoint (Pyroclast style).
/// Reflects what the backend is doing right now, as opposed to cumulative metrics.
#[derive(Debug, Clone, Serialize, Default)]
pub struct LiveState {
    /// Whether the backend currently has a request running.
    pub busy: bool,
    /// Requests queued waiting for a slot on the backend.
    pub queued: Option<u64>,
    /// Requests currently running on the backend.
    pub running: Option<u64>,
    /// Number of slots the backend reports (concurrency).
    pub slots: Option<u64>,
    /// What the backend is doing: prefilling the prompt or decoding (generating).
    pub phase: Option<String>,
    /// Prompt tokens of the currently running request.
    pub prompt_tokens: Option<u64>,
    /// Generated tokens so far for the currently running request.
    pub generated: Option<u64>,
    /// Model name of the currently running request.
    pub model: Option<String>,
    /// Live generation speed (tokens/sec), derived by diffing `generated` across polls.
    pub tg_s: Option<f64>,
    /// Per-slot detail from the backend's `/stats` endpoint, when it exposes one.
    /// Empty for single-slot backends (which do not report agents) and backends
    /// without `/stats`.
    pub agents: Vec<AgentSlot>,
    /// When this state was last observed, in seconds since the last poll.
    pub updated_ago_secs: Option<u64>,
}

/// State of one backend slot, from `/stats` (`agents[]`).
#[derive(Debug, Clone, Serialize, Default)]
pub struct AgentSlot {
    pub slot: u64,
    /// `idle`, `reading` (prefill), `writing` (decode) or `waiting` (queued).
    pub state: String,
    /// Total prompt tokens for this slot's current request.
    pub prompt: u64,
    /// Prompt tokens processed so far (advances during prefill).
    pub read: u64,
    /// Tokens generated so far (advances during decode).
    pub written: u64,
    /// Live tokens/sec for this slot, derived by diffing `written`/`read` across polls.
    pub tg_s: Option<f64>,
}

/// Tracks the previous counters so the next poll can derive live tokens/sec.
#[derive(Debug, Clone, Default)]
struct LiveRate {
    last_generated: Option<u64>,
    last_at: Option<Instant>,
    tg_s: Option<f64>,
    /// Per-slot previous `(written, read)` counters, in slot order.
    slot_prev: Vec<(u64, u64)>,
}

#[derive(Debug, Clone)]
pub struct BackendRuntime {
    pub name: String,
    pub base_url: String,
    pub api_key: Option<String>,
    pub healthy: bool,
    pub models: HashSet<String>,
    pub static_models: bool,
    pub last_error: Option<String>,
    pub checked_once: bool,
    pub configured_capacity: Option<usize>,
    pub discovered_capacity: Option<usize>,
    pub inflight: Arc<AtomicUsize>,
    pub notify: Arc<Notify>,
    /// Latest live state observed from the backend, if any.
    pub live: Option<LiveState>,
    /// Timestamp (monotonic) at which `live` was last refreshed.
    pub live_at: Option<Instant>,
    live_rate: LiveRate,
}

impl BackendRuntime {
    /// Effective concurrency cap: static config overrides API-discovered capacity.
    pub fn capacity(&self) -> Option<usize> {
        self.configured_capacity.or(self.discovered_capacity)
    }
}

/// Holds one concurrency slot for a backend; releasing happens on Drop.
pub struct BackendPermit {
    pub backend: BackendRuntime,
}

impl Drop for BackendPermit {
    fn drop(&mut self) {
        self.backend.inflight.fetch_sub(1, Ordering::AcqRel);
        self.backend.notify.notify_waiters();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcquireError {
    NoHealthyBackend,
    CapacityTimeout,
}

#[derive(Debug, Clone, Serialize)]
pub struct BackendSnapshot {
    pub name: String,
    pub base_url: String,
    pub healthy: bool,
    pub models: Vec<String>,
    pub static_models: bool,
    pub last_error: Option<String>,
    pub max_concurrent_requests: Option<usize>,
    pub discovered_concurrency: Option<usize>,
    pub inflight_requests: usize,
    /// Live state reported by the backend (`/status`), if available.
    pub live: Option<LiveState>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StateSnapshot {
    pub backends: Vec<BackendSnapshot>,
    pub models: Vec<String>,
}

/// Pin of a session key to a backend name, with the time it was last used.
#[derive(Debug, Clone)]
struct StickyEntry {
    backend: String,
    last_seen: Instant,
}

pub struct AppState {
    pub client: reqwest::Client,
    pub backends: RwLock<Vec<BackendRuntime>>,
    pub rr_counter: AtomicUsize,
    pub rr_by_model: RwLock<HashMap<String, AtomicUsize>>,
    pub health_check_interval: Duration,
    pub queue_timeout: Duration,
    pub include_stream_usage: bool,
    pub sticky_sessions: bool,
    pub sticky_ttl: Duration,
    pub sticky_max_entries: usize,
    sticky: RwLock<HashMap<String, StickyEntry>>,
    pub metrics: Arc<Metrics>,
}

impl AppState {
    pub fn new(cfg: Config) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(cfg.request_timeout_secs))
            .build()
            .expect("failed to build http client");

        let backends = cfg
            .backends
            .into_iter()
            .map(|b| {
                let static_models = b.models.is_some();
                let models = b
                    .models
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|m| !m.trim().is_empty())
                    .collect::<HashSet<_>>();
                BackendRuntime {
                    name: b.name,
                    base_url: b.base_url.trim_end_matches('/').to_string(),
                    api_key: b.api_key,
                    healthy: false,
                    models,
                    static_models,
                    last_error: Some("not checked yet".to_string()),
                    checked_once: false,
                    configured_capacity: b.max_concurrent_requests,
                    discovered_capacity: None,
                    inflight: Arc::new(AtomicUsize::new(0)),
                    notify: Arc::new(Notify::new()),
                    live: None,
                    live_at: None,
                    live_rate: LiveRate::default(),
                }
            })
            .collect::<Vec<_>>();
        let known_models = backends
            .iter()
            .flat_map(|b| b.models.iter().cloned())
            .collect();

        Self {
            client,
            backends: RwLock::new(backends),
            rr_counter: AtomicUsize::new(0),
            rr_by_model: RwLock::new(HashMap::new()),
            health_check_interval: Duration::from_secs(cfg.health_check_interval_secs),
            queue_timeout: Duration::from_secs(cfg.queue_timeout_secs),
            include_stream_usage: cfg.include_stream_usage,
            sticky_sessions: cfg.sticky_sessions,
            sticky_ttl: Duration::from_secs(cfg.sticky_ttl_secs),
            sticky_max_entries: cfg.sticky_max_entries,
            sticky: RwLock::new(HashMap::new()),
            metrics: Arc::new(Metrics::with_known_models(known_models)),
        }
    }

    pub fn spawn_health_checks(self: &Arc<Self>) {
        let this = Arc::clone(self);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(this.health_check_interval);
            // first tick completes immediately; we already did an initial refresh, so consume it.
            ticker.tick().await;
            loop {
                ticker.tick().await;
                this.refresh_all().await;
                this.purge_sticky().await;
            }
        });
    }

    pub async fn refresh_all(&self) {
        // Snapshot names/urls to avoid holding lock during network calls.
        let targets: Vec<(String, String, Option<String>, bool)> = {
            let backends = self.backends.read().await;
            backends
                .iter()
                .map(|b| {
                    (
                        b.name.clone(),
                        b.base_url.clone(),
                        b.api_key.clone(),
                        b.static_models,
                    )
                })
                .collect()
        };

        let checks = targets
            .into_iter()
            .map(|(name, base_url, api_key, static_models)| {
                let client = self.client.clone();
                async move {
                    let res =
                        probe_backend(&client, &base_url, api_key.as_deref(), static_models).await;
                    let live = probe_live(&client, &base_url, api_key.as_deref()).await;
                    (name, res, live)
                }
            });
        let results = futures_util::future::join_all(checks).await;

        let mut backends = self.backends.write().await;
        for (name, res, live) in results {
            if let Some(b) = backends.iter_mut().find(|b| b.name == name) {
                if let Some(mut live) = live {
                    apply_live_state(b, &mut live);
                    b.live = Some(live);
                    b.live_at = Some(Instant::now());
                }
                match res {
                    Ok(probe) => {
                        let was_unhealthy = !b.healthy;
                        let capacity_changed = b.discovered_capacity != probe.discovered_capacity;
                        b.healthy = true;
                        b.checked_once = true;
                        b.last_error = None;
                        b.discovered_capacity = probe.discovered_capacity;
                        if let Some(models) = probe.models {
                            b.models = models;
                        }
                        // if static_models, keep existing models
                        if was_unhealthy {
                            info!(backend = %b.name, models = ?b.models.iter().cloned().collect::<Vec<_>>(), max_concurrent_requests = ?b.capacity(), "backend is now healthy");
                        } else if capacity_changed {
                            info!(backend = %b.name, max_concurrent_requests = ?b.capacity(), discovered = ?probe.discovered_capacity, "backend concurrency updated");
                        } else {
                            debug!(backend = %b.name, model_count = b.models.len(), "backend health ok");
                        }
                    }
                    Err(err) => {
                        let was_healthy = b.healthy;
                        let first_check = !b.checked_once;
                        let error_changed = b.last_error.as_deref() != Some(err.as_str());
                        b.healthy = false;
                        b.checked_once = true;
                        b.last_error = Some(err.clone());
                        if was_healthy {
                            warn!(backend = %b.name, base_url = %b.base_url, error = %err, "backend marked unhealthy");
                        } else if first_check {
                            warn!(backend = %b.name, base_url = %b.base_url, error = %err, "initial health check failed; backend unavailable (check DNS/network if in a container)");
                        } else if error_changed {
                            warn!(backend = %b.name, base_url = %b.base_url, error = %err, "backend health check error changed");
                        } else {
                            debug!(backend = %b.name, error = %err, "backend still unhealthy");
                        }
                    }
                }
            }
        }
        let known_models = backends
            .iter()
            .flat_map(|b| b.models.iter().cloned())
            .collect();
        self.metrics.set_known_models(known_models);
    }

    pub async fn mark_backend_unhealthy(&self, name: &str, reason: &str) {
        let mut backends = self.backends.write().await;
        if let Some(b) = backends.iter_mut().find(|b| b.name == name) {
            if b.healthy {
                warn!(backend = %b.name, reason = %reason, "marking backend unhealthy due to request failure");
            }
            b.healthy = false;
            b.last_error = Some(reason.to_string());
        }
    }

    /// Selects a healthy backend (respecting model availability and concurrency limits)
    /// and holds a concurrency slot until the caller drops the returned permit.
    pub async fn acquire_backend(
        &self,
        model: Option<&str>,
        sticky_key: Option<&str>,
    ) -> Result<BackendPermit, AcquireError> {
        if self.sticky_sessions
            && let Some(key) = sticky_key
        {
            let pinned = self.sticky_backend(key).await;
            // Fresh lookup so health/model/capacity changes are always honoured.
            if let Some(name) = pinned {
                let candidates = self.healthy_candidates(model).await;
                if let Some(b) = candidates.iter().find(|b| b.name == name) {
                    // Only take the pinned backend if a slot is free right now.
                    // If it is busy we spill to round-robin rather than blocking a
                    // session on a saturated backend while others sit idle.
                    if try_claim_slot(&b.inflight, b.capacity()) {
                        self.touch_sticky(key, &b.name).await;
                        return Ok(BackendPermit { backend: b.clone() });
                    }
                }
            }
        }

        let start = if let Some(model) = model {
            // Unknown models do not get a per-model counter; candidate selection
            // below will reject them without allocating state.
            self.next_index_for_model(model).await.unwrap_or(0)
        } else {
            self.rr_counter.fetch_add(1, Ordering::Relaxed)
        };
        let deadline = Instant::now() + self.queue_timeout;

        loop {
            let mut candidates = self.healthy_candidates(model).await;
            if candidates.is_empty() {
                return Err(AcquireError::NoHealthyBackend);
            }
            let rot = start % candidates.len();
            candidates.rotate_left(rot);

            for b in &candidates {
                if try_claim_slot(&b.inflight, b.capacity()) {
                    // Re-pin on fallback so the session converges on a backend that
                    // is actually serving it (e.g. after failover or a full slot).
                    if self.sticky_sessions
                        && let Some(key) = sticky_key
                    {
                        self.touch_sticky(key, &b.name).await;
                    }
                    return Ok(BackendPermit { backend: b.clone() });
                }
            }

            if Instant::now() >= deadline {
                return Err(AcquireError::CapacityTimeout);
            }
            let wait = (deadline - Instant::now()).min(Duration::from_millis(100));
            let notifies: Vec<_> = candidates
                .iter()
                .map(|b| Box::pin(b.notify.notified()))
                .collect();
            tokio::select! {
                _ = futures_util::future::select_all(notifies) => {},
                _ = tokio::time::sleep(wait) => {},
            }
        }
    }

    async fn healthy_candidates(&self, model: Option<&str>) -> Vec<BackendRuntime> {
        let backends = self.backends.read().await;
        backends
            .iter()
            .filter(|b| b.healthy && model.is_none_or(|m| b.models.contains(m)))
            .cloned()
            .collect()
    }

    async fn next_index_for_model(&self, model: &str) -> Option<usize> {
        let known = {
            let backends = self.backends.read().await;
            backends.iter().any(|b| b.models.contains(model))
        };
        if !known {
            return None;
        }

        // Per-model round robin counter.
        let mut map = self.rr_by_model.write().await;
        let counter = map
            .entry(model.to_string())
            .or_insert_with(|| AtomicUsize::new(0));
        Some(counter.fetch_add(1, Ordering::Relaxed))
    }

    async fn sticky_backend(&self, key: &str) -> Option<String> {
        let map = self.sticky.read().await;
        let entry = map.get(key)?;
        if entry.last_seen.elapsed() > self.sticky_ttl {
            return None;
        }
        Some(entry.backend.clone())
    }

    /// Records/refreshes a session pin and evicts expired or excess entries.
    async fn touch_sticky(&self, key: &str, backend: &str) {
        let mut map = self.sticky.write().await;
        let now = Instant::now();
        map.retain(|_, e| now.duration_since(e.last_seen) <= self.sticky_ttl);
        if map.len() >= self.sticky_max_entries && !map.contains_key(key) {
            // Evict the oldest entry to keep the map bounded.
            if let Some(oldest) = map
                .iter()
                .min_by_key(|(_, e)| e.last_seen)
                .map(|(k, _)| k.clone())
            {
                map.remove(&oldest);
            }
        }
        map.insert(
            key.to_string(),
            StickyEntry {
                backend: backend.to_string(),
                last_seen: now,
            },
        );
    }

    pub async fn sticky_entry_count(&self) -> usize {
        self.sticky.read().await.len()
    }

    pub async fn aggregated_models(&self) -> Vec<serde_json::Value> {
        let backends = self.backends.read().await;
        let mut seen: HashSet<String> = HashSet::new();
        let mut models: Vec<String> = Vec::new();
        for b in backends.iter().filter(|b| b.healthy) {
            for m in &b.models {
                if seen.insert(m.clone()) {
                    models.push(m.clone());
                }
            }
        }
        models.sort();
        models
            .into_iter()
            .map(|id| {
                serde_json::json!({
                    "id": id,
                    "object": "model",
                    "owned_by": "mini-balancer"
                })
            })
            .collect()
    }

    pub async fn snapshot(&self) -> StateSnapshot {
        let backends = self.backends.read().await;
        let mut models: Vec<String> = backends
            .iter()
            .filter(|b| b.healthy)
            .flat_map(|b| b.models.iter().cloned())
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        models.sort();
        let backends = backends
            .iter()
            .map(|b| {
                let mut m: Vec<String> = b.models.iter().cloned().collect();
                m.sort();
                let mut live = b.live.clone();
                if let Some(l) = live.as_mut() {
                    l.updated_ago_secs = b.live_at.map(|t| t.elapsed().as_secs());
                }
                BackendSnapshot {
                    name: b.name.clone(),
                    base_url: b.base_url.clone(),
                    healthy: b.healthy,
                    models: m,
                    static_models: b.static_models,
                    last_error: b.last_error.clone(),
                    max_concurrent_requests: b.capacity(),
                    discovered_concurrency: b.discovered_capacity,
                    inflight_requests: b.inflight.load(Ordering::Acquire),
                    live,
                }
            })
            .collect();
        StateSnapshot { backends, models }
    }
}

impl AppState {
    /// Drops expired session pins; called periodically so idle maps don't grow
    /// between requests.
    pub async fn purge_sticky(&self) {
        if !self.sticky_sessions {
            return;
        }
        let now = Instant::now();
        let mut map = self.sticky.write().await;
        map.retain(|_, e| now.duration_since(e.last_seen) <= self.sticky_ttl);
    }
}

struct ProbeResult {
    models: Option<HashSet<String>>,
    discovered_capacity: Option<usize>,
}

/// Updates a backend's live rate estimate from a freshly observed `/status` payload,
/// deriving tokens/second by diffing the `generated` counter across polls.
fn apply_live_state(b: &mut BackendRuntime, live: &mut LiveState) {
    let now = Instant::now();
    let dt = b
        .live_rate
        .last_at
        .map(|t| now.duration_since(t).as_secs_f64());
    if let Some(generated) = live.generated {
        if let (Some(prev), Some(dt)) = (b.live_rate.last_generated, dt)
            && dt > 0.0
            && live.busy
        {
            let delta = generated.saturating_sub(prev);
            if delta > 0 {
                b.live_rate.tg_s = Some(delta as f64 / dt);
            }
        }
        b.live_rate.last_generated = Some(generated);
        b.live_rate.last_at = Some(now);
    } else if !live.busy {
        // No request running: keep the last rate so the field isn't stale-looking
        // when idle, but stop updating it.
        b.live_rate.last_generated = None;
        b.live_rate.last_at = None;
    }
    live.tg_s = b.live_rate.tg_s;

    // Per-slot live speed: diff each slot's tokens across polls. While writing
    // the counter is `written`; while reading it is `read`.
    if !live.agents.is_empty() {
        let mut prev = std::mem::take(&mut b.live_rate.slot_prev);
        for a in live.agents.iter_mut() {
            let idx = a.slot as usize;
            let (old_written, old_read) = prev.get(idx).copied().unwrap_or((0, 0));
            if let Some(dt) = dt
                && dt > 0.0
            {
                let delta = match a.state.as_str() {
                    "writing" => a.written.saturating_sub(old_written),
                    "reading" => a.read.saturating_sub(old_read),
                    _ => 0,
                };
                if delta > 0 {
                    a.tg_s = Some(delta as f64 / dt);
                }
            }
        }
        prev.clear();
        for a in &live.agents {
            let idx = a.slot as usize;
            if prev.len() <= idx {
                prev.resize(idx + 1, (0, 0));
            }
            prev[idx] = (a.written, a.read);
        }
        b.live_rate.slot_prev = prev;
    } else {
        b.live_rate.slot_prev.clear();
    }
}

/// Fetches `GET /status` (aggregate live state) and `GET /stats` (per-slot
/// `agents[]`, Pyroclast style). Returns `None` when neither endpoint is
/// available; both are optional so OpenAI-only backends still work.
async fn probe_live(
    client: &reqwest::Client,
    base_url: &str,
    api_key: Option<&str>,
) -> Option<LiveState> {
    let base = base_url.trim_end_matches('/');
    let status_url = format!("{base}/status");
    let stats_url = format!("{base}/stats");
    let (status_res, stats_res) = tokio::join!(
        get_json(client, &status_url, api_key),
        get_json(client, &stats_url, api_key),
    );
    let status_json = status_res.ok();
    let stats_json = stats_res.ok();
    if status_json.is_none() && stats_json.is_none() {
        return None;
    }
    let mut live = LiveState::default();
    if let Some(v) = status_json {
        live.busy = v.get("busy").and_then(|b| b.as_bool()).unwrap_or(false);
        live.queued = v.get("queued").and_then(|x| x.as_u64());
        live.running = v.get("running").and_then(|x| x.as_u64());
        live.slots = v.get("slots").and_then(|x| x.as_u64());
        live.phase = v.get("phase").and_then(|x| x.as_str()).map(str::to_string);
        live.prompt_tokens = v.get("prompt_tokens").and_then(|x| x.as_u64());
        live.generated = v.get("generated").and_then(|x| x.as_u64());
        live.model = v.get("model").and_then(|x| x.as_str()).map(str::to_string);
    }
    if let Some(v) = stats_json {
        // /stats has some of the same aggregate fields as /status; fill gaps
        // and prefer its per-slot data.
        if live.queued.is_none() {
            live.queued = v.get("queued").and_then(|x| x.as_u64());
        }
        if live.running.is_none() {
            live.running = v.get("active").and_then(|x| x.as_u64());
        }
        if live.slots.is_none() {
            live.slots = v.get("slots").and_then(|x| x.as_u64());
        }
        if !live.busy {
            live.busy = v
                .get("active")
                .and_then(|x| x.as_u64())
                .map(|a| a > 0)
                .unwrap_or(false);
        }
        if let Some(agents) = v.get("agents").and_then(|a| a.as_array()) {
            live.agents = agents
                .iter()
                .filter_map(|a| {
                    Some(AgentSlot {
                        slot: a.get("slot")?.as_u64()?,
                        state: a.get("state")?.as_str()?.to_string(),
                        prompt: a.get("prompt").and_then(|x| x.as_u64()).unwrap_or(0),
                        read: a.get("read").and_then(|x| x.as_u64()).unwrap_or(0),
                        written: a.get("written").and_then(|x| x.as_u64()).unwrap_or(0),
                        tg_s: None,
                    })
                })
                .collect();
        }
    }
    Some(live)
}

async fn get_json(
    client: &reqwest::Client,
    url: &str,
    api_key: Option<&str>,
) -> Result<serde_json::Value, String> {
    let mut req = client.get(url);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("GET {url} failed: {e}"))?;
    let status = resp.status();
    let body = resp
        .text()
        .await
        .map_err(|e| format!("failed to read {url} response: {e}"))?;
    if !status.is_success() {
        return Err(format!(
            "GET {url} returned {}: {}",
            status,
            truncate(&body, 200)
        ));
    }
    serde_json::from_str(&body).map_err(|e| format!("invalid JSON from {url}: {e}"))
}

async fn probe_backend(
    client: &reqwest::Client,
    base_url: &str,
    api_key: Option<&str>,
    static_models: bool,
) -> Result<ProbeResult, String> {
    let base = base_url.trim_end_matches('/');
    // /props is llama.cpp / Pyroclast style and reports `total_slots` (concurrency).
    // It's optional: failures are ignored so OpenAI-only backends still work.
    let models_url = format!("{base}/v1/models");
    let props_url = format!("{base}/props");
    let (models_res, props_res) = tokio::join!(
        get_json(client, &models_url, api_key),
        get_json(client, &props_url, api_key),
    );

    let models_json = models_res?;
    let props_json = props_res.ok();

    let discovered_capacity = props_json.as_ref().and_then(|v| {
        extract_positive_usize(
            v,
            &[
                "total_slots",
                "max_concurrent_requests",
                "max_concurrency",
                "concurrency",
            ],
        )
    });

    if static_models {
        // Just a health check; keep configured models.
        return Ok(ProbeResult {
            models: None,
            discovered_capacity,
        });
    }

    let parsed = models_json;
    let models = extract_models_from_response(&parsed);
    let discovered_capacity =
        discovered_capacity.or_else(|| extract_concurrency_from_models(&parsed));
    Ok(ProbeResult {
        models: Some(models),
        discovered_capacity,
    })
}

fn extract_positive_usize(v: &serde_json::Value, keys: &[&str]) -> Option<usize> {
    for key in keys {
        if let Some(n) = v.get(key).and_then(|x| x.as_u64())
            && n > 0
        {
            return Some(n as usize);
        }
    }
    None
}

fn extract_concurrency_from_models(v: &serde_json::Value) -> Option<usize> {
    let items = v
        .get("data")
        .and_then(|d| d.as_array())
        .or_else(|| v.as_array())?;
    let mut caps = Vec::new();
    let keys = &[
        "max_concurrent_requests",
        "max_concurrency",
        "concurrency",
        "total_slots",
        "max_slots",
    ];
    for item in items {
        if let Some(c) = extract_positive_usize(item, keys) {
            caps.push(c);
        }
        if let Some(meta) = item.get("meta")
            && let Some(c) = extract_positive_usize(meta, keys)
        {
            caps.push(c);
        }
    }
    caps.into_iter().min()
}

fn extract_models_from_response(v: &serde_json::Value) -> HashSet<String> {
    let mut out = HashSet::new();
    // OpenAI format: {"object":"list","data":[{"id":"..."}, ...]}
    if let Some(data) = v.get("data").and_then(|d| d.as_array()) {
        for item in data {
            if let Some(id) = item.get("id").and_then(|s| s.as_str()) {
                if !id.is_empty() {
                    out.insert(id.to_string());
                }
            } else if let Some(id) = item.as_str() {
                // Some servers may return simple string arrays
                if !id.is_empty() {
                    out.insert(id.to_string());
                }
            }
        }
    } else if let Some(arr) = v.as_array() {
        // Bare array response
        for item in arr {
            if let Some(id) = item.get("id").and_then(|s| s.as_str()) {
                out.insert(id.to_string());
            } else if let Some(id) = item.as_str() {
                out.insert(id.to_string());
            }
        }
    }
    out
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        let mut end = max;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &s[..end])
    }
}

#[cfg(test)]
mod tests {
    use super::{AppState, BackendRuntime, LiveRate, LiveState, apply_live_state, truncate};
    use crate::config::{BackendConfig, Config};

    fn test_config() -> Config {
        Config {
            listen: "127.0.0.1:0".to_string(),
            health_check_interval_secs: 10,
            request_timeout_secs: 120,
            include_stream_usage: false,
            queue_timeout_secs: 60,
            sticky_sessions: false,
            sticky_ttl_secs: 1800,
            sticky_max_entries: 10_000,
            backends: vec![BackendConfig {
                name: "backend".to_string(),
                base_url: "http://localhost:8080".to_string(),
                api_key: None,
                models: Some(vec!["known".to_string()]),
                max_concurrent_requests: None,
            }],
        }
    }

    #[test]
    fn truncate_preserves_short_strings() {
        assert_eq!(truncate("hello", 200), "hello");
    }

    #[test]
    fn truncate_handles_ascii() {
        assert_eq!(
            truncate(&"a".repeat(201), 200),
            format!("{}...", "a".repeat(200))
        );
    }

    #[test]
    fn truncate_does_not_split_utf8_characters() {
        let input = format!("{}étail", "a".repeat(199));
        assert_eq!(truncate(&input, 200), format!("{}...", "a".repeat(199)));
    }

    #[tokio::test]
    async fn unknown_models_do_not_get_round_robin_counters() {
        let state = AppState::new(test_config());

        assert_eq!(state.next_index_for_model("unknown").await, None);
        assert!(state.rr_by_model.read().await.is_empty());

        assert_eq!(state.next_index_for_model("known").await, Some(0));
        assert_eq!(state.next_index_for_model("known").await, Some(1));
        assert_eq!(state.rr_by_model.read().await.len(), 1);
    }

    fn test_backend() -> BackendRuntime {
        BackendRuntime {
            name: "backend".to_string(),
            base_url: "http://localhost:8080".to_string(),
            api_key: None,
            healthy: true,
            models: Default::default(),
            static_models: false,
            last_error: None,
            checked_once: true,
            configured_capacity: None,
            discovered_capacity: Some(1),
            inflight: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            notify: std::sync::Arc::new(tokio::sync::Notify::new()),
            live: None,
            live_at: None,
            live_rate: LiveRate::default(),
        }
    }

    #[test]
    fn live_rate_is_derived_from_generated_delta() {
        let mut b = test_backend();
        let mut live = LiveState {
            busy: true,
            generated: Some(100),
            ..Default::default()
        };
        apply_live_state(&mut b, &mut live);
        assert_eq!(live.tg_s, None);

        // Simulate a poll one second later with 20 more tokens generated.
        b.live_rate.last_at = Some(std::time::Instant::now() - std::time::Duration::from_secs(1));
        let mut live2 = LiveState {
            busy: true,
            generated: Some(120),
            ..Default::default()
        };
        apply_live_state(&mut b, &mut live2);
        let rate = live2.tg_s.expect("speed should be derived");
        assert!((rate - 20.0).abs() < 1.0, "unexpected rate {rate}");
    }

    #[test]
    fn live_rate_cleared_when_idle() {
        let mut b = test_backend();
        let mut live = LiveState {
            busy: true,
            generated: Some(100),
            ..Default::default()
        };
        apply_live_state(&mut b, &mut live);
        b.live_rate.tg_s = Some(5.0);

        let mut idle = LiveState {
            busy: false,
            generated: None,
            ..Default::default()
        };
        apply_live_state(&mut b, &mut idle);
        assert_eq!(idle.tg_s, Some(5.0));
        assert!(b.live_rate.last_generated.is_none());
    }

    #[test]
    fn agent_speed_is_derived_per_slot() {
        use super::AgentSlot;
        let mut b = test_backend();
        let slot = |state: &str, written: u64, read: u64| AgentSlot {
            slot: 0,
            state: state.to_string(),
            prompt: 1000,
            read,
            written,
            tg_s: None,
        };

        let mut first = LiveState {
            busy: true,
            agents: vec![slot("writing", 10, 1000)],
            ..Default::default()
        };
        apply_live_state(&mut b, &mut first);
        assert!(first.agents[0].tg_s.is_none());

        // Simulate a poll one second later with 30 more tokens written.
        b.live_rate.last_at = Some(std::time::Instant::now() - std::time::Duration::from_secs(1));
        let mut second = LiveState {
            busy: true,
            agents: vec![slot("writing", 40, 1000)],
            ..Default::default()
        };
        apply_live_state(&mut b, &mut second);
        let rate = second.agents[0]
            .tg_s
            .expect("per-slot speed should be derived");
        assert!((rate - 30.0).abs() < 1.0, "unexpected rate {rate}");
    }

    #[test]
    fn agent_reading_speed_uses_read_counter() {
        use super::AgentSlot;
        let mut b = test_backend();
        let slot = |read: u64| AgentSlot {
            slot: 0,
            state: "reading".to_string(),
            prompt: 1000,
            read,
            written: 0,
            tg_s: None,
        };
        let mut first = LiveState {
            busy: true,
            agents: vec![slot(100)],
            ..Default::default()
        };
        apply_live_state(&mut b, &mut first);

        b.live_rate.last_at = Some(std::time::Instant::now() - std::time::Duration::from_secs(1));
        let mut second = LiveState {
            busy: true,
            agents: vec![slot(500)],
            ..Default::default()
        };
        apply_live_state(&mut b, &mut second);
        let rate = second.agents[0].tg_s.expect("read speed should be derived");
        assert!((rate - 400.0).abs() < 1.0, "unexpected rate {rate}");
    }
}
