use crate::state::BackendPermit;
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use serde::Serialize;
use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    pin::Pin,
    sync::{Arc, RwLock as StdRwLock},
    time::{Duration, Instant},
};
use tokio::sync::RwLock;

/// Decrements the inflight counters for a request when dropped, so the count is
/// correct even if the request errors out or the stream is dropped early.
pub struct InflightGuard {
    metrics: Arc<Metrics>,
    backend: String,
    model: Option<String>,
    armed: bool,
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let backend = std::mem::take(&mut self.backend);
        let model = self.model.take();
        // Drop can run outside an async context; use try_write when the lock is
        // immediately available and otherwise fall back to spawning a task.
        let locked = match self.metrics.inner.try_write() {
            Ok(mut inner) => {
                inner.total.inflight = inner.total.inflight.saturating_sub(1);
                let b = inner.by_backend.entry(backend.clone()).or_default();
                b.inflight = b.inflight.saturating_sub(1);
                if let Some(m) = model
                    .as_deref()
                    .and_then(|model| inner.by_model.get_mut(model))
                {
                    m.inflight = m.inflight.saturating_sub(1);
                }
                true
            }
            Err(_) => false,
        };
        if !locked {
            let metrics = Arc::clone(&self.metrics);
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    metrics
                        .record_inflight_end(&backend, model.as_deref())
                        .await;
                });
            }
        }
    }
}

const MAX_RESPONSE_CAPTURE: usize = 4 * 1024 * 1024;
const RECENT_WINDOW: usize = 20;

#[derive(Debug, Default)]
struct Stat {
    requests: u64,
    errors: u64,
    completions: u64,
    inflight: u64,
    total_completion_tokens: u64,
    total_prompt_tokens: u64,
    total_latency_ms: f64,
    latency_samples: u64,
    total_generation_ms: f64,
    last_tg_s: Option<f64>,
    last_completion_tokens: Option<u64>,
    recent_tg_s: VecDeque<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StatSnapshot {
    pub requests: u64,
    pub errors: u64,
    pub completions: u64,
    /// Requests currently in flight (started, not yet finished).
    pub inflight: u64,
    pub total_completion_tokens: u64,
    pub total_prompt_tokens: u64,
    pub avg_latency_ms: f64,
    /// Average generation tokens per second (completion tokens / generation time).
    pub avg_tg_s: f64,
    /// Average tg/s over the most recent completions (up to 20).
    pub recent_avg_tg_s: f64,
    pub last_tg_s: Option<f64>,
    pub last_completion_tokens: Option<u64>,
}

impl From<&Stat> for StatSnapshot {
    fn from(s: &Stat) -> Self {
        let avg_tg_s = if s.total_generation_ms > 0.0 {
            s.total_completion_tokens as f64 / (s.total_generation_ms / 1000.0)
        } else {
            0.0
        };
        let recent_avg_tg_s = if s.recent_tg_s.is_empty() {
            0.0
        } else {
            s.recent_tg_s.iter().sum::<f64>() / s.recent_tg_s.len() as f64
        };
        Self {
            requests: s.requests,
            errors: s.errors,
            completions: s.completions,
            inflight: s.inflight,
            total_completion_tokens: s.total_completion_tokens,
            total_prompt_tokens: s.total_prompt_tokens,
            avg_latency_ms: if s.latency_samples > 0 {
                s.total_latency_ms / s.latency_samples as f64
            } else {
                0.0
            },
            avg_tg_s,
            recent_avg_tg_s,
            last_tg_s: s.last_tg_s,
            last_completion_tokens: s.last_completion_tokens,
        }
    }
}

#[derive(Debug, Default)]
struct MetricsInner {
    total: Stat,
    by_model: BTreeMap<String, Stat>,
    by_backend: BTreeMap<String, Stat>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MetricsSnapshot {
    pub requests: u64,
    pub errors: u64,
    pub completions: u64,
    /// Requests currently in flight (started, not yet finished).
    pub inflight: u64,
    pub total_completion_tokens: u64,
    pub avg_tg_s: f64,
    pub recent_avg_tg_s: f64,
    pub last_tg_s: Option<f64>,
    pub by_model: BTreeMap<String, StatSnapshot>,
    pub by_backend: BTreeMap<String, StatSnapshot>,
}

#[derive(Clone)]
pub struct Metrics {
    inner: Arc<RwLock<MetricsInner>>,
    known_models: Arc<StdRwLock<HashSet<String>>>,
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Metrics {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(RwLock::new(MetricsInner::default())),
            known_models: Arc::new(StdRwLock::new(HashSet::new())),
        }
    }

    pub fn with_known_models(models: HashSet<String>) -> Self {
        let metrics = Self::new();
        metrics.set_known_models(models);
        metrics
    }

    pub fn set_known_models(&self, models: HashSet<String>) {
        *self.known_models.write().unwrap_or_else(|e| e.into_inner()) = models;
    }

    fn is_known_model(&self, model: &str) -> bool {
        self.known_models
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(model)
    }

    fn known_model<'a>(&self, model: Option<&'a str>) -> Option<&'a str> {
        model.filter(|m| self.is_known_model(m))
    }

    pub async fn record_request(&self, backend: &str, model: Option<&str>) {
        let mut inner = self.inner.write().await;
        inc_requests(&mut inner.total, 1, 0);
        inc_requests(
            inner.by_backend.entry(backend.to_string()).or_default(),
            1,
            0,
        );
        if let Some(model) = self.known_model(model) {
            inc_requests(inner.by_model.entry(model.to_string()).or_default(), 1, 0);
        }
    }

    pub async fn record_error(&self, backend: &str, model: Option<&str>) {
        let mut inner = self.inner.write().await;
        inc_requests(&mut inner.total, 0, 1);
        inc_requests(
            inner.by_backend.entry(backend.to_string()).or_default(),
            0,
            1,
        );
        if let Some(model) = self.known_model(model) {
            inc_requests(inner.by_model.entry(model.to_string()).or_default(), 0, 1);
        }
    }

    /// Marks a request as in flight (increments the inflight counters for total,
    /// backend, and model). Pair with [`Metrics::record_inflight_end`].
    pub async fn record_inflight_start(&self, backend: &str, model: Option<&str>) {
        let mut inner = self.inner.write().await;
        inner.total.inflight += 1;
        inner
            .by_backend
            .entry(backend.to_string())
            .or_default()
            .inflight += 1;
        if let Some(model) = self.known_model(model) {
            inner
                .by_model
                .entry(model.to_string())
                .or_default()
                .inflight += 1;
        }
    }

    /// Starts tracking an in-flight request and returns a guard that ends the tracking
    /// when dropped.
    pub fn inflight_guard(self: &Arc<Self>, backend: &str, model: Option<String>) -> InflightGuard {
        InflightGuard {
            metrics: Arc::clone(self),
            backend: backend.to_string(),
            model,
            armed: true,
        }
    }

    /// Marks an in-flight request as finished (saturating decrement).
    pub async fn record_inflight_end(&self, backend: &str, model: Option<&str>) {
        let mut inner = self.inner.write().await;
        inner.total.inflight = inner.total.inflight.saturating_sub(1);
        let b = inner.by_backend.entry(backend.to_string()).or_default();
        b.inflight = b.inflight.saturating_sub(1);
        if let Some(m) = model.and_then(|model| inner.by_model.get_mut(model)) {
            m.inflight = m.inflight.saturating_sub(1);
        }
    }

    /// Records a completed request.
    ///
    /// `generation` is the measured generation window (first token to last token).
    /// `reported` is the backend's own `timings` block; when present it is authoritative
    /// and used for the tg/s figure instead of the measured window (which also includes
    /// network/queueing overhead the backend's number excludes).
    #[allow(clippy::too_many_arguments)]
    pub async fn record_completion(
        &self,
        backend: &str,
        model: Option<&str>,
        prompt_tokens: Option<u64>,
        completion_tokens: u64,
        latency: Duration,
        generation: Option<Duration>,
        reported: Option<&Timings>,
    ) {
        let measured_gen = generation.unwrap_or(latency);
        let gen_ms = measured_gen.as_secs_f64() * 1000.0;
        let tg_s = match reported {
            Some(t) => t.tg_s(completion_tokens),
            None => (gen_ms > 0.0).then(|| completion_tokens as f64 / (gen_ms / 1000.0)),
        };
        // For the aggregates, use a generation time derived from the backend-reported rate
        // when available, so avg_tg_s reproduces the backend's own number (the measured
        // window includes network/queueing overhead the backend's rate excludes).
        let effective_gen = match (reported, tg_s) {
            (Some(t), Some(rate)) if t.predicted_per_second.is_some() && rate > 0.0 => {
                Duration::from_secs_f64(completion_tokens as f64 / rate)
            }
            _ => reported
                .and_then(|t| t.predicted_ms.filter(|ms| *ms > 0.0))
                .map(|ms| Duration::from_secs_f64(ms / 1000.0))
                .unwrap_or(measured_gen),
        };
        let mut inner = self.inner.write().await;
        add_completion(
            &mut inner.total,
            prompt_tokens,
            completion_tokens,
            latency,
            Some(effective_gen),
            tg_s,
        );
        let b = inner.by_backend.entry(backend.to_string()).or_default();
        add_completion(
            b,
            prompt_tokens,
            completion_tokens,
            latency,
            Some(effective_gen),
            tg_s,
        );
        if let Some(model) = self.known_model(model) {
            let m = inner.by_model.entry(model.to_string()).or_default();
            add_completion(
                m,
                prompt_tokens,
                completion_tokens,
                latency,
                Some(effective_gen),
                tg_s,
            );
        }
    }

    pub async fn record_latency_only(&self, backend: &str, model: Option<&str>, latency: Duration) {
        let mut inner = self.inner.write().await;
        add_latency(&mut inner.total, latency);
        add_latency(
            inner.by_backend.entry(backend.to_string()).or_default(),
            latency,
        );
        if let Some(model) = self.known_model(model) {
            add_latency(
                inner.by_model.entry(model.to_string()).or_default(),
                latency,
            );
        }
    }

    pub async fn snapshot(&self) -> MetricsSnapshot {
        let inner = self.inner.read().await;
        let total = StatSnapshot::from(&inner.total);
        MetricsSnapshot {
            requests: total.requests,
            errors: total.errors,
            completions: total.completions,
            inflight: total.inflight,
            total_completion_tokens: total.total_completion_tokens,
            avg_tg_s: total.avg_tg_s,
            recent_avg_tg_s: total.recent_avg_tg_s,
            last_tg_s: total.last_tg_s,
            by_model: inner
                .by_model
                .iter()
                .map(|(k, v)| (k.clone(), StatSnapshot::from(v)))
                .collect(),
            by_backend: inner
                .by_backend
                .iter()
                .map(|(k, v)| (k.clone(), StatSnapshot::from(v)))
                .collect(),
        }
    }

    pub async fn format_text(&self) -> String {
        let snap = self.snapshot().await;
        let mut out = String::new();
        out.push_str(&format!(
            "TOTAL  requests={} errors={} completions={} inflight={} tokens={} avg_tg_s={:.2} recent_avg_tg_s={:.2} last_tg_s={}\n\n",
            snap.requests,
            snap.errors,
            snap.completions,
            snap.inflight,
            snap.total_completion_tokens,
            snap.avg_tg_s,
            snap.recent_avg_tg_s,
            fmt_opt(snap.last_tg_s),
        ));
        out.push_str(&format!(
            "{:<36} {:>6} {:>6} {:>9} {:>8} {:>10} {:>11} {:>11} {:>10}\n",
            "model",
            "reqs",
            "errs",
            "tokens",
            "inflight",
            "avg tg/s",
            "recent tg/s",
            "last tg/s",
            "avg ms"
        ));
        for (model, s) in &snap.by_model {
            out.push_str(&format!(
                "{:<36} {:>6} {:>6} {:>9} {:>8} {:>10.2} {:>11.2} {:>10} {:>10.0}\n",
                truncate(model, 36),
                s.requests,
                s.errors,
                s.total_completion_tokens,
                s.inflight,
                s.avg_tg_s,
                s.recent_avg_tg_s,
                fmt_opt(s.last_tg_s),
                s.avg_latency_ms,
            ));
        }
        out.push('\n');
        out.push_str(&format!(
            "{:<36} {:>6} {:>6} {:>9} {:>8} {:>10} {:>11} {:>11} {:>10}\n",
            "backend",
            "reqs",
            "errs",
            "tokens",
            "inflight",
            "avg tg/s",
            "recent tg/s",
            "last tg/s",
            "avg ms"
        ));
        for (backend, s) in &snap.by_backend {
            out.push_str(&format!(
                "{:<36} {:>6} {:>6} {:>9} {:>8} {:>10.2} {:>11.2} {:>10} {:>10.0}\n",
                truncate(backend, 36),
                s.requests,
                s.errors,
                s.total_completion_tokens,
                s.inflight,
                s.avg_tg_s,
                s.recent_avg_tg_s,
                fmt_opt(s.last_tg_s),
                s.avg_latency_ms,
            ));
        }
        out
    }
}

fn fmt_opt(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{x:.2}"),
        None => "-".to_string(),
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        s.chars().take(max.saturating_sub(3)).collect::<String>() + "..."
    }
}

fn inc_requests(s: &mut Stat, requests: u64, errors: u64) {
    s.requests += requests;
    s.errors += errors;
}

fn add_latency(s: &mut Stat, latency: Duration) {
    s.total_latency_ms += latency.as_secs_f64() * 1000.0;
    s.latency_samples += 1;
}

#[allow(clippy::too_many_arguments)]
fn add_completion(
    s: &mut Stat,
    prompt_tokens: Option<u64>,
    completion_tokens: u64,
    latency: Duration,
    generation: Option<Duration>,
    tg_s: Option<f64>,
) {
    s.completions += 1;
    s.total_prompt_tokens += prompt_tokens.unwrap_or(0);
    s.total_completion_tokens += completion_tokens;
    s.total_latency_ms += latency.as_secs_f64() * 1000.0;
    s.latency_samples += 1;
    s.total_generation_ms += generation.unwrap_or(latency).as_secs_f64() * 1000.0;
    s.last_completion_tokens = Some(completion_tokens);
    if let Some(tg) = tg_s {
        s.last_tg_s = Some(tg);
        if s.recent_tg_s.len() == RECENT_WINDOW {
            s.recent_tg_s.pop_front();
        }
        s.recent_tg_s.push_back(tg);
    }
}

#[derive(Debug, Default)]
struct Usage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    model: Option<String>,
}

/// Backend-reported timings (llama.cpp / Pyroclast style `timings` block).
#[derive(Debug, Clone, Default)]
pub struct Timings {
    /// Generation speed as reported by the backend, if it gave one directly.
    pub predicted_per_second: Option<f64>,
    /// Generation duration in milliseconds as reported by the backend.
    pub predicted_ms: Option<f64>,
    /// Number of tokens the backend says it generated.
    pub predicted_n: Option<u64>,
}

impl Timings {
    fn is_empty(&self) -> bool {
        self.predicted_per_second.is_none()
            && self.predicted_ms.is_none()
            && self.predicted_n.is_none()
    }

    /// Generation tokens/sec for this request, preferring the backend's own figure.
    pub fn tg_s(&self, completion_tokens: u64) -> Option<f64> {
        if let Some(v) = self.predicted_per_second
            && v > 0.0
        {
            return Some(v);
        }
        // Recompute from predicted_n / predicted_ms when the rate itself is missing.
        if let Some(ms) = self.predicted_ms
            && ms > 0.0
        {
            let n = self.predicted_n.unwrap_or(completion_tokens);
            if n > 0 {
                return Some(n as f64 / (ms / 1000.0));
            }
        }
        None
    }
}

fn parse_timings(v: &serde_json::Value) -> Option<Timings> {
    let t = v.get("timings")?;
    let timings = Timings {
        predicted_per_second: t.get("predicted_per_second").and_then(|x| x.as_f64()),
        predicted_ms: t.get("predicted_ms").and_then(|x| x.as_f64()),
        predicted_n: t.get("predicted_n").and_then(|x| x.as_u64()),
    };
    (!timings.is_empty()).then_some(timings)
}

fn parse_usage(v: &serde_json::Value) -> Option<Usage> {
    let usage = v.get("usage")?;
    let completion_tokens = usage
        .get("completion_tokens")
        .or_else(|| usage.get("output_tokens"))
        .and_then(|x| x.as_u64());
    let prompt_tokens = usage
        .get("prompt_tokens")
        .or_else(|| usage.get("input_tokens"))
        .and_then(|x| x.as_u64());
    completion_tokens?;
    Some(Usage {
        prompt_tokens,
        completion_tokens,
        model: v.get("model").and_then(|m| m.as_str()).map(str::to_string),
    })
}

fn has_content_delta(v: &serde_json::Value) -> bool {
    let Some(choices) = v.get("choices").and_then(|c| c.as_array()) else {
        return false;
    };
    choices.iter().any(|c| {
        let delta = c.get("delta").or_else(|| c.get("text"));
        match delta {
            Some(serde_json::Value::String(s)) => !s.is_empty(),
            Some(d) => ["content", "reasoning_content", "reasoning", "tool_calls"]
                .iter()
                .any(|key| match d.get(*key) {
                    Some(serde_json::Value::String(s)) => !s.is_empty(),
                    Some(serde_json::Value::Array(a)) => !a.is_empty(),
                    _ => false,
                }),
            None => false,
        }
    })
}

struct MeterState {
    stream: Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>,
    metrics: Arc<Metrics>,
    backend: String,
    model: Option<String>,
    started: Instant,
    first_token_at: Option<Instant>,
    is_sse: bool,
    usage: Option<Usage>,
    timings: Option<Timings>,
    sse_buf: Vec<u8>,
    json_buf: Vec<u8>,
    // Kept alive until the response stream ends or is dropped, so backend concurrency
    // limits apply to the full lifetime of a request.
    _permit: Option<BackendPermit>,
    // Held until the response stream ends or is dropped so the inflight metric
    // reflects the full request lifetime.
    _inflight: Option<InflightGuard>,
}

/// Wraps an upstream response stream and records token/generation metrics once it completes.
#[allow(clippy::too_many_arguments)]
pub fn meter_stream(
    stream: impl Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
    metrics: Arc<Metrics>,
    backend: String,
    model: Option<String>,
    is_sse: bool,
    started: Instant,
    permit: Option<BackendPermit>,
    inflight: Option<InflightGuard>,
) -> impl Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static {
    let state = MeterState {
        stream: Box::pin(stream),
        metrics,
        backend,
        model,
        started,
        first_token_at: None,
        is_sse,
        usage: None,
        timings: None,
        sse_buf: Vec::new(),
        json_buf: Vec::new(),
        _permit: permit,
        _inflight: inflight,
    };
    futures_util::stream::unfold(state, |mut st| async move {
        match st.stream.next().await {
            Some(item) => {
                if let Ok(ref bytes) = item {
                    let now = Instant::now();
                    if st.is_sse {
                        if st.sse_buf.len() < MAX_RESPONSE_CAPTURE {
                            // Keep incomplete UTF-8 sequences buffered until the next chunk.
                            // A newline cannot occur inside a multibyte UTF-8 character, so
                            // complete lines can be decoded independently.
                            st.sse_buf.extend_from_slice(bytes);
                            if st.sse_buf.len() > MAX_RESPONSE_CAPTURE {
                                st.sse_buf.clear();
                            } else {
                                while let Some(pos) = st.sse_buf.iter().position(|&b| b == b'\n') {
                                    let line: Vec<u8> = st.sse_buf.drain(..=pos).collect();
                                    let Ok(line) = std::str::from_utf8(&line) else {
                                        continue;
                                    };
                                    let line = line.trim();
                                    if let Some(data) = line.strip_prefix("data:") {
                                        let data = data.trim();
                                        if data.is_empty() || data == "[DONE]" {
                                            continue;
                                        }
                                        if let Ok(v) =
                                            serde_json::from_str::<serde_json::Value>(data)
                                        {
                                            if st.usage.is_none() {
                                                if let Some(u) = parse_usage(&v) {
                                                    st.usage = Some(u);
                                                }
                                            } else if let Some(u) = parse_usage(&v) {
                                                st.usage = Some(u);
                                            }
                                            if let Some(t) = parse_timings(&v) {
                                                st.timings = Some(t);
                                            }
                                            if st.first_token_at.is_none() && has_content_delta(&v)
                                            {
                                                st.first_token_at = Some(now);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else if st.json_buf.len() < MAX_RESPONSE_CAPTURE {
                        st.json_buf.extend_from_slice(bytes);
                        // Non-SSE responses arrive as a whole; there is no first-token
                        // event to wait for, so start the clock on the first body byte.
                        if st.first_token_at.is_none() {
                            st.first_token_at = Some(now);
                        }
                    }
                    // For SSE, first_token_at is set below only when an actual
                    // content/reasoning delta arrives (empty role chunks don't count).
                }
                Some((item, st))
            }
            None => {
                let latency = st.started.elapsed();
                if !st.is_sse
                    && st.json_buf.len() <= MAX_RESPONSE_CAPTURE
                    && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&st.json_buf)
                {
                    st.usage = parse_usage(&v);
                    if let Some(t) = parse_timings(&v) {
                        st.timings = Some(t);
                    }
                }
                let model = st
                    .usage
                    .as_ref()
                    .and_then(|u| u.model.clone())
                    .or(st.model.clone());
                let generation = if st.is_sse
                    && let Some(first) = st.first_token_at
                {
                    // SSE: measure from first content token to final chunk (decode time).
                    // Use the last chunk timestamp as end.
                    let elapsed = first.elapsed();
                    if elapsed > Duration::ZERO {
                        Some(elapsed)
                    } else {
                        None
                    }
                } else {
                    // Non-streaming: no per-token timing available, approximate with total latency.
                    None
                };
                match st.usage {
                    Some(u) => {
                        st.metrics
                            .record_completion(
                                &st.backend,
                                model.as_deref(),
                                u.prompt_tokens,
                                u.completion_tokens.unwrap_or(0),
                                latency,
                                generation,
                                st.timings.as_ref(),
                            )
                            .await;
                    }
                    None => {
                        st.metrics
                            .record_latency_only(&st.backend, model.as_deref(), latency)
                            .await;
                    }
                }
                None
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::stream;

    fn metrics_with_models(models: &[&str]) -> Metrics {
        Metrics::with_known_models(models.iter().map(|m| (*m).to_string()).collect())
    }

    #[tokio::test]
    async fn sse_preserves_split_utf8_and_metrics() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"héllo 😀\"}}]}\n\n",
            "data: {\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2},\"model\":\"test-model\"}\n\n",
            "data: {\"timings\":{\"predicted_per_second\":12.5,\"predicted_ms\":160.0,\"predicted_n\":2}}\n\n",
            "data: [DONE]\n\n"
        );
        let chunks: Vec<Vec<u8>> = body.bytes().map(|b| vec![b]).collect();
        let input = stream::iter(
            chunks
                .into_iter()
                .map(|chunk| Ok::<Bytes, reqwest::Error>(Bytes::from(chunk))),
        );
        let metrics = Arc::new(metrics_with_models(&["test-model"]));
        let output = meter_stream(
            input,
            Arc::clone(&metrics),
            "backend".to_string(),
            None,
            true,
            Instant::now(),
            None,
            None,
        );

        let received = output.collect::<Vec<_>>().await;
        assert_eq!(received.len(), body.len());
        assert!(received.into_iter().all(|item| item.is_ok()));

        let snapshot = metrics.snapshot().await;
        assert_eq!(snapshot.completions, 1);
        assert_eq!(snapshot.total_completion_tokens, 2);
        assert_eq!(snapshot.avg_tg_s, 12.5);
        assert_eq!(snapshot.by_model["test-model"].total_completion_tokens, 2);
    }

    #[tokio::test]
    async fn latency_average_includes_responses_without_usage() {
        let metrics = metrics_with_models(&["model"]);
        metrics
            .record_completion(
                "backend",
                Some("model"),
                Some(1),
                1,
                Duration::from_millis(100),
                None,
                None,
            )
            .await;
        metrics
            .record_latency_only("backend", Some("model"), Duration::from_millis(300))
            .await;

        let snapshot = metrics.snapshot().await;
        assert_eq!(snapshot.by_model["model"].avg_latency_ms, 200.0);
        assert_eq!(snapshot.by_backend["backend"].avg_latency_ms, 200.0);
        assert_eq!(snapshot.completions, 1);

        let inner = metrics.inner.read().await;
        assert_eq!(StatSnapshot::from(&inner.total).avg_latency_ms, 200.0);
    }

    #[tokio::test]
    async fn unknown_models_are_not_tracked() {
        let metrics = metrics_with_models(&["known"]);
        metrics.record_request("backend", Some("known")).await;
        metrics.record_error("backend", Some("unknown")).await;
        metrics
            .record_inflight_start("backend", Some("unknown"))
            .await;
        metrics
            .record_inflight_end("backend", Some("unknown"))
            .await;
        metrics
            .record_completion(
                "backend",
                Some("unknown"),
                None,
                1,
                Duration::from_millis(1),
                None,
                None,
            )
            .await;

        let snapshot = metrics.snapshot().await;
        assert!(snapshot.by_model.contains_key("known"));
        assert!(!snapshot.by_model.contains_key("unknown"));
        assert_eq!(snapshot.requests, 1);
        assert_eq!(snapshot.errors, 1);
    }

    #[tokio::test]
    async fn sse_split_utf8_preserves_first_token_timing() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"😀\"}}]}\n\n",
            "data: {\"usage\":{\"completion_tokens\":1}}\n\n"
        );
        let chunks: Vec<Vec<u8>> = body.bytes().map(|b| vec![b]).collect();
        let input = stream::iter(
            chunks
                .into_iter()
                .map(|chunk| Ok::<Bytes, reqwest::Error>(Bytes::from(chunk))),
        );
        let metrics = Arc::new(Metrics::new());
        let output = meter_stream(
            input,
            Arc::clone(&metrics),
            "backend".to_string(),
            None,
            true,
            Instant::now() - Duration::from_secs(60),
            None,
            None,
        );

        output.collect::<Vec<_>>().await;
        let inner = metrics.inner.read().await;
        assert!(
            inner.total.total_generation_ms < 1_000.0,
            "first-token timing was not recorded: {} ms",
            inner.total.total_generation_ms
        );
    }
}
