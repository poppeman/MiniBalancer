mod config;
mod metrics;
mod state;

use axum::{
    Router,
    body::Body,
    extract::{Request, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{any, get},
};
use bytes::Bytes;
use clap::Parser;
use config::Config;
use std::{net::SocketAddr, sync::Arc, time::Instant};
use tracing::{error, info, warn};

#[derive(Parser, Debug)]
#[command(
    name = "mini-balancer",
    about = "Tiny OpenAI-compatible inference load balancer"
)]
struct Args {
    /// Path to TOML config file
    #[arg(short, long, default_value = "config.toml")]
    config: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "mini_balancer=info,tower_http=info".into()),
        )
        .init();

    let args = Args::parse();
    let cfg = Config::load(&args.config)?;
    let listen: SocketAddr = cfg.listen.parse()?;
    let state = Arc::new(state::AppState::new(cfg.clone()));

    // Initial health check so we know model availability before serving.
    state.refresh_all().await;
    state.spawn_health_checks();

    let app = Router::new()
        .route("/healthz", get(healthz))
        .route("/backends", get(healthz))
        .route("/metrics", get(metrics_view))
        .route(
            "/v1/models",
            axum::routing::get(list_models).post(proxy_fallback),
        )
        .route("/v1/*rest", any(proxy))
        .route("/*rest", any(proxy))
        .with_state(state.clone());

    info!("mini-balancer listening on {}", listen);
    info!(
        "loaded {} backends from {}",
        cfg.backends.len(),
        args.config
    );
    let listener = tokio::net::TcpListener::bind(listen).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

async fn healthz(State(state): State<Arc<state::AppState>>) -> impl IntoResponse {
    let snap = state.snapshot().await;
    let body = serde_json::json!({
        "status": "ok",
        "sticky_sessions": state.sticky_sessions,
        "sticky_entries": state.sticky_entry_count().await,
        "backends": snap.backends,
        "models": snap.models,
    });
    (StatusCode::OK, axum::Json(body))
}

async fn list_models(State(state): State<Arc<state::AppState>>) -> impl IntoResponse {
    let models = state.aggregated_models().await;
    let body = serde_json::json!({
        "object": "list",
        "data": models,
    });
    (StatusCode::OK, axum::Json(body))
}

/// Metrics view (JSON by default, plain text with `?format=text`).
async fn metrics_view(State(state): State<Arc<state::AppState>>, uri: axum::http::Uri) -> Response {
    let want_text = uri
        .query()
        .map(|q| q.contains("format=text"))
        .unwrap_or(false);
    if want_text {
        let text = state.metrics.format_text().await;
        (
            StatusCode::OK,
            [("content-type", "text/plain; charset=utf-8")],
            text,
        )
            .into_response()
    } else {
        (StatusCode::OK, axum::Json(state.metrics.snapshot().await)).into_response()
    }
}

async fn proxy_fallback(state: State<Arc<state::AppState>>, req: Request) -> Response {
    proxy(state, req).await
}

async fn proxy(State(state): State<Arc<state::AppState>>, req: Request) -> Response {
    let method = req.method().clone();
    let uri = req.uri().clone();
    let headers = req.headers().clone();
    let path_and_query = uri
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| uri.path().to_string());

    // Buffer body (needed to inspect model). Limit to 32MB.
    let body_bytes = match axum::body::to_bytes(req.into_body(), 32 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(serde_json::json!({"error": {"message": format!("failed to read request body: {e}"), "type": "invalid_request_error"}})),
            )
                .into_response();
        }
    };

    let requested_model = extract_model(&body_bytes);
    let sticky_key = sticky_key_for(&headers, &body_bytes);
    let body_bytes = if state.include_stream_usage {
        inject_stream_usage(&body_bytes).unwrap_or(body_bytes)
    } else {
        body_bytes
    };
    let is_stream_request = is_streaming_request(&body_bytes);

    let permit = match state
        .acquire_backend(requested_model.as_deref(), sticky_key.as_deref())
        .await
    {
        Ok(p) => p,
        Err(err) => {
            let msg = match err {
                state::AcquireError::NoHealthyBackend => {
                    if let Some(ref model) = requested_model {
                        format!("no healthy backend available for model '{model}'")
                    } else {
                        "no healthy backends available".to_string()
                    }
                }
                state::AcquireError::CapacityTimeout => {
                    "timed out waiting for backend capacity".to_string()
                }
            };
            warn!("{}", msg);
            state
                .metrics
                .record_error("(no-backend)", requested_model.as_deref())
                .await;
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                axum::Json(
                    serde_json::json!({"error": {"message": msg, "type": "service_unavailable"}}),
                ),
            )
                .into_response();
        }
    };
    let backend = &permit.backend;

    state
        .metrics
        .record_request(&backend.name, requested_model.as_deref())
        .await;
    state
        .metrics
        .record_inflight_start(&backend.name, requested_model.as_deref())
        .await;
    let inflight = state
        .metrics
        .inflight_guard(&backend.name, requested_model.clone());
    let started = Instant::now();

    let target_url = format!(
        "{}{}",
        backend.base_url.trim_end_matches('/'),
        path_and_query
    );
    info!(model = ?requested_model, backend = %backend.name, method = %method, path = %path_and_query, "proxying request");

    let client = &state.client;
    let mut upstream = client.request(method.clone(), &target_url);

    // Forward headers, except host and content-length (reqwest sets it)
    for (name, value) in headers.iter() {
        if name == header::HOST || name == header::CONTENT_LENGTH {
            continue;
        }
        // Don't forward client's authorization if backend has its own key configured
        if name == header::AUTHORIZATION && backend.api_key.is_some() {
            continue;
        }
        upstream = upstream.header(name, value);
    }

    if let Some(ref key) = backend.api_key {
        upstream = upstream.header(header::AUTHORIZATION, format!("Bearer {key}"));
    }

    if !body_bytes.is_empty() {
        upstream = upstream.body(body_bytes.to_vec());
    }

    let upstream_resp = match upstream.send().await {
        Ok(r) => r,
        Err(e) => {
            error!(backend = %backend.name, error = %e, "upstream request failed");
            state
                .metrics
                .record_error(&backend.name, requested_model.as_deref())
                .await;
            // Mark backend unhealthy on connect/request failure so we recover via health checks.
            state
                .mark_backend_unhealthy(&backend.name, &format!("request error: {e}"))
                .await;
            return (
                StatusCode::BAD_GATEWAY,
                axum::Json(serde_json::json!({"error": {"message": format!("upstream request failed: {e}"), "type": "upstream_error"}})),
            )
                .into_response();
        }
    };

    let status =
        StatusCode::from_u16(upstream_resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut out_headers = HeaderMap::new();
    for (name, value) in upstream_resp.headers().iter() {
        // Skip hop-by-hop / length headers that axum/hyper will manage.
        if name == header::TRANSFER_ENCODING
            || name == header::CONNECTION
            || name == header::CONTENT_LENGTH
        {
            continue;
        }
        out_headers.insert(name.clone(), value.clone());
    }

    let is_sse = upstream_resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.contains("text/event-stream"))
        .unwrap_or(false)
        || is_stream_request;

    let stream = metrics::meter_stream(
        upstream_resp.bytes_stream(),
        Arc::clone(&state.metrics),
        backend.name.clone(),
        requested_model,
        is_sse,
        started,
        Some(permit),
        Some(inflight),
    );
    let body = Body::from_stream(stream);
    (status, out_headers, body).into_response()
}

fn is_streaming_request(body: &[u8]) -> bool {
    serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v.get("stream").and_then(|s| s.as_bool()))
        .unwrap_or(false)
}

fn inject_stream_usage(body: &[u8]) -> Option<Bytes> {
    if body.is_empty() {
        return None;
    }
    let mut v: serde_json::Value = serde_json::from_slice(body).ok()?;
    if v.get("stream").and_then(|s| s.as_bool()) != Some(true) {
        return None;
    }
    let obj = v.as_object_mut()?;
    let opts = obj
        .entry("stream_options")
        .or_insert_with(|| serde_json::json!({}));
    opts.as_object_mut()?
        .insert("include_usage".to_string(), serde_json::Value::Bool(true));
    serde_json::to_vec(&v).ok().map(Bytes::from)
}

/// Derives a best-effort session key for sticky routing. Explicit per-session
/// cues win over coarse proxies (client address) so that concurrent chats from
/// the same client don't collapse onto one backend.
///
/// Precedence: `x-session-id`, `x-conversation-id`, OpenAI `user` body field,
/// then the client address (X-Forwarded-For, then X-Real-IP).
fn sticky_key_for(headers: &HeaderMap, body: &[u8]) -> Option<String> {
    for name in ["x-session-id", "x-conversation-id"] {
        if let Some(v) = headers.get(name).and_then(|v| v.to_str().ok()) {
            let v = v.trim();
            if !v.is_empty() {
                return Some(v.to_string());
            }
        }
    }
    if !body.is_empty()
        && let Ok(v) = serde_json::from_slice::<serde_json::Value>(body)
        && let Some(user) = v.get("user").and_then(|u| u.as_str())
    {
        let user = user.trim();
        if !user.is_empty() {
            return Some(user.to_string());
        }
    }
    for name in ["x-forwarded-for", "x-real-ip"] {
        if let Some(v) = headers.get(name).and_then(|v| v.to_str().ok()) {
            // X-Forwarded-For may be a comma-separated chain; the client is first.
            let client = v.split(',').next().unwrap_or("").trim();
            if !client.is_empty() {
                return Some(client.to_string());
            }
        }
    }
    None
}

fn extract_model(body: &[u8]) -> Option<String> {
    if body.is_empty() {
        return None;
    }
    let v: serde_json::Value = serde_json::from_slice(body).ok()?;
    v.get("model")
        .and_then(|m| m.as_str())
        .map(|s| s.to_string())
        .filter(|s| !s.is_empty())
}
