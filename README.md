# MiniBalancer

A tiny OpenAI-compatible inference load balancer in a single Rust binary.

## Scope

MiniBalancer is intended for home/internal use on a trusted network. It is a simple load balancer, not an authenticated public API gateway; do not expose it directly to untrusted networks.

## Features

- **Single binary** (`mini-balancer`) built with Rust.
- **Static config file** (TOML) — no runtime config API.
- **OpenAI-compatible API** proxy: forwards `/v1/*` requests (including `/v1/chat/completions`) to backends.
- **Model-aware routing**: periodically polls each backend's `GET /v1/models` to discover which models it serves, then routes requests to a healthy backend that advertises the requested `model`.
- **Round-robin** load balancing per model (and round-robin across healthy backends for requests with no model in the body).
- **Optional session stickiness**: consecutive requests from the same session prefer the same backend (warm prompt/KV cache); falls back to round-robin when the pinned backend is unhealthy, lacks the model, or is at capacity.
- **Health / offline-online handling**: backends are health-checked on an interval; failed backends are marked unhealthy and automatically returned to service when they recover. Request transport failures also mark a backend unhealthy.
- **Aggregated model list**: `GET /v1/models` on the balancer returns the union of models available on healthy backends.
- **Status endpoint**: `GET /healthz` (alias `GET /backends`) shows backend health, discovered models, last errors, and per-backend **live state** (what the backend is doing right now: `phase` prefill/decode, prompt/generated tokens, model, live tok/s).
- **Metrics view**: `GET /metrics` (JSON) or `GET /metrics?format=text` shows request/error counts, token counts, average latency, **in-flight request counts**, and **average generation tokens per second (`avg_tg_s`)** overall plus per model and per backend.

## Build

```sh
cargo build --release
# binary: ./target/release/mini-balancer
```

## Configure

Copy and edit the example config:

```sh
cp config.example.toml config.toml
```

`config.toml`:

```toml
# Address the balancer listens on.
listen = "0.0.0.0:8080"

# How often to poll each backend for health and model discovery (seconds).
health_check_interval_secs = 10

# Timeout for requests to backends (seconds).
request_timeout_secs = 120

# Add stream_options.include_usage=true to streaming requests so backends report token usage
# (needed for tg/s metrics on streamed responses).
include_stream_usage = true

# How long a request waits for a backend concurrency slot when all eligible backends are
# at capacity (seconds). Requests that cannot get a slot in time get 503.
queue_timeout_secs = 60

# Session stickiness (default on). Set sticky_sessions = false for plain round-robin.
sticky_sessions = true
sticky_ttl_secs = 1800
sticky_max_entries = 10000

[[backends]]
name = "local-1"
base_url = "http://localhost:8083"
# api_key = "sk-..."          # optional: sent as Authorization: Bearer <key> to this backend
# models = ["my-model"]       # optional: static model list; skips discovery but still health-checks
# max_concurrent_requests = 1 # optional: cap in-flight requests (overrides discovered concurrency)

[[backends]]
name = "local-2"
base_url = "http://localhost:8084"
```

## Run

```sh
./target/release/mini-balancer --config config.toml
```

## Container (Podman/Docker)

A teensy `Containerfile` is included (multi-stage build, Alpine runtime). Config is meant to be mounted (static file).

Build:

```sh
podman build -t mini-balancer -f Containerfile .
```

Run (mount your config):

```sh
podman run --rm -p 8080:8080 \
  -v ./config.toml:/config/config.toml:ro,Z \
  mini-balancer
```

The container expects the config at `/config/config.toml` (default `CMD`). You can point elsewhere with `--config`, e.g.:

```sh
podman run --rm -p 8080:8080 \
  -v ./config.toml:/app/config.toml:ro,Z \
  mini-balancer --config /app/config.toml
```

With Compose (`compose.yml` example, mounts `./config.toml` read-only):

```sh
cp config.example.toml config.toml   # edit your backends
docker compose up --build -d         # or: podman-compose up --build -d
```

`compose.yml` uses bridge networking on a shared `caddy` network so it can sit behind Caddy (or any other reverse proxy) in a compose stack. Container DNS does not inherit the host's `/etc/hosts` or `localhost`, so:

- Reach backends on the Docker host via `http://host.docker.internal:<port>` (provided by `extra_hosts: ["host.docker.internal:host-gateway"]` in `compose.yml`) instead of `localhost` or host-local `/etc/hosts` names.
- Reach LAN backends by IP, or add mappings to `extra_hosts` (e.g. `"backend-host:192.168.1.10"`).
- Some inference servers restrict allowed client hosts; if you see `403 Forbidden` with a message about `--hosts`, add the hostname/IP you connect from to the backend's allowlist (e.g. Pyroclast `--hosts host.docker.internal`).
- If you don't need a shared compose network, `network_mode: host` (Linux) is an alternative that makes host `/etc/hosts` and `localhost` work directly.

If backends stay unhealthy, check `GET /healthz` or the startup warnings: they include the exact `/v1/models` probe error (DNS failure, connection refused, 403, etc.).

## Use

Point your OpenAI-compatible client at the balancer:

```sh
curl http://localhost:8080/v1/models

curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"your-model","messages":[{"role":"user","content":"Hello"}]}'
```

Check balancer status and metrics:

```sh
curl http://localhost:8080/healthz
curl http://localhost:8080/metrics?format=text
curl http://localhost:8080/metrics   # JSON
```

Example text metrics view:

```text
TOTAL  requests=2 errors=0 completions=2 inflight=0 tokens=20 avg_tg_s=20.99 recent_avg_tg_s=21.04 last_tg_s=22.13

model                                  reqs   errs    tokens inflight   avg tg/s recent tg/s   last tg/s     avg ms
fast-model                                2      0        20        0      20.99       21.04      22.13        502
```

`inflight` counts requests that are currently being processed (from when a backend slot is acquired until the response completes or is dropped), shown overall and per model/backend.

Token counts come from the backend's `usage.completion_tokens` field, so backends must include `usage` in responses (with `include_stream_usage = true` the balancer requests it for streamed responses).

`tg/s` (tokens per second) is the generation (decode) speed:

- If the backend reports its own timings (llama.cpp/Pyroclast-style `timings` block with `predicted_per_second` / `predicted_ms`, in either the final SSE chunk or a non-streaming JSON body), that number is used verbatim — it matches the backend's own logs.
- Otherwise, for streamed SSE responses it is measured as completion tokens / (first generated token → final chunk), i.e. wall-clock decode time from the first `content`/`reasoning_content`/tool-call delta; for non-streaming responses it is approximated by total response time. That measure also includes network/queueing overhead, so it can read lower than a backend's internal decode rate.
- `last_tg_s` is the most recent request, `recent_avg_tg_s` is the unweighted mean of the last 20 requests' `tg/s`, and `avg_tg_s` is the token-weighted aggregate (total tokens / total generation time).

## How routing works

- On startup and every `health_check_interval_secs`, the balancer calls `GET /v1/models` on each backend.
  - Success => backend is healthy and its advertised model IDs are recorded.
  - Failure => backend is marked unhealthy (and kept out of rotation) until a later check succeeds.
- For a proxied request, the balancer reads the `model` field from the JSON body (if present) and picks the next healthy backend that serves that model using round-robin.
- If the request has no `model` field, it round-robins across any healthy backend.
- If an upstream request fails at transport level, that backend is marked unhealthy immediately.
- **Concurrency limiting**: each backend has a cap on concurrent in-flight requests. The balancer
  discovers the cap when the backend API exposes it (`GET /props` -> `total_slots` for
  llama.cpp/Pyroclast-style servers, or a `max_concurrent_requests`/`max_concurrency`/
  `concurrency`/`total_slots`/`max_slots` field in `/v1/models`, top-level or per-model).
  `max_concurrent_requests` in a backend's config overrides the discovered value (and is the
  way to cap a backend whose API does not report it). A request that finds all eligible
  backends at capacity waits up to `queue_timeout_secs` for a slot, then gets `503`.
  Current caps and in-flight counts are visible in `GET /healthz`
  (`max_concurrent_requests`, `discovered_concurrency`, `inflight_requests`).
- **Live backend state**: on the health-check interval the balancer also probes each
  backend's `GET /status` and `GET /stats` (Pyroclast-style; optional, failures are ignored).
  When present, the response is surfaced as a `live` object per backend in `GET /healthz` /
  `GET /backends` with `busy`, `queued`, `running`, `slots`, `phase` (`prefill` or `decode`),
  `prompt_tokens`, `generated`, `model`, `tg_s` (live tokens/sec derived by diffing
  `generated` between polls), `updated_ago_secs`, and an `agents` array with one entry per
  backend slot (`slot`, `state` = `idle`/`reading`/`writing`/`waiting`, `prompt`, `read`,
  `written`, `tg_s` — live tokens/sec derived by diffing each slot's `written` while
  writing or `read` while reading). Single-slot backends report no agents. This describes
  what the backend is doing right now, as opposed to the cumulative counters in
  `GET /metrics`.
- **Session stickiness** (enabled by default; `sticky_sessions = false` restores plain
  round-robin): the balancer derives a session key from the request and pins it to the
  backend that last served it. The key is taken from, in order: the `x-session-id` or
  `x-conversation-id` header, the OpenAI `user` body field, or the client address
  (`X-Forwarded-For` first hop, else `X-Real-IP`). Pins expire after `sticky_ttl_secs` of
  inactivity and the map is bounded to `sticky_max_entries`. Stickiness is best-effort:
  if the pinned backend is unhealthy, does not serve the requested model, or has no free
  concurrency slot, the request falls through to normal round-robin and re-pins to the
  backend that actually served it. Fine for long multi-turn chats where prompt-prefix
  (KV) cache reuse matters; the current number of active pins is shown as
  `sticky_entries` in `GET /healthz`.

## Notes

- Designed for OpenAI-style inference APIs that expose `/v1/models` and `/v1/chat/completions`.
- Streaming responses are proxied through (request/response body is streamed from upstream).
- The balancer buffers the request body (up to 32 MB) so it can inspect the requested model.
