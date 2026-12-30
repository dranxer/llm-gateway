# `llm-gateway`

[![CI](https://github.com/dranxer/llm-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/dranxer/llm-gateway/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-async-009688.svg)](https://fastapi.tiangolo.com/)
[![Coverage](https://img.shields.io/badge/coverage-88%25-brightgreen.svg)](#testing--verification)

A production-grade, **OpenAI-compatible LLM Gateway** built with **Python 3.11+, FastAPI, asyncio, httpx, SQLite, and Redis**. Sit it in front of OpenAI, Anthropic, Google Gemini, and local Ollama models to get unified SSE streaming, automatic failover, circuit breakers, virtual API keys, RPM/TPM rate limiting, USD budgets, two-tier (exact + semantic) caching, and real-time Prometheus/UI observability — without changing your application's OpenAI SDK code.

---

## Architecture

```mermaid
flowchart LR
    Client["Client (OpenAI SDK / curl)"] -->|"POST /v1/chat/completions"| GW

    subgraph GW["LLM Gateway (FastAPI + asyncio)"]
        direction TB
        MW["1. Request ID + Structured JSON Logs"]
        AUTH["2. Virtual Key Auth (SHA-256) + Model Allowlist"]
        RL["3. Sliding-Window Rate Limiter (RPM/TPM) + USD Budget"]
        CACHE["4. Two-Tier Cache (L1 Exact SHA-256 + L2 Semantic)"]
        ROUTER["5. Smart Router (Fallback / Weighted / EWMA Latency / Cost)"]
        RES["6. Resilience (Exp Backoff + Jitter + Circuit Breaker)"]
        ADAPT["7. Protocol Translators (OpenAI / Anthropic / Gemini / Ollama)"]
        OBS["8. Telemetry (TTFT, TPOT, Prometheus /metrics, Async Audit Log)"]

        MW --> AUTH --> RL --> CACHE --> ROUTER --> RES --> ADAPT --> OBS
    end

    ADAPT --> OAI["OpenAI API"]
    ADAPT --> ANT["Anthropic Messages API"]
    ADAPT --> GEM["Google Gemini API"]
    ADAPT --> OLL["Ollama (Local NDJSON)"]
    ADAPT --> MOCK["Mock / Chaos Provider"]

    RL -.-> REDIS["In-Memory / Redis (Lua)"]
    CACHE -.-> REDIS
    AUTH -.-> SQLITE["SQLite (aiosqlite WAL)"]
    OBS -.-> SQLITE
    OBS -.-> UI["Prometheus + Grafana + /ui"]
```

### Circuit Breaker State Machine

```mermaid
stateDiagram-v2
    [*] --> CLOSED
    CLOSED --> OPEN: consecutive_failures >= failure_threshold
    OPEN --> HALF_OPEN: recovery_timeout elapsed
    HALF_OPEN --> OPEN: probe fails (no retries)
    HALF_OPEN --> CLOSED: consecutive_successes >= success_threshold
```

---

## Key Features

| Capability | Implementation Details |
| :--- | :--- |
| **OpenAI Drop-In API** | `POST /v1/chat/completions` (JSON + SSE `stream: true`), `GET /v1/models`, `GET /healthz`, standard OpenAI error envelopes |
| **Multi-Provider Translation** | Live protocol & stream translation for **OpenAI** (SSE), **Anthropic** (named SSE events + `system` extraction), **Gemini** (`generateContent` + `?alt=sse` + `x-goog-api-key`), **Ollama** (NDJSON -> OpenAI SSE), and a programmable **Mock/Chaos** provider |
| **Resilience & Smart Routing** | Per-target 3-state **Circuit Breaker**, exponential backoff with **full jitter** + `Retry-After` handling, **4 routing strategies** (`fallback`, `weighted`, `lowest_latency` EWMA, `lowest_cost`), and **pre-first-token SSE streaming failover** |
| **Virtual Keys, Rate Limits & Budgets** | `vk_live_...` virtual keys (SHA-256 hashed in SQLite — plaintext shown once), model allowlists, sliding-window **RPM & TPM** limiters (In-Memory + **atomic Redis Lua script**), and hard USD budget enforcement (`402 budget_exceeded`) |
| **Two-Tier Caching** | **L1 Exact** (canonical SHA-256) + **L2 Semantic** (cosine similarity with model/system-prompt namespace isolation), LRU+TTL eviction, `Cache-Control: no-cache`, temperature guardrails, and **SSE stream replay** on cache hits |
| **Observability & Control Plane** | LLM-specific **TTFT** (Time to First Token) & **TPOT** (Time Per Output Token) histograms, Prometheus `/metrics`, non-blocking batched async SQLite audit writer, and live Admin UI at `/ui` |

---

## 30-Second Quickstart (Zero API Keys Required)

`llm-gateway` ships with a built-in `MockProvider` (`mock-gpt`, `mock-ha`) and in-memory/SQLite defaults so you can run and test every feature locally with zero external dependencies.

```bash
# 1. Clone and set up virtualenv
git clone https://github.com/dranxer/llm-gateway.git
cd llm-gateway
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Start the gateway
uvicorn llm_gateway.main:app --reload --port 8000
```

Open the live control plane in your browser: **`http://127.0.0.1:8000/ui`** (default dev admin key: `admin-dev-key`).

### Test with `curl`

```bash
# Standard completion
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"mock-gpt","messages":[{"role":"user","content":"Explain circuit breakers"}]}' | jq

# SSE Streaming
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"mock-gpt","messages":[{"role":"user","content":"Stream tokens!"}],"stream":true}'

# High-availability fallback group + inspect routing & cache headers
curl -i -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"mock-ha","messages":[{"role":"user","content":"Hello HA"}]}'
```

### Drop-In OpenAI Python SDK Example

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="vk_live_your_virtual_key",  # or any string when auth.enabled=false
)

# Routes seamlessly to OpenAI, Anthropic, Gemini, or Ollama behind logical aliases
resp = client.chat.completions.create(
    model="reliable-chat",  # OpenAI -> Anthropic -> Gemini fallback chain
    messages=[{"role": "user", "content": "Summarize Raft consensus in 2 sentences."}],
)
print(resp.choices[0].message.content)
```

---

## Benchmarks

Measured locally on Apple Silicon (Python 3.11.9) via `python scripts/benchmark.py`:

| Benchmark | Metric | Measured Result |
| :--- | :--- | :--- |
| **Pure Proxy Overhead** (300 reqs, concurrency=24, 0ms upstream) | Throughput / P50 / P95 / P99 | **1,837.9 req/s** · **8.37 ms** / **30.15 ms** / **31.34 ms** |
| **L1 Exact Cache Speedup** (25ms simulated upstream) | MISS vs `HIT-EXACT` | `27.92 ms` -> **`0.94 ms` (29.6× faster)** |
| **L2 Semantic Cache Speedup** (paraphrased prompt) | MISS vs `HIT-SEMANTIC` | `27.92 ms` -> **`0.98 ms` (28.6× faster)** |
| **Circuit Breaker Fast-Fail** (20ms failing primary -> 1ms backup) | Before `OPEN` vs After `OPEN` | `50.01 ms` -> **`2.23 ms` (22.4× faster failover)** |

Reproduce anytime:
```bash
python scripts/benchmark.py
```

---

## Docker Compose Stack (Gateway + Redis + Prometheus + Grafana)

```bash
cp .env.example .env
# Add any real OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY in .env (optional)
docker compose up --build
```

| Service | URL |
| :--- | :--- |
| Gateway API & Control Plane | `http://localhost:8000/ui` |
| Prometheus Metrics | `http://localhost:8000/metrics` & `http://localhost:9090` |
| Grafana | `http://localhost:3000` (`admin` / `admin`) |

---

## API Reference

| Method & Path | Auth | Description |
| :--- | :--- | :--- |
| `POST /v1/chat/completions` | Virtual Key (if `auth.enabled`) | OpenAI-compatible sync & SSE streaming completions |
| `GET /v1/models` | Public | List configured models, aliases, and routing groups |
| `GET /healthz` | Public | Provider readiness, circuit breaker snapshots, EWMA latencies |
| `GET /metrics` | Public | Prometheus scrape endpoint (latency, TTFT, TPOT, tokens, USD cost, circuits) |
| `GET /ui` | Admin Key in UI | Live dashboard for spend, circuits, recent logs, and key management |
| `POST /admin/keys` | `X-Admin-Key` | Issue a virtual key (`vk_live_...`, RPM/TPM limits, USD budget, model allowlist) |
| `GET /admin/keys` | `X-Admin-Key` | List virtual keys and cumulative spend |
| `DELETE /admin/keys/{id}` | `X-Admin-Key` | Immediately revoke a virtual key |
| `GET /admin/usage` | `X-Admin-Key` | Aggregate usage, cache hit ratio, per-model breakdown & recent logs |
| `GET /admin/providers/health` | `X-Admin-Key` | Detailed provider health, circuit states, and EWMA latency stats |

---

## Engineering Design & Trade-Offs

1. **Pre-First-Token Streaming Failover**: Before returning HTTP `200 text/event-stream`, `SmartRouter.route_stream()` opens the upstream stream and pulls the **first chunk**. If Provider A returns `429`, `503`, or times out before yielding the first token, the gateway retries or fails over silently to Provider B. Once bytes reach the client, mid-stream drops emit a clean SSE error frame + `[DONE]` and trip the circuit breaker.
2. **Atomic Distributed Rate Limiting**: Multi-replica gateways suffer check-then-increment race conditions under naive `GET`/`INCR` rate limiters. `RedisRateLimiter` executes a single atomic **Redis Lua script** (`ZREMRANGEBYSCORE` + `ZCARD`/token sum + `ZADD` + `EXPIRE`) for sliding-window RPM & TPM enforcement, while `InMemoryRateLimiter` provides zero-infra local/CI parity.
3. **Why `400 Bad Request` Never Trips Circuits or Fails Over**: A `400` indicates an invalid caller payload, not an upstream outage. Failing over to Anthropic on a malformed prompt wastes latency and money, and counting caller errors toward circuit trips would cause false outages.
4. **Decoupled Observability Hot Path**: Usage audit rows are pushed into a bounded `asyncio.Queue` (`put_nowait`) and flushed to SQLite in batches by a background task, ensuring disk I/O never adds tail latency to completions.
5. **Semantic Cache Safety**: L2 semantic lookup isolates vectors by `(model, system_prompt_hash)` and skips high-temperature (`temperature > 0`) requests by default so creative prompts or different system personas never cross-contaminate.

---

## Testing & Verification

```bash
# Lint, strict static type check, and full async + chaos test suite
ruff check src tests scripts
mypy src tests
pytest --cov=llm_gateway --cov-report=term-missing
```

All **44 tests** run deterministically offline in **<1 second** (using `respx` HTTP mocking, injectable clocks for circuit breakers/rate limiters/TTL, and chaos fault injection) with **88% coverage** and **0 `mypy --strict` / `ruff` issues**.
