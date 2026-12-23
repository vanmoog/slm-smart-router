# SLM Benchmarking & Smart Model Router Gateway

A production-oriented **Async Model Routing Gateway** in Python (**FastAPI, Ollama, Gemini/OpenAI, Pydantic**) that slashes LLM API costs and latency while strengthening data privacy — routing routine structured workloads to **local Small Language Models (SLMs)** and escalating only complex reasoning tasks (or failed validations) to a **Frontier Cloud LLM**.

---

## Business Problem & Architecture

Sending 100% of enterprise AI traffic (ticket classification, JSON invoice extraction, short summaries) to expensive Frontier Cloud LLMs wastes 60–80% of API budget, adds high latency, and exposes sensitive PII to external clouds.

```mermaid
flowchart LR
    C["Client / Enterprise App"] --> API["FastAPI Gateway (/v1/complete)"]
    API --> GATE{"Complexity & Privacy Gate"}
    GATE -- "strict_privacy=true OR PII detected" --> SLM_ONLY["Local SLM (Ollama) — Zero Cloud Fallback"]
    GATE -- "Routine (Extraction / Triage / Summary)" --> SLM["Local SLM (Ollama)"]
    GATE -- "Complex Reasoning / Long Context" --> FRONTIER["Frontier Cloud LLM (Gemini / OpenAI)"]
    SLM --> VAL{"Pydantic Schema & Confidence Check"}
    VAL -- "Valid & Confident" --> OUT["Response + Cost Savings Telemetry (/v1/metrics)"]
    VAL -- "Invalid JSON / Low Confidence" --> FRONTIER
    SLM_ONLY --> OUT
    FRONTIER --> OUT
```

---

## Empirical Benchmark: Quality vs. Latency vs. Cost

Evaluated across **36 realistic business tasks** (`benchmarks/dataset.json`: 14 easy, 12 medium, 10 hard) via `python -m benchmarks.run_benchmark` — full report in [`benchmarks/results.md`](benchmarks/results.md):

| Strategy | Schema Validity & Accuracy (%) | Latency p50 (ms) | Latency p95 (ms) | Local SLM Share (%) | Cost / 1,000 Requests (USD) | Cost Savings vs. Frontier (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **100% Local SLM** | 72.2% | 193.0 ms | 231.2 ms | 100.0% | $0.0000 | 100.0% |
| **100% Frontier LLM** | 100.0% | 1146.0 ms | 1404.0 ms | 0.0% | $1.0461 | 0.0% |
| **Smart Router (Hybrid)** | 100.0% | 220.5 ms | 1352.2 ms | 72.2% | $0.3636 | 65.2% |

**Trade-off Takeaway:** The **Smart Router (Hybrid)** preserves **100.0% Frontier-grade schema validity & confidence** while cutting cloud API spend by **65.2%** and reducing median latency from **1,146 ms to 220.5 ms** (5.2x faster p50).

---

## Key Engineering Features

- **Unified Async Provider Layer (`src/providers/`):** Swappable async interfaces for **Ollama** (`httpx.AsyncClient`), **Frontier Cloud APIs** (Google Gemini & OpenAI-compatible), and a **Deterministic Mock Provider** (`MOCK_MODELS=true`) for zero-cost CI/CD.
- **Privacy-First Policy Gate (`src/router/classifier.py`):** Automatically detects structured PII (IBAN, Email, DE phone, Tax ID) or `strict_privacy=true` and hard-locks execution to the local SLM — **cloud fallback is strictly disabled**.
- **Quality Fallback Cascade (`src/router/engine.py`):** Automatically escalates to the Frontier LLM if the local SLM produces invalid Pydantic JSON or falls below `CONFIDENCE_THRESHOLD`.
- **Live Cost & Savings Telemetry (`GET /v1/metrics`):** Tracks local routing share (%), fallback rate (%), average latency (`ms`), and exact USD/% savings versus a 100% Frontier baseline.

---

## Quickstart

### 1. Local Mock Mode (Zero Dependencies / Instant Demo)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Run linter, async unit/security tests, and 36-case benchmark
ruff check src benchmarks tests
pytest -v
python -m benchmarks.run_benchmark

# Start FastAPI Gateway
uvicorn src.api.app:app --reload
# Swagger UI: http://127.0.0.1:8000/docs
```

### 2. Local Live Mode with Ollama + Gemini/OpenAI

```bash
ollama pull qwen2.5:7b
cp .env.example .env
# Set MOCK_MODELS=false and GEMINI_API_KEY=... in .env
uvicorn src.api.app:app --reload
```

### 3. Docker Compose (Gateway + Optional Local Ollama)

```bash
# Gateway only (Mock or Cloud)
docker compose up --build

# Gateway + Local Ollama Container
docker compose --profile local-llm up --build
```

---

## Demo Screenshots

### Benchmark Results (`benchmarks/results.md`)
> *Add screenshot of the 3-strategy benchmark comparison:*
> `![SLM vs Frontier Benchmark](docs/screenshots/benchmark_table.png)`

### Live Telemetry (`GET /v1/metrics`)
> *Add screenshot of `/v1/metrics` JSON output showing local routing share and cost savings:*
> `![Live Metrics Telemetry](docs/screenshots/metrics_output.png)`
