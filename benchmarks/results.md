# SLM vs. Frontier LLM vs. Smart Router — Benchmark Results

- **Run Timestamp:** 2026-12-23 19:22 UTC
- **Dataset Size:** 36 business tasks (14 easy, 12 medium, 10 hard)
- **Execution Mode:** `Deterministic Mock (CI/Offline)`

| Strategy | Schema Validity & Accuracy (%) | Latency p50 (ms) | Latency p95 (ms) | Local SLM Share (%) | Cost / 1,000 Requests (USD) | Cost Savings vs. Frontier (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **100% Local SLM** | 72.2% | 193.0 ms | 231.2 ms | 100.0% | $0.0000 | 100.0% |
| **100% Frontier LLM** | 100.0% | 1146.0 ms | 1404.0 ms | 0.0% | $1.0461 | 0.0% |
| **Smart Router (Hybrid)** | 100.0% | 220.5 ms | 1352.2 ms | 72.2% | $0.3636 | 65.2% |

## Key Takeaway
- **100% Local SLM** achieves $0 API cost and lowest latency (193 ms p50), but drops to **72.2%** validity/confidence on complex reasoning tasks.
- **100% Frontier LLM** reaches **100.0%** accuracy, but incurs highest latency (1146 ms p50) and full cloud cost ($1.0461 / 1k reqs).
- **Smart Router (Hybrid)** matches Frontier-grade **100.0%** accuracy while cutting cloud API spend by **65.2%** and handling **72.2%** of workloads locally (with automatic fallback cascades on JSON/confidence failures).
