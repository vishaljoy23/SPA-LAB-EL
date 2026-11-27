# Uncertainty-Aware Online Learning for Stream Processing

A complete **7th-Semester Stream Processing Lab** implementation pairing true $O(1)$ incremental learners (`river`) with **Adaptive Conformal Inference (ACI)**, **Online Ensembles (Bagging / Leveraging Bagging)**, **ADWIN Concept Drift Detection**, **Selective Prediction (Abstention Routing)**, and **Delayed Ground-Truth Feedback**.

---

## Core Architecture

1. **Dual-Backend Streaming Broker (`src/streaming/broker.py`)**
   - Supports **Apache Kafka / Redpanda** via `docker-compose.yml` (`broker_mode="kafka"`) as well as a **Zero-Docker Local Topic Engine** (`broker_mode="file"` using append-only JSONL topic logs, and `broker_mode="memory"` for high-throughput benchmarking).
   - Canonical Topics:
     - `raw-events` — incoming feature vectors $x_t$
     - `delayed-labels` — ground-truth labels $y_t$ released after lag $D$
     - `predictions-sink` — finalized predictions, intervals/sets, coverage, and latency
     - `low-confidence-alerts` — abstained high-uncertainty events routed for human-in-the-loop review
     - `drift-events` — ADWIN / Page-Hinkley concept drift triggers

2. **True Incremental Learners (`src/models/`)**
   - **Regression**: `OnlineEnsembleRegressor` — Online Bagging ($M$ River `PARegressor` / `HoeffdingAdaptiveTreeRegressor` models) updated via `Poisson(1)` `learn_one(x_t, y_t)` outputting $(\hat{y}_t, \hat{\sigma}_{\text{epistemic}, t})$.
   - **Classification**: `OnlineLeveragingBaggingClassifier` — Leveraging Bagging of River `HoeffdingTreeClassifier` trees with per-tree ADWIN detectors outputting class probabilities, Shannon entropy $H(p_t)$, and epistemic mutual information.

3. **Uncertainty Quantification Layer (`src/uq/`)**
   - **Adaptive Conformal Inference (ACI)** (Gibbs & Candès, 2021):
     $$\alpha_{t+1} = \text{clip}\Big(\alpha_t + \gamma_{\text{eff}}(\alpha_{\text{target}} - \text{err}_t),\; 0.001,\; 0.999\Big)$$
     where $\text{err}_t = \mathbb{I}(y_t \notin C_t(x_t))$. Guarantees $1 - \alpha$ long-run coverage even under abrupt, gradual, and heteroscedastic concept drift.
   - **Selective Prediction Router**: Routes events whose interval width or predictive entropy exceeds rolling threshold $\tau_t$ to `low-confidence-alerts`.

4. **Concept Drift & Fast Adaptation (`src/drift/detectors.py`)**
   - Monitors online error signals with `river.drift.ADWIN` and `river.drift.PageHinkley`. On drift detection, emits a `DriftAlert`, triggers partial ensemble reset, and temporarily boosts ACI step size ($\gamma_{\text{eff}} = 3\gamma$) for rapid interval expansion.

---

## Quick Start (Python 3.13 / Local Zero-Docker Mode)

### 1. Run Unit & Integration Tests
```bash
py -3.13 -m pytest -v
```

### 2. Run Automated Lab Report Benchmarks
Generates `reports/benchmark_results.md`, `reports/benchmark_summary.csv`, and `reports/risk_coverage_curves.csv`:
```bash
py -3.13 -m src.evaluation.run_experiments --n-samples 2000
```

### 3. Launch Live Streamlit Monitoring Dashboard
```bash
py -3.13 -m streamlit run src/dashboard/app.py
```

### 4. Optional: Run with Redpanda / Kafka via Docker
```bash
docker compose up -d
# Redpanda Console available at http://localhost:8080
```
Set `broker_mode="kafka"` in `PipelineConfig` (requires `pip install confluent-kafka`).
