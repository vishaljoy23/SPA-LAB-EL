# Multi-Agent Build Plan: Uncertainty-Aware Online Learning for Stream Processing

> **Environment Discovery Note**: Diagnostic checks on this machine found **Python 3.14.7** installed and **Docker not installed**. To ensure the project runs out-of-the-box on this machine *and* satisfies full Kafka/Redpanda lab rubric requirements, the streaming architecture uses a **Dual-Backend Broker Protocol** (`LocalSegmentedBroker` for zero-Docker multi-process streaming via append-only JSONL/SQLite WAL topics + `KafkaBroker` with `docker-compose.yml` for Redpanda/Kafka).

---

## 1. System Architecture & Dataflow

```mermaid
flowchart LR
    subgraph Producer["1. Stream Producer & Drift Simulator"]
        DS["Synthetic (SEA, Agrawal, Sine/Friedman)\n& Real-World (Elec2, BikeSharing)"]
        DI["Drift Injector\n(Abrupt / Gradual / Recurring)"]
        DL["Delayed Label Queue\n(Lag D steps / ms)"]
        DS --> DI
    end

    subgraph Broker["2. Streaming Broker (Kafka / Local Topic Engine)"]
        T1[("topic: raw-events\n(event_id, t, x_t)")]
        T2[("topic: delayed-labels\n(event_id, t, y_t)")]
        T3[("topic: predictions-sink\n(y_hat, interval, alpha_t, latency_ms)")]
        T4[("topic: low-confidence-alerts\n(Abstained / Human-in-the-Loop)")]
        T5[("topic: drift-events\n(ADWIN / DDM Triggers)")]
    end

    subgraph Engine["3. Prequential Online Learning & UQ Engine (O(1) State)"]
        ENS["Online Ensemble Learner\n(River Leveraging Bagging / HAT)"]
        ACI["Adaptive Conformal Inference (ACI)\nalpha_{t+1} = alpha_t + gamma*(alpha - err_t)"]
        DRIFT["Drift Detector\n(ADWIN / Page-Hinkley)"]
        GATE["Selective Abstention Router\n(Uncertainty > tau_t)"]
    end

    subgraph UI["4. Evaluation & Live Monitoring"]
        ST["Streamlit Real-Time Dashboard"]
        BENCH["Lab Report Benchmark Runner\n(Coverage, Width, Risk-Coverage, P99 Latency)"]
    end

    DI -->|x_t| T1
    DI -->|Hold D steps| DL --> T2
    T1 --> ENS
    ENS -->|y_hat_t, sigma_t| ACI
    ACI -->|C_t(x_t), width_t| GATE
    GATE -->|Confidence OK| T3
    GATE -->|Uncertainty > tau| T4
    T2 -->|y_t arrives| ACI
    T2 -->|y_t arrives| ENS
    ACI -->|err_t = I(y_t notin C_t)| DRIFT
    DRIFT -->|Drift Alert + Gamma Boost| ACI
    DRIFT --> T5
    T3 & T4 & T5 --> ST
    T3 & T4 & T5 --> BENCH
```

---

## 2. Repository Structure & File Ownership Contracts

To allow multiple AI agents to build in parallel without merge conflicts, every module has an explicit file boundary and interface contract:

```text
7 SEM SPA LAB EL/
├── BUILD_PLAN.md                     # Copy of this specification for workspace agents
├── pyproject.toml                    # Dependencies & pytest config
├── requirements.txt                  # Pinned dependencies (river, streamlit, plotly, numpy, pandas, confluent-kafka)
├── docker-compose.yml                # Redpanda (Kafka-compatible) + Console for Docker environments
├── README.md                         # Lab setup, architecture explanation, and execution commands
├── src/
│   ├── __init__.py
│   ├── config.py                     # Global hyperparameters (alpha=0.10, gamma=0.01, window_size, delay_steps, tau)
│   ├── schemas.py                    # Dataclasses/Pydantic models for all 5 topic payloads
│   ├── streaming/
│   │   ├── __init__.py
│   │   ├── broker.py                 # Abstract StreamBroker + LocalTopicBroker + KafkaTopicBroker
│   │   ├── delayed_feedback.py       # O(1) ring buffer / priority queue for delayed ground-truth labels y_t
│   │   └── producer.py               # Stream publisher with configurable throughput (events/sec)
│   ├── datasets/
│   │   ├── __init__.py
│   │   ├── synthetic.py              # Concept drift generators (Regression: DriftFriedman/Sine; Classification: SEA/Agrawal)
│   │   └── real_world.py             # River Elec2 (classification) & Bikes/Demand (regression) with drift injection
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py                   # OnlineUQModel interface: predict_with_uncertainty(x), learn_one(x, y)
│   │   ├── online_regressor.py       # Online Bagging Regressor (Hoeffding Adaptive Trees / Linear) -> (mean, epistemic_std)
│   │   └── online_classifier.py      # Leveraging Bagging Classifier (Hoeffding Trees) -> (proba_dict, entropy, mutual_info)
│   ├── uq/
│   │   ├── __init__.py
│   │   ├── aci_regressor.py          # Adaptive Conformal Inference for intervals + Naive Static Conformal baseline
│   │   ├── aci_classifier.py         # Adaptive Prediction Sets (APS) with ACI alpha_t update for classification
│   │   └── abstention.py             # Selective prediction router (quantile-adaptive or fixed threshold tau)
│   ├── drift/
│   │   ├── __init__.py
│   │   └── detectors.py              # ADWIN & DDM/Page-Hinkley wrappers + Drift-Triggered ACI Gamma Booster
│   ├── engine/
│   │   ├── __init__.py
│   │   └── prequential_worker.py     # Main test-then-train consumer loop connecting Broker -> Model -> ACI -> Drift -> Sinks
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py                # Rolling coverage, interval width, Risk-Coverage AURC, P50/P95/P99 latency tracker
│   │   └── run_experiments.py        # Automated lab report suite generating CSV tables & publication-ready plots
│   └── dashboard/
│       └── app.py                    # Live Streamlit app with real-time stream playback, confidence bands, and abstention feed
└── tests/
    ├── test_schemas_and_broker.py
    ├── test_aci_coverage.py
    ├── test_models_and_drift.py
    ├── test_abstention_and_delay.py
    └── test_end_to_end_pipeline.py
```

---

## 3. Core Data Contracts (`src/schemas.py`)

All agents must strictly adhere to these immutable JSON-serializable schemas across the producer, prequential worker, evaluator, and Streamlit dashboard:

1. **`FeatureEvent` (Topic: `raw-events`)**
   - `event_id: int` — Monotonically increasing index $t \in \{1, 2, \dots\}$
   - `timestamp_ns: int` — Producer ingestion timestamp (`time.perf_counter_ns()`)
   - `task_type: Literal["regression", "classification"]`
   - `features: dict[str, float | int | str]` — Input feature vector $x_t$
   - `is_injected_drift: bool` — Ground-truth marker indicating whether a known synthetic drift occurred at step $t$ (used for evaluation charts only, unseen by learner)

2. **`LabelEvent` (Topic: `delayed-labels`)**
   - `event_id: int` — Matches `FeatureEvent.event_id`
   - `true_label: float | int` — True target $y_t$
   - `release_step: int` — Step $t + D$ at which the label becomes observable

3. **`PredictionRecord` (Topic: `predictions-sink`)**
   - `event_id: int`
   - `task_type: Literal["regression", "classification"]`
   - `y_hat: float | int` — Point prediction $\hat{y}_t$
   - `y_true: float | int | None` — Populated once label feedback arrives
   - `lower_bound: float | None` — Lower bound $L_t(x_t)$ of $C_t(x_t)$ (regression)
   - `upper_bound: float | None` — Upper bound $U_t(x_t)$ of $C_t(x_t)$ (regression)
   - `prediction_set: list[int] | None` — Conformal prediction set $C_t(x_t) \subseteq \mathcal{Y}$ (classification)
   - `interval_width: float` — $U_t - L_t$ (regression) or $|C_t(x_t)|$ (classification)
   - `epistemic_uncertainty: float` — Ensemble standard deviation $\sigma_t$ or predictive entropy $H_t$
   - `alpha_t: float` — Current adaptive conformal miscoverage rate $\alpha_t$
   - `covered: bool | None` — $\mathbb{I}(y_t \in C_t(x_t))$
   - `abstained: bool` — `True` if routed to `low-confidence-alerts`
   - `drift_detected: bool` — `True` if ADWIN/DDM fired at step $t$
   - `latency_ms: float` — End-to-end per-event processing latency in milliseconds

4. **`AbstentionAlert` (Topic: `low-confidence-alerts`)**
   - `event_id: int`, `timestamp_ns: int`, `y_hat: float | int`, `uncertainty_score: float`, `threshold_tau: float`, `reason: str`, `features_summary: dict[str, float]`

5. **`DriftAlert` (Topic: `drift-events`)**
   - `event_id: int`, `detector_name: str`, `error_metric_before: float`, `error_metric_after: float`, `alpha_t_at_drift: float`

---

## 4. Mathematical & Algorithmic Specifications

### 4.1 True Online Ensembles ($O(1)$ Memory Update)
- **Regression (`OnlineBaggingRegressor`)**:
  Maintains $M$ incremental base regressors (e.g., `river.tree.HoeffdingAdaptiveTreeRegressor` or `river.preprocessing.StandardScaler | river.linear_model.PARegressor`).
  - **Prediction**: Queries all $M$ members to compute ensemble mean $\hat{y}_t = \frac{1}{M}\sum_{m=1}^M \hat{y}_{t,m}$ and epistemic spread $\hat{\sigma}_t = \sqrt{\frac{1}{M}\sum_{m=1}^M (\hat{y}_{t,m} - \hat{y}_t)^2} + \epsilon$.
  - **Online Update (`learn_one`)**: For each member $m \in \{1, \dots, M\}$, draws $k_m \sim \text{Poisson}(\lambda=1)$ and calls `member.learn_one(x_t, y_t)` $k_m$ times.
- **Classification (`OnlineLeveragingBaggingClassifier`)**:
  Maintains $M$ `HoeffdingTreeClassifier` instances with Leveraging Bagging weight $\lambda = 6$ and internal ADWIN change detectors.
  - **Prediction**: Aggregates class probability distributions $P_m(y \mid x_t)$ across members:
    $$\bar{P}(y \mid x_t) = \frac{1}{M}\sum_{m=1}^M P_m(y \mid x_t)$$
  - **Uncertainty Metrics**:
    - Total Predictive Entropy: $H(\bar{P}) = -\sum_{c \in \mathcal{Y}} \bar{P}(c \mid x_t) \log \bar{P}(c \mid x_t)$
    - Epistemic Disagreement (Mutual Information): $I(y; M \mid x_t) = H(\bar{P}) - \frac{1}{M}\sum_{m=1}^M H(P_m)$

### 4.2 Adaptive Conformal Inference (ACI)
Unlike static conformal prediction (which assumes exchangeability and fails during concept drift), ACI (Gibbs & Candès, 2021) dynamically adapts the effective miscoverage rate $\alpha_t$ online:

1. **Non-Conformity Score Buffer**:
   Maintain a fixed-capacity deque $\mathcal{S}_W = \{s_{t-W}, \dots, s_{t-1}\}$ of size $W$ (default $W = 300$, $O(1)$ space):
   - **Locally-Weighted Regression Score**:
     $$s_t = \frac{|y_t - \hat{y}_t|}{\max(\hat{\sigma}_t, \epsilon)}$$
   - **Adaptive Prediction Set (APS) Classification Score**:
     Sort class probabilities $\bar{P}(c_{(1)} \mid x_t) \ge \bar{P}(c_{(2)} \mid x_t) \ge \dots$, and compute the cumulative probability mass required to include the true class $y_t$:
     $$s_t = \sum_{j=1}^{\text{rank}(y_t)} \bar{P}(c_{(j)} \mid x_t)$$

2. **Prediction Interval / Set Construction at Step $t$**:
   Compute the empirical $(1 - \alpha_t)$-quantile $\hat{q}_t = \text{Quantile}_{1 - \alpha_t}(\mathcal{S}_W)$:
   - **Regression Interval**:
     $$C_t(x_t) = \left[\hat{y}_t - \hat{q}_t \cdot \hat{\sigma}_t,\; \hat{y}_t + \hat{q}_t \cdot \hat{\sigma}_t\right]$$
   - **Classification Prediction Set**:
     Include top-ranked classes until cumulative probability exceeds $\hat{q}_t$.

3. **Online Update Upon Observing $y_t$**:
   Compute miscoverage indicator $\text{err}_t = \mathbb{I}\big(y_t \notin C_t(x_t)\big) \in \{0, 1\}$ and update $\alpha_t$:
   $$\alpha_{t+1} = \text{clip}\Big(\alpha_t + \gamma_{\text{eff}} \cdot (\alpha_{\text{target}} - \text{err}_t),\; 0.001,\; 0.999\Big)$$
   - When drift hits and predictions miss ($\text{err}_t = 1 > \alpha_{\text{target}}$), $\alpha_{t+1}$ **decreases**, pushing $(1 - \alpha_{t+1})$ closer to $1.0$, immediately widening $C_{t+1}(x_{t+1})$ to restore $1 - \alpha_{\text{target}}$ coverage.
   - **Drift-Triggered Gamma Boost**: When ADWIN detects a concept drift on the error stream, temporarily set $\gamma_{\text{eff}} = 3\gamma$ for the next $50$ samples so intervals expand 3x faster during abrupt regime shifts.

### 4.3 Selective Prediction (Abstention Router)
- Maintain a rolling deque of recent uncertainty scores $u_t$ (normalized interval width $w_t$ for regression, or predictive entropy $H_t$ for classification).
- Given target maximum abstention rate $r_{\text{abstain}} \in (0, 1)$ (e.g., $r = 0.15$) or fixed threshold $\tau$:
  $$\tau_t = \text{Quantile}_{1 - r_{\text{abstain}}}\big(\{u_{t-W}, \dots, u_{t-1}\}\big)$$
- If $u_t > \tau_t$ (or if an active drift recovery window is flagged and $u_t$ exceeds safety threshold), mark `abstained = True` and publish an `AbstentionAlert` to `low-confidence-alerts`.

### 4.4 Delayed Ground-Truth Feedback Queue
- In real stream processing, $x_t$ arrives at step $t$, while $y_t$ arrives at step $t + D$ ($D \ge 0$).
- `DelayedFeedbackBuffer` stores pending predictions `{event_id: (x_t, y_hat_t, C_t, sigma_t)}` in an $O(1)$ lookup dict and releases mature labels at step $t \ge t_{\text{ingest}} + D$, triggering `aci.update(y_t)`, `drift_detector.update(err_t)`, and `model.learn_one(x_t, y_t)`.

---

## 5. Phased Agent Execution Plan (Work Packages)

An orchestrator agent or multi-agent swarm should execute the build in the following 6 Work Packages (WPs). Notice how WP-2, WP-3, and WP-4 can run in parallel once WP-1 completes.

### Work Package 1 (WP-1): Foundation, Dependencies & Dual-Mode Broker
- **Assigned Role**: Infrastructure & Streaming Agent
- **Tasks**:
  1. Create `requirements.txt` and `pyproject.toml` with `river`, `numpy`, `pandas`, `plotly`, `streamlit`, `pytest`, and optional `confluent-kafka`. Verify installation in the local Python environment.
  2. Implement `src/config.py` and `src/schemas.py` with full type annotations and fast JSON serialization (`to_dict()` / `from_dict()`).
  3. Implement `src/streaming/broker.py`:
     - `InMemoryTopicBroker`: Fast thread/queue-safe broker for unit tests and single-process benchmarking.
     - `LocalFileTopicBroker`: Append-only JSONL topic files under `data/streams/` allowing separate Producer, Prequential Worker, and Streamlit Dashboard processes to stream live without Docker.
     - `KafkaTopicBroker` + `docker-compose.yml` (Redpanda single-node broker on `localhost:9092` with auto-created topics `raw-events`, `delayed-labels`, `predictions-sink`, `low-confidence-alerts`, `drift-events`).
- **Verification**:
  - `pytest tests/test_schemas_and_broker.py` (tests round-trip publish/consume across all 5 topics and verifies latency $< 0.2\text{ ms}$).

### Work Package 2 (WP-2): Drift Datasets & Delayed Label Simulator
- **Assigned Role**: Data & Drift Simulation Agent
- **Tasks**:
  1. Implement `src/datasets/synthetic.py`:
     - `SyntheticRegressionDriftStream`: Continuous stream $y_t = f_k(x_t) + \epsilon_t$ with abrupt regime shift at $t = 1000$, gradual linear transition between $t = 2000 \dots 2300$, and heteroscedastic noise jump at $t = 3000$.
     - `SyntheticClassificationDriftStream`: Wraps `river.datasets.synth.SEA` or `Agrawal` (with fallback pure-NumPy generator if needed) flipping classification concepts at $t = 1000, 2000, 3000$.
  2. Implement `src/datasets/real_world.py`:
     - `Elec2Stream`: Wraps `river.datasets.Elec2` (or bundled offline CSV sample fallback so offline lab machines never fail due to firewall/network issues) for binary price up/down prediction under real demand shift.
     - `BikeSharingDriftStream`: Wraps `river.datasets.Bikes` (with bundled offline sample fallback + optional shock injection representing sudden weather/holiday demand spikes).
  3. Implement `src/streaming/delayed_feedback.py`:
     - `DelayedLabelQueue(delay_steps: int, jitter_std: int = 0)` that holds ground-truth labels and yields all mature `(event_id, y_t)` pairs at each timestep $t$.
- **Verification**:
  - `pytest tests/test_abstention_and_delay.py -k "delay or dataset"` (verifies exact drift boundaries, zero network dependency fallback, and FIFO/jittered label release).

### Work Package 3 (WP-3): True Incremental Ensembles & Drift Detectors
- **Assigned Role**: Online ML & Drift Agent
- **Tasks**:
  1. Implement `src/models/online_regressor.py`:
     - `OnlineEnsembleRegressor(n_models=10, base_learner="hat" | "pa")`: Uses `river` incremental regressors with Poisson($\lambda=1$) online bagging to output `(y_hat, epistemic_std)` in a single pass and update in $O(1)$ memory via `learn_one(x, y)`.
  2. Implement `src/models/online_classifier.py`:
     - `OnlineLeveragingBaggingClassifier(n_models=10, lam=6.0)`: Uses `river.tree.HoeffdingTreeClassifier` ensemble members to output `(predicted_class, proba_dict, predictive_entropy, mutual_information)`.
  3. Implement `src/drift/detectors.py`:
     - `DriftMonitor`: Combines `river.drift.ADWIN(delta=0.002)` and `river.drift.PageHinkley()` (or `DDM`) on the online prediction error stream. Outputs structured `DriftAlert` triggers and tracks recovery windows.
- **Verification**:
  - `pytest tests/test_models_and_drift.py` (verifies $O(1)$ memory footprint, positive epistemic variance, and guaranteed ADWIN trigger within 50 steps of an injected distribution shift).

### Work Package 4 (WP-4): Adaptive Conformal Inference (ACI) & Selective Abstention
- **Assigned Role**: Uncertainty Quantification (UQ) Agent
- **Tasks**:
  1. Implement `src/uq/aci_regressor.py`:
     - `AdaptiveConformalRegressor(alpha_target=0.10, gamma=0.02, window_size=300)`
     - Also supports `static_alpha=True` mode (Standard Split/Rolling Conformal with fixed $\alpha_t \equiv 0.10$) as a control baseline for the lab report.
  2. Implement `src/uq/aci_classifier.py`:
     - `AdaptiveConformalClassifier(alpha_target=0.10, gamma=0.02, window_size=300)` implementing Adaptive Prediction Sets (APS) with dynamic $\alpha_t$.
  3. Implement `src/uq/abstention.py`:
     - `SelectiveAbstentionRouter(max_abstention_rate=0.15, warmup_steps=100)` computing rolling uncertainty thresholds $\tau_t$ and emitting `AbstentionAlert` objects when uncertainty spikes.
- **Verification**:
  - `pytest tests/test_aci_coverage.py` (proves mathematically and empirically on a shifted Gaussian stream that ACI recovers $90\% \pm 2\%$ coverage after an abrupt $3\sigma$ mean/variance shift while static conformal drops below $75\%$).

### Work Package 5 (WP-5): Prequential Worker & Experimental Evaluation Suite
- **Assigned Role**: Systems Integration & Benchmarking Agent
- **Tasks**:
  1. Implement `src/engine/prequential_worker.py`:
     - Connects `StreamBroker`, `DelayedLabelQueue`, `OnlineUQModel`, `ACI`, `DriftMonitor`, and `SelectiveAbstentionRouter`.
     - Records high-precision per-event execution time (`time.perf_counter_ns()`) and publishes `PredictionRecord`, `AbstentionAlert`, and `DriftAlert` events.
  2. Implement `src/evaluation/metrics.py` & `src/evaluation/run_experiments.py`:
     - Runs 4 automated experiments across Synthetic Regression, Synthetic Classification (SEA), Real-World Elec2, and Real-World Bike Sharing:
       - **Experiment 1**: Empirical Coverage & Average Interval Width over time (Static Conformal vs. ACI vs. ACI + ADWIN Gamma Boost).
       - **Experiment 2**: Risk-Coverage Curve (error rate vs. abstention rate from $0\%$ to $40\%$), demonstrating error reduction when routing the top $10\text{--}15\%$ most uncertain events to `low-confidence-alerts`.
       - **Experiment 3**: Sensitivity to Delayed Feedback ($D \in \{0, 25, 100, 250\}$ steps).
       - **Experiment 4**: Systems SLA Benchmark (Throughput in events/sec and P50, P95, P99 latency in ms, verifying P99 $< 5\text{ ms}$).
     - Outputs clean Markdown tables and CSV logs into `reports/benchmark_results.md` and `reports/*.csv`.
- **Verification**:
  - `pytest tests/test_end_to_end_pipeline.py`
  - `python -m src.evaluation.run_experiments --quick`

### Work Package 6 (WP-6): Live Streamlit Dashboard & Lab Report Documentation
- **Assigned Role**: Frontend Visualization & Documentation Agent
- **Tasks**:
  1. Build `src/dashboard/app.py`:
     - **Sidebar Controls**: Select dataset (`Synthetic Regression Drift`, `Bike Sharing Demand`, `Elec2 Price Shift`, `SEA Concept Drift`), target coverage ($1-\alpha \in [0.80, 0.99]$), ACI learning rate $\gamma$, label delay $D$, abstention rate $r_{\text{abstain}}$, and live stream playback speed / step size.
     - **Tab 1 — Live Stream & Confidence Bands**: Real-time Plotly chart of $y_t$, $\hat{y}_t$, shaded $1-\alpha_t$ ACI prediction interval widening at drift points, red vertical lines on ADWIN drift alerts, and amber markers on abstained events.
     - **Tab 2 — Coverage & Dynamic $\alpha_t$ Adaptation**: Dual chart comparing Rolling Empirical Coverage vs. Target $(1-\alpha)$ and the trajectory of $\alpha_t$ (ACI vs. Naive Static Conformal baseline).
     - **Tab 3 — Selective Prediction & Low-Confidence Alerts Sink**: Interactive Risk-Coverage curve showing error drop vs. abstention rate + live table of events routed to `topic: low-confidence-alerts`.
     - **Tab 4 — Latency, Throughput & Lab Report Summary**: Real-time P50/P95/P99 latency gauge (against the $5\text{--}10\text{ ms}$ SLA threshold), throughput counter, and downloadable CSV/Markdown experiment summary for the 7th-semester lab report.
  2. Write `README.md` with architecture overview, theoretical equations, CLI execution instructions, and lab viva/report talking points.
- **Verification**:
  - Launch Streamlit headless smoke check and verify HTTP 200 response.

---

## 6. Acceptance Criteria & Lab Rubric Checklist

| Lab Requirement | Target Metric / Proof | Automated Verification Test |
| :--- | :--- | :--- |
| **True Online Learning ($O(1)$ update)** | No batch retraining; strictly `learn_one(x_t, y_t)` per sample | `tests/test_models_and_drift.py::test_o1_incremental_update` |
| **Empirical Coverage under Concept Drift** | Rolling & global coverage within $[1-\alpha - 0.02, 1-\alpha + 0.03]$ (e.g., $\approx 90\%$ for $\alpha=0.10$) even across 3 drift events | `tests/test_aci_coverage.py::test_aci_recovers_after_abrupt_drift` |
| **Interval Sharpness (Width Adaptation)** | Interval widens within 25 steps of drift and tightens back down during stationary regimes | `tests/test_aci_coverage.py::test_interval_sharpness_and_adaptation` |
| **Selective Prediction (Risk-Coverage)** | Rejecting top $10\text{--}15\%$ uncertain events reduces RMSE / classification error by $\ge 25\%$ | `tests/test_abstention_and_delay.py::test_risk_coverage_monotonic_improvement` |
| **Delayed Label Handling** | Pipeline operates without blocking when ground truth $y_t$ is delayed by $D$ steps | `tests/test_abstention_and_delay.py::test_delayed_label_feedback_loop` |
| **Real-Time Streaming SLA** | P99 per-event latency $< 5\text{ ms}$ (well below the $10\text{ ms}$ budget) | `tests/test_end_to_end_pipeline.py::test_p99_latency_sla` |
