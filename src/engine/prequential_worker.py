"""Prequential (Test-Then-Train) Online Learning & UQ Stream Worker."""

from __future__ import annotations

import time
from typing import Any, Iterator

from src.config import (
    TOPIC_DELAYED_LABELS,
    TOPIC_DRIFT_EVENTS,
    TOPIC_LOW_CONFIDENCE_ALERTS,
    TOPIC_PREDICTIONS_SINK,
    TOPIC_RAW_EVENTS,
    PipelineConfig,
)
from src.datasets import load_stream
from src.drift.detectors import DriftMonitor
from src.models.online_classifier import OnlineLeveragingBaggingClassifier
from src.models.online_regressor import OnlineEnsembleRegressor
from src.schemas import FeatureEvent, LabelEvent, PredictionRecord
from src.streaming.broker import StreamBroker, create_broker
from src.streaming.producer import StreamProducer
from src.uq.abstention import SelectiveAbstentionRouter
from src.uq.aci_classifier import AdaptiveConformalClassifier
from src.uq.aci_regressor import AdaptiveConformalRegressor


class PrequentialEngine:
    """End-to-end streaming worker implementing test-then-train with ACI, ADWIN, and abstention."""

    def __init__(self, config: PipelineConfig, broker: StreamBroker | None = None) -> None:
        self.config = config
        self.broker = broker or create_broker(
            mode=config.broker_mode,
            stream_dir=config.stream_dir,
            kafka_bootstrap_servers=config.kafka_bootstrap_servers,
            clear_on_init=True,
        )

        if config.task_type == "regression":
            base = "hat" if config.base_learner == "hat" else "pa"
            self.model = OnlineEnsembleRegressor(
                n_models=config.n_ensemble_members,
                base_learner=base,
                seed=config.seed,
            )
            self.aci = AdaptiveConformalRegressor(
                alpha_target=config.alpha_target,
                gamma=config.gamma,
                window_size=config.calibration_window,
                static_alpha=config.static_conformal,
            )
        else:
            self.model = OnlineLeveragingBaggingClassifier(
                n_models=config.n_ensemble_members,
                leveraging_lambda=config.leveraging_lambda,
                adwin_delta=config.adwin_delta,
                seed=config.seed,
            )
            self.aci = AdaptiveConformalClassifier(
                alpha_target=config.alpha_target,
                gamma=config.gamma,
                window_size=config.calibration_window,
                static_alpha=config.static_conformal,
            )

        self.drift_monitor = DriftMonitor(
            adwin_delta=config.adwin_delta,
            boost_steps=config.drift_boost_steps,
            enabled=config.enable_drift_detector,
        )
        self.abstention_router = SelectiveAbstentionRouter(
            max_abstention_rate=config.max_abstention_rate,
            window_size=config.abstention_window,
            warmup_steps=config.abstention_warmup,
            fixed_threshold=config.fixed_abstention_threshold,
            enabled=config.enable_abstention,
        )

        # Maps event_id -> pending prediction context waiting for delayed ground-truth y_t
        self._pending: dict[int, dict[str, Any]] = {}
        self._current_step = 0

    def process_feature_event(self, event: FeatureEvent) -> PredictionRecord:
        """Step 1 (Test): Predict y_hat, uncertainty bounds C_t(x_t), and abstention decision."""
        t0 = time.perf_counter_ns()
        self._current_step = max(self._current_step, event.event_id)

        pred_out = self.model.predict_with_uncertainty(event.features)
        y_hat = pred_out["y_hat"]
        epistemic = float(pred_out["epistemic_uncertainty"])
        alpha_t = float(self.aci.alpha_t)

        if self.config.task_type == "regression":
            sigma = float(pred_out["sigma"])
            lower, upper, width = self.aci.predict_interval(y_hat=float(y_hat), sigma=sigma)
            pred_set = None
            # Uncertainty score for selective abstention combines interval width & epistemic spread
            uncertainty_score = width
        else:
            proba = pred_out["proba"]
            pred_set, set_size = self.aci.predict_set(proba)
            lower, upper, width = None, None, float(set_size)
            # Predictive entropy gives smooth ranking for selective abstention on classification
            uncertainty_score = float(pred_out["predictive_entropy"])

        abstained, _tau, alert = self.abstention_router.evaluate(
            event_id=event.event_id,
            timestamp_ns=event.timestamp_ns,
            task_type=self.config.task_type,
            y_hat=y_hat,
            uncertainty_score=uncertainty_score,
            alpha_t=alpha_t,
            features=event.features,
            in_drift_boost=self.drift_monitor.is_in_boost_window,
        )
        if alert is not None:
            self.broker.publish(TOPIC_LOW_CONFIDENCE_ALERTS, alert.to_dict())

        latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        record = PredictionRecord(
            event_id=event.event_id,
            task_type=self.config.task_type,
            y_hat=y_hat,
            lower_bound=lower,
            upper_bound=upper,
            prediction_set=pred_set,
            interval_width=width,
            epistemic_uncertainty=epistemic if self.config.task_type == "regression" else uncertainty_score,
            alpha_t=alpha_t,
            abstained=abstained,
            is_injected_drift=event.is_injected_drift,
            latency_ms=latency_ms,
        )

        self._pending[event.event_id] = {
            "event": event,
            "pred_out": pred_out,
            "record": record,
        }
        return record

    def process_label_event(self, label_event: LabelEvent) -> PredictionRecord | None:
        """Step 2 (Train): Observe delayed y_t, update ACI alpha_t, check ADWIN drift, learn_one."""
        ctx = self._pending.pop(label_event.event_id, None)
        if ctx is None:
            return None

        t0 = time.perf_counter_ns()
        event: FeatureEvent = ctx["event"]
        pred_out: dict[str, Any] = ctx["pred_out"]
        record: PredictionRecord = ctx["record"]
        y_true = label_event.true_label

        gamma_mult = (
            self.config.drift_gamma_multiplier
            if self.drift_monitor.is_in_boost_window
            else 1.0
        )

        if self.config.task_type == "regression":
            y_true_f = float(y_true)
            aci_res = self.aci.update(
                y_true=y_true_f,
                y_hat=float(record.y_hat),
                sigma=float(pred_out["sigma"]),
                lower=float(record.lower_bound),
                upper=float(record.upper_bound),
                gamma_multiplier=gamma_mult,
            )
            error_val = abs(y_true_f - float(record.y_hat))
            # Monitor normalized non-conformity error in ADWIN for scale-invariant drift detection
            drift_signal = float(aci_res["score"])
        else:
            y_true_i = int(y_true)
            aci_res = self.aci.update(
                y_true=y_true_i,
                proba=pred_out["proba"],
                prediction_set=record.prediction_set or [],
                gamma_multiplier=gamma_mult,
            )
            error_val = 0.0 if int(record.y_hat) == y_true_i else 1.0
            drift_signal = error_val

        drift_alert = self.drift_monitor.update(
            error_value=drift_signal,
            event_id=event.event_id,
            alpha_t=float(aci_res["alpha_t"]),
        )
        if drift_alert is not None:
            record.drift_detected = True
            self.broker.publish(TOPIC_DRIFT_EVENTS, drift_alert.to_dict())
            self.model.reset_on_drift()

        # True O(1) incremental learning step (never retrains on batch windows)
        self.model.learn_one(event.features, y_true)

        train_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        record.y_true = y_true
        record.covered = bool(aci_res["covered"])
        record.error = float(error_val)
        record.latency_ms = float(record.latency_ms + train_ms)
        record.label_delay_observed = max(0, label_event.release_step - event.event_id)

        self.broker.publish(TOPIC_PREDICTIONS_SINK, record.to_dict())
        return record

    def drain_broker_step(self) -> list[PredictionRecord]:
        """Consume all currently queued raw-events and delayed-labels from the broker."""
        for raw in self.broker.consume(TOPIC_RAW_EVENTS):
            self.process_feature_event(FeatureEvent.from_dict(raw))

        finalized: list[PredictionRecord] = []
        for raw_label in self.broker.consume(TOPIC_DELAYED_LABELS):
            rec = self.process_label_event(LabelEvent.from_dict(raw_label))
            if rec is not None:
                finalized.append(rec)
        return finalized

    def run_dataset(self) -> list[PredictionRecord]:
        """Execute a complete streaming simulation for the configured dataset and return all records."""
        return list(self.iter_dataset())

    def iter_dataset(self) -> Iterator[PredictionRecord]:
        """Stream and yield finalized PredictionRecord objects incrementally."""
        task_type, dataset = load_stream(
            self.config.dataset_name,
            n_samples=self.config.n_samples,
            seed=self.config.seed,
        )
        if task_type != self.config.task_type:
            raise ValueError(
                f"Config task_type={self.config.task_type!r} does not match dataset "
                f"{self.config.dataset_name!r} ({task_type!r})."
            )

        producer = StreamProducer(
            broker=self.broker,
            task_type=self.config.task_type,
            delay_steps=self.config.label_delay_steps,
            delay_jitter=self.config.label_delay_jitter,
            seed=self.config.seed,
        )

        for features, y_true, is_drift, drift_label in dataset:
            producer.emit_one(
                features=features,
                true_label=y_true,
                is_injected_drift=is_drift,
                drift_label=drift_label,
            )
            for rec in self.drain_broker_step():
                yield rec

        # Flush any trailing delayed labels at end-of-stream
        producer.flush_delayed_labels()
        for rec in self.drain_broker_step():
            yield rec
