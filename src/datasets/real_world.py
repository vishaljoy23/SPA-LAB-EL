"""Real-world streaming datasets (Elec2 & Bike Sharing) with offline-safe drift generators."""

from __future__ import annotations

import math
from typing import Iterator

import numpy as np


class Elec2Stream:
    """Electricity (Elec2) binary classification stream (predicting price UP/DOWN).

    Attempts to stream from `river.datasets.Elec2` if already cached locally; otherwise
    uses a deterministic NSW Electricity Market simulator with diurnal demand cycles,
    tariff regime shifts, and peak-load volatility so offline lab environments run
    instantly without network blocking.
    """

    def __init__(self, n_samples: int = 3000, seed: int = 42, use_river_if_cached: bool = True) -> None:
        self.n_samples = n_samples
        self.seed = seed
        self.use_river_if_cached = use_river_if_cached

    def _try_river_elec2(self) -> Iterator[tuple[dict[str, float], int, bool, str]] | None:
        if not self.use_river_if_cached:
            return None
        try:
            from river import datasets

            ds = datasets.Elec2()
            # Only use if already downloaded locally to avoid blocking offline runs
            if hasattr(ds, "path") and ds.path.exists():
                def _gen():
                    for idx, (x, y) in enumerate(ds, start=1):
                        if idx > self.n_samples:
                            break
                        clean_x = {k: float(v) for k, v in x.items() if isinstance(v, (int, float))}
                        yield clean_x, int(bool(y)), False, ""
                return _gen()
        except Exception:
            return None
        return None

    def __iter__(self) -> Iterator[tuple[dict[str, float], int, bool, str]]:
        river_iter = self._try_river_elec2()
        if river_iter is not None:
            yield from river_iter
            return

        rng = np.random.default_rng(self.seed)
        shift_1 = max(300, int(self.n_samples * 0.35))
        shift_2 = max(600, int(self.n_samples * 0.70))

        nsw_price = 0.055
        vic_price = 0.050

        for t in range(1, self.n_samples + 1):
            period = (t % 48) / 48.0  # 30-minute intervals per day
            day = (t // 48) % 7
            is_weekend = 1.0 if day >= 5 else 0.0

            diurnal = 0.35 + 0.30 * math.sin(2 * math.pi * (period - 0.25))
            nsw_demand = float(np.clip(diurnal - 0.08 * is_weekend + rng.normal(0, 0.06), 0.05, 0.99))
            vic_demand = float(np.clip(diurnal * 0.92 + rng.normal(0, 0.05), 0.05, 0.99))
            transfer = float(np.clip(0.4 + 0.2 * (nsw_demand - vic_demand) + rng.normal(0, 0.04), 0.0, 1.0))

            is_drift = False
            drift_label = ""

            if t < shift_1:
                # Normal tariff regime: price rises when NSW demand exceeds 0.42
                logit = 7.5 * (nsw_demand - 0.42) + 3.0 * (nsw_price - vic_price) - 1.2 * transfer
            elif t < shift_2:
                # Interconnector congestion / summer heatwave tariff shift
                logit = 6.0 * (vic_demand - 0.38) - 4.5 * transfer + 2.0 * (nsw_demand - 0.50) + 1.1
                if t == shift_1:
                    is_drift = True
                    drift_label = "Elec2 Tariff & Heatwave Shift"
            else:
                # Market deregulation + volatile renewable supply shock
                logit = -5.0 * (nsw_demand - 0.48) + 6.5 * (nsw_price - 0.052) + rng.normal(0, 0.8)
                if t == shift_2:
                    is_drift = True
                    drift_label = "Elec2 Supply Volatility Regime"

            prob_up = 1.0 / (1.0 + math.exp(-np.clip(logit, -15.0, 15.0)))
            y_up = 1 if rng.random() < prob_up else 0

            # Update rolling prices for next tick
            nsw_price = float(np.clip(nsw_price + (0.004 if y_up else -0.0038) + rng.normal(0, 0.002), 0.01, 0.25))
            vic_price = float(np.clip(vic_price + rng.normal(0, 0.0025), 0.01, 0.25))

            features = {
                "period": float(period),
                "day": float(day),
                "nswprice": nsw_price,
                "nswdemand": nsw_demand,
                "vicprice": vic_price,
                "vicdemand": vic_demand,
                "transfer": transfer,
            }
            yield features, int(y_up), is_drift, drift_label


class BikeSharingDriftStream:
    """Continuous Bike Sharing / Urban Mobility Demand regression stream with weather & holiday shocks."""

    def __init__(self, n_samples: int = 3000, seed: int = 42) -> None:
        self.n_samples = n_samples
        self.seed = seed
        self.weather_shock = max(250, int(n_samples * 0.33))
        self.holiday_surge = max(550, int(n_samples * 0.68))

    def __iter__(self) -> Iterator[tuple[dict[str, float], float, bool, str]]:
        rng = np.random.default_rng(self.seed)

        for t in range(1, self.n_samples + 1):
            hour = t % 24
            day_of_week = (t // 24) % 7
            is_weekend = 1.0 if day_of_week >= 5 else 0.0
            is_rush = 1.0 if (not is_weekend and hour in (8, 9, 17, 18, 19)) else 0.0

            temp = float(np.clip(20.0 + 7.0 * math.sin(2 * math.pi * (hour - 9) / 24.0) + rng.normal(0, 1.5), 2.0, 38.0))
            humidity = float(np.clip(55.0 - 0.6 * (temp - 20.0) + rng.normal(0, 5.0), 15.0, 98.0))
            windspeed = float(np.clip(12.0 + rng.normal(0, 4.0), 0.0, 45.0))

            is_drift = False
            drift_label = ""

            # Baseline commuter demand
            base_demand = (
                18.0
                + 2.4 * temp
                - 0.35 * humidity
                - 0.25 * windspeed
                + 35.0 * is_rush
                + 12.0 * is_weekend * math.sin(math.pi * max(0, hour - 7) / 14.0)
            )
            noise_std = 6.5

            if self.weather_shock <= t < self.holiday_surge:
                # Sudden monsoon/storm regime: commuter demand collapses & sensitivity to wind/humidity jumps
                base_demand = 0.55 * base_demand - 0.5 * humidity + 10.0
                noise_std = 11.5
                if t == self.weather_shock:
                    is_drift = True
                    drift_label = "Sudden Storm / Weather Drift"
            elif t >= self.holiday_surge:
                # Festival / Holiday surge: leisure demand spikes heavily in afternoons & high variance
                base_demand = 1.35 * base_demand + 28.0 * (1.0 - is_rush) + 15.0
                noise_std = 16.0
                if t == self.holiday_surge:
                    is_drift = True
                    drift_label = "Holiday / Festival Demand Surge"

            demand = float(max(0.0, base_demand + rng.normal(0.0, noise_std)))
            features = {
                "hour_sin": math.sin(2 * math.pi * hour / 24.0),
                "hour_cos": math.cos(2 * math.pi * hour / 24.0),
                "temp": temp,
                "humidity": humidity,
                "windspeed": windspeed,
                "is_weekend": is_weekend,
                "is_rush": is_rush,
            }
            yield features, demand, is_drift, drift_label
