"""
Day 1 - Solution 1 (Data Science / Pandas & Feature Engineering)
Topic: Vectorized Rolling Time-Series Features & Robust MAD Anomaly Detection

Problem:
Given noisy telemetry / financial event streams, compute leak-free rolling
statistics (EWMA, rolling volatility, lag deltas) per entity and flag outliers
using Modified Z-Score based on Median Absolute Deviation (MAD), which resists
extreme skew unlike standard mean/std Z-scores.

Complexity: O(N) time and space via vectorized Pandas/NumPy operations.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class AnomalyConfig:
    window: int = 5
    ewma_span: int = 5
    mad_threshold: float = 3.5
    eps: float = 1e-9


def engineer_telemetry_features(
    df: pd.DataFrame,
    config: AnomalyConfig = AnomalyConfig(),
) -> pd.DataFrame:
    """Return a feature-enriched DataFrame with leak-free rolling stats and MAD anomaly flags."""
    required = {"entity_id", "timestamp", "metric"}
    if missing := (required - set(df.columns)):
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.sort_values(["entity_id", "timestamp"], kind="mergesort").copy()
    grouped = out.groupby("entity_id", sort=False)["metric"]

    # Leak-free lag delta and EWMA trend
    out["lag_1_diff"] = grouped.diff(1).fillna(0.0)
    out["ewma"] = grouped.transform(
        lambda s: s.ewm(span=config.ewma_span, adjust=False).mean()
    )
    out["rolling_std"] = grouped.transform(
        lambda s: s.rolling(config.window, min_periods=2).std().fillna(0.0)
    )

    # Robust Modified Z-Score per entity: 0.6745 * |x - median| / MAD
    medians = grouped.transform("median")
    abs_dev = (out["metric"] - medians).abs()
    mad = abs_dev.groupby(out["entity_id"], sort=False).transform("median")
    out["modified_z_score"] = 0.6745 * abs_dev / np.maximum(mad, config.eps)
    out["is_anomaly"] = out["modified_z_score"] > config.mad_threshold

    return out


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    base_metrics = np.concatenate([rng.normal(loc=100.0, scale=2.0, size=19), [240.0]])
    sample = pd.DataFrame(
        {
            "entity_id": ["srv-1"] * 20,
            "timestamp": pd.date_range("2026-12-31", periods=20, freq="min"),
            "metric": base_metrics,
        }
    )

    enriched = engineer_telemetry_features(sample)
    flagged_indices = enriched.index[enriched["is_anomaly"]].tolist()
    assert flagged_indices == [19], f"Expected spike at index 19, got {flagged_indices}"
    assert not enriched[["ewma", "rolling_std", "modified_z_score"]].isna().any().any()
    print(
        f"[PASS] 01_rolling_anomaly_feature_pipeline | spike Z={enriched.loc[19, 'modified_z_score']:.2f}"
    )
