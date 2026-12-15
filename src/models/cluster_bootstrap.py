"""Paired, calendar-date cluster bootstrap for pooled reconstruction RMSE.

All rows (including mask repeats) belonging to a sampled date travel together.
Dates are drawn with replacement, preserving multiplicities. RMSE remains
row-weighted within each resample; this is not an average of daily RMSEs.
The same finite rows and bootstrap draws are used for every supplied model.
"""

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


@dataclass
class DateClusterBootstrap:
    model_names: tuple[str, ...]
    point_rmse: np.ndarray
    bootstrap_rmse: np.ndarray
    valid_rows: np.ndarray
    cluster_dates: tuple[str, ...]
    seed: int
    confidence_level: float

    def metadata(self) -> dict:
        return {
            "cluster_unit": "calendar_date_UTC",
            "method": "paired percentile cluster bootstrap with replacement",
            "estimand": "pooled row-weighted RMSE; mask repeats retained within date",
            "finite_sample": "intersection of target and all supplied model predictions",
            "n_input_rows": int(len(self.valid_rows)),
            "n_common_finite_rows": int(self.valid_rows.sum()),
            "n_excluded_rows": int((~self.valid_rows).sum()),
            "n_date_clusters": len(self.cluster_dates),
            "date_min": self.cluster_dates[0],
            "date_max": self.cluster_dates[-1],
            "n_resamples": len(self.bootstrap_rmse),
            "seed": self.seed,
            "rng": "numpy.random.Generator(PCG64)",
            "confidence_level": self.confidence_level,
            "model_names": list(self.model_names),
        }

    def rmse_records(self) -> list[dict]:
        alpha = (1.0 - self.confidence_level) / 2.0
        limits = np.quantile(self.bootstrap_rmse, [alpha, 1 - alpha], axis=0)
        return [
            {
                "Model": name,
                "N": int(self.valid_rows.sum()),
                "N_Date_Clusters": len(self.cluster_dates),
                "Point_RMSE": float(self.point_rmse[i]),
                "Bootstrap_Mean_RMSE": float(self.bootstrap_rmse[:, i].mean()),
                "CI_Lower": float(limits[0, i]),
                "CI_Upper": float(limits[1, i]),
                "Confidence_Level": self.confidence_level,
            }
            for i, name in enumerate(self.model_names)
        ]

    def paired_records(self, pairs: Sequence[tuple[str, str]]) -> list[dict]:
        alpha = (1.0 - self.confidence_level) / 2.0
        records = []
        for first, second in pairs:
            i, j = self.model_names.index(first), self.model_names.index(second)
            differences = self.bootstrap_rmse[:, i] - self.bootstrap_rmse[:, j]
            lower, upper = np.quantile(differences, [alpha, 1 - alpha])
            records.append({
                "Pair": f"{first} - {second}",
                "Model_A": first,
                "Model_B": second,
                "Point_RMSE_Difference": float(self.point_rmse[i] - self.point_rmse[j]),
                "Bootstrap_Mean_RMSE_Difference": float(differences.mean()),
                "CI_Lower": float(lower),
                "CI_Upper": float(upper),
                "CI_Excludes_Zero": bool(lower > 0 or upper < 0),
                "Confidence_Level": self.confidence_level,
                "N": int(self.valid_rows.sum()),
                "N_Date_Clusters": len(self.cluster_dates),
            })
        return records


def date_cluster_rmse(
    y_true: Sequence[float],
    predictions: Mapping[str, Sequence[float]],
    dates: Sequence,
    *,
    n_resamples: int = 5000,
    seed: int = 42,
    confidence_level: float = 0.95,
    batch_size: int = 128,
) -> DateClusterBootstrap:
    """Compute paired RMSE intervals without expanding resampled pixel rows.

    Date-level squared-error sums and row counts are sufficient statistics.
    Repeated date draws index these arrays repeatedly, exactly matching an
    explicit concatenation of each selected date's rows.
    """
    truth = np.asarray(y_true, dtype=np.float64)
    if truth.ndim != 1 or not len(truth):
        raise ValueError("y_true must be a nonempty one-dimensional array")
    if not predictions:
        raise ValueError("At least one model prediction array is required")
    if not isinstance(n_resamples, (int, np.integer)) or n_resamples < 2:
        raise ValueError("n_resamples must be an integer of at least 2")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must lie strictly between 0 and 1")
    names = tuple(predictions)
    columns = []
    for name in names:
        values = np.asarray(predictions[name], dtype=np.float64)
        if values.shape != truth.shape:
            raise ValueError(f"Prediction shape for {name} does not match y_true")
        columns.append(values)
    predicted = np.column_stack(columns)
    if len(dates) != len(truth):
        raise ValueError("dates length does not match y_true")
    parsed_dates = pd.to_datetime(np.asarray(dates), errors="coerce", utc=True, format="mixed")
    if parsed_dates.isna().any():
        raise ValueError("Every row must have a valid calendar date")
    date_keys = parsed_dates.strftime("%Y-%m-%d").to_numpy()
    valid = np.isfinite(truth) & np.isfinite(predicted).all(axis=1)
    if not valid.any():
        raise ValueError("No common finite target/prediction rows")
    cluster_dates, cluster_ids = np.unique(date_keys[valid], return_inverse=True)
    n_clusters = len(cluster_dates)
    if n_clusters < 2:
        raise ValueError("At least two dates with common finite rows are required")
    errors_squared = (predicted[valid] - truth[valid, None]) ** 2
    if not np.isfinite(errors_squared).all():
        raise ValueError("Squared prediction errors overflowed")
    counts = np.bincount(cluster_ids, minlength=n_clusters)
    sums = np.column_stack([
        np.bincount(cluster_ids, weights=errors_squared[:, i], minlength=n_clusters)
        for i in range(len(names))
    ])
    point = np.sqrt(sums.sum(axis=0) / counts.sum())
    samples = np.empty((n_resamples, len(names)), dtype=np.float64)
    rng = np.random.default_rng(seed)
    for begin in range(0, n_resamples, batch_size):
        end = min(begin + batch_size, n_resamples)
        drawn = rng.integers(0, n_clusters, size=(end - begin, n_clusters))
        samples[begin:end] = np.sqrt(
            sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1, keepdims=True)
        )
    return DateClusterBootstrap(
        names, point, samples, valid, tuple(cluster_dates), int(seed), float(confidence_level)
    )
