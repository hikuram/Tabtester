"""Central predictive intervals for future observations, in original target units."""
from statistics import NormalDist

import numpy as np
import pandas as pd

LEVELS = (50, 80, 90)


def normal_prediction(mean, std):
    result = dict(predicted=mean, median=mean, predictive_sd=std)
    for level in LEVELS:
        half = NormalDist().inv_cdf(0.5 + level / 200) * std
        result[f"lower_{level}"] = mean - half
        result[f"upper_{level}"] = mean + half
    return result


def quantile_prediction(values):
    # SDM q001 ... q999. Preserve the existing device-side reduction for point predictions.
    if values.ndim != 2 or values.shape[1] != 999:
        raise ValueError("Expected SDM regression output with 999 quantiles.")
    mean = values.mean(dim=-1)
    ordered = values.sort(dim=-1).values
    result = dict(predicted=mean, median=ordered[:, 499],
                  predictive_sd=values.std(dim=-1, unbiased=False))
    for level in LEVELS:
        offset = level * 5
        result[f"lower_{level}"] = ordered[:, 499 - offset]
        result[f"upper_{level}"] = ordered[:, 499 + offset]
    return {name: v.detach().cpu().numpy() for name, v in result.items()}


def interval_metrics(rows):
    df = pd.DataFrame(rows)
    if not np.isfinite(df[["predicted", "observed", "median", "predictive_sd"]]).all().all():
        raise ValueError("Non-finite prediction or observation.")
    error = (df.observed - df.predicted).abs()
    median_error = (df.observed - df["median"]).abs()
    for level in LEVELS:
        lo, hi = df[f"lower_{level}"], df[f"upper_{level}"]
        width = hi - lo
        if not np.isfinite(width).all() or (width < 0).any():
            raise ValueError("Invalid prediction interval.")
        missed = (lo - df.observed).clip(lower=0) + (df.observed - hi).clip(lower=0)
        score = width + 2 * missed / (1 - level / 100)
        rho = None
        if width.nunique() > 1 and error.nunique() > 1:
            rho = float(width.rank().corr(error.rank()))
        yield dict(level=level, count=len(df), coverage=(missed == 0).mean(),
                   width=width.mean(), interval_score=score.mean(),
                   width_error_rho=rho, mean_MAE=error.mean(), median_MAE=median_error.mean())


def export_intervals(out, records):
    keys = ["dataset", "target", "n_train", "model"]
    rows = []
    for record in records:
        info = {k: record["score"][k] for k in keys + ["seed"]}
        rows.extend({**info, **stats} for stats in record["intervals"])
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "interval_metrics.csv", index=False)
    if frame.empty:
        return
    summary = frame.groupby(keys + ["level"], as_index=False).agg(
        runs=("seed", "size"), predictions=("count", "sum"),
        coverage=("coverage", "mean"), coverage_sd=("coverage", "std"),
        width=("width", "mean"), interval_score=("interval_score", "mean"),
        width_error_rho=("width_error_rho", "mean"), rho_runs=("width_error_rho", "count"),
        mean_MAE=("mean_MAE", "mean"), median_MAE=("median_MAE", "mean"))
    summary["coverage_gap"] = summary.coverage - summary.level / 100
    summary.to_csv(out / "interval_summary.csv", index=False)


def empirical_crps(values, observed):
    """CRPS of the equally weighted empirical distribution of 999 quantiles."""
    q = np.sort(np.asarray(values, dtype=float), axis=1)
    n = q.shape[1]
    # Half the pairwise absolute difference, using order statistics.
    spread = q @ (2 * np.arange(n) + 1 - n) / n**2
    return np.abs(q - np.asarray(observed)[:, None]).mean(axis=1) - spread


def gaussian_crps(mean, std, observed):
    """Closed-form Gaussian CRPS, including the point-mass limit."""
    from scipy.special import ndtr

    residual = np.asarray(observed) - mean
    z = residual / np.where(std > 0, std, 1)
    density = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return np.where(std > 0, residual * (2 * ndtr(z) - 1)
                    + std * (2 * density - 1 / np.sqrt(np.pi)), np.abs(residual))
