"""Evaluate regression models and prediction distributions on cached OpenML tasks."""
import argparse
import json
from importlib import metadata
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from scripts.openml_data import TASKS, partitions, read_task
from tabtester.backends import BackendConfig, make_backend
from tabtester.backends.foundation import resolve_device
from tabtester.uncertainty import gaussian_crps, interval_metrics
from tabtester.utils import regression_metrics

SIZES = ("small", "medium", "large")
KEYS = ["experiment", "dataset", "target", "protocol", "budget"]
GROUP = KEYS + ["model", "estimators"]


def plan(args, frames):
    for name, (x, _) in frames.items():
        exp, _, _, target, *_ = TASKS[name]
        for repeat, fold, train, test in partitions(name, x, args.cache, args.protocol, args.repeats):
            if args.smoke:
                train, test = train[:82], test[:21]
            cap = len(train) if args.protocol == "openml" else min(len(train), args.max_train)
            sizes = [n for n in args.curve if n < cap] + [cap]
            for n in sorted(set(sizes)):
                info = dict(experiment=exp, dataset=name, target=target, protocol=args.protocol,
                            repeat=repeat, fold=fold, n_train=n, n_test=len(test),
                            budget="full" if n == len(train) and not args.smoke else str(n))
                yield info, train[:n], test
            if args.smoke:
                break


def jobs(args, info):
    for model in args.models:
        if model == "gp" and info["n_train"] > args.gp_limit:
            continue
        for count in (args.estimators if model in SIZES else [8 if model == "sdm" else 0]):
            yield dict(**info, model=model, estimators=count)


def evaluate(x, y, train, test, job, args):
    model = job["model"]
    gp = model == "gp"
    config = BackendConfig("Regression", device=args.device, random_state=job["repeat"] * 3
                           + job["fold"] if args.protocol == "openml" else job["repeat"],
                           kumo_size=model if model in SIZES else "small",
                           kumo_n_estimators=job["estimators"] or 8)
    label = {"gp": "GP (Generic Matern)", "sdm": "TabICLv2 (SDM)"}.get(model, "KumoTabular")
    backend = make_backend(label, config)
    start = perf_counter()
    backend.fit(x.iloc[train], y.iloc[train])
    chunks = []
    for i in range(0, len(test), args.batch):
        ids = test[i:i + args.batch]
        obs = y.iloc[ids].to_numpy(dtype=float)
        if gp:
            dist = backend.predict_distribution(x.iloc[ids])
            dist["crps"] = gaussian_crps(dist["predicted"], dist["predictive_sd"], obs)
        else:
            dist = backend.predict_distribution(x.iloc[ids], observed=obs)
        chunks.append(pd.DataFrame(dict(row=ids, observed=obs, **dist)))
    frame = pd.concat(chunks, ignore_index=True)
    frame = frame.astype({k: float for k in dist})
    seconds = perf_counter() - start
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Non-finite prediction")
    score = dict(**job, **regression_metrics(frame.observed, frame.predicted),
                 CRPS=frame.crps.mean(), seconds=seconds)
    return dict(score=score, intervals=list(interval_metrics(frame)),
                predictions=frame.to_dict("list"))


def summarize(out, scores, intervals):
    if not scores:
        return
    df = pd.DataFrame(scores)
    df.to_csv(out / "metrics.csv", index=False)
    summary = df.groupby(GROUP, as_index=False).agg(
        runs=("repeat", "size"), n_train=("n_train", "mean"), R2=("R2", "mean"),
        SD=("R2", "std"), RMSE=("RMSE", "mean"), MAE=("MAE", "mean"),
        CRPS=("CRPS", "mean"), CRPS_sd=("CRPS", "std"), seconds=("seconds", "mean"))
    summary.to_csv(out / "summary.csv", index=False)
    columns = GROUP + ["level"]
    details = pd.DataFrame(intervals)
    details.to_csv(out / "interval_metrics.csv", index=False)
    stats = details.groupby(columns, as_index=False).agg(
        runs=("repeat", "size"), coverage=("coverage", "mean"), coverage_sd=("coverage", "std"),
        width=("width", "mean"), interval_score=("interval_score", "mean"),
        width_error_rho=("width_error_rho", "mean"), rho_runs=("width_error_rho", "count"),
        mean_MAE=("mean_MAE", "mean"), median_MAE=("median_MAE", "mean"))
    stats["coverage_gap"] = stats.coverage - stats.level / 100
    stats.to_csv(out / "interval_summary.csv", index=False)
    keys = KEYS + ["model", "repeat", "fold", "n_train", "n_test"]
    pair = df[df.estimators == 8].merge(df[df.estimators == 16], on=keys,
                                        suffixes=("_8", "_16"), validate="one_to_one")
    for col in ("RMSE", "R2", "CRPS", "MAE"):
        pair["delta_" + col] = pair[col + "_16"] - pair[col + "_8"]
    pair["time_ratio"] = pair.seconds_16 / pair.seconds_8
    pair.to_csv(out / "estimator_pairs.csv", index=False)


def run(args, frames, settings):
    out = args.out
    cache = out / "runs"
    cache.mkdir(parents=True, exist_ok=True)
    config = out / "settings.json"
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError("Inputs or settings changed. Select a fresh output directory.")
    config.write_text(json.dumps(settings, indent=2))
    folds = list(plan(args, frames))
    (out / "splits.json").write_text(json.dumps([
        dict(**info, train=train.tolist(), test=test.tolist()) for info, train, test in folds]))
    tasks = [(job, train, test) for info, train, test in folds for job in jobs(args, info)]
    if not tasks:
        raise ValueError("No eligible runs. Check --gp-limit and --curve.")
    pd.DataFrame([j for j, _, _ in tasks]).to_csv(out / "plan.csv", index=False)
    print(f"{len(tasks)} fits planned", flush=True)
    if args.plan_only:
        return
    scores, intervals, errors = [], [], []
    tmp = out / "predictions.tmp"
    with tmp.open("w", newline="") as dest:
        for i, (job, train, test) in enumerate(tasks, 1):
            name = "{dataset}-{repeat}-{fold}-{n_train}-{model}-{estimators}".format(**job)
            path = cache / (name + ".json")
            if not path.exists():
                print(f"[{i}/{len(tasks)}] {name}", flush=True)
                try:
                    result = evaluate(*frames[job["dataset"]], train, test, job, args)
                except Exception as exc:
                    errors.append(dict(**job, error=repr(exc)))
                    print(repr(exc), flush=True)
                    continue
                part = path.with_suffix(".tmp")
                part.write_text(json.dumps(result, allow_nan=False))
                part.replace(path)
            else:
                result = json.loads(path.read_text())
            pd.DataFrame({**job, **result["predictions"]}).to_csv(dest, header=not scores, index=False)
            scores.append(result["score"])
            intervals.extend({**job, **row} for row in result["intervals"])
    tmp.replace(out / "predictions.csv")
    summarize(out, scores, intervals)
    (out / "errors.json").write_text(json.dumps(errors, indent=2))
    if errors:
        raise SystemExit(f"{len(errors)} failed fits. See errors.json.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--cache", type=Path, default=Path("runs/openml"))
    parser.add_argument("--fetch-only", action="store_true", help="Cache tables and official splits, then exit")
    parser.add_argument("--fetch", action="store_true", help="Fetch missing files before fitting")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--protocol", choices=["holdout", "group", "openml"], default="holdout")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--models", nargs="+", choices=[*SIZES, "gp", "sdm"], default=[*SIZES, "gp"])
    parser.add_argument("--estimators", nargs="+", type=int, choices=[8, 16], default=[8, 16])
    parser.add_argument("--curve", nargs="*", type=int, default=None, help="Add nested training sizes")
    parser.add_argument("--max-train", type=int, default=3000, help="Holdout cap")
    parser.add_argument("--gp-limit", type=int, default=1300)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--plan-only", action="store_true", help="Write settings and splits without fitting models")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.fetch_only and args.out is None:
        parser.error("--out is required for evaluation")
    if args.repeats is not None and args.repeats < 1:
        parser.error("Use at least one repeat")
    if args.curve == []:
        args.curve = [100, 300, 500, 1000, 3000]
    elif args.curve is None:
        args.curve = []
    if args.batch < 1 or min([args.max_train, *args.curve]) < 3:
        parser.error("Invalid batch or training size")
    for key in ("models", "datasets", "estimators"):
        setattr(args, key, list(dict.fromkeys(getattr(args, key))))
    frames, hashes = {}, {}
    for name in args.datasets:
        x, y, digest = read_task(name, args.cache, args.fetch_only or args.fetch,
                                 args.protocol == "openml" or args.fetch_only)
        frames[name] = (x, y)
        hashes.update(digest)
        print(name, x.shape, flush=True)
    if args.fetch_only:
        return
    args.device = resolve_device(args.device)
    settings = {k: v for k, v in vars(args).items()
                if k not in ("cache", "out", "plan_only", "fetch", "fetch_only")}
    settings["sha256"] = hashes
    settings["versions"] = {k: metadata.version(k) for k in
                            ("torch", "scikit-learn", "numpy", "pandas", "structured-data-models")
                            if k != "structured-data-models" or args.models != ["gp"]}
    run(args, frames, settings)


if __name__ == "__main__":
    main()
