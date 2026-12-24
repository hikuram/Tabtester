"""Compare regression models on shared holdouts and optional learning curves."""
import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from tabtester.backends import BackendConfig, make_backend
from tabtester.backends.foundation import resolve_device
from tabtester.uncertainty import export_intervals, interval_metrics
from tabtester.utils import prepare_benchmark_target, regression_metrics

BASE = Path(__file__).with_name("data")
DATA = {
    "concrete": (103, ["Cement", "Slag", "Fly ash", "Water", "SP", "Coarse Aggr.", "Fine Aggr."],
                 {"Strength": "Compressive Strength (28-day)(Mpa)", "Slump": "SLUMP(cm)", "Flow": "FLOW(cm)"}),
    "healthcare": (1338, ["age", "sex", "bmi", "children", "smoker", "region"], {"charges": "charges"}),
    "fiat": (1538, ["model", "engine_power", "age_in_days", "km", "previous_owners", "lat", "lon"], {"price": "price"}),
}
MODELS = {
    "tabicl": "TabICLv2", "sdm": "TabICLv2 (SDM)", "small": "KumoTabular",
    "medium": "KumoTabular", "large": "KumoTabular", "gp": "GP (Generic Matern)",
    "xgb": "XGBoost (Default)", "tuned": "XGBoost (Tuned)", "lgb": "LightGBM",
    "cat": "CatBoost", "tabfm": "TabFM",
}


def splits(n, seeds, curve):
    for seed in seeds:
        train, test = train_test_split(np.arange(n), test_size=0.2, random_state=seed)
        for size in ([10, 20, 40, 60] if curve else []) + [len(train)]:
            yield seed, train[:size], test


def export(out, records, *, legacy=False):
    scores = pd.DataFrame([r["score"] for r in records])
    scores.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame([p for r in records for p in r["rows"]]).to_csv(out / "predictions.csv", index=False)
    if scores.empty:
        return
    keys = ["dataset", "target", "n_train", "model"]
    summary = scores.groupby(keys, as_index=False).agg(
        runs=("seed", "size"), R2=("R2", "mean"), SD=("R2", "std"),
        RMSE=("RMSE", "mean"), MAE=("MAE", "mean"), seconds=("seconds", "mean"))
    summary.to_csv(out / "summary.csv", index=False)
    full = scores[scores.full]
    complete = full.groupby(keys).seed.transform("size") == full.dataset.map(
        {"concrete": 10, "healthcare": 3, "fiat": 3})
    comparison = summary.merge(full[complete][keys].drop_duplicates(), on=keys)
    comparison = comparison.merge(pd.read_csv(BASE / "reference.csv"), how="left")
    comparison["delta_R2"] = comparison.R2 - comparison.report_R2
    if legacy:
        comparison.to_csv(out / "table6_comparison.csv", index=False)
    else:
        comparison.rename(columns={"report_R2": "reference_R2", "report_SD": "reference_SD"}).to_csv(
            out / "reference_comparison.csv", index=False)
    pairs = []
    scores["name_index"] = scores.index
    for key, group in scores.groupby(["dataset", "target", "seed", "n_train"]):
        by = group.set_index("model")
        if {"TabICLv2", "TabICLv2 (SDM)"}.issubset(by.index):
            a, b = by.loc["TabICLv2"], by.loc["TabICLv2 (SDM)"]
            native, sdm = (records[int(r.name_index)]["rows"] for r in (a, b))
            diff = np.abs([j["predicted"] - i["predicted"] for i, j in zip(native, sdm)])
            pairs.append(dict(zip(["dataset", "target", "seed", "n_train"], key),
                              delta_R2=b.R2-a.R2, mean_abs_diff=diff.mean(),
                              max_abs_diff=diff.max(), native_s=a.seconds, sdm_s=b.seconds))
    if pairs:
        pd.DataFrame(pairs).to_csv(out / "tabicl_pairs.csv", index=False)


def main(*, legacy=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--concrete", type=Path, default=BASE / "slump_test.csv")
    for name in ("healthcare", "fiat"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", choices=MODELS, nargs="+", default=None)
    p.add_argument("--curve", action="store_true", help="Add nested Concrete training subsets")
    p.add_argument("--smoke", action="store_true", help="Seed 0 only")
    p.add_argument("--plan-only", action="store_true", help="Write settings and splits without fitting models")
    p.add_argument("--accept-tabfm-license", action="store_true")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--uncertainty", action="store_true", help="Kumo and GP prediction intervals")
    args = p.parse_args()
    supported = ["small", "medium", "large", "gp"]
    if args.models is None:
        args.models = supported if args.uncertainty else ["tabicl", "sdm", "small", "gp"]
    if args.uncertainty and set(args.models) - set(supported):
        p.error("--uncertainty supports only small, medium, large and gp")
    if "tabfm" in args.models and not args.accept_tabfm_license and not args.plan_only:
        p.error("TabFM requires acknowledgement of non-commercial/non-production weight terms.")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    packages = ["torch", "numpy", "pandas", "scikit-learn", "structured-data-models",
                "tabicl", "tabfm", "xgboost", "lightgbm", "catboost", "optuna"]
    installed = {d.name.lower(): d.version for d in metadata.distributions() if d.name}
    meta = dict(python=platform.python_version(), device=device, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                versions={k: installed.get(k) for k in packages}, models=list(dict.fromkeys(args.models)),
                defaults=asdict(BackendConfig("Regression", device=device, n_trials=50)),
                curve=args.curve, smoke=args.smoke, datasets={})
    if args.uncertainty:
        meta["uncertainty"] = "central-observation-v1"
    frames, plan = {}, []
    for name, (n, features, targets) in DATA.items():
        path = getattr(args, name)
        if not path:
            continue
        df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
        df.columns = df.columns.str.strip()
        df = df[features + list(targets.values())]
        if len(df) != n or df[list(targets.values())].isna().any().any():
            p.error(f"{name}: expected {n} rows with complete targets")
        meta["datasets"][name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                      features=features, targets=targets)
        frames[name] = df
        seeds = range(1 if args.smoke else 10 if name == "concrete" else 3)
        for seed, train, test in splits(n, seeds, args.curve and name == "concrete"):
            plan.append(dict(dataset=name, seed=seed, train=train.tolist(), test=test.tolist()))
    settings = out / "settings.json"
    if settings.exists() and json.loads(settings.read_text()) != meta:
        p.error("Run settings or input changed. Use a new output directory.")
    settings.write_text(json.dumps(meta, indent=2))
    split_file = out / "splits.json"
    if split_file.exists():
        plan = json.loads(split_file.read_text())
    else:
        split_file.write_text(json.dumps(plan, indent=2))
    if args.plan_only:
        return
    cache = out / "runs"
    cache.mkdir(exist_ok=True)
    records, errors = [], []
    for split in plan:
        name, seed, train, test = (split[k] for k in ("dataset", "seed", "train", "test"))
        targets = DATA[name][2]
        for target, col in targets.items():
            x, y = prepare_benchmark_target(frames[name], col, list(targets.values()), [], "Regression")
            for model in meta["models"]:
                file = cache / f"{name}-{target}-{seed}-{len(train)}-{model}.json"
                if file.exists():
                    records.append(json.loads(file.read_text()))
                    continue
                label = MODELS[model]
                size = model if label == "KumoTabular" else "small"
                info = dict(dataset=name, target=target, seed=seed, n_train=len(train),
                            model=f"KumoTabular {size}" if label == "KumoTabular" else label)
                print(file.stem, flush=True)
                try:
                    config = BackendConfig("Regression", device=device, random_state=seed,
                                           n_trials=50, kumo_size=size)
                    backend = make_backend(label, config)
                    xt, yt, query = x.iloc[train], y.iloc[train], x.iloc[test]
                    start = time.perf_counter()
                    backend.fit(xt, yt)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    mid = time.perf_counter()
                    dist = backend.predict_distribution(query) if args.uncertainty else None
                    pred = np.asarray(dist["predicted"] if dist else backend.predict(query),
                                      dtype=float).reshape(-1)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    end = time.perf_counter()
                    metrics = regression_metrics(y.iloc[test], pred)
                    record = dict(score=dict(**info, **metrics, full=len(train)+len(test)==len(x),
                                             fit_s=mid-start, predict_s=end-mid, seconds=end-start),
                                  rows=[dict(**info, row=i, observed=float(y.iloc[i]), predicted=v)
                                        for i, v in zip(test, pred.tolist())])
                    if dist:
                        for j, row in enumerate(record["rows"]):
                            row.update({k: float(v[j]) for k, v in dist.items()})
                        record["intervals"] = list(interval_metrics(record["rows"]))
                except Exception as exc:
                    errors.append(dict(**info, error=repr(exc)))
                    print(repr(exc), flush=True)
                    continue
                finally:
                    backend = None
                temp = file.with_suffix(".tmp")
                temp.write_text(json.dumps(record))
                temp.replace(file)
                records.append(record)
    export(out, records, legacy=legacy)
    if args.uncertainty:
        export_intervals(out, records)
    (out / "errors.json").write_text(json.dumps(errors, indent=2))
    if errors:
        raise SystemExit(f"{len(errors)} failed fits. See errors.json.")


if __name__ == "__main__":
    main()
