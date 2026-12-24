"""Pinned TabArena regression tasks. Cache the original OpenML files."""
import hashlib
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

# Experiment, data ID, task ID, target, rows, predictors
TASKS = {
    "strength": (11, 46917, 363625, "ConcreteCompressiveStrength", 1030, 8),
    "fish": (12, 46954, 363698, "LC50", 907, 6),
    "super": (13, 46961, 363705, "critical_temp", 21263, 81),
    "airfoil": (14, 46904, 363612, "scaled-sound-pressure", 1503, 5),
}


def sources(name):
    _, did, tid, *_ = TASKS[name]
    return {
        f"{did}.pq": f"https://data.openml.org/datasets/0004/{did}/dataset_{did}.pq",
        f"{tid}.arff": f"https://openml.org//api_splits/get/{tid}/Task_{tid}_splits.arff",
    }


def read_task(name, cache, fetch=False, official=False):
    _, did, tid, target, n, p = TASKS[name]
    hashes = {}
    for filename, url in sources(name).items():
        if not (fetch or official) and filename.endswith(".arff"):
            continue
        path = cache / filename
        if not path.exists():
            if not fetch:
                raise FileNotFoundError(f"{path} missing. Run --fetch-only first.")
            cache.mkdir(exist_ok=True, parents=True)
            print("Fetching", url, flush=True)
            with urlopen(url, timeout=180) as response:
                data = response.read()
            if filename.endswith(".pq") and not data.startswith(b"PAR1"):
                raise ValueError(f"Invalid Parquet response from {url}")
            if filename.endswith(".arff") and b"@data" not in data[:2048].lower():
                raise ValueError(f"Invalid split file from {url}")
            temp = path.with_suffix(".part")
            temp.write_bytes(data)
            temp.replace(path)
        if official or filename.endswith(".pq"):
            hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    df = pd.read_parquet(cache / f"{did}.pq").reset_index(drop=True)
    y = df.pop(target)
    if df.shape != (n, p) or y.isna().any():
        raise ValueError(f"Unexpected data for OpenML task {tid}")
    return df, y, hashes


def official_splits(path, n):
    with path.open() as stream:
        for line in stream:
            if line.strip().lower() == "@data":
                break
        table = pd.read_csv(stream, names=["type", "row", "repeat", "fold"])
    for (repeat, fold), block in table.groupby(["repeat", "fold"]):
        train = block.loc[block.type == "TRAIN", "row"].to_numpy()
        test = block.loc[block.type == "TEST", "row"].to_numpy()
        if not len(test) or not len(train) or not np.array_equal(
                np.sort(np.r_[train, test]), np.arange(n)):
            raise ValueError(f"Invalid split {path} {repeat}/{fold}")
        yield int(repeat), int(fold), train, test


def partitions(name, x, cache, protocol, repeats):
    if protocol == "openml":
        tid = TASKS[name][2]
        limit = repeats or (3 if name == "super" else 10)
        folds = list(official_splits(cache / f"{tid}.arff", len(x)))
        if [(r, f) for r, f, *_ in folds[:limit*3]] != [
                (r, f) for r in range(limit) for f in range(3)]:
            raise ValueError(f"Expected {limit} complete three-fold repeats for {name}")
        yield from folds[:limit*3]
        return
    for seed in range(repeats or 3):
        if protocol == "group":
            features = x.drop(columns="Age") if name == "strength" else x
            groups = features.groupby(list(features), sort=False, observed=True).ngroup()
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
            train, test = next(splitter.split(x, groups=groups))
            train = np.random.default_rng(seed).permutation(train)
        else:
            train, test = train_test_split(np.arange(len(x)), test_size=0.2, random_state=seed)
        yield seed, 0, train, test
