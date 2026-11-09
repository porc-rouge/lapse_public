"""Pickle-free embedding interchange with explicit labels and frozen splits."""
from pathlib import Path

import numpy as np

REQUIRED = ("X", "y", "ids", "projects", "pair_ids", "project_y", "split")


def validate_arrays(data, *, use_xn=False, split_policy="pair"):
    if split_policy not in ("pair", "project"):
        raise ValueError("split_policy must be pair or project")
    missing = set(REQUIRED) - set(data)
    if missing:
        raise ValueError(f"NPZ missing required fields: {sorted(missing)}. Re-export using this release.")
    feature = "Xn" if use_xn else "X"
    if feature not in data:
        raise ValueError(f"Requested feature array {feature!r} is absent")
    result = {key: np.asarray(data[key]) for key in REQUIRED}
    result["X"] = np.asarray(data[feature])
    X = result["X"]
    if X.ndim != 2 or not X.shape[0] or not X.shape[1] or not np.issubdtype(X.dtype, np.number) or not np.isfinite(X).all():
        raise ValueError("X must be a finite, nonempty numeric N-by-D matrix")
    n = len(X)
    for key in REQUIRED[1:]:
        value = result[key]
        if value.ndim != 1 or len(value) != n:
            raise ValueError(f"{key} must have shape ({n},)")
        if value.dtype.hasobject:
            raise ValueError(f"{key} must not be a pickled/object array")
    for key in ("y", "project_y"):
        if not np.issubdtype(result[key].dtype, np.number) or not np.isin(result[key], [0, 1]).all():
            raise ValueError(f"{key} must contain numeric binary labels")
        result[key] = result[key].astype(np.int64)
    if (result["y"] > result["project_y"]).any():
        raise ValueError("Positive local y inside a negative project")
    for key in ("ids", "projects", "pair_ids", "split"):
        if result[key].dtype.kind not in "US":
            raise ValueError(f"{key} must be a string array")
        result[key] = result[key].astype(str)
        if not all(str(v).strip() for v in result[key]):
            raise ValueError(f"{key} contains empty strings")
    if len(set(result["ids"])) != n:
        raise ValueError("Duplicate NPZ IDs")
    if set(result["split"]) != {"train", "val", "test"}:
        raise ValueError("NPZ must contain nonempty train, val, test splits and no other split names")
    projects, pairs, truth, project_pairs = {}, {}, {}, {}
    for project, pair, split, label in zip(result["projects"], result["pair_ids"], result["split"], result["project_y"]):
        if project in project_pairs and project_pairs[project] != pair:
            raise ValueError(f"Inconsistent pair_ids for project {project!r}")
        project_pairs[project] = pair
        for name, mapping, kind in ((project, projects, "project"), (pair, pairs, "pair")):
            if kind == "pair" and split_policy == "project":
                continue
            if name in mapping and mapping[name] != split:
                raise ValueError(f"{kind} {name!r} crosses split boundaries")
            mapping[name] = split
        if project in truth and truth[project] != label:
            raise ValueError(f"Inconsistent project_y for project {project!r}")
        truth[project] = label
    return result


def load_embeddings(path: Path, *, use_xn=False, split_policy="pair"):
    with np.load(path, allow_pickle=False) as source:
        return validate_arrays(source, use_xn=use_xn, split_policy=split_policy)
