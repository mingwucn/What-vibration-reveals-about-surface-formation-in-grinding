"""Audit the cached 44-D physics vector for constant and duplicate aggregations."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from grinding_physic_fusion.data.dataset import (  # noqa: E402
    INTERMEDIATE_DIR,
    PHYSICS_KEYS,
    aggregate_physics_features,
    discover_samples,
)
from train_and_evaluate import CVSplitter  # noqa: E402


def main() -> None:
    vectors, conditions = [], []
    for cid, sid in discover_samples(config="physics"):
        with np.load(INTERMEDIATE_DIR / f"{cid}-{sid:02d}-0_physics.npz", allow_pickle=True) as data:
            vectors.append(aggregate_physics_features(data))
        conditions.append(cid)
    X = np.asarray(vectors, dtype=float)
    groups = np.asarray(conditions)
    names = [f"{key}_{agg}" for key in PHYSICS_KEYS for agg in ("mean", "std", "max", "min")]
    global_var = X.var(axis=0)
    rows = []
    for index, name in enumerate(names):
        zero_folds = 0
        for _, _, train_idx, _, _ in CVSplitter(n_folds=16, logo=True, seed=42).split(groups):
            if np.isclose(X[train_idx, index].var(), 0.0, atol=1e-14):
                zero_folds += 1
        rows.append({"feature": name, "global_variance": global_var[index], "zero_variance_train_folds": zero_folds})
    audit = pd.DataFrame(rows)
    out = ROOT / "reports/evidence/tables/physics_feature_audit.csv"
    audit.to_csv(out, index=False)
    summary = {
        "n_features_constructed": len(names),
        "n_nonconstant_global": int((global_var > 1e-14).sum()),
        "n_globally_constant": int((global_var <= 1e-14).sum()),
        "max_zero_variance_train_folds": int(audit["zero_variance_train_folds"].max()),
    }
    (ROOT / "reports/evidence/tables/physics_feature_audit_summary.csv").write_text(
        pd.DataFrame([summary]).to_csv(index=False), encoding="ascii"
    )
    print(pd.DataFrame([summary]).to_string(index=False))


if __name__ == "__main__":
    main()
