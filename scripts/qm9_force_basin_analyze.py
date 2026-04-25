#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyze QM9 Force/Basin/Symmetry derived base.

Input:
  qm9_force_basin_molecule_summary.csv

Does:
  - take first/random N molecules, e.g. 30000
  - compute feature correlations with selected QM9 targets
  - compute low/high quantile separation for each feature
  - summarize dominant basins vs target quantiles
  - run quick ML probes:
      ridge
      random_forest
    using only derived force/symmetry/basin/chem descriptors

Recommended:
  python3 qm9_force_basin_analyze.py \
    --csv ./qm9_force_basin_full_merged/qm9_force_basin_molecule_summary.csv \
    --out ./qm9_force_basin_analysis_30k \
    --max-rows 30000 \
    --targets target_4_gap,target_3_lumo,target_0_mu,target_1_alpha \
    --random-sample
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_TARGETS = [
    "target_4_gap",
    "target_3_lumo",
    "target_0_mu",
    "target_1_alpha",
]

DROP_PREFIXES = [
    "target_",
]

DROP_EXACT = {
    "mol_id",
}

TEXT_COLS = {
    "edge_geom_dominant_basin",
    "edge_coupling_dominant_basin",
    "edge_force_dominant_basin",
    "edge_z_ratio_dominant_basin",
    "angle_dominant_basin",
}


def numeric_feature_columns(df: pd.DataFrame, targets: list[str]) -> list[str]:
    cols = []
    for c in df.columns:
        if c in DROP_EXACT:
            continue
        if c in targets:
            continue
        if any(c.startswith(p) for p in DROP_PREFIXES):
            continue
        if c in TEXT_COLS:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def safe_corr(x, y) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 5:
        return 0.0
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def correlation_tables(df: pd.DataFrame, features: list[str], targets: list[str], out: Path):
    all_rows = []
    sep_rows = []

    for t in targets:
        y = pd.to_numeric(df[t], errors="coerce").to_numpy()
        q25 = np.nanquantile(y, 0.25)
        q75 = np.nanquantile(y, 0.75)
        low = y <= q25
        high = y >= q75

        for f in features:
            x = pd.to_numeric(df[f], errors="coerce").to_numpy()
            corr = safe_corr(x, y)

            lx = x[low & np.isfinite(x)]
            hx = x[high & np.isfinite(x)]
            low_mean = float(np.mean(lx)) if len(lx) else np.nan
            high_mean = float(np.mean(hx)) if len(hx) else np.nan
            pooled_std = float(np.nanstd(x)) + 1e-12
            delta = high_mean - low_mean
            effect = delta / pooled_std

            row = {
                "target": t,
                "feature": f,
                "corr": corr,
                "abs_corr": abs(corr),
                "low_mean": low_mean,
                "high_mean": high_mean,
                "delta_high_low": delta,
                "effect_size_std": effect,
                "abs_effect_size_std": abs(effect),
            }
            all_rows.append(row)
            sep_rows.append(row)

        sub = pd.DataFrame([r for r in all_rows if r["target"] == t])
        sub.sort_values("abs_corr", ascending=False).to_csv(out / f"top_correlations_{t}.csv", index=False)
        sub.sort_values("abs_effect_size_std", ascending=False).to_csv(out / f"top_quantile_separation_{t}.csv", index=False)

    pd.DataFrame(all_rows).to_csv(out / "all_feature_target_correlations.csv", index=False)
    pd.DataFrame(sep_rows).to_csv(out / "all_feature_quantile_separation.csv", index=False)


def basin_quantile_summary(df: pd.DataFrame, targets: list[str], out: Path):
    basin_cols = [c for c in [
        "edge_geom_dominant_basin",
        "edge_coupling_dominant_basin",
        "edge_force_dominant_basin",
        "edge_z_ratio_dominant_basin",
        "angle_dominant_basin",
    ] if c in df.columns]

    rows = []
    for t in targets:
        y = pd.to_numeric(df[t], errors="coerce").to_numpy()
        q25 = np.nanquantile(y, 0.25)
        q75 = np.nanquantile(y, 0.75)

        for bc in basin_cols:
            for group_name, mask in [
                ("low", y <= q25),
                ("mid", (y > q25) & (y < q75)),
                ("high", y >= q75),
            ]:
                sub = df.loc[mask, bc].astype(str)
                n = len(sub)
                vc = sub.value_counts(normalize=True)
                for basin, frac in vc.items():
                    rows.append({
                        "target": t,
                        "basin_column": bc,
                        "target_quantile": group_name,
                        "basin": basin,
                        "fraction": float(frac),
                        "n": int(n),
                    })

    if rows:
        pd.DataFrame(rows).to_csv(out / "basin_quantile_summary.csv", index=False)


def ml_probe(df: pd.DataFrame, features: list[str], targets: list[str], out: Path, seed=42):
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import mean_absolute_error, r2_score
    except Exception as e:
        print("[warn] sklearn unavailable, skipping ML probe:", e)
        return

    rows = []
    importance_rows = []

    # Basic cleanup.
    Xdf = df[features].replace([np.inf, -np.inf], np.nan).copy()
    Xdf = Xdf.fillna(Xdf.median(numeric_only=True))
    Xdf = Xdf.fillna(0.0)

    # Drop near-constant columns.
    good = []
    for c in Xdf.columns:
        if float(Xdf[c].std()) > 1e-12:
            good.append(c)
    Xdf = Xdf[good]
    features = good

    for t in targets:
        y = pd.to_numeric(df[t], errors="coerce")
        mask = np.isfinite(y.to_numpy())
        X = Xdf.loc[mask].to_numpy(dtype=np.float32)
        yy = y.loc[mask].to_numpy(dtype=np.float32)

        Xtr, Xte, ytr, yte = train_test_split(X, yy, test_size=0.2, random_state=seed)

        models = {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "random_forest": RandomForestRegressor(
                n_estimators=240,
                max_depth=18,
                min_samples_leaf=2,
                random_state=seed,
                n_jobs=-1,
            ),
        }

        for name, model in models.items():
            print(f"[ml] {t} {name} n_features={len(features)}")
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            mae = float(mean_absolute_error(yte, pred))
            r2 = float(r2_score(yte, pred))
            rows.append({
                "target": t,
                "model": name,
                "n": int(len(yy)),
                "n_features": int(len(features)),
                "mae": mae,
                "r2": r2,
            })

            if name == "random_forest":
                imp = model.feature_importances_
                order = np.argsort(-imp)[:80]
                for rank, idx in enumerate(order):
                    importance_rows.append({
                        "target": t,
                        "rank": int(rank + 1),
                        "feature": features[int(idx)],
                        "importance": float(imp[int(idx)]),
                    })

    pd.DataFrame(rows).to_csv(out / "ml_probe_scores.csv", index=False)
    if importance_rows:
        pd.DataFrame(importance_rows).to_csv(out / "ml_probe_rf_feature_importance.csv", index=False)


def feature_family_summary(df: pd.DataFrame, features: list[str], targets: list[str], out: Path):
    families = {
        "force": ["force", "coupling"],
        "symmetry": ["isotropy", "anisotropy", "linearity", "planarity", "symmetry"],
        "basin": ["basin", "phi", "sqrt", "pi_over_e", "e_over_pi"],
        "angle": ["angle", "tetra", "planar", "linear", "right"],
        "chem": ["count_", "frac_", "electronegativity", "covalent", "mass", "hetero", "heavy", "z_"],
        "dipole_polar": ["dipole", "polarizability", "charge"],
        "cov_shape": ["cov_", "rad_"],
    }

    rows = []
    for t in targets:
        y = pd.to_numeric(df[t], errors="coerce").to_numpy()
        for fam, keys in families.items():
            fam_features = [f for f in features if any(k in f for k in keys)]
            corrs = [safe_corr(df[f].to_numpy(), y) for f in fam_features]
            if not corrs:
                continue
            abs_corrs = np.abs(corrs)
            rows.append({
                "target": t,
                "family": fam,
                "n_features": len(fam_features),
                "mean_abs_corr": float(np.mean(abs_corrs)),
                "max_abs_corr": float(np.max(abs_corrs)),
                "best_feature": fam_features[int(np.argmax(abs_corrs))],
                "best_corr": float(corrs[int(np.argmax(abs_corrs))]),
            })
    pd.DataFrame(rows).sort_values(["target", "max_abs_corr"], ascending=[True, False]).to_csv(
        out / "feature_family_summary.csv",
        index=False,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="./qm9_force_basin_analysis")
    ap.add_argument("--max-rows", type=int, default=30000)
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    ap.add_argument("--random-sample", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-ml", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("[read]", args.csv)
    df = pd.read_csv(args.csv)
    print("[rows]", len(df), "[cols]", len(df.columns))

    if args.max_rows and args.max_rows > 0 and len(df) > args.max_rows:
        if args.random_sample:
            df = df.sample(n=args.max_rows, random_state=args.seed).sort_values("mol_id")
        else:
            df = df.iloc[:args.max_rows].copy()
        print("[sample rows]", len(df))

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    targets = [t for t in targets if t in df.columns]
    print("[targets]", targets)

    features = numeric_feature_columns(df, targets)
    print("[features]", len(features))

    # Save selected subset metadata.
    meta = {
        "input_csv": args.csv,
        "out": str(out),
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
        "n_features": int(len(features)),
        "targets": targets,
        "random_sample": bool(args.random_sample),
        "seed": args.seed,
    }
    (out / "analysis_run_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    correlation_tables(df, features, targets, out)
    basin_quantile_summary(df, targets, out)
    feature_family_summary(df, features, targets, out)

    if not args.no_ml:
        ml_probe(df, features, targets, out, seed=args.seed)

    print("\n=== DONE ===")
    print("Out:", out)
    print("Key files:")
    print(" - all_feature_target_correlations.csv")
    print(" - all_feature_quantile_separation.csv")
    print(" - feature_family_summary.csv")
    print(" - basin_quantile_summary.csv")
    print(" - ml_probe_scores.csv")
    print(" - ml_probe_rf_feature_importance.csv")


if __name__ == "__main__":
    main()
