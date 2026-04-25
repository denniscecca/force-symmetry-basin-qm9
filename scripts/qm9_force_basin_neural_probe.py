#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QM9 Force/Basin Neural Probe

Input:
  qm9_force_basin_molecule_summary.csv

Models:
  mlp   : standard tabular neural network
  cnn1d : simple 1D-CNN over ordered feature vector blocks

Purpose:
  Test whether neural models can exploit the force/symmetry/basin base
  produced from QM9.

Recommended quick run:
  python3 qm9_force_basin_neural_probe.py \
    --csv ./qm9_force_basin_full_merged/qm9_force_basin_molecule_summary.csv \
    --out ./qm9_force_basin_neural_quick \
    --targets target_4_gap,target_3_lumo,target_0_mu,target_1_alpha \
    --models mlp,cnn1d \
    --max-rows 30000 \
    --epochs 30 \
    --batch-size 512 \
    --device cuda

Recommended full run:
  python3 qm9_force_basin_neural_probe.py \
    --csv ./qm9_force_basin_full_merged/qm9_force_basin_molecule_summary.csv \
    --out ./qm9_force_basin_neural_full \
    --targets target_4_gap,target_3_lumo,target_0_mu,target_1_alpha \
    --models mlp,cnn1d \
    --max-rows 0 \
    --epochs 240 \
    --batch-size 1024 \
    --hidden-dim 512 \
    --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


DEFAULT_TARGETS = [
    "target_4_gap",
    "target_3_lumo",
    "target_0_mu",
    "target_1_alpha",
]

DROP_PREFIXES = ["target_"]
DROP_EXACT = {"mol_id"}

TEXT_COLS = {
    "edge_geom_dominant_basin",
    "edge_coupling_dominant_basin",
    "edge_force_dominant_basin",
    "edge_z_ratio_dominant_basin",
    "angle_dominant_basin",
}


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def order_features(features: list[str]) -> list[str]:
    """
    Keep feature groups contiguous so CNN1D has a meaningful local ordering.
    """
    groups = [
        ("chem", ["count_", "frac_", "z_", "mass", "electronegativity", "covalent", "hetero", "heavy"]),
        ("shape", ["rad_", "cov_"]),
        ("force", ["force", "coupling", "edge_distance", "edge_en_delta", "edge_z_ratio"]),
        ("symmetry", ["isotropy", "anisotropy", "linearity", "planarity", "symmetry"]),
        ("angle", ["angle", "tetra", "planar", "linear", "right"]),
        ("basin", ["basin", "phi", "sqrt", "pi_over_e", "e_over_pi", "two"]),
        ("dipole_polar", ["dipole", "polarizability", "charge"]),
        ("other", []),
    ]

    assigned = set()
    ordered = []

    for _, keys in groups:
        if keys:
            part = [f for f in features if f not in assigned and any(k in f for k in keys)]
        else:
            part = [f for f in features if f not in assigned]
        part = sorted(part)
        ordered.extend(part)
        assigned.update(part)

    return ordered


class TabularDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class MLPRegressor(nn.Module):
    def __init__(self, n_features, hidden_dim=512, dropout=0.08):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        return self.net(x).view(-1)


class CNN1DRegressor(nn.Module):
    def __init__(self, n_features, hidden_dim=256, dropout=0.08):
        super().__init__()
        # Input [B, F] -> [B, 1, F]
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.SiLU(),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(dropout),

            nn.Conv1d(64, 96, kernel_size=5, padding=2),
            nn.BatchNorm1d(96),
            nn.SiLU(),

            nn.Conv1d(96, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.SiLU(),
        )

        self.pool_avg = nn.AdaptiveAvgPool1d(1)
        self.pool_max = nn.AdaptiveMaxPool1d(1)

        self.head = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        h = self.conv(x)
        a = self.pool_avg(h).squeeze(-1)
        m = self.pool_max(h).squeeze(-1)
        g = torch.cat([a, m], dim=-1)
        return self.head(g).view(-1)


def train_eval_one(
    X,
    y,
    model_name: str,
    target_name: str,
    args,
    out_dir: Path,
    feature_names: list[str],
):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, r2_score

    # Fixed split.
    idx = np.arange(len(y))
    train_idx, temp_idx = train_test_split(idx, test_size=0.20, random_state=args.seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=args.seed)

    Xtr, Xval, Xte = X[train_idx], X[val_idx], X[test_idx]
    ytr, yval, yte = y[train_idx], y[val_idx], y[test_idx]

    # Standardize features from train only.
    x_mean = np.nanmean(Xtr, axis=0)
    x_std = np.nanstd(Xtr, axis=0)
    x_std[x_std < 1e-12] = 1.0

    Xtr = (Xtr - x_mean) / x_std
    Xval = (Xval - x_mean) / x_std
    Xte = (Xte - x_mean) / x_std

    Xtr = np.nan_to_num(Xtr, nan=0.0, posinf=0.0, neginf=0.0)
    Xval = np.nan_to_num(Xval, nan=0.0, posinf=0.0, neginf=0.0)
    Xte = np.nan_to_num(Xte, nan=0.0, posinf=0.0, neginf=0.0)

    # Standardize target.
    y_mean = float(np.mean(ytr))
    y_std = float(np.std(ytr) + 1e-12)
    ytr_n = (ytr - y_mean) / y_std
    yval_n = (yval - y_mean) / y_std
    yte_n = (yte - y_mean) / y_std

    train_loader = DataLoader(
        TabularDataset(Xtr, ytr_n),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )
    val_loader = DataLoader(
        TabularDataset(Xval, yval_n),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )
    test_loader = DataLoader(
        TabularDataset(Xte, yte_n),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    if model_name == "mlp":
        model = MLPRegressor(X.shape[1], hidden_dim=args.hidden_dim, dropout=args.dropout)
    elif model_name == "cnn1d":
        model = CNN1DRegressor(X.shape[1], hidden_dim=args.hidden_dim, dropout=args.dropout)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    best_val = float("inf")
    best_path = out_dir / f"best_{target_name}_{model_name}.pt"
    log_path = out_dir / f"log_{target_name}_{model_name}.jsonl"
    if log_path.exists():
        log_path.unlink()

    patience_left = args.patience

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            train_losses.append(float(loss.detach().cpu()))

        sched.step()

        val_mae, val_rmse, val_r2 = evaluate_loader(model, val_loader, y_mean, y_std, device)

        row = {
            "epoch": epoch,
            "target": target_name,
            "model": model_name,
            "train_loss": float(np.mean(train_losses)),
            "val_mae": val_mae,
            "val_rmse": val_rmse,
            "val_r2": val_r2,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        print(
            f"[{target_name}][{model_name}] "
            f"epoch {epoch:03d}/{args.epochs} "
            f"loss={row['train_loss']:.5f} val_mae={val_mae:.6f} val_r2={val_r2:.4f}"
        )

        if val_mae < best_val - 1e-8:
            best_val = val_mae
            torch.save({
                "model_state": model.state_dict(),
                "x_mean": x_mean,
                "x_std": x_std,
                "y_mean": y_mean,
                "y_std": y_std,
                "features": feature_names,
            }, best_path)
            patience_left = args.patience
        else:
            patience_left -= 1

        if args.patience > 0 and patience_left <= 0:
            print(f"[early-stop] {target_name}/{model_name} epoch={epoch}")
            break

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    test_mae, test_rmse, test_r2, pred, true = evaluate_loader(
        model, test_loader, y_mean, y_std, device, return_arrays=True
    )

    pred_df = pd.DataFrame({
        "target": true,
        "pred": pred,
        "abs_error": np.abs(pred - true),
    })
    pred_df.to_csv(out_dir / f"predictions_{target_name}_{model_name}.csv", index=False)

    return {
        "target": target_name,
        "model": model_name,
        "n": int(len(y)),
        "n_features": int(X.shape[1]),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "epochs_requested": int(args.epochs),
        "best_val_mae": float(best_val),
        "test_mae": float(test_mae),
        "test_rmse": float(test_rmse),
        "test_r2": float(test_r2),
        "hidden_dim": int(args.hidden_dim),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "dropout": float(args.dropout),
    }


@torch.no_grad()
def evaluate_loader(model, loader, y_mean, y_std, device, return_arrays=False):
    model.eval()
    preds, ys = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        pred_n = model(xb).cpu().numpy()
        y_n = yb.cpu().numpy()
        preds.append(pred_n * y_std + y_mean)
        ys.append(y_n * y_std + y_mean)

    pred = np.concatenate(preds)
    y = np.concatenate(ys)
    mae = float(np.mean(np.abs(pred - y)))
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    denom = float(np.sum((y - np.mean(y)) ** 2)) + 1e-12
    r2 = float(1.0 - np.sum((pred - y) ** 2) / denom)

    if return_arrays:
        return mae, rmse, r2, pred, y
    return mae, rmse, r2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="./qm9_force_basin_neural_out")
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    ap.add_argument("--models", default="mlp,cnn1d")
    ap.add_argument("--max-rows", type=int, default=0, help="0 = full CSV")
    ap.add_argument("--random-sample", action="store_true")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--hidden-dim", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.08)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_all(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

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
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    features = numeric_feature_columns(df, targets)
    features = order_features(features)

    print("[targets]", targets)
    print("[models]", models)
    print("[features]", len(features))

    Xdf = df[features].replace([np.inf, -np.inf], np.nan).copy()
    # Median fill before numpy.
    med = Xdf.median(numeric_only=True)
    Xdf = Xdf.fillna(med).fillna(0.0)
    X = Xdf.to_numpy(dtype=np.float32)

    rows = []
    score_path = out_dir / "qm9_force_basin_neural_scores.csv"

    for target in targets:
        y = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=np.float32)
        mask = np.isfinite(y) & np.isfinite(X).all(axis=1)
        X_use = X[mask]
        y_use = y[mask]

        for model_name in models:
            row = train_eval_one(
                X_use,
                y_use,
                model_name=model_name,
                target_name=target,
                args=args,
                out_dir=out_dir,
                feature_names=features,
            )
            rows.append(row)
            pd.DataFrame(rows).to_csv(score_path, index=False)

    scores = pd.DataFrame(rows)
    scores.to_csv(score_path, index=False)

    meta = {
        "input_csv": args.csv,
        "out": str(out_dir),
        "n_rows": int(len(df)),
        "n_features": int(len(features)),
        "targets": targets,
        "models": models,
        "features": features,
    }
    (out_dir / "neural_run_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== DONE ===")
    print("Scores:", score_path)
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
