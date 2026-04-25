#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QM9 Force/Basin Global-Fusion Neural Probe

Architecture idea:
  Local branch:
    CNN1D or MLP over local force/symmetry/basin/chem feature vector.

  Global branch:
    MLP over global Origami-Unity descriptors:
      alpha_global
      beta_global
      R_global = pi * beta^3 / alpha
      residuals to {1/phi, phi, phi^2, pi/e, e/pi, sqrt2, sqrt3, 2}
      unity_closure
      global isotropy/anisotropy/shape closure

  Fusion:
    fusion_concat:
      concat(local_embedding, global_embedding) -> head

    fusion_residual:
      pred = pred_local + residual_alpha * delta_global

    fusion_film:
      global branch produces gamma,beta and modulates local embedding:
      h = gamma(g) * h_local + beta(g)

Purpose:
  Let the local network read local force/basin patterns while the global branch
  provides the final Origami-Unity manifold constraint.

Input:
  qm9_force_basin_molecule_summary.csv

Recommended quick:
  CUDA_VISIBLE_DEVICES=0 python3 qm9_force_basin_global_fusion_probe.py \
    --csv ./qm9_force_basin_full_merged/qm9_force_basin_molecule_summary.csv \
    --out ./qm9_force_basin_global_fusion_30k \
    --max-rows 30000 \
    --random-sample \
    --targets target_4_gap,target_3_lumo,target_0_mu,target_1_alpha \
    --models fusion_concat,fusion_residual,fusion_film \
    --epochs 40 \
    --batch-size 512 \
    --hidden-dim 256 \
    --device cuda

Recommended full:
  CUDA_VISIBLE_DEVICES=0 python3 qm9_force_basin_global_fusion_probe.py \
    --csv ./qm9_force_basin_full_merged/qm9_force_basin_molecule_summary.csv \
    --out ./qm9_force_basin_global_fusion_full \
    --max-rows 0 \
    --targets target_4_gap,target_3_lumo,target_0_mu,target_1_alpha \
    --models fusion_concat,fusion_residual,fusion_film \
    --epochs 120 \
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

PHI = (1.0 + math.sqrt(5.0)) / 2.0
BASINS = {
    "inv_phi": 1.0 / PHI,
    "phi": PHI,
    "phi2": PHI * PHI,
    "pi_over_e": math.pi / math.e,
    "e_over_pi": math.e / math.pi,
    "sqrt2": math.sqrt(2.0),
    "sqrt3": math.sqrt(3.0),
    "two": 2.0,
}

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


def build_global_origami_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Derive explicit global Origami-Unity features from the molecule summary.

    We use:
      alpha_global ~ folding/asymmetry from shape + force anisotropy
      beta_global  ~ spherical scale from spatial radius/covariance
      R_global     = pi * beta^3 / alpha
      residuals in log-space to role constants.

    The definitions are proxies, not chemical laws.
    They are intended as global manifold descriptors.
    """
    out = pd.DataFrame(index=df.index)

    def col(name, default=0.0):
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").fillna(default).astype(float)
        return pd.Series(default, index=df.index, dtype=float)

    eps = 1e-9

    # Shape / folding ingredients.
    cov_aniso = col("cov_anisotropy")
    cov_iso = col("cov_isotropy")
    atom_aniso = col("atom_anisotropy_mean")
    atom_plan_std = col("atom_planarity_std")
    force_aniso = col("force_anisotropy")
    chiral_abs = col("chiral_proxy_abs_mean")

    # alpha: global folding / asymmetry.
    alpha = (
        1.0
        + 0.55 * cov_aniso
        + 0.45 * atom_aniso
        + 0.25 * atom_plan_std
        + 0.20 * force_aniso
        + 0.10 * np.log1p(chiral_abs.clip(lower=0))
    )

    # beta: global spherical/radial scale normalized by atom count/mass to reduce trivial size.
    rad_mean = col("rad_geom_mean")
    rad_std = col("rad_geom_std")
    n_atoms = col("n_atoms", 1.0).clip(lower=1.0)
    mass_sum = col("mass_sum", 1.0).clip(lower=1.0)
    cov_trace = col("cov_eig_min") + col("cov_eig_mid") + col("cov_eig_max")
    beta = (
        0.50 * np.log1p(rad_mean.clip(lower=0))
        + 0.25 * np.log1p(rad_std.clip(lower=0))
        + 0.25 * np.log1p(cov_trace.clip(lower=0))
    )
    beta = beta / (np.log1p(n_atoms) ** 0.33 + eps)
    beta = beta + 0.15 * cov_iso
    beta = beta.clip(lower=0.05)

    R = math.pi * (beta ** 3) / (alpha.clip(lower=eps))

    out["global_alpha_folding"] = alpha
    out["global_beta_spherical"] = beta
    out["global_R_pi_beta3_over_alpha"] = R
    out["global_log_R"] = np.log(R.clip(lower=eps))
    out["global_unity_residual_phi"] = np.abs(np.log(R.clip(lower=eps) / PHI))
    out["global_unity_closure_phi"] = 1.0 / (1.0 + out["global_unity_residual_phi"])

    for name, const in BASINS.items():
        out[f"global_residual_{name}"] = np.abs(np.log(R.clip(lower=eps) / const))
        out[f"global_score_{name}"] = np.exp(-(out[f"global_residual_{name}"] ** 2) / (0.33 ** 2))

    score_cols = [f"global_score_{name}" for name in BASINS]
    scores = out[score_cols].to_numpy(dtype=float)
    scores = scores / (scores.sum(axis=1, keepdims=True) + eps)
    out["global_basin_lock"] = scores.max(axis=1)
    out["global_basin_entropy"] = -(scores * np.log(scores + eps)).sum(axis=1) / math.log(len(BASINS))
    out["global_basin_argmax"] = scores.argmax(axis=1).astype(float)

    # Compatibility fields from existing derived summary.
    for c in [
        "symmetry_isotropic_score",
        "symmetry_anisotropic_score",
        "regime_basin_lock_mean",
        "regime_basin_entropy_mean",
        "force_balance",
        "dipole_proxy_norm",
        "polarizability_proxy",
    ]:
        if c in df.columns:
            out[f"global_context_{c}"] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(float)

    names = list(out.columns)
    return out, names


def feature_groups(features: list[str], global_cols: set[str]) -> tuple[list[str], list[str]]:
    """
    Split local and global features.
    Local = all numeric feature columns except explicit global origami features.
    Global = explicit global origami/context features.
    """
    global_features = [f for f in features if f in global_cols]
    local_features = [f for f in features if f not in global_cols]
    return local_features, global_features


def order_local_features(features: list[str]) -> list[str]:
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


class FusionDataset(Dataset):
    def __init__(self, X_local, X_global, y):
        self.Xl = torch.tensor(X_local, dtype=torch.float32)
        self.Xg = torch.tensor(X_global, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1)

    def __len__(self):
        return self.y.shape[0]

    def __getitem__(self, idx):
        return self.Xl[idx], self.Xg[idx], self.y[idx]


class LocalCNNEncoder(nn.Module):
    def __init__(self, n_local, hidden_dim=512, dropout=0.08):
        super().__init__()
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
        self.proj = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.conv(x.unsqueeze(1))
        a = self.pool_avg(h).squeeze(-1)
        m = self.pool_max(h).squeeze(-1)
        return self.proj(torch.cat([a, m], dim=-1))


class LocalMLPEncoder(nn.Module):
    def __init__(self, n_local, hidden_dim=512, dropout=0.08):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_local, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class GlobalMLPEncoder(nn.Module):
    def __init__(self, n_global, hidden_dim=512, dropout=0.08):
        super().__init__()
        hg = max(64, hidden_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(n_global, hg),
            nn.LayerNorm(hg),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hg, hg),
            nn.LayerNorm(hg),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.out_dim = hg

    def forward(self, x):
        return self.net(x)


class FusionModel(nn.Module):
    def __init__(
        self,
        n_local,
        n_global,
        model_kind="fusion_concat",
        local_kind="cnn1d",
        hidden_dim=512,
        dropout=0.08,
        residual_alpha=0.25,
    ):
        super().__init__()
        self.model_kind = model_kind
        self.residual_alpha = residual_alpha

        if local_kind == "cnn1d":
            self.local = LocalCNNEncoder(n_local, hidden_dim=hidden_dim, dropout=dropout)
        elif local_kind == "mlp":
            self.local = LocalMLPEncoder(n_local, hidden_dim=hidden_dim, dropout=dropout)
        else:
            raise ValueError(f"unknown local_kind {local_kind}")

        self.global_enc = GlobalMLPEncoder(n_global, hidden_dim=hidden_dim, dropout=dropout)
        gdim = self.global_enc.out_dim

        self.local_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        if model_kind == "fusion_concat":
            self.head = nn.Sequential(
                nn.Linear(hidden_dim + gdim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
        elif model_kind == "fusion_residual":
            self.delta_head = nn.Sequential(
                nn.Linear(gdim, hidden_dim // 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, hidden_dim // 4),
                nn.SiLU(),
                nn.Linear(hidden_dim // 4, 1),
            )
            # neutral start
            nn.init.zeros_(self.delta_head[-1].weight)
            nn.init.zeros_(self.delta_head[-1].bias)
        elif model_kind == "fusion_film":
            self.film = nn.Linear(gdim, hidden_dim * 2)
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
            )
        else:
            raise ValueError(f"unknown model_kind {model_kind}")

    def forward(self, xl, xg, return_parts=False):
        hl = self.local(xl)
        hg = self.global_enc(xg)

        base = self.local_head(hl).view(-1)

        if self.model_kind == "fusion_concat":
            pred = self.head(torch.cat([hl, hg], dim=-1)).view(-1)
            delta = pred - base
        elif self.model_kind == "fusion_residual":
            delta_raw = self.delta_head(hg).view(-1)
            delta = self.residual_alpha * delta_raw
            pred = base + delta
        elif self.model_kind == "fusion_film":
            gb = self.film(hg)
            gamma, beta = gb.chunk(2, dim=-1)
            gamma = 1.0 + 0.20 * torch.tanh(gamma)
            beta = 0.20 * torch.tanh(beta)
            hmod = gamma * hl + beta
            pred = self.head(hmod).view(-1)
            delta = pred - base
        else:
            raise ValueError(self.model_kind)

        if return_parts:
            return pred, base, delta
        return pred


def split_indices(n, seed=42):
    from sklearn.model_selection import train_test_split
    idx = np.arange(n)
    train_idx, temp_idx = train_test_split(idx, test_size=0.20, random_state=seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=seed)
    return train_idx, val_idx, test_idx


@torch.no_grad()
def evaluate(model, loader, y_mean, y_std, device, return_arrays=False):
    model.eval()
    preds, bases, deltas, ys = [], [], [], []
    for xl, xg, yb in loader:
        xl = xl.to(device, non_blocking=True)
        xg = xg.to(device, non_blocking=True)
        pred_n, base_n, delta_n = model(xl, xg, return_parts=True)
        pred = pred_n.cpu().numpy() * y_std + y_mean
        base = base_n.cpu().numpy() * y_std + y_mean
        delta = delta_n.cpu().numpy() * y_std
        y = yb.numpy() * y_std + y_mean
        preds.append(pred); bases.append(base); deltas.append(delta); ys.append(y)

    pred = np.concatenate(preds)
    base = np.concatenate(bases)
    delta = np.concatenate(deltas)
    y = np.concatenate(ys)

    mae = float(np.mean(np.abs(pred - y)))
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    denom = float(np.sum((y - np.mean(y)) ** 2)) + 1e-12
    r2 = float(1.0 - np.sum((pred - y) ** 2) / denom)

    if return_arrays:
        return mae, rmse, r2, pred, base, delta, y
    return mae, rmse, r2


def train_eval_one(Xl, Xg, y, target, model_kind, args, out_dir):
    train_idx, val_idx, test_idx = split_indices(len(y), seed=args.seed)

    Xl_tr, Xl_val, Xl_te = Xl[train_idx], Xl[val_idx], Xl[test_idx]
    Xg_tr, Xg_val, Xg_te = Xg[train_idx], Xg[val_idx], Xg[test_idx]
    y_tr, y_val, y_te = y[train_idx], y[val_idx], y[test_idx]

    # Standardize local and global separately.
    xl_mean = np.nanmean(Xl_tr, axis=0); xl_std = np.nanstd(Xl_tr, axis=0); xl_std[xl_std < 1e-12] = 1.0
    xg_mean = np.nanmean(Xg_tr, axis=0); xg_std = np.nanstd(Xg_tr, axis=0); xg_std[xg_std < 1e-12] = 1.0

    Xl_tr = np.nan_to_num((Xl_tr - xl_mean) / xl_std, nan=0.0, posinf=0.0, neginf=0.0)
    Xl_val = np.nan_to_num((Xl_val - xl_mean) / xl_std, nan=0.0, posinf=0.0, neginf=0.0)
    Xl_te = np.nan_to_num((Xl_te - xl_mean) / xl_std, nan=0.0, posinf=0.0, neginf=0.0)

    Xg_tr = np.nan_to_num((Xg_tr - xg_mean) / xg_std, nan=0.0, posinf=0.0, neginf=0.0)
    Xg_val = np.nan_to_num((Xg_val - xg_mean) / xg_std, nan=0.0, posinf=0.0, neginf=0.0)
    Xg_te = np.nan_to_num((Xg_te - xg_mean) / xg_std, nan=0.0, posinf=0.0, neginf=0.0)

    y_mean = float(np.mean(y_tr))
    y_std = float(np.std(y_tr) + 1e-12)
    y_trn = (y_tr - y_mean) / y_std
    y_valn = (y_val - y_mean) / y_std
    y_ten = (y_te - y_mean) / y_std

    pin = args.device.startswith("cuda")

    train_loader = DataLoader(FusionDataset(Xl_tr, Xg_tr, y_trn), batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=pin)
    val_loader = DataLoader(FusionDataset(Xl_val, Xg_val, y_valn), batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)
    test_loader = DataLoader(FusionDataset(Xl_te, Xg_te, y_ten), batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    model = FusionModel(
        n_local=Xl.shape[1],
        n_global=Xg.shape[1],
        model_kind=model_kind,
        local_kind=args.local_kind,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        residual_alpha=args.residual_alpha,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    best_val = float("inf")
    best_path = out_dir / f"best_{target}_{model_kind}.pt"
    log_path = out_dir / f"log_{target}_{model_kind}.jsonl"
    if log_path.exists():
        log_path.unlink()

    patience_left = args.patience

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xl, xg, yb in train_loader:
            xl = xl.to(device, non_blocking=True)
            xg = xg.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            pred = model(xl, xg)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        sched.step()

        val_mae, val_rmse, val_r2 = evaluate(model, val_loader, y_mean, y_std, device)
        row = {
            "epoch": epoch, "target": target, "model": model_kind,
            "train_loss": float(np.mean(losses)),
            "val_mae": val_mae, "val_rmse": val_rmse, "val_r2": val_r2,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        print(f"[{target}][{model_kind}] epoch {epoch:03d}/{args.epochs} loss={row['train_loss']:.5f} val_mae={val_mae:.6f} val_r2={val_r2:.4f}")

        if val_mae < best_val - 1e-8:
            best_val = val_mae
            torch.save({"model_state": model.state_dict()}, best_path)
            patience_left = args.patience
        else:
            patience_left -= 1

        if args.patience > 0 and patience_left <= 0:
            print(f"[early-stop] {target}/{model_kind} epoch={epoch}")
            break

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    test_mae, test_rmse, test_r2, pred, base, delta, true = evaluate(
        model, test_loader, y_mean, y_std, device, return_arrays=True
    )

    pred_df = pd.DataFrame({
        "target": true,
        "pred": pred,
        "base_local_pred": base,
        "global_delta": delta,
        "abs_error": np.abs(pred - true),
        "abs_error_base_local": np.abs(base - true),
    })
    pred_df.to_csv(out_dir / f"predictions_{target}_{model_kind}.csv", index=False)

    return {
        "target": target,
        "model": model_kind,
        "local_kind": args.local_kind,
        "n": int(len(y)),
        "n_local_features": int(Xl.shape[1]),
        "n_global_features": int(Xg.shape[1]),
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
        "residual_alpha": float(args.residual_alpha),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="./qm9_force_basin_global_fusion_out")
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    ap.add_argument("--models", default="fusion_concat,fusion_residual,fusion_film")
    ap.add_argument("--local-kind", default="cnn1d", choices=["cnn1d", "mlp"])
    ap.add_argument("--max-rows", type=int, default=0)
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
    ap.add_argument("--residual-alpha", type=float, default=0.25)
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

    # Build explicit global origami features and append.
    gdf, global_names = build_global_origami_features(df)
    work = pd.concat([df.reset_index(drop=True), gdf.reset_index(drop=True)], axis=1)

    all_features = numeric_feature_columns(work, targets)
    global_set = set(global_names)
    local_features, global_features = feature_groups(all_features, global_set)
    local_features = order_local_features(local_features)
    global_features = sorted(global_features)

    print("[targets]", targets)
    print("[models]", models)
    print("[local_kind]", args.local_kind)
    print("[local features]", len(local_features))
    print("[global features]", len(global_features))

    # Prepare matrices.
    Ldf = work[local_features].replace([np.inf, -np.inf], np.nan).copy()
    Gdf = work[global_features].replace([np.inf, -np.inf], np.nan).copy()
    Ldf = Ldf.fillna(Ldf.median(numeric_only=True)).fillna(0.0)
    Gdf = Gdf.fillna(Gdf.median(numeric_only=True)).fillna(0.0)

    Xl = Ldf.to_numpy(dtype=np.float32)
    Xg = Gdf.to_numpy(dtype=np.float32)

    score_path = out_dir / "qm9_force_basin_global_fusion_scores.csv"
    rows = []

    for target in targets:
        y = pd.to_numeric(work[target], errors="coerce").to_numpy(dtype=np.float32)
        mask = np.isfinite(y) & np.isfinite(Xl).all(axis=1) & np.isfinite(Xg).all(axis=1)
        Xl_use = Xl[mask]
        Xg_use = Xg[mask]
        y_use = y[mask]

        for model_kind in models:
            row = train_eval_one(Xl_use, Xg_use, y_use, target, model_kind, args, out_dir)
            rows.append(row)
            pd.DataFrame(rows).to_csv(score_path, index=False)

    scores = pd.DataFrame(rows)
    scores.to_csv(score_path, index=False)

    meta = {
        "input_csv": args.csv,
        "out": str(out_dir),
        "n_rows": int(len(work)),
        "targets": targets,
        "models": models,
        "local_kind": args.local_kind,
        "local_features": local_features,
        "global_features": global_features,
        "basins": BASINS,
    }
    (out_dir / "global_fusion_run_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== DONE ===")
    print("Scores:", score_path)
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
