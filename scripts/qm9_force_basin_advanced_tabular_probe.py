#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QM9 Force/Basin Advanced Tabular Neural Probe

Input:
  qm9_force_basin_molecule_summary.csv

Models:
  1) mlp_resnet
     Residual MLP for tabular force/symmetry/basin descriptors.

  2) mlp_resnet_huber_l1
     Same architecture, two-phase training:
       phase A: SmoothL1/Huber
       phase B: L1 fine-tune
     Useful when R² is high but MAE should go lower.

  3) multitask_resnet
     Shared residual trunk, separate heads for all requested targets.
     Learns gap/lumo/mu/alpha jointly.

  4) block_fusion_mlp
     Separate encoders for feature families:
       chem, shape, force, symmetry, angle, basin, dipole/polar, other
     Then fuses block embeddings.

Recommended quick run:
  CUDA_VISIBLE_DEVICES=0 python3 qm9_force_basin_advanced_tabular_probe.py \
    --csv ./qm9_force_basin_full_merged/qm9_force_basin_molecule_summary.csv \
    --out ./qm9_force_basin_advanced_quick_30k \
    --max-rows 30000 \
    --random-sample \
    --targets target_4_gap,target_3_lumo,target_0_mu,target_1_alpha \
    --models mlp_resnet,mlp_resnet_huber_l1,block_fusion_mlp,multitask_resnet \
    --epochs 50 \
    --batch-size 512 \
    --hidden-dim 512 \
    --device cuda

Recommended full run:
  CUDA_VISIBLE_DEVICES=0 python3 qm9_force_basin_advanced_tabular_probe.py \
    --csv ./qm9_force_basin_full_merged/qm9_force_basin_molecule_summary.csv \
    --out ./qm9_force_basin_advanced_full \
    --max-rows 0 \
    --targets target_4_gap,target_3_lumo,target_0_mu,target_1_alpha \
    --models mlp_resnet,mlp_resnet_huber_l1,block_fusion_mlp,multitask_resnet \
    --epochs 160 \
    --batch-size 1024 \
    --hidden-dim 768 \
    --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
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


FEATURE_GROUPS = {
    "chem": ["count_", "frac_", "z_", "mass", "electronegativity", "covalent", "hetero", "heavy"],
    "shape": ["rad_", "cov_"],
    "force": ["force", "coupling", "edge_distance", "edge_en_delta", "edge_z_ratio"],
    "symmetry": ["isotropy", "anisotropy", "linearity", "planarity", "symmetry"],
    "angle": ["angle", "tetra", "planar", "linear", "right"],
    "basin": ["basin", "phi", "sqrt", "pi_over_e", "e_over_pi", "two"],
    "dipole_polar": ["dipole", "polarizability", "charge"],
}


def assign_feature_groups(features: list[str]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {k: [] for k in FEATURE_GROUPS}
    groups["other"] = []

    for i, f in enumerate(features):
        found = False
        for g, keys in FEATURE_GROUPS.items():
            if any(k in f for k in keys):
                groups[g].append(i)
                found = True
                break
        if not found:
            groups["other"].append(i)

    # Remove empty groups only later when building model.
    return groups


def order_features(features: list[str]) -> list[str]:
    groups = assign_feature_groups(features)
    ordered = []
    for g in ["chem", "shape", "force", "symmetry", "angle", "basin", "dipole_polar", "other"]:
        part = [features[i] for i in groups[g]]
        ordered.extend(sorted(part))
    return ordered


class SingleTargetDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class MultiTargetDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, hidden_mult: float = 2.0, dropout: float = 0.08):
        super().__init__()
        h = int(dim * hidden_mult)
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, h),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(h, dim),
            nn.Dropout(dropout),
        )
        self.gate = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        return x + torch.tanh(self.gate) * self.net(x)


class TabularResNet(nn.Module):
    def __init__(self, n_features: int, hidden_dim: int = 512, depth: int = 5, dropout: float = 0.08, out_dim: int = 1):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(*[
            ResidualBlock(hidden_dim, hidden_mult=2.0, dropout=dropout)
            for _ in range(depth)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, out_dim),
        )

    def forward(self, x):
        h = self.inp(x)
        h = self.blocks(h)
        return self.head(h)


class BlockFusionMLP(nn.Module):
    def __init__(self, group_sizes: dict[str, int], hidden_dim: int = 512, dropout: float = 0.08):
        super().__init__()
        self.group_names = [g for g, n in group_sizes.items() if n > 0]
        block_dim = max(32, hidden_dim // 8)

        self.encoders = nn.ModuleDict()
        for g in self.group_names:
            n = group_sizes[g]
            self.encoders[g] = nn.Sequential(
                nn.Linear(n, block_dim),
                nn.LayerNorm(block_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(block_dim, block_dim),
                nn.SiLU(),
            )

        fusion_in = block_dim * len(self.group_names)
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            ResidualBlock(hidden_dim, dropout=dropout),
            ResidualBlock(hidden_dim, dropout=dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, group_inputs: dict[str, torch.Tensor]):
        parts = []
        for g in self.group_names:
            parts.append(self.encoders[g](group_inputs[g]))
        h = torch.cat(parts, dim=-1)
        return self.fusion(h).view(-1)


@dataclass
class SplitData:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def split_indices(n: int, seed: int = 42) -> SplitData:
    from sklearn.model_selection import train_test_split
    idx = np.arange(n)
    train_idx, temp_idx = train_test_split(idx, test_size=0.20, random_state=seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=seed)
    return SplitData(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)


def standardize_from_train(X: np.ndarray, train_idx: np.ndarray):
    mean = np.nanmean(X[train_idx], axis=0)
    std = np.nanstd(X[train_idx], axis=0)
    std[std < 1e-12] = 1.0
    Xn = (X - mean) / std
    Xn = np.nan_to_num(Xn, nan=0.0, posinf=0.0, neginf=0.0)
    return Xn.astype(np.float32), mean, std


def standardize_y_from_train(y: np.ndarray, train_idx: np.ndarray):
    mean = float(np.nanmean(y[train_idx]))
    std = float(np.nanstd(y[train_idx]) + 1e-12)
    return ((y - mean) / std).astype(np.float32), mean, std


@torch.no_grad()
def eval_single(model, loader, y_mean, y_std, device, block_groups=None, return_arrays=False):
    model.eval()
    preds, ys = [], []
    for batch in loader:
        xb, yb = batch
        xb = xb.to(device, non_blocking=True)

        if block_groups is None:
            pred_n = model(xb).view(-1)
        else:
            group_inputs = {
                g: xb[:, idxs].to(device, non_blocking=True)
                for g, idxs in block_groups.items()
                if len(idxs) > 0
            }
            pred_n = model(group_inputs).view(-1)

        pred = pred_n.cpu().numpy() * y_std + y_mean
        y = yb.numpy() * y_std + y_mean
        preds.append(pred)
        ys.append(y)

    pred = np.concatenate(preds)
    y = np.concatenate(ys)
    mae = float(np.mean(np.abs(pred - y)))
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    denom = float(np.sum((y - np.mean(y)) ** 2)) + 1e-12
    r2 = float(1.0 - np.sum((pred - y) ** 2) / denom)
    if return_arrays:
        return mae, rmse, r2, pred, y
    return mae, rmse, r2


@torch.no_grad()
def eval_multi(model, loader, y_means, y_stds, device, return_arrays=False):
    model.eval()
    preds, ys = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        pred_n = model(xb)
        pred = pred_n.cpu().numpy() * y_stds.reshape(1, -1) + y_means.reshape(1, -1)
        y = yb.numpy() * y_stds.reshape(1, -1) + y_means.reshape(1, -1)
        preds.append(pred)
        ys.append(y)

    pred = np.concatenate(preds, axis=0)
    y = np.concatenate(ys, axis=0)

    maes, rmses, r2s = [], [], []
    for j in range(y.shape[1]):
        mae = float(np.mean(np.abs(pred[:, j] - y[:, j])))
        rmse = float(np.sqrt(np.mean((pred[:, j] - y[:, j]) ** 2)))
        denom = float(np.sum((y[:, j] - np.mean(y[:, j])) ** 2)) + 1e-12
        r2 = float(1.0 - np.sum((pred[:, j] - y[:, j]) ** 2) / denom)
        maes.append(mae); rmses.append(rmse); r2s.append(r2)

    if return_arrays:
        return np.array(maes), np.array(rmses), np.array(r2s), pred, y
    return np.array(maes), np.array(rmses), np.array(r2s)


def make_loaders_single(Xn, yn, split: SplitData, batch_size: int, workers: int, pin: bool):
    train = DataLoader(SingleTargetDataset(Xn[split.train_idx], yn[split.train_idx]), batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=pin)
    val = DataLoader(SingleTargetDataset(Xn[split.val_idx], yn[split.val_idx]), batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin)
    test = DataLoader(SingleTargetDataset(Xn[split.test_idx], yn[split.test_idx]), batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin)
    return train, val, test


def make_loaders_multi(Xn, Yn, split: SplitData, batch_size: int, workers: int, pin: bool):
    train = DataLoader(MultiTargetDataset(Xn[split.train_idx], Yn[split.train_idx]), batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=pin)
    val = DataLoader(MultiTargetDataset(Xn[split.val_idx], Yn[split.val_idx]), batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin)
    test = DataLoader(MultiTargetDataset(Xn[split.test_idx], Yn[split.test_idx]), batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin)
    return train, val, test


def train_single_model(X, y, target_name: str, model_kind: str, split: SplitData, args, out_dir: Path, features: list[str], block_groups=None):
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    pin = str(device).startswith("cuda")

    Xn, x_mean, x_std = standardize_from_train(X, split.train_idx)
    yn, y_mean, y_std = standardize_y_from_train(y, split.train_idx)

    train_loader, val_loader, test_loader = make_loaders_single(Xn, yn, split, args.batch_size, args.workers, pin)

    if model_kind in ["mlp_resnet", "mlp_resnet_huber_l1"]:
        model = TabularResNet(
            n_features=X.shape[1],
            hidden_dim=args.hidden_dim,
            depth=args.depth,
            dropout=args.dropout,
            out_dim=1,
        ).to(device)
        bg = None
    elif model_kind == "block_fusion_mlp":
        assert block_groups is not None
        group_sizes = {g: len(idxs) for g, idxs in block_groups.items()}
        model = BlockFusionMLP(group_sizes, hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
        bg = block_groups
    else:
        raise ValueError(model_kind)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    best_val = float("inf")
    best_path = out_dir / f"best_{target_name}_{model_kind}.pt"
    log_path = out_dir / f"log_{target_name}_{model_kind}.jsonl"
    if log_path.exists():
        log_path.unlink()

    patience_left = args.patience

    # For huber_l1, first 75% epochs SmoothL1, last 25% L1.
    switch_epoch = int(args.epochs * args.huber_fraction)

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []

        if model_kind == "mlp_resnet_huber_l1":
            loss_mode = "huber" if epoch <= switch_epoch else "l1"
        else:
            loss_mode = args.loss

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            if bg is None:
                pred = model(xb).view(-1)
            else:
                group_inputs = {g: xb[:, idxs].to(device, non_blocking=True) for g, idxs in bg.items() if len(idxs) > 0}
                pred = model(group_inputs).view(-1)

            if loss_mode == "mse":
                loss = F.mse_loss(pred, yb)
            elif loss_mode == "l1":
                loss = F.l1_loss(pred, yb)
            elif loss_mode == "huber":
                loss = F.smooth_l1_loss(pred, yb, beta=args.huber_beta)
            else:
                raise ValueError(loss_mode)

            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        sched.step()
        val_mae, val_rmse, val_r2 = eval_single(model, val_loader, y_mean, y_std, device, block_groups=bg)

        row = {
            "epoch": epoch,
            "target": target_name,
            "model": model_kind,
            "loss_mode": loss_mode,
            "train_loss": float(np.mean(losses)),
            "val_mae": val_mae,
            "val_rmse": val_rmse,
            "val_r2": val_r2,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        print(f"[{target_name}][{model_kind}] epoch {epoch:03d}/{args.epochs} loss={row['train_loss']:.5f} mode={loss_mode} val_mae={val_mae:.6f} val_r2={val_r2:.4f}")

        if val_mae < best_val - 1e-8:
            best_val = val_mae
            torch.save({"model_state": model.state_dict()}, best_path)
            patience_left = args.patience
        else:
            patience_left -= 1

        if args.patience > 0 and patience_left <= 0:
            print(f"[early-stop] {target_name}/{model_kind} epoch={epoch}")
            break

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    test_mae, test_rmse, test_r2, pred, true = eval_single(
        model, test_loader, y_mean, y_std, device, block_groups=bg, return_arrays=True
    )

    pd.DataFrame({
        "target": true,
        "pred": pred,
        "abs_error": np.abs(pred - true),
    }).to_csv(out_dir / f"predictions_{target_name}_{model_kind}.csv", index=False)

    return {
        "target": target_name,
        "model": model_kind,
        "n": int(len(y)),
        "n_features": int(X.shape[1]),
        "n_train": int(len(split.train_idx)),
        "n_val": int(len(split.val_idx)),
        "n_test": int(len(split.test_idx)),
        "epochs_requested": int(args.epochs),
        "best_val_mae": float(best_val),
        "test_mae": float(test_mae),
        "test_rmse": float(test_rmse),
        "test_r2": float(test_r2),
        "hidden_dim": int(args.hidden_dim),
        "depth": int(args.depth),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "dropout": float(args.dropout),
    }


def train_multitask(X, Y, target_names: list[str], split: SplitData, args, out_dir: Path):
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    pin = str(device).startswith("cuda")

    Xn, x_mean, x_std = standardize_from_train(X, split.train_idx)

    y_means = np.nanmean(Y[split.train_idx], axis=0).astype(np.float32)
    y_stds = (np.nanstd(Y[split.train_idx], axis=0) + 1e-12).astype(np.float32)
    Yn = ((Y - y_means.reshape(1, -1)) / y_stds.reshape(1, -1)).astype(np.float32)

    train_loader, val_loader, test_loader = make_loaders_multi(Xn, Yn, split, args.batch_size, args.workers, pin)

    model = TabularResNet(
        n_features=X.shape[1],
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        dropout=args.dropout,
        out_dim=Y.shape[1],
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    best_val = float("inf")
    best_path = out_dir / "best_multitask_resnet.pt"
    log_path = out_dir / "log_multitask_resnet.jsonl"
    if log_path.exists():
        log_path.unlink()

    patience_left = args.patience

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            pred = model(xb)

            if args.multitask_loss == "mse":
                loss = F.mse_loss(pred, yb)
            elif args.multitask_loss == "huber":
                loss = F.smooth_l1_loss(pred, yb, beta=args.huber_beta)
            elif args.multitask_loss == "l1":
                loss = F.l1_loss(pred, yb)
            else:
                raise ValueError(args.multitask_loss)

            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        sched.step()

        val_maes, val_rmses, val_r2s = eval_multi(model, val_loader, y_means, y_stds, device)
        val_score = float(np.mean(val_maes))

        row = {
            "epoch": epoch,
            "model": "multitask_resnet",
            "train_loss": float(np.mean(losses)),
            "val_mae_mean": val_score,
        }
        for i, t in enumerate(target_names):
            row[f"{t}_val_mae"] = float(val_maes[i])
            row[f"{t}_val_r2"] = float(val_r2s[i])
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        print(f"[multitask_resnet] epoch {epoch:03d}/{args.epochs} loss={row['train_loss']:.5f} val_mae_mean={val_score:.6f}")

        if val_score < best_val - 1e-8:
            best_val = val_score
            torch.save({"model_state": model.state_dict()}, best_path)
            patience_left = args.patience
        else:
            patience_left -= 1

        if args.patience > 0 and patience_left <= 0:
            print(f"[early-stop] multitask_resnet epoch={epoch}")
            break

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    test_maes, test_rmses, test_r2s, pred, true = eval_multi(
        model, test_loader, y_means, y_stds, device, return_arrays=True
    )

    rows = []
    for i, t in enumerate(target_names):
        pd.DataFrame({
            "target": true[:, i],
            "pred": pred[:, i],
            "abs_error": np.abs(pred[:, i] - true[:, i]),
        }).to_csv(out_dir / f"predictions_{t}_multitask_resnet.csv", index=False)

        rows.append({
            "target": t,
            "model": "multitask_resnet",
            "n": int(len(Y)),
            "n_features": int(X.shape[1]),
            "n_train": int(len(split.train_idx)),
            "n_val": int(len(split.val_idx)),
            "n_test": int(len(split.test_idx)),
            "epochs_requested": int(args.epochs),
            "best_val_mae": float(best_val),
            "test_mae": float(test_maes[i]),
            "test_rmse": float(test_rmses[i]),
            "test_r2": float(test_r2s[i]),
            "hidden_dim": int(args.hidden_dim),
            "depth": int(args.depth),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "dropout": float(args.dropout),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="./qm9_force_basin_advanced_tabular_out")
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    ap.add_argument("--models", default="mlp_resnet,mlp_resnet_huber_l1,block_fusion_mlp,multitask_resnet")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--random-sample", action="store_true")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--hidden-dim", type=int, default=768)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--dropout", type=float, default=0.08)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--loss", default="mse", choices=["mse", "huber", "l1"])
    ap.add_argument("--multitask-loss", default="huber", choices=["mse", "huber", "l1"])
    ap.add_argument("--huber-beta", type=float, default=0.35)
    ap.add_argument("--huber-fraction", type=float, default=0.75)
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
    Xdf = Xdf.fillna(Xdf.median(numeric_only=True)).fillna(0.0)
    X = Xdf.to_numpy(dtype=np.float32)

    Y = np.stack([
        pd.to_numeric(df[t], errors="coerce").to_numpy(dtype=np.float32)
        for t in targets
    ], axis=1)

    mask = np.isfinite(Y).all(axis=1) & np.isfinite(X).all(axis=1)
    X = X[mask]
    Y = Y[mask]
    print("[usable rows]", len(X))

    split = split_indices(len(X), seed=args.seed)

    # Build block groups after feature ordering.
    group_idx_raw = assign_feature_groups(features)
    block_groups = {g: idxs for g, idxs in group_idx_raw.items() if len(idxs) > 0}

    rows = []
    score_path = out_dir / "qm9_force_basin_advanced_tabular_scores.csv"

    single_models = [m for m in models if m != "multitask_resnet"]
    for j, target in enumerate(targets):
        y = Y[:, j]
        for m in single_models:
            row = train_single_model(
                X=X,
                y=y,
                target_name=target,
                model_kind=m,
                split=split,
                args=args,
                out_dir=out_dir,
                features=features,
                block_groups=block_groups if m == "block_fusion_mlp" else None,
            )
            rows.append(row)
            pd.DataFrame(rows).to_csv(score_path, index=False)

    if "multitask_resnet" in models:
        mt_rows = train_multitask(X, Y, targets, split, args, out_dir)
        rows.extend(mt_rows)
        pd.DataFrame(rows).to_csv(score_path, index=False)

    scores = pd.DataFrame(rows)
    scores.to_csv(score_path, index=False)

    meta = {
        "input_csv": args.csv,
        "out": str(out_dir),
        "n_rows": int(len(X)),
        "n_features": int(len(features)),
        "targets": targets,
        "models": models,
        "features": features,
        "block_groups": {k: [features[i] for i in v] for k, v in block_groups.items()},
    }
    (out_dir / "advanced_tabular_run_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== DONE ===")
    print("Scores:", score_path)
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
