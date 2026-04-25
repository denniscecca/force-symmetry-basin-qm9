#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QM9 Force / Symmetry / Basin Base Builder

Pure analyzer, no neural network.

It builds a reusable dataset over QM9 with:
- molecular force-line proxies
- local symmetry / isotropy basis
- basin-regime projections:
    1/phi, phi, phi^2, pi/e, e/pi, sqrt2, sqrt3, 2
- triplet angle statistics
- target columns from QM9

Outputs:
  qm9_force_basin_molecule_summary.csv
  qm9_force_basin_edge_sample.csv      optional sampled edges
  qm9_force_basin_atom_sample.csv      optional sampled atoms
  qm9_force_basin_run_summary.json

Recommended full run:
  python3 qm9_force_basin_symmetry_probe.py \
    --root ./qm9_data \
    --out ./qm9_force_basin_full \
    --max-mols 0 \
    --edge-sample-per-mol 0 \
    --atom-sample-per-mol 0

Quick debug:
  python3 qm9_force_basin_symmetry_probe.py \
    --root ./qm9_data \
    --out ./qm9_force_basin_debug_1000 \
    --max-mols 1000 \
    --edge-sample-per-mol 6 \
    --atom-sample-per-mol 6
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

from torch_geometric.datasets import QM9


TARGET_NAMES = [
    "mu", "alpha", "homo", "lumo", "gap", "r2", "zpve",
    "U0", "U", "H", "G", "Cv", "U0_atom", "U_atom",
    "H_atom", "G_atom", "A", "B", "C"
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

# Simple atomic tables for QM9 atom types H,C,N,O,F.
# Values are lightweight physical proxies, not quantum chemistry claims.
ELECTRONEGATIVITY = {
    1: 2.20,  # H
    6: 2.55,  # C
    7: 3.04,  # N
    8: 3.44,  # O
    9: 3.98,  # F
}

COVALENT_RADIUS = {
    1: 0.31,
    6: 0.76,
    7: 0.71,
    8: 0.66,
    9: 0.57,
}

ATOMIC_MASS = {
    1: 1.008,
    6: 12.011,
    7: 14.007,
    8: 15.999,
    9: 18.998,
}

ATOMREF_TYPES = [1, 6, 7, 8, 9]


def safe_entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    p = p[np.isfinite(p) & (p > 0)]
    if len(p) == 0:
        return 0.0
    p = p / (p.sum() + 1e-12)
    return float(-(p * np.log(p + 1e-12)).sum())


def norm_entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    p = p[np.isfinite(p) & (p > 0)]
    if len(p) <= 1:
        return 0.0
    return safe_entropy(p) / math.log(len(p))


def weighted_stats(x, w=None):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {
            "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0,
            "q25": 0.0, "q50": 0.0, "q75": 0.0
        }
    if w is None:
        return {
            "mean": float(np.mean(x)),
            "std": float(np.std(x)),
            "min": float(np.min(x)),
            "max": float(np.max(x)),
            "q25": float(np.quantile(x, 0.25)),
            "q50": float(np.quantile(x, 0.50)),
            "q75": float(np.quantile(x, 0.75)),
        }
    w = np.asarray(w, dtype=np.float64)
    w = w[:len(x)]
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    if w.sum() <= 1e-12:
        return weighted_stats(x, None)
    mu = float(np.sum(w * x) / (np.sum(w) + 1e-12))
    var = float(np.sum(w * (x - mu) ** 2) / (np.sum(w) + 1e-12))
    return {
        "mean": mu,
        "std": math.sqrt(max(0.0, var)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "q25": float(np.quantile(x, 0.25)),
        "q50": float(np.quantile(x, 0.50)),
        "q75": float(np.quantile(x, 0.75)),
    }


def basin_scores(ratios: np.ndarray, sigma: float = 0.33):
    """
    ratios: [N] positive values
    returns scores [N, B] and basin names.
    """
    names = list(BASINS.keys())
    const = np.array([BASINS[n] for n in names], dtype=np.float64)
    r = np.asarray(ratios, dtype=np.float64).reshape(-1, 1)
    r = np.nan_to_num(r, nan=1.0, posinf=1.0, neginf=1.0)
    r = np.clip(r, 1e-8, 1e8)
    log_err = np.log(r / const.reshape(1, -1))
    scores = np.exp(-(log_err ** 2) / (sigma ** 2))
    scores = scores / (scores.sum(axis=1, keepdims=True) + 1e-12)
    return names, scores


def add_stat_prefix(row, prefix, values, weights=None):
    st = weighted_stats(values, weights)
    for k, v in st.items():
        row[f"{prefix}_{k}"] = v


def top_basin_summary(scores: np.ndarray):
    """
    scores: [N, B]
    """
    names = list(BASINS.keys())
    if scores.size == 0:
        out = {
            "basin_lock": 0.0,
            "basin_entropy": 0.0,
            "dominant_basin": "none",
            "dominant_basin_index": -1,
        }
        for n in names:
            out[f"basin_frac_{n}"] = 0.0
            out[f"basin_score_{n}"] = 0.0
        return out

    P = np.mean(scores, axis=0)
    P = P / (P.sum() + 1e-12)
    dom = int(np.argmax(P))
    out = {
        "basin_lock": float(np.max(P)),
        "basin_entropy": float(norm_entropy(P)),
        "dominant_basin": names[dom],
        "dominant_basin_index": dom,
    }
    labels = np.argmax(scores, axis=1)
    for i, n in enumerate(names):
        out[f"basin_frac_{n}"] = float(np.mean(labels == i))
        out[f"basin_score_{n}"] = float(P[i])
    return out


def compute_angle(a, b, c):
    """
    angle a-b-c in radians, b is center.
    """
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-12 or n2 < 1e-12:
        return np.nan
    cosv = float(np.dot(v1, v2) / (n1 * n2))
    cosv = max(-1.0, min(1.0, cosv))
    return math.acos(cosv)


def undirected_edges(edge_index):
    """
    PyG QM9 edge_index is generally directed. Collapse to undirected unique pairs.
    """
    e = np.asarray(edge_index, dtype=np.int64)
    pairs = set()
    for a, b in zip(e[0], e[1]):
        if a == b:
            continue
        i, j = (int(a), int(b))
        if i > j:
            i, j = j, i
        pairs.add((i, j))
    return sorted(pairs)


def analyze_molecule(data, mol_id: int, sigma: float = 0.33,
                     edge_sample_per_mol: int = 0,
                     atom_sample_per_mol: int = 0,
                     triplet_sample_limit: int = 0):
    z = data.z.cpu().numpy().astype(int)
    pos = data.pos.cpu().numpy().astype(np.float64)
    y = data.y.view(-1).cpu().numpy().astype(np.float64)

    n = len(z)
    pairs = undirected_edges(data.edge_index.cpu().numpy())

    row = {
        "mol_id": mol_id,
        "n_atoms": int(n),
        "n_edges_undirected": int(len(pairs)),
    }

    # Targets.
    for i, name in enumerate(TARGET_NAMES):
        if i < len(y):
            row[f"target_{i}_{name}"] = float(y[i])

    # Atom composition and simple chemistry.
    for atom_z in ATOMREF_TYPES:
        row[f"count_Z{atom_z}"] = int(np.sum(z == atom_z))
        row[f"frac_Z{atom_z}"] = float(np.mean(z == atom_z)) if n else 0.0

    masses = np.array([ATOMIC_MASS.get(int(zi), float(zi)) for zi in z], dtype=np.float64)
    en = np.array([ELECTRONEGATIVITY.get(int(zi), 0.0) for zi in z], dtype=np.float64)
    cr = np.array([COVALENT_RADIUS.get(int(zi), 0.0) for zi in z], dtype=np.float64)

    row["z_sum"] = float(np.sum(z))
    row["z_mean"] = float(np.mean(z)) if n else 0.0
    row["z_std"] = float(np.std(z)) if n else 0.0
    row["mass_sum"] = float(np.sum(masses))
    row["electronegativity_mean"] = float(np.mean(en)) if n else 0.0
    row["electronegativity_std"] = float(np.std(en)) if n else 0.0
    row["covalent_radius_mean"] = float(np.mean(cr)) if n else 0.0
    row["covalent_radius_std"] = float(np.std(cr)) if n else 0.0
    row["hetero_frac"] = float(np.mean(~np.isin(z, [1, 6]))) if n else 0.0
    row["heavy_frac"] = float(np.mean(z > 1)) if n else 0.0

    # Centering and covariance geometry.
    center_geom = pos.mean(axis=0)
    center_mass = np.sum(pos * masses[:, None], axis=0) / (masses.sum() + 1e-12)
    r_geom = np.linalg.norm(pos - center_geom[None, :], axis=1)
    r_mass = np.linalg.norm(pos - center_mass[None, :], axis=1)
    add_stat_prefix(row, "rad_geom", r_geom)
    add_stat_prefix(row, "rad_mass", r_mass)

    X = pos - center_geom[None, :]
    cov = (X.T @ X) / max(1, n)
    eig_cov = np.linalg.eigvalsh(cov)
    eig_cov = np.sort(np.clip(eig_cov, 0, None))
    row["cov_eig_min"] = float(eig_cov[0])
    row["cov_eig_mid"] = float(eig_cov[1])
    row["cov_eig_max"] = float(eig_cov[2])
    row["cov_anisotropy"] = float((eig_cov[-1] - eig_cov[0]) / (eig_cov[-1] + 1e-12))
    row["cov_planarity"] = float((eig_cov[1] - eig_cov[0]) / (eig_cov[-1] + 1e-12))
    row["cov_linearity"] = float((eig_cov[-1] - eig_cov[1]) / (eig_cov[-1] + 1e-12))
    row["cov_isotropy"] = float(1.0 / (1.0 + np.std(eig_cov) / (np.mean(eig_cov) + 1e-12)))

    # Graph neighbors.
    neigh = defaultdict(list)
    for i, j in pairs:
        neigh[i].append(j)
        neigh[j].append(i)
    degrees = np.array([len(neigh[i]) for i in range(n)], dtype=np.float64)
    add_stat_prefix(row, "degree", degrees)

    # Edge force lines.
    edge_rows = []
    forces = np.zeros((n, 3), dtype=np.float64)

    edge_d, edge_c, edge_force, edge_en_delta, edge_z_ratio = [], [], [], [], []
    edge_r_geom, edge_r_coupling, edge_r_force = [], [], []
    edge_unit_vectors = []

    for i, j in pairs:
        rij = pos[j] - pos[i]
        d = float(np.linalg.norm(rij))
        if d < 1e-12:
            continue
        u = rij / d
        zi, zj = int(z[i]), int(z[j])
        coupling = math.log1p((zi * zj) / (d * d + 1e-12))
        J = coupling * u

        # Opposite action/reaction proxy.
        forces[i] += J
        forces[j] -= J

        edge_d.append(d)
        edge_c.append(coupling)
        edge_force.append(float(np.linalg.norm(J)))
        edge_en_delta.append(abs(ELECTRONEGATIVITY.get(zi, 0.0) - ELECTRONEGATIVITY.get(zj, 0.0)))
        edge_z_ratio.append(max(zi, zj) / max(1, min(zi, zj)))
        edge_unit_vectors.append(u)

    edge_d = np.asarray(edge_d, dtype=np.float64)
    edge_c = np.asarray(edge_c, dtype=np.float64)
    edge_force = np.asarray(edge_force, dtype=np.float64)
    edge_en_delta = np.asarray(edge_en_delta, dtype=np.float64)
    edge_z_ratio = np.asarray(edge_z_ratio, dtype=np.float64)

    mean_d = float(np.mean(edge_d)) if len(edge_d) else 1.0
    mean_c = float(np.mean(edge_c)) if len(edge_c) else 1.0
    mean_f = float(np.mean(edge_force)) if len(edge_force) else 1.0

    if len(edge_d):
        edge_r_geom = edge_d / (mean_d + 1e-12)
        edge_r_coupling = edge_c / (mean_c + 1e-12)
        edge_r_force = edge_force / (mean_f + 1e-12)

    add_stat_prefix(row, "edge_distance", edge_d)
    add_stat_prefix(row, "edge_coupling", edge_c)
    add_stat_prefix(row, "edge_force", edge_force)
    add_stat_prefix(row, "edge_en_delta", edge_en_delta)
    add_stat_prefix(row, "edge_z_ratio", edge_z_ratio)

    # Edge basin summaries by ratio type.
    for label, ratios in [
        ("geom", edge_r_geom),
        ("coupling", edge_r_coupling),
        ("force", edge_r_force),
        ("z_ratio", edge_z_ratio),
    ]:
        names, scores = basin_scores(ratios, sigma=sigma)
        bs = top_basin_summary(scores)
        for k, v in bs.items():
            row[f"edge_{label}_{k}"] = v

    # Force field per atom.
    force_norm = np.linalg.norm(forces, axis=1)
    add_stat_prefix(row, "atom_force_norm", force_norm)
    row["force_total_norm"] = float(np.linalg.norm(forces.sum(axis=0)))
    row["force_balance"] = float(1.0 / (1.0 + row["force_total_norm"]))
    row["force_anisotropy"] = float(np.std(force_norm) / (np.mean(force_norm) + 1e-12)) if n else 0.0

    # Dipole-like proxy from electronegativity deviations.
    q_proxy = en - (np.mean(en) if n else 0.0)
    dip = np.sum(q_proxy[:, None] * (pos - center_geom[None, :]), axis=0)
    row["dipole_proxy_norm"] = float(np.linalg.norm(dip))
    row["charge_proxy_abs_sum"] = float(np.sum(np.abs(q_proxy)))
    # Polarizability-like spread proxy.
    atom_alpha_proxy = np.array([COVALENT_RADIUS.get(int(zi), 0.0) ** 3 for zi in z], dtype=np.float64)
    row["polarizability_proxy"] = float(np.sum(atom_alpha_proxy * (r_geom ** 2)))

    # Local isotropy/symmetry basis at atom level.
    atom_isotropy, atom_anisotropy, atom_linearity, atom_planarity = [], [], [], []
    atom_rows = []

    for i in range(n):
        ns = neigh[i]
        if len(ns) == 0:
            iso = 0.0
            ani = 0.0
            lin = 0.0
            pla = 0.0
        else:
            M = np.zeros((3, 3), dtype=np.float64)
            for j in ns:
                rij = pos[j] - pos[i]
                d = np.linalg.norm(rij)
                if d < 1e-12:
                    continue
                u = rij / d
                w = math.log1p((int(z[i]) * int(z[j])) / (d * d + 1e-12))
                M += w * np.outer(u, u)
            ev = np.linalg.eigvalsh(M)
            ev = np.sort(np.clip(ev, 0, None))
            mean_ev = float(np.mean(ev))
            iso = float(1.0 / (1.0 + np.std(ev) / (mean_ev + 1e-12)))
            ani = float((ev[-1] - ev[0]) / (ev[-1] + 1e-12))
            lin = float((ev[-1] - ev[1]) / (ev[-1] + 1e-12))
            pla = float((ev[1] - ev[0]) / (ev[-1] + 1e-12))

        atom_isotropy.append(iso)
        atom_anisotropy.append(ani)
        atom_linearity.append(lin)
        atom_planarity.append(pla)

        if atom_sample_per_mol and len(atom_rows) < atom_sample_per_mol:
            atom_rows.append({
                "mol_id": mol_id,
                "atom_idx": i,
                "Z": int(z[i]),
                "degree": int(degrees[i]),
                "force_norm": float(force_norm[i]) if i < len(force_norm) else 0.0,
                "isotropy": iso,
                "anisotropy": ani,
                "linearity": lin,
                "planarity": pla,
                "x": float(pos[i, 0]),
                "y": float(pos[i, 1]),
                "zcoord": float(pos[i, 2]),
            })

    atom_isotropy = np.asarray(atom_isotropy, dtype=np.float64)
    atom_anisotropy = np.asarray(atom_anisotropy, dtype=np.float64)
    atom_linearity = np.asarray(atom_linearity, dtype=np.float64)
    atom_planarity = np.asarray(atom_planarity, dtype=np.float64)

    add_stat_prefix(row, "atom_isotropy", atom_isotropy)
    add_stat_prefix(row, "atom_anisotropy", atom_anisotropy)
    add_stat_prefix(row, "atom_linearity", atom_linearity)
    add_stat_prefix(row, "atom_planarity", atom_planarity)

    # Triplet angles around central atoms.
    angles = []
    angle_center_Z = []
    for j in range(n):
        ns = neigh[j]
        if len(ns) < 2:
            continue
        count_for_center = 0
        for a_idx in range(len(ns)):
            for b_idx in range(a_idx + 1, len(ns)):
                i = ns[a_idx]
                k = ns[b_idx]
                ang = compute_angle(pos[i], pos[j], pos[k])
                if np.isfinite(ang):
                    angles.append(ang)
                    angle_center_Z.append(int(z[j]))
                    count_for_center += 1
                    if triplet_sample_limit and len(angles) >= triplet_sample_limit:
                        break
            if triplet_sample_limit and len(angles) >= triplet_sample_limit:
                break
        if triplet_sample_limit and len(angles) >= triplet_sample_limit:
            break

    angles = np.asarray(angles, dtype=np.float64)
    angle_deg = angles * 180.0 / math.pi
    add_stat_prefix(row, "angle_deg", angle_deg)

    if len(angle_deg):
        row["angle_residual_tetra_109_mean"] = float(np.mean(np.abs(angle_deg - 109.471)))
        row["angle_residual_planar_120_mean"] = float(np.mean(np.abs(angle_deg - 120.0)))
        row["angle_residual_linear_180_mean"] = float(np.mean(np.abs(angle_deg - 180.0)))
        row["angle_residual_right_90_mean"] = float(np.mean(np.abs(angle_deg - 90.0)))

        # Ratios to mean angle for basin reading.
        angle_ratio = angle_deg / (np.mean(angle_deg) + 1e-12)
        names, scores = basin_scores(angle_ratio, sigma=sigma)
        bs = top_basin_summary(scores)
        for k, v in bs.items():
            row[f"angle_{k}"] = v
    else:
        row["angle_residual_tetra_109_mean"] = 0.0
        row["angle_residual_planar_120_mean"] = 0.0
        row["angle_residual_linear_180_mean"] = 0.0
        row["angle_residual_right_90_mean"] = 0.0
        bs = top_basin_summary(np.zeros((0, len(BASINS))))
        for k, v in bs.items():
            row[f"angle_{k}"] = v

    # Chiral/oriented proxy from local force field.
    # r · (force x radial covariance direction) style global quantity.
    if n >= 3:
        rvec = pos - center_geom[None, :]
        # Use force cross radial vector; aggregate signed triple with principal axis.
        principal = np.linalg.eigh(cov)[1][:, -1]
        ch_vals = []
        for i in range(n):
            cross = np.cross(rvec[i], forces[i])
            ch_vals.append(float(np.dot(cross, principal)))
        ch_vals = np.asarray(ch_vals)
        row["chiral_proxy_mean"] = float(np.mean(ch_vals))
        row["chiral_proxy_abs_mean"] = float(np.mean(np.abs(ch_vals)))
        row["chiral_proxy_std"] = float(np.std(ch_vals))
    else:
        row["chiral_proxy_mean"] = 0.0
        row["chiral_proxy_abs_mean"] = 0.0
        row["chiral_proxy_std"] = 0.0

    # Overall molecule classes.
    row["symmetry_isotropic_score"] = float(row["atom_isotropy_mean"] * row["cov_isotropy"])
    row["symmetry_anisotropic_score"] = float(0.5 * row["atom_anisotropy_mean"] + 0.5 * row["cov_anisotropy"])
    row["regime_basin_lock_mean"] = float(np.mean([
        row.get("edge_geom_basin_lock", 0.0),
        row.get("edge_coupling_basin_lock", 0.0),
        row.get("edge_force_basin_lock", 0.0),
        row.get("angle_basin_lock", 0.0),
    ]))
    row["regime_basin_entropy_mean"] = float(np.mean([
        row.get("edge_geom_basin_entropy", 0.0),
        row.get("edge_coupling_basin_entropy", 0.0),
        row.get("edge_force_basin_entropy", 0.0),
        row.get("angle_basin_entropy", 0.0),
    ]))

    # Optional edge sample for visualization/debugging.
    if edge_sample_per_mol and len(edge_d):
        # Use strongest force edges.
        sorted_edge_indices = np.argsort(-edge_force)[:edge_sample_per_mol]
        valid_pairs = []
        idx = 0
        for i, j in pairs:
            rij = pos[j] - pos[i]
            d = float(np.linalg.norm(rij))
            if d < 1e-12:
                continue
            if idx in set(sorted_edge_indices):
                # Basin top by force ratio for this edge.
                _, sc = basin_scores(np.array([edge_force[idx] / (mean_f + 1e-12)]), sigma=sigma)
                top = int(np.argmax(sc[0]))
                valid_pairs.append({
                    "mol_id": mol_id,
                    "edge_rank_by_force": int(np.where(sorted_edge_indices == idx)[0][0]) if idx in sorted_edge_indices else -1,
                    "i": int(i), "j": int(j),
                    "Zi": int(z[i]), "Zj": int(z[j]),
                    "distance": float(edge_d[idx]),
                    "coupling": float(edge_c[idx]),
                    "force_norm": float(edge_force[idx]),
                    "force_ratio": float(edge_force[idx] / (mean_f + 1e-12)),
                    "basin_top": list(BASINS.keys())[top],
                    "basin_top_score": float(sc[0, top]),
                    "xi": float(pos[i, 0]), "yi": float(pos[i, 1]), "zi_coord": float(pos[i, 2]),
                    "xj": float(pos[j, 0]), "yj": float(pos[j, 1]), "zj_coord": float(pos[j, 2]),
                })
            idx += 1
        edge_rows = valid_pairs

    return row, edge_rows, atom_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./qm9_data")
    ap.add_argument("--out", default="./qm9_force_basin_out")
    ap.add_argument("--max-mols", type=int, default=0, help="0 = full QM9")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=0.33, help="basin score width in log-space")
    ap.add_argument("--edge-sample-per-mol", type=int, default=0,
                    help="save top-K force edges per molecule; 0 disables")
    ap.add_argument("--atom-sample-per-mol", type=int, default=0,
                    help="save first/top atom rows per molecule; 0 disables")
    ap.add_argument("--triplet-sample-limit", type=int, default=0,
                    help="optional max triplets per molecule for speed; 0 = all")
    ap.add_argument("--flush-every", type=int, default=5000)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary_path = out / "qm9_force_basin_molecule_summary.csv"
    edge_path = out / "qm9_force_basin_edge_sample.csv"
    atom_path = out / "qm9_force_basin_atom_sample.csv"

    print("[load] QM9...")
    dataset = QM9(root=args.root)

    total = len(dataset)
    end = total if args.max_mols == 0 else min(total, args.start + args.max_mols)
    indices = list(range(args.start, end))
    print(f"[data] total={total} range={args.start}:{end} n={len(indices)}")

    done = set()
    write_header = True

    if args.resume and summary_path.exists():
        try:
            prev_ids = pd.read_csv(summary_path, usecols=["mol_id"])["mol_id"].astype(int).tolist()
            done = set(prev_ids)
            write_header = False
            print(f"[resume] found {len(done)} completed molecule rows")
        except Exception as e:
            print("[resume] could not read previous summary:", e)

    rows = []
    edge_rows_all = []
    atom_rows_all = []

    processed = 0
    errors = 0

    for idx in indices:
        if idx in done:
            continue
        try:
            row, edge_rows, atom_rows = analyze_molecule(
                dataset[idx],
                mol_id=idx,
                sigma=args.sigma,
                edge_sample_per_mol=args.edge_sample_per_mol,
                atom_sample_per_mol=args.atom_sample_per_mol,
                triplet_sample_limit=args.triplet_sample_limit,
            )
            rows.append(row)
            edge_rows_all.extend(edge_rows)
            atom_rows_all.extend(atom_rows)
            processed += 1
        except Exception as e:
            print(f"[error] mol_id={idx}: {e}")
            errors += 1

        if processed % args.flush_every == 0 and rows:
            pd.DataFrame(rows).to_csv(
                summary_path,
                mode="a" if summary_path.exists() else "w",
                header=not summary_path.exists(),
                index=False,
            )
            rows.clear()

            if edge_rows_all:
                pd.DataFrame(edge_rows_all).to_csv(
                    edge_path,
                    mode="a" if edge_path.exists() else "w",
                    header=not edge_path.exists(),
                    index=False,
                )
                edge_rows_all.clear()

            if atom_rows_all:
                pd.DataFrame(atom_rows_all).to_csv(
                    atom_path,
                    mode="a" if atom_path.exists() else "w",
                    header=not atom_path.exists(),
                    index=False,
                )
                atom_rows_all.clear()

            print(f"[flush] processed={processed} current_mol={idx} errors={errors}")

    if rows:
        pd.DataFrame(rows).to_csv(
            summary_path,
            mode="a" if summary_path.exists() else "w",
            header=not summary_path.exists(),
            index=False,
        )

    if edge_rows_all:
        pd.DataFrame(edge_rows_all).to_csv(
            edge_path,
            mode="a" if edge_path.exists() else "w",
            header=not edge_path.exists(),
            index=False,
        )

    if atom_rows_all:
        pd.DataFrame(atom_rows_all).to_csv(
            atom_path,
            mode="a" if atom_path.exists() else "w",
            header=not atom_path.exists(),
            index=False,
        )

    run_summary = {
        "root": args.root,
        "out": str(out),
        "total_qm9": total,
        "start": args.start,
        "end": end,
        "processed_new": processed,
        "errors": errors,
        "sigma": args.sigma,
        "basins": BASINS,
        "summary_csv": str(summary_path),
        "edge_sample_csv": str(edge_path) if edge_path.exists() else None,
        "atom_sample_csv": str(atom_path) if atom_path.exists() else None,
    }

    (out / "qm9_force_basin_run_summary.json").write_text(
        json.dumps(run_summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== DONE ===")
    print("Summary:", summary_path)
    if edge_path.exists():
        print("Edge sample:", edge_path)
    if atom_path.exists():
        print("Atom sample:", atom_path)
    print("Run summary:", out / "qm9_force_basin_run_summary.json")


if __name__ == "__main__":
    main()
