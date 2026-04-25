# Force–Symmetry–Basin QM9

Interpretable molecular geometry descriptors for QM9.

This repository contains a reproducible pipeline that converts QM9 molecules into a **force–symmetry–basin** feature representation. The goal is not to replace quantum chemistry or state-of-the-art equivariant GNNs, but to provide an interpretable geometric layer for molecular analysis.

The method treats a molecule as a discretized 3D graph:

- atoms = nodes
- molecular relations = edges
- optimized QM9 coordinates = geometric support
- atomic numbers = local chemical identity

From this structure the scripts derive:

- force-like coupling proxies
- local force-line descriptors
- local isotropy / anisotropy / planarity / linearity
- angular triplet descriptors
- ratio-basin projections over selected geometric centroids
- molecule-level CSV features usable with classical ML or neural models

The current full-QM9 experiment shows that the derived representation is strongly predictive while remaining interpretable.

---

## Main results

On full QM9, using the derived force–symmetry–basin CSV:

| Model | Gap R² | Gap MAE | LUMO R² | LUMO MAE | μ R² | μ MAE | α R² | α MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.9409 | 0.2154 | 0.9592 | 0.1728 | 0.7422 | 0.5157 | 0.9861 | 0.6070 |
| MLP | 0.9755 | 0.1429 | 0.9857 | 0.1068 | 0.8253 | 0.4383 | 0.9951 | 0.3789 |
| CNN1D | 0.9426 | 0.2189 | 0.9639 | 0.1699 | 0.7262 | 0.5617 | 0.9917 | 0.5074 |

These are not claimed as state-of-the-art QM9 benchmark numbers. They show that the proposed interpretable descriptor layer captures meaningful molecular structure.

---

## Concept

For each molecular edge \(i,j\):

\[
d_{ij} = \|r_j-r_i\|
\]

\[
\hat u_{ij} = \frac{r_j-r_i}{d_{ij}+\varepsilon}
\]

\[
C_{ij} = \log\left(1+\frac{Z_iZ_j}{d_{ij}^2+\varepsilon}\right)
\]

\[
J_{ij} = C_{ij}\hat u_{ij}
\]

where:

- \(d_{ij}\) is the interatomic distance
- \(Z_i,Z_j\) are atomic numbers
- \(C_{ij}\) is a force-like coupling proxy
- \(J_{ij}\) is a directed force-line proxy

The local symmetry tensor around atom \(i\) is:

\[
M_i = \sum_{j\in\mathcal N(i)} w_{ij}\hat u_{ij}\hat u_{ij}^{T}
\]

Its eigenvalues are used to derive isotropy, anisotropy, linearity, and planarity.

For ratio-basin analysis, local ratios are projected onto:

\[
\mathcal C =
\left\{
\frac{1}{\phi},
\phi,
\phi^2,
\frac{\pi}{e},
\frac{e}{\pi},
\sqrt2,
\sqrt3,
2
\right\}
\]

using log-space soft scores:

\[
S_c(R)=\exp\left(-\frac{\log^2(R/c)}{\sigma^2}\right)
\]

The constants are not treated as molecular laws. They are used as role-dependent centroids in ratio space.

---

## Repository structure

Recommended layout:

```text
force-symmetry-basin-qm9/
├── README.md
├── requirements.txt
├── scripts/
│   ├── qm9_force_basin_symmetry_probe.py
│   ├── qm9_force_basin_analyze.py
│   ├── qm9_force_basin_neural_probe.py
│   ├── qm9_force_basin_global_fusion_probe.py
│   └── qm9_force_basin_advanced_tabular_probe.py
├── paper/
│   └── force_symmetry_basin_qm9_paper.tex
├── results/
│   ├── ml_probe_scores.csv
│   ├── feature_family_summary.csv
│   └── top_correlations_target_4_gap.csv
└── data/
    └── optional generated CSV files
```

Large generated QM9 feature CSVs should usually not be committed directly unless they are small examples.

---

## Installation

Create a Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch and PyTorch Geometric installation can depend on CUDA version. If the install fails, use the official PyTorch and PyG installation selectors.

For CPU-only use, the scripts still work, but the neural training scripts will be slower.

---

## Step 1 — Build the force–symmetry–basin dataset

Run the main descriptor builder:

```bash
python3 scripts/qm9_force_basin_symmetry_probe.py \
  --root ./qm9_data \
  --out ./outputs/qm9_force_basin_full \
  --max-mols 0 \
  --edge-sample-per-mol 0 \
  --atom-sample-per-mol 0
```

Main output:

```text
outputs/qm9_force_basin_full/qm9_force_basin_molecule_summary.csv
```

This CSV contains one row per molecule and the derived force, symmetry, angle, basin, and chemical descriptors.

---

## Parallel full-QM9 generation

For faster CPU processing, split QM9 into chunks and merge later.

Example with 4 processes:

```bash
mkdir -p outputs/qm9_force_basin_parts

python3 scripts/qm9_force_basin_symmetry_probe.py \
  --root ./qm9_data \
  --out ./outputs/qm9_force_basin_parts/part_0 \
  --start 0 \
  --max-mols 33000 > part_0.log 2>&1 &

python3 scripts/qm9_force_basin_symmetry_probe.py \
  --root ./qm9_data \
  --out ./outputs/qm9_force_basin_parts/part_1 \
  --start 33000 \
  --max-mols 33000 > part_1.log 2>&1 &

python3 scripts/qm9_force_basin_symmetry_probe.py \
  --root ./qm9_data \
  --out ./outputs/qm9_force_basin_parts/part_2 \
  --start 66000 \
  --max-mols 33000 > part_2.log 2>&1 &

python3 scripts/qm9_force_basin_symmetry_probe.py \
  --root ./qm9_data \
  --out ./outputs/qm9_force_basin_parts/part_3 \
  --start 99000 \
  --max-mols 40000 > part_3.log 2>&1 &
```

Merge:

```bash
python3 - <<'PY'
from pathlib import Path
import pandas as pd

base = Path("./outputs/qm9_force_basin_parts")
parts = sorted(base.glob("part_*/qm9_force_basin_molecule_summary.csv"))

dfs = []
for p in parts:
    print("[read]", p)
    dfs.append(pd.read_csv(p))

df = pd.concat(dfs, ignore_index=True)
df = df.sort_values("mol_id").drop_duplicates("mol_id")

out = Path("./outputs/qm9_force_basin_full_merged")
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "qm9_force_basin_molecule_summary.csv", index=False)

print("merged rows:", len(df))
print("saved:", out / "qm9_force_basin_molecule_summary.csv")
PY
```

---

## Step 2 — Classical ML analysis

Run correlation, feature-family, basin, Random Forest, and Ridge analysis:

```bash
python3 scripts/qm9_force_basin_analyze.py \
  --csv ./outputs/qm9_force_basin_full_merged/qm9_force_basin_molecule_summary.csv \
  --out ./outputs/qm9_force_basin_analysis_full \
  --max-rows 0 \
  --targets target_4_gap,target_3_lumo,target_0_mu,target_1_alpha
```

Important outputs:

```text
ml_probe_scores.csv
feature_family_summary.csv
all_feature_target_correlations.csv
top_correlations_target_4_gap.csv
top_correlations_target_3_lumo.csv
top_correlations_target_0_mu.csv
top_correlations_target_1_alpha.csv
basin_quantile_summary.csv
```

---

## Step 3 — Neural probe

Run MLP and CNN1D on the derived CSV:

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/qm9_force_basin_neural_probe.py \
  --csv ./outputs/qm9_force_basin_full_merged/qm9_force_basin_molecule_summary.csv \
  --out ./outputs/qm9_force_basin_neural_full \
  --targets target_4_gap,target_3_lumo,target_0_mu,target_1_alpha \
  --models mlp,cnn1d \
  --max-rows 0 \
  --epochs 120 \
  --batch-size 1024 \
  --hidden-dim 512 \
  --device cuda
```

Main output:

```text
qm9_force_basin_neural_scores.csv
```

---

## Optional ablations

Global fusion:

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/qm9_force_basin_global_fusion_probe.py \
  --csv ./outputs/qm9_force_basin_full_merged/qm9_force_basin_molecule_summary.csv \
  --out ./outputs/qm9_force_basin_global_fusion_full \
  --max-rows 0 \
  --targets target_4_gap,target_3_lumo,target_0_mu,target_1_alpha \
  --models fusion_concat,fusion_residual,fusion_film \
  --epochs 120 \
  --batch-size 1024 \
  --hidden-dim 512 \
  --device cuda
```

Advanced tabular models:

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/qm9_force_basin_advanced_tabular_probe.py \
  --csv ./outputs/qm9_force_basin_full_merged/qm9_force_basin_molecule_summary.csv \
  --out ./outputs/qm9_force_basin_advanced_full \
  --max-rows 0 \
  --targets target_4_gap,target_3_lumo,target_0_mu,target_1_alpha \
  --models mlp_resnet,mlp_resnet_huber_l1,block_fusion_mlp,multitask_resnet \
  --epochs 160 \
  --batch-size 1024 \
  --hidden-dim 768 \
  --device cuda
```

---

## Interpretation guide

The representation is meant to be read, not only scored.

Typical interpretation observed in the current QM9 runs:

### HOMO–LUMO gap

Lower gap tends to associate with:

- stronger force-like coupling
- stronger edge force norms
- higher heavy-atom fraction
- higher anisotropy
- more complex planarity structure

Higher gap tends to associate with:

- more hydrogen-rich composition
- lower mean coupling
- lower average force intensity
- lighter, less compressed structure

### LUMO

LUMO is strongly influenced by force/coupling and basin descriptors. In the current analysis, \(e/\pi\)-like basin scores appear among informative descriptors.

### Dipole moment

The dipole moment benefits from asymmetry-related descriptors:

- dipole proxy
- force imbalance
- local anisotropy
- heteroatom content
- basin entropy/lock

### Polarizability

Polarizability is strongly linked to:

- molecule size
- radius/covariance shape
- heavy atom content
- force and polarizability proxies

---

## Limitations

This implementation is proxy-based.

The coupling

\[
C_{ij}=\log\left(1+\frac{Z_iZ_j}{d_{ij}^2+\varepsilon}\right)
\]

is not an ab initio molecular force. It is a reproducible, interpretable geometric proxy.

QM9 targets are quantum-chemical computed values, not experimental measurements. Therefore this repository does not estimate the intrinsic error of DFT itself.

The representation aggregates molecule-level descriptors. This gives interpretability and compactness, but loses fine-grained geometric information available to modern 3D equivariant neural networks.

---

## Future work

The same pipeline can be made more physical by replacing or augmenting the current proxies with:

- partial atomic charges
- bond order estimates
- electronic density samples
- DFT grid-derived local fields
- molecular dynamics trajectories
- vibrational normal modes
- experimental IR spectra
- higher-level quantum chemistry references

With time-resolved data, static basin entropy and dispersion could be replaced by dynamic ECR-style observables such as:

\[
\Xi(t)
\]

and

\[
T(t)\propto\frac{d}{dt}E_{\mathrm{disp}}(t)
\]

---

## Citation

If you use this repository, please cite the accompanying paper or preprint when available.

For now, cite as:

```bibtex
@misc{ceccaroli2026forcebasinqm9,
  title={A Force--Symmetry--Basin Representation for Interpretable Molecular Geometry on QM9},
  author={Ceccaroli, Dennis},
  year={2026},
  note={GitHub repository / preprint in preparation}
}
```

---

## License

Choose a license before public release.

Recommended options:

- MIT License for permissive reuse
- Apache-2.0 if you want explicit patent language
- CC BY 4.0 for paper/text only, not code

A practical setup is:

- code: MIT
- paper/text/figures: CC BY 4.0
