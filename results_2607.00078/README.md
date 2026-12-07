# Scan Ensembles and Analysis Reproduction for arXiv:2607.00078

This directory provides the pre-computed reference CSV statistics (`csv/`), archive checksums (`SHA256SUMS.txt`), a standalone download/extraction utility (`download_solutions.py`), and step-by-step instructions to reproduce the post-processing tables and analyses of [arXiv:2607.00078](https://arxiv.org/abs/2607.00078) from the discovered line-bundle ensembles.

---

## 1. Overview of the Four Datasets

Because the raw JSONL solution ensembles total $\sim 6.75\text{ GB}$ uncompressed ($\sim 560\text{ MB}$ compressed), they are distributed as four `.tar.gz` archives attached to the GitHub Releases of this repository (`alexmininno/LB-Explorer`), while all summary CSV tables (`~250 KB`) are committed directly under `results_2607.00078/csv/`.

| Archive / Folder | Runs & Contents | Corresponding Sections & Tables in [arXiv:2607.00078](https://arxiv.org/abs/2607.00078) |
| :--- | :--- | :--- |
| `Sol_Runs` | $54$ baseline RL scans ($4 \leq h^{1,1}(\mathbf{X}_3) \leq 15$, $\|\Gamma\|\in\{2,3,4\}$, $5\text{ seeds}\times 10^7\text{ episodes}$): `54` `raw_cy_*.jsonl` files ($21{,}425{,}129$ pre-candidates) + `54` `exact_raw_cy_*.jsonl` files ($8{,}663{,}563$ `SLSQP` Kähler-cone witnesses). | Sections 5.1, 5.3, and 6; Tables 2, 3, 5, and 6; Appendix B (baseline discovery tables). |
| `Sol_Runs_CP` | $14$ hybrid LB-Explorer + CP-SAT scans at $h^{1,1}(\mathbf{X}_3)=4$ (seeds $42\text{--}46$): `14` `raw_cy_*.jsonl` files ($32{,}127$ unique closed pre-candidates across the $7$ scans with feasible closures) + `7` `exact_raw_cy_*.jsonl` files. | Section 7; Table 7; Appendix B (CP-SAT discovery and spectrum tables). |
| `Sol_Runs_Extra` | $2$ extended scaling runs (`CICY 7300` at $2\times 10^7$ episodes/seed across $5$ seeds; `CICY 6` across $10$ seeds $42\text{--}51$): `2` `raw_cy_*.jsonl` + `2` `exact_raw_cy_*.jsonl` files. | Section 5.1; Appendix B (`CICY 7300` 20M-episode and `CICY 6` 10-seed tables). |
| `Sol_Runs_TL` | $91$ JSONL files across `within_bucket/`, `cross_gamma/`, and `cross_h11/`: $50$ transfer-learning target runs (`raw_src_cy_<Src>_tgt_cy_<Tgt>_h11_<h11>_g_<Gamma>.jsonl`) + $41$ matched from-scratch control runs (`raw_cy_<Tgt>_h11_<h11>_g_<Gamma>.jsonl`). | Section 5.2 (Tables 8–19); Appendix B (`tab:detailed_counts_within_bucket`, `tab:detailed_counts_cross_gamma`, `tab:detailed_counts_cross_h11`). |

### JSONL Format and Naming Conventions

Each line in a `.jsonl` file is a JSON $h^{1,1}(\mathbf{X}_3) \times 5$ integer matrix $\mathbf{K} = (k_a^i)$, where row $i \in \{1,\dots,h^{1,1}(\mathbf{X}_3)\}$ indexes the ambient favorable divisor $J_i$ and column $a \in \{1,\dots,5\}$ indexes the line bundle $L_a = \mathcal{O}_{\mathbf{X}_3}(\mathbf{k}_a)$ satisfying $\sum_{a=1}^5 \mathbf{k}_a = \mathbf{0}$:

- `raw_cy_<CY>_h11_<h11>_g_<Gamma>.jsonl`: deduplicated RL pre-candidates satisfying all learned polynomial constraints ($c_1(V)=0$, tadpole bound, $[-2,2]^5$ matrix-sign proxy, $\text{ind}(V)=-3|\Gamma|$, single-bundle and pairwise index bounds, and non-triviality).
- `raw_src_cy_<Src>_tgt_cy_<Tgt>_h11_<h11>_g_<Gamma>.jsonl` (in `Sol_Runs_TL/`): pre-candidates collected during transfer-learning fine-tuning from source CICY `<Src>` onto target CICY `<Tgt>`.
- `exact_raw_cy_<CY>_h11_<h11>_g_<Gamma>.jsonl`: subset of `raw_cy_*.jsonl` for which `scripts/check_polystability.py` found an explicit interior Kähler-cone root $t^i \geq 10^{-6}$ ($\sum_i t^i = h^{1,1}(\mathbf{X}_3)$) with $\sum_{a=1}^4 (\kappa_{ijk} k_a^i t^j t^k)^2 < 10^{-9}$.

---

## 2. Downloading and Extracting the Solution Archives

Run all commands below from the **repository root** (`LB-Explorer/`) inside the `cy-explorer` Conda environment (`conda activate cy-explorer`).

### Option A: One-Command Automatic Download & Verification

To download all four `.tar.gz` archives from the latest GitHub Release, verify their SHA-256 digests against `results_2607.00078/SHA256SUMS.txt`, and extract them into `results_2607.00078/`:

```bash
python results_2607.00078/download_solutions.py
```

To download only a specific subset (for example, the lightweight `Sol_Runs_CP` archive first for a fast smoke test):

```bash
python results_2607.00078/download_solutions.py --datasets Sol_Runs_CP
```

### Option B: Manual Browser Download

If you download `Sol_Runs.tar.gz`, `Sol_Runs_CP.tar.gz`, `Sol_Runs_Extra.tar.gz`, and `Sol_Runs_TL.tar.gz` manually from the GitHub Releases page into a local folder `<path_to_archives>`, run:

```bash
python results_2607.00078/download_solutions.py --local-archives-dir <path_to_archives>
```

After extraction, the directory layout is:

```text
results_2607.00078/
├── README.md
├── SHA256SUMS.txt
├── download_solutions.py
├── csv/                       # Pre-computed reference CSVs from arXiv:2607.00078
│   ├── Baseline/
│   ├── CP_SAT/
│   ├── Extra/
│   └── Transfer_Learning/
├── Sol_Runs/                  # Extracted from Sol_Runs.tar.gz
├── Sol_Runs_CP/               # Extracted from Sol_Runs_CP.tar.gz
├── Sol_Runs_Extra/            # Extracted from Sol_Runs_Extra.tar.gz
└── Sol_Runs_TL/               # Extracted from Sol_Runs_TL.tar.gz
```

---

## 3. Reproducing the `.csv` Tables and Post-Processing Analyses

### 3.1 Standalone Verification of Learned Polynomial Constraints

`scripts/check_validity_solutions.py` independently checks $c_2(V) \leq c_2(T\mathbf{X}_3)$, the $1{,}560$-ray $[-2,2]^5$ matrix-sign proxy, $\text{ind}(V) = -3|\Gamma|$, $-3|\Gamma| \leq \text{ind}(L_a), \text{ind}(L_a \otimes L_b) \leq 0$, and column/pair non-triviality across every matrix:

```bash
python scripts/check_validity_solutions.py --m_bound 8 --workers 8 --input_dir results_2607.00078/Sol_Runs
python scripts/check_validity_solutions.py --m_bound 8 --workers 8 --input_dir results_2607.00078/Sol_Runs_CP
python scripts/check_validity_solutions.py --m_bound 8 --workers 8 --input_dir results_2607.00078/Sol_Runs_Extra
python scripts/check_validity_solutions.py --m_bound 8 --workers 8 --input_dir results_2607.00078/Sol_Runs_TL
```

### 3.2 Redundancy Reductions $(N, N_{S_5}, N_{G_{\mathbf{X}_3}}, N_{\text{full}})$ and $\Gamma$-Equivariance CSVs

`scripts/check_equivariance.py` canonicalizes every ensemble under line-bundle permutations $S_5$ (`n_unique_col`), divisor symmetries $G_{\mathbf{X}_3}$ (`n_unique_geom`), and the combined group $G_{\mathbf{X}_3}\times S_5$ (`n_unique_full`), and tests the necessary $\Gamma$-equivariance conditions (Equations (2.24)–(2.26) of [arXiv:2607.00078](https://arxiv.org/abs/2607.00078)) using exact 64-bit integer Hirzebruch–Riemann–Roch arithmetic:

```bash
# 1. Baseline 54 scans -> reproduces csv/Baseline/equivariance_stats.csv (Tables 2, 5, 6 & Appendix B)
python scripts/check_equivariance.py \
    --input_dir results_2607.00078/Sol_Runs \
    --output_csv results_2607.00078/reproduced_csv/Baseline/equivariance_stats.csv \
    --workers 8

# 2. Hybrid CP-SAT 14 scans -> reproduces csv/CP_SAT/equivariance_stats.csv (Table 7 & Appendix B)
python scripts/check_equivariance.py \
    --input_dir results_2607.00078/Sol_Runs_CP \
    --output_csv results_2607.00078/reproduced_csv/CP_SAT/equivariance_stats.csv \
    --workers 8

# 3. Extended runs (CICY 7300 20M & CICY 6 10-seed) -> reproduces csv/Extra/equivariance_stats.csv
python scripts/check_equivariance.py \
    --input_dir results_2607.00078/Sol_Runs_Extra \
    --output_csv results_2607.00078/reproduced_csv/Extra/equivariance_stats.csv \
    --workers 8

# 4. Transfer-learning runs -> reproduces csv/Transfer_Learning/equivariance_stats_TL.csv (Appendix B)
python scripts/check_equivariance.py \
    --input_dir results_2607.00078/Sol_Runs_TL \
    --output_csv results_2607.00078/reproduced_csv/Transfer_Learning/equivariance_stats_TL.csv \
    --workers 8
```

*(Note: Running `check_equivariance.py` on `Sol_Runs_TL` evaluates all $91$ files in `Sol_Runs_TL/`—both the $50$ transfer runs with `src_cy` populated and the $41$ matched from-scratch control runs with `src_cy` empty; filtering to rows with `src_cy` populated matches the $50$ rows of `csv/Transfer_Learning/equivariance_stats_TL.csv`.)*

### 3.3 Exact Upstairs $\mathrm{SU}(5)$ GUT Cohomology Spectrum CSVs (`pyCICY`, $|k_a^i| \leq 2$)

`scripts/check_lb_spec.py` restricts to the small-charge box $|k_a^i| \leq 2$ ($a=1,\dots,5$), checks necessary $\Gamma$-equivariance, and computes exact sheaf cohomologies via `pyCICY` to enforce the upstairs $\mathrm{SU}(5)$ GUT spectrum (Equation (6.1) of [arXiv:2607.00078](https://arxiv.org/abs/2607.00078), including $n_h = h^2(\mathbf{X}_3, \wedge^2 V) \geq 1$):

```bash
# 1. Baseline trivial-divisor-action scans with h^{1,1}(X_3) <= 9 (28 scans across 22 CICYs; Tables 3 & 6)
python scripts/check_lb_spec.py \
    --input_dir results_2607.00078/Sol_Runs \
    --output_dir results_2607.00078/reproduced_csv/Baseline/Spectrum \
    --m_bound 2 \
    --only_trivial \
    --cy_index 7862 7487 7447 6947 6927 6890 6836 6788 6715 5452 5301 5256 7709 6281 6187 5302 6178 5248 4185 4078 7300 2639 \
    --workers 8

# 2. Hybrid CP-SAT trivial-divisor-action scans at h^{1,1}(X_3) = 4 (Appendix B)
python scripts/check_lb_spec.py \
    --input_dir results_2607.00078/Sol_Runs_CP \
    --output_dir results_2607.00078/reproduced_csv/CP_SAT/Spectrum \
    --m_bound 2 \
    --only_trivial \
    --workers 8
```

*(As explained in Section 6.2 of [arXiv:2607.00078](https://arxiv.org/abs/2607.00078), `CICY 5257` at $h^{1,1}=10$ and `CICY 6` at $h^{1,1}=15$ are excluded from the baseline `pyCICY` run due to ambient Koszul-sequence cost; for a fast single-manifold check, pass e.g. `--cy_index 7447 --gamma 2`.)*

### 3.4 Constructive Kähler-Cone Slope Poly-Stability Audit (`SLSQP`)

The pre-computed `exact_raw_cy_*.jsonl` files produced by `scripts/check_polystability.py` (using $10{,}000$ Sobol initializations followed by local `SLSQP` minimization; see Footnote 2 and Section 6.3 of [arXiv:2607.00078](https://arxiv.org/abs/2607.00078)) are already included in `Sol_Runs/`, `Sol_Runs_CP/`, and `Sol_Runs_Extra/`, with canonicalized summary counts recorded in `csv/Baseline/exact_diversity_stats.csv`.

Because `scripts/check_polystability.py` skips any `raw_*.jsonl` file whose companion `exact_raw_*.jsonl` file already exists in the same folder, to re-run the optimizer from scratch on a specific manifold copy the `raw_*.jsonl` file to a scratch directory (or remove the corresponding `exact_raw_*.jsonl` file) and run:

```bash
python scripts/check_polystability.py \
    results_2607.00078/Sol_Runs/raw_cy_7447_h11_5_g_2.jsonl \
    --workers 8
```

---

## 4. Reference CSV Column Glossary (`results_2607.00078/csv/`)

- **`equivariance_stats.csv` / `equivariance_stats_TL.csv`**:
  - `cy`, `h11`, `g`, `mode`: CICY number, Picard number $h^{1,1}(\mathbf{X}_3)$, symmetry order $|\Gamma|$, and divisor action mode (`trivial` vs. `nontrivial`).
  - `n_total`, `n_unique_col`, `n_unique_geom`, `n_unique_full`: pre-candidate counts $(N, N_{S_5}, N_{G_{\mathbf{X}_3}}, N_{\text{full}})$.
  - `n_total_equiv`, `n_unique_col_equiv`, `n_unique_geom_equiv`, `n_unique_full_equiv`: subsets passing necessary $\Gamma$-equivariance.
  - `src_cy`, `tl_type` (in `equivariance_stats_TL.csv`): source CICY number and transfer-learning regime (`within_bucket`, `cross_gamma`, `cross_h11`).
- **`diversity_stats.csv` / `diversity_stats_TL.csv` / `exact_diversity_stats.csv`**:
  - Per-seed counts (`n_total_s42`, ..., `n_unique_full_s46`), seed-exclusive counts (`*_only_s*`), cross-seed duplicate counts (`n_repeated*`), and ensemble totals (`n_total`, `n_unique_col`, `n_unique_geom`, `n_unique_full`).
- **`Spectrum/histogram_stats_spec_cy_<CY>_h11_<h11>_g_<Gamma>.csv`**:
  - `*_in_range`: configurations in the uniform five-bundle box $|k_a^i| \leq 2$ ($a=1,\dots,5$).
  - `*_in_range_equiv`: subset inside $|k_a^i| \leq 2$ passing necessary $\Gamma$-equivariance.
  - `*_in_range_spectrum`: subset inside $|k_a^i| \leq 2$ passing both necessary $\Gamma$-equivariance and the exact `pyCICY` upstairs $\mathrm{SU}(5)$ GUT cohomology spectrum.
- **`Transfer_Learning/{transfer_analysis,sample_efficiency,forgetting,policy_divergence_summary,weight_distance}_*.csv`**:
  - Trajectory-level metrics (zero-shot reward, episodes to first solution, episodes to $1{,}000$ unique solutions, backward transfer / forgetting retention, KL divergence, and L2 weight distance) reported in Section 5.2 (Tables 8–19) of [arXiv:2607.00078](https://arxiv.org/abs/2607.00078).
