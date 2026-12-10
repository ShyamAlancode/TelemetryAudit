# Results & Findings

> **Scope & Provenance:**
> - **Unified Local Protocol (§2–§4, §6):** All 6 non-PyTorch models (`random`, `positional`, `persistence`, `zscore`, `ewma`, `iforest`) were run locally on `archive/` under one consistent protocol (`dedup_channels=True` → **54** SMAP / **27** MSL channels, `ddof=1` sample std across seeds `[0, 1, 2]`, `needs_heldout_calib=True` with `calib_frac=0.2` for `iforest` only).
> - **Earlier Kaggle PyTorch Run (§5):** `TelemanomLSTM` (`telemanom`) was run on a Kaggle T4 GPU (`/kaggle/input/nasa-anomaly-detection-dataset-smap-msl`, Python 3.13; committed in [results/smap/](results/smap/) and [results/msl/](results/msl/)). Those runs predate `dedup_channels=True` (55 SMAP rows), `ddof=1`, `PA%K`, `positional`, and `calib_frac=0.2`, and are kept in their own section rather than mixed into the unified tables.
> - `ESA-ADB` runs are pending.

---

## 1. Headline Findings on Real NASA Data

1. **Point-Adjust Inverts Rankings; PA%K Fixes It:**
   - **SMAP (54 unique channels, 435,826 test steps, 55,972 anomalous steps):** `random` scores **0.956 ± 0.006 PA-F1** vs. **0.010 ± 0.001 Point F1** (inflation **+0.946**). Under `PA%20` and `PA%50`, `random` collapses to **0.010** while `ewma` retains **0.383 / 0.360**.
   - **MSL (27 channels, 73,729 test steps, 7,766 anomalous steps):** `random` scores **0.841 ± 0.023 PA-F1** vs. **0.013 ± 0.002 Point F1** (inflation **+0.829**). Under `PA%20` and `PA%50`, `random` collapses to **0.013** while `zscore` retains **0.220 / 0.142**.

2. **Positional Concentration Alone Rivals Baselines on Event F1:**
   Because **95.6%** of SMAP and **80.5%** of MSL anomalous steps occur in the second half of test series, a signal-free `positional` baseline (random alarms only in the second half at the same `q=0.995` budget) scores **0.377 ± 0.010 Event F1** on SMAP and **0.262 ± 0.035** on MSL. In a paired channel-level bootstrap (§3), **no** real baseline beats `positional` on SMAP Event F1 at 95% confidence, whereas **all 4** real baselines beat both `random` and `positional` on Point-wise F1.

3. **Random Alarm-Rate Sweep (Pre-empting Threshold Luck):**
   The inflation is not an artifact of picking `q=0.995` (`0.5%` alarm rate): **SMAP PA-F1 is ≥ 0.8 at every tested rate (`0.05%–5%`)**, while **MSL starts around `0.48` at `0.05%` and passes `0.8` at about `0.5%` (`q=0.995`)**. Meanwhile, `Point-F1` and `Event-F1` remain low on both datasets:

   ![Random detector F1 vs. alarm rate](random_rate_curve.png)

   Reproduced with `python scripts/plot_random_rate_curve.py --data-root archive`.

---

## 2. Unified Local Results: SMAP (54 Channels) & MSL (27 Channels), Seeds `[0, 1, 2]`

Note: `persistence`, `zscore`, and `ewma` are deterministic (`std = 0` across seeds); channel-level uncertainty is reported in §3.

### SMAP (54 unique channels, `435,826` test steps, `55,972` anomalous steps)

| Model | Point F1 | Point-adj F1 | PA%20 F1 | PA%50 F1 | Inflation | Event P | Event R | Event F1 | FA /1k | AUC-PR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 0.010 ± 0.001 | 0.956 ± 0.006 | 0.010 ± 0.001 | 0.010 ± 0.001 | 0.946 ± 0.005 | 0.128 ± 0.015 | 0.564 ± 0.052 | 0.208 ± 0.020 | 4.48 ± 0.18 | 0.125 |
| positional | 0.020 ± 0.001 | 0.953 ± 0.001 | 0.020 ± 0.001 | 0.020 ± 0.001 | 0.933 ± 0.001 | 0.260 ± 0.007 | 0.681 ± 0.022 | 0.377 ± 0.010 | 3.85 ± 0.16 | 0.243 |
| persistence | 0.105 | 0.863 | 0.304 | 0.105 | 0.758 | 0.381 | 0.735 | 0.502 | 7.64 | 0.177 |
| zscore | 0.207 | 0.864 | 0.306 | 0.215 | 0.656 | 0.234 | 0.824 | 0.364 | 1.70 | 0.253 |
| ewma | 0.327 | 0.570 | 0.383 | 0.360 | 0.243 | 0.267 | 0.779 | 0.397 | 2.74 | 0.401 |
| iforest | 0.173 ± 0.032 | 0.507 ± 0.013 | 0.230 ± 0.044 | 0.186 ± 0.034 | 0.334 ± 0.041 | 0.178 ± 0.033 | 0.529 ± 0.029 | 0.265 ± 0.036 | 2.27 ± 0.61 | 0.228 ± 0.002 |

### MSL (27 channels, `73,729` test steps, `7,766` anomalous steps)

| Model | Point F1 | Point-adj F1 | PA%20 F1 | PA%50 F1 | Inflation | Event P | Event R | Event F1 | FA /1k | AUC-PR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 0.013 ± 0.002 | 0.841 ± 0.023 | 0.013 ± 0.002 | 0.013 ± 0.002 | 0.829 ± 0.022 | 0.134 ± 0.013 | 0.481 ± 0.016 | 0.210 ± 0.016 | 4.43 ± 0.15 | 0.124 ± 0.001 |
| positional | 0.017 ± 0.003 | 0.851 ± 0.022 | 0.017 ± 0.003 | 0.017 ± 0.003 | 0.834 ± 0.025 | 0.174 ± 0.030 | 0.537 ± 0.032 | 0.262 ± 0.035 | 4.53 ± 0.45 | 0.208 |
| persistence | 0.077 | 0.623 | 0.095 | 0.082 | 0.545 | 0.139 | 0.833 | 0.239 | 19.87 | 0.192 |
| zscore | 0.111 | 0.551 | 0.220 | 0.142 | 0.440 | 0.305 | 0.583 | 0.401 | 2.13 | 0.237 |
| ewma | 0.110 | 0.530 | 0.123 | 0.117 | 0.420 | 0.111 | 0.806 | 0.195 | 13.63 | 0.378 |
| iforest | 0.145 ± 0.002 | 0.363 ± 0.038 | 0.180 ± 0.009 | 0.160 ± 0.003 | 0.218 ± 0.037 | 0.268 ± 0.034 | 0.667 ± 0.028 | 0.382 ± 0.039 | 2.50 ± 0.14 | 0.245 ± 0.002 |

---

## 3. Channel-Level 95% Bootstrap CIs & Paired Differences (`scripts/bootstrap_cis.py`, Seed 0)

Resampling channels with replacement (`1,000` iterations) captures spatial uncertainty across channels, and **paired bootstrap differences** (`A - B` on the same resampled channels) isolate real improvements from channel-to-channel variance:

### SMAP (54 series, 68 true anomaly segments)

| Model | PW F1 (95% CI) | PA F1 (95% CI) | PA%20 F1 (95% CI) | PA%50 F1 (95% CI) | Ev F1 (95% CI) | True hits | Pred hits |
|---|---|---|---|---|---|---:|---:|
| random | 0.011 [0.009, 0.013] | 0.958 [0.932, 0.973] | 0.011 [0.009, 0.013] | 0.011 [0.009, 0.013] | 0.218 [0.150, 0.294] | 35/68 | 317/2290 |
| positional | 0.020 [0.016, 0.025] | 0.952 [0.903, 0.980] | 0.020 [0.016, 0.025] | 0.020 [0.016, 0.025] | 0.370 [0.259, 0.484] | 46/68 | 590/2319 |
| persistence | 0.105 [0.041, 0.162] | 0.863 [0.757, 0.935] | 0.304 [0.076, 0.487] | 0.105 [0.042, 0.162] | 0.502 [0.357, 0.676] | 50/68 | 2050/5378 |
| zscore | 0.207 [0.061, 0.380] | 0.864 [0.747, 0.956] | 0.306 [0.080, 0.517] | 0.215 [0.067, 0.394] | 0.364 [0.222, 0.549] | 56/68 | 226/966 |
| ewma | 0.327 [0.151, 0.500] | 0.570 [0.389, 0.752] | 0.383 [0.190, 0.572] | 0.360 [0.175, 0.553] | 0.397 [0.157, 0.690] | 53/68 | 435/1631 |
| iforest | 0.168 [0.050, 0.299] | 0.497 [0.322, 0.671] | 0.257 [0.090, 0.416] | 0.180 [0.055, 0.324] | 0.225 [0.110, 0.400] | 36/68 | 212/1488 |

### MSL (27 series, 36 true anomaly segments)

| Model | PW F1 (95% CI) | PA F1 (95% CI) | PA%20 F1 (95% CI) | PA%50 F1 (95% CI) | Ev F1 (95% CI) | True hits | Pred hits |
|---|---|---|---|---|---|---:|---:|
| random | 0.014 [0.010, 0.018] | 0.861 [0.729, 0.932] | 0.014 [0.010, 0.018] | 0.014 [0.010, 0.018] | 0.226 [0.129, 0.326] | 17/36 | 57/384 |
| positional | 0.016 [0.011, 0.021] | 0.855 [0.710, 0.930] | 0.016 [0.011, 0.021] | 0.016 [0.011, 0.021] | 0.260 [0.149, 0.378] | 18/36 | 66/375 |
| persistence | 0.077 [0.043, 0.116] | 0.623 [0.376, 0.912] | 0.095 [0.055, 0.149] | 0.082 [0.044, 0.119] | 0.239 [0.086, 0.650] | 30/36 | 237/1702 |
| zscore | 0.111 [0.044, 0.192] | 0.551 [0.328, 0.776] | 0.220 [0.051, 0.426] | 0.142 [0.049, 0.257] | 0.401 [0.195, 0.550] | 21/36 | 69/226 |
| ewma | 0.110 [0.066, 0.176] | 0.530 [0.323, 0.797] | 0.123 [0.078, 0.189] | 0.117 [0.072, 0.182] | 0.195 [0.067, 0.638] | 29/36 | 125/1130 |
| iforest | 0.145 [0.070, 0.270] | 0.321 [0.179, 0.531] | 0.189 [0.091, 0.336] | 0.161 [0.080, 0.291] | 0.345 [0.256, 0.424] | 23/36 | 57/241 |

### Paired Bootstrap Differences vs. `positional` (95% CI, same resampled channels)

| Comparison | SMAP PW F1 Diff [95% CI] | SMAP Ev F1 Diff [95% CI] | MSL PW F1 Diff [95% CI] | MSL Ev F1 Diff [95% CI] |
|---|---|---|---|---|
| persistence - positional | +0.084 [+0.022, +0.142] | +0.132 [-0.011, +0.342] | +0.061 [+0.027, +0.100] | -0.022 [-0.190, +0.372] |
| zscore - positional | +0.187 [+0.040, +0.360] | -0.005 [-0.164, +0.203] | +0.095 [+0.026, +0.175] | +0.140 [-0.095, +0.328] |
| ewma - positional | +0.307 [+0.128, +0.479] | +0.028 [-0.234, +0.333] | +0.094 [+0.050, +0.159] | -0.066 [-0.205, +0.390] |
| iforest - positional | +0.147 [+0.032, +0.280] | -0.145 [-0.282, +0.029] | +0.129 [+0.053, +0.258] | +0.085 [-0.050, +0.206] |

---

## 4. Circular-Shift Null-Model Audit (`scripts/run_null_audit.py`, 1,000 Shifts, Seed 0 Only)

> **Notes:**
> 1. **Seed 0 only:** Observed values are from **Seed 0** (not 3-seed means).
> 2. **P-value floor:** With `n_shifts = 1000`, `p = 0.001` is the permutation floor `1 / (n_shifts + 1) = 1 / 1001` (meaning 0 of 1,000 shifts exceeded observed, i.e., `p < 0.001`).
> 3. **Positional blind spot demonstrated:** `positional` beats the uniform circular-shift null on every metric on both SMAP (`p = 0.001`) and MSL (`p ≤ 0.042`), proving that beating uniform circular shifts tests temporal alignment, not signal modeling. Conversely, under held-out calibration `iforest` fails the uniform null on SMAP `pw_f1` (`p = 0.260`) and `pa_f1` (`p = 0.368`).

| Dataset | Model | PW F1 (Obs / Null / p) | PA F1 (Obs / Null / p) | Event F1 (Obs / Null / p) |
|---|---|---|---|---|
| SMAP | random | 0.011 / 0.011 ± 0.001 / 0.289 | 0.958 / 0.960 ± 0.004 / 0.692 | 0.218 / 0.218 ± 0.010 / 0.504 |
| SMAP | positional | 0.020 / 0.011 ± 0.002 / 0.001 | 0.952 / 0.849 ± 0.049 / 0.001 | 0.370 / 0.205 ± 0.029 / 0.001 |
| SMAP | persistence | 0.105 / 0.068 ± 0.010 / 0.001 | 0.863 / 0.766 ± 0.040 / 0.001 | 0.502 / 0.305 ± 0.027 / 0.001 |
| SMAP | zscore | 0.207 / 0.075 ± 0.036 / 0.001 | 0.864 / 0.717 ± 0.057 / 0.001 | 0.364 / 0.194 ± 0.025 / 0.001 |
| SMAP | ewma | 0.327 / 0.128 ± 0.040 / 0.001 | 0.570 / 0.466 ± 0.048 / 0.008 | 0.397 / 0.147 ± 0.053 / 0.001 |
| SMAP | iforest | 0.168 / 0.143 ± 0.037 / 0.260 | 0.497 / 0.479 ± 0.048 / 0.368 | 0.225 / 0.147 ± 0.026 / 0.003 |
| MSL | random | 0.014 / 0.012 ± 0.002 / 0.066 | 0.861 / 0.855 ± 0.030 / 0.453 | 0.226 / 0.198 ± 0.024 / 0.121 |
| MSL | positional | 0.016 / 0.010 ± 0.002 / 0.004 | 0.855 / 0.747 ± 0.078 / 0.042 | 0.260 / 0.169 ± 0.034 / 0.005 |
| MSL | persistence | 0.077 / 0.048 ± 0.007 / 0.001 | 0.623 / 0.472 ± 0.058 / 0.001 | 0.239 / 0.124 ± 0.027 / 0.001 |
| MSL | zscore | 0.111 / 0.051 ± 0.015 / 0.001 | 0.551 / 0.572 ± 0.075 / 0.660 | 0.401 / 0.207 ± 0.075 / 0.002 |
| MSL | ewma | 0.110 / 0.061 ± 0.014 / 0.001 | 0.530 / 0.398 ± 0.045 / 0.001 | 0.195 / 0.130 ± 0.026 / 0.003 |
| MSL | iforest | 0.145 / 0.088 ± 0.018 / 0.001 | 0.321 / 0.279 ± 0.046 / 0.204 | 0.345 / 0.172 ± 0.038 / 0.001 |

![Null audit chart](null_audit_chart.png)

---

## 5. Earlier Kaggle PyTorch Run: `TelemanomLSTM` & Threshold-Policy Ablation (55 SMAP / 27 MSL Rows, `ddof=0`)

> **Protocol note:** These numbers are from the earlier Kaggle T4 GPU runs (`55` SMAP rows before union-dedup, `ddof=0`, in-sample calibration). They are kept separate from §2–§4 because `torch` DLLs are blocked by host policy on the local Windows machine.

- **Default `dynamic_threshold` (`threshold_window=None`, `prune_p=0.13`):**
  - **SMAP:** `0.017 ± 0.001` PW F1, `0.139 ± 0.098` PA-F1, `0.852 ± 0.032` Event P, `0.217 ± 0.012` Event R, `0.346 ± 0.014` Event F1, `0.01` FA/1k, `0.473 ± 0.006` AUC-PR.
  - **MSL:** `0.108 ± 0.011` PW F1, `0.314 ± 0.041` PA-F1, `0.789 ± 0.029` Event P, `0.241 ± 0.013` Event R, `0.369 ± 0.015` Event F1, `0.03` FA/1k, `0.401 ± 0.003` AUC-PR.
- **Matched `q=0.995` quantile threshold vs. `dynamic_threshold` (`telemanom` vs. `ewma`):**
  - Under `q=0.995`, `telemanom` ties `ewma` on SMAP Point F1 (**0.342 ± 0.006** vs. **0.340**) and scores **0.204 ± 0.007** on MSL (vs. `ewma` **0.110**). Its Event Recall rises to **0.918** (SMAP) and **0.806** (MSL), but at the cost of low Event Precision (**~0.12** SMAP, **~0.31** MSL, implied by `Ev F1 = 0.216` / `0.449` and `4.05` / `2.70` FA/1k)—slightly below `random` on SMAP Event F1 (`0.221`).
  - Conversely, applying `dynamic_threshold` to `ewma` cuts false alarms to `0.02` / `0.16` per 1k steps and yields `0.651` / `0.510` Event F1 (`0.013` / `0.057` PW F1).

---

## 6. Re-Implementation Scope & Pending Work

Our `TelemanomLSTM` is a PyTorch re-implementation of Hundman et al. (KDD 2018, `arXiv:1802.04431`), not a port of the reference Keras codebase (`1-step-ahead` prediction, `threshold_window=None`, `window=100`, `hidden=80`, `epochs=20`, `smooth_span=30`, `prune_p=0.13`, `merge_gap=10`). The original paper uses per-batch dynamic thresholding and multi-step prediction; whether `threshold_window=None` is the main driver of our lower deployed recall (`0.217` SMAP / `0.241` MSL) remains an **untested hypothesis** until `threshold_window` is ablated and compared directly against `khundman/telemanom`.

### Pending Next Steps
1. **Reference `khundman/telemanom` & `threshold_window` ablation:** Run the original `khundman/telemanom` codebase and a `threshold_window` sweep on SMAP/MSL in a PyTorch-enabled environment, and re-run `telemanom` under the unified `dedup_channels=True` / `calib_frac=0.2` / `ddof=1` protocol with `bootstrap_cis.py`.
2. **ESA-ADB Mission 1 Subset & official pipeline** (after `v0.2`).
