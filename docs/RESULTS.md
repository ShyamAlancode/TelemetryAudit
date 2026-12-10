# Results & Findings

> **Scope & Provenance:**
> - **Unified Local Protocol (§1–§4):** All 8 non-PyTorch models (`random`, `always_on`, `persistence`, `zscore`, `ewma`, `iforest`, plus label-informed diagnostics `positional` and `late_only`) were run locally on `archive/` under one consistent protocol (`dedup_channels=True` → **54** SMAP / **27** MSL channels, `ddof=1` sample std across seeds `[0, 1, 2]`, `needs_heldout_calib=True` with `calib_frac=0.2` for `iforest` only). Machine-readable outputs are committed in [results/smap_unified/](results/smap_unified/) and [results/msl_unified/](results/msl_unified/).
> - **Earlier Kaggle PyTorch Run (§5):** `TelemanomLSTM` (`telemanom`) was run on a Kaggle T4 GPU (`/kaggle/input/nasa-anomaly-detection-dataset-smap-msl`, Python 3.13; committed in [results/smap/](results/smap/) and [results/msl/](results/msl/)). Those runs predate `dedup_channels=True` (55 SMAP rows), `ddof=1`, `PA%K`, `PA%K AUC`, `wEvent F1`, `always_on`/`late_only`/`positional`, and `calib_frac=0.2`, and are kept in their own section rather than mixed into the unified tables.
> - `ESA-ADB` runs are pending.

---

## 1. Headline Findings on Real NASA Data

1. **Point-Adjust Inverts `random`; Unweighted Event F1 Inverts `always_on`:**
   - **SMAP (54 unique channels, 435,826 test steps, 55,972 anomalous = 12.84% base rate, 68 segments; `scripts/dataset_stats.py`):** `random` scores **0.956 ± 0.006 PA-F1** vs. **0.010 ± 0.001 Point F1**. Conversely, `always_on` (flagging every step) gets **1.000 Event F1** and **0.00 FA/1k**, and **0.228 Point F1**. Duration-aware **wEvent F1** (`0.221` for `always_on`) and **PA%K AUC** (`pa_k_auc`, `0.228` for `always_on`, `0.057` for `random`, `0.371` for `ewma`) eliminate both pathologies.
   - **MSL (27 channels, 73,729 test steps, 7,766 anomalous = 10.53% base rate, 36 segments):** `random` scores **0.841 ± 0.023 PA-F1** vs. **0.013 ± 0.002 Point F1**. `always_on` gets **1.000 Event F1**, **0.00 FA/1k**, and **0.191 Point F1**—beating all 4 real baselines on Point F1. Under **wEvent F1**, `always_on` drops to **0.215**.
   - **AUC-PR lift over base rate:** Unlike thresholded F1 on dense labels, `AUC-PR` shows clear signal above the base rate (`0.128` SMAP / `0.105` MSL; `always_on` scores `0.124` / `0.120`): `ewma` reaches **0.401** on SMAP and **0.378** on MSL.

2. **Label-Informed Positional Diagnostics Rival Baselines on Point & Event F1:**
   Because **95.5%** of SMAP and **80.5%** of MSL anomalous steps occur in the second half of test series, the label-informed `late_only` diagnostic scores **0.390 Point F1 / 0.374 wEvent F1** on SMAP and **0.280 Point F1 / 0.310 wEvent F1** on MSL, and `positional` scores **0.377 ± 0.010 wEvent F1** on SMAP. In a paired channel-level bootstrap (§3), real baselines **cannot be distinguished** from `positional` on SMAP `wEvent F1` at 95% confidence (low statistical power with 68/36 segments), whereas **all 4** beat both `random` and `positional` on Point-wise F1.

3. **Random Alarm-Rate Sweep (Pre-empting Threshold Luck):**
   The inflation is not an artifact of picking `q=0.995` (`0.5%` alarm rate): **SMAP PA-F1 is ≥ 0.8 at every tested rate (`0.05%–5%`)**, while **MSL starts around `0.48` at `0.05%` and passes `0.8` at about `0.5%` (`q=0.995`)**. Meanwhile, `Point-F1` and `Event-F1` remain low on both datasets:

   ![Random detector F1 vs. alarm rate](random_rate_curve.png)

   Reproduced with `python scripts/plot_random_rate_curve.py --data-root archive`.

---

## 2. Unified Local Results: SMAP (54 Channels) & MSL (27 Channels), Seeds `[0, 1, 2]`

Note: `always_on`, `late_only`, `persistence`, `zscore`, and `ewma` are deterministic (`std = 0` across seeds); channel-level uncertainty is reported in §3. `positional` and `late_only` are label-informed benchmark diagnostics, not deployable baselines.

### SMAP (54 unique channels, `435,826` test steps, `55,972` anomalous steps)

| Model | Point F1 | Point-adj F1 | PA%20 F1 | PA%50 F1 | PA%K AUC | Inflation | Event P | Event R | Event F1 | wEvent P | wEvent F1 | FA /1k | AUC-PR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 0.010 ± 0.001 | 0.956 ± 0.006 | 0.010 ± 0.001 | 0.010 ± 0.001 | 0.057 ± 0.001 | 0.946 ± 0.005 | 0.128 ± 0.015 | 0.564 ± 0.052 | 0.208 ± 0.020 | 0.128 ± 0.015 | 0.208 ± 0.020 | 4.48 ± 0.18 | 0.125 |
| positional | 0.020 ± 0.001 | 0.953 ± 0.001 | 0.020 ± 0.001 | 0.020 ± 0.001 | 0.067 ± 0.001 | 0.933 ± 0.001 | 0.260 ± 0.007 | 0.681 ± 0.022 | 0.377 ± 0.010 | 0.260 ± 0.007 | 0.377 ± 0.010 | 3.85 ± 0.16 | 0.243 |
| always_on | 0.228 | 0.228 | 0.228 | 0.228 | 0.228 | 0.000 | 1.000 | 1.000 | 1.000 | 0.124 | 0.221 | 0.00 | 0.124 |
| late_only | 0.390 | 0.390 | 0.390 | 0.390 | 0.390 | 0.000 | 0.981 | 0.882 | 0.929 | 0.238 | 0.374 | 0.00 | 0.241 |
| persistence | 0.105 | 0.863 | 0.304 | 0.105 | 0.191 | 0.758 | 0.381 | 0.735 | 0.502 | 0.381 | 0.502 | 7.64 | 0.177 |
| zscore | 0.207 | 0.864 | 0.306 | 0.215 | 0.275 | 0.656 | 0.234 | 0.824 | 0.364 | 0.227 | 0.356 | 1.70 | 0.253 |
| ewma | 0.327 | 0.570 | 0.383 | 0.360 | 0.371 | 0.243 | 0.267 | 0.779 | 0.397 | 0.261 | 0.391 | 2.74 | 0.401 |
| iforest | 0.173 ± 0.032 | 0.507 ± 0.013 | 0.230 ± 0.044 | 0.186 ± 0.034 | 0.219 ± 0.030 | 0.334 ± 0.041 | 0.178 ± 0.033 | 0.529 ± 0.029 | 0.265 ± 0.036 | 0.174 ± 0.033 | 0.261 ± 0.036 | 2.27 ± 0.61 | 0.228 ± 0.002 |

### MSL (27 channels, `73,729` test steps, `7,766` anomalous steps)

| Model | Point F1 | Point-adj F1 | PA%20 F1 | PA%50 F1 | PA%K AUC | Inflation | Event P | Event R | Event F1 | wEvent P | wEvent F1 | FA /1k | AUC-PR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 0.013 ± 0.002 | 0.841 ± 0.023 | 0.013 ± 0.002 | 0.013 ± 0.002 | 0.054 ± 0.003 | 0.829 ± 0.022 | 0.134 ± 0.013 | 0.481 ± 0.016 | 0.210 ± 0.016 | 0.134 ± 0.013 | 0.210 ± 0.016 | 4.43 ± 0.15 | 0.124 ± 0.001 |
| positional | 0.017 ± 0.003 | 0.851 ± 0.022 | 0.017 ± 0.003 | 0.017 ± 0.003 | 0.059 ± 0.001 | 0.834 ± 0.025 | 0.174 ± 0.030 | 0.537 ± 0.032 | 0.262 ± 0.035 | 0.174 ± 0.030 | 0.262 ± 0.035 | 4.53 ± 0.45 | 0.208 |
| always_on | 0.191 | 0.191 | 0.191 | 0.191 | 0.191 | 0.000 | 1.000 | 1.000 | 1.000 | 0.120 | 0.215 | 0.00 | 0.120 |
| late_only | 0.280 | 0.301 | 0.301 | 0.282 | 0.287 | 0.021 | 0.852 | 0.750 | 0.798 | 0.195 | 0.310 | 0.05 | 0.204 |
| persistence | 0.077 | 0.623 | 0.095 | 0.082 | 0.119 | 0.545 | 0.139 | 0.833 | 0.239 | 0.138 | 0.236 | 19.87 | 0.192 |
| zscore | 0.111 | 0.551 | 0.220 | 0.142 | 0.165 | 0.440 | 0.305 | 0.583 | 0.401 | 0.286 | 0.383 | 2.13 | 0.237 |
| ewma | 0.110 | 0.530 | 0.123 | 0.117 | 0.148 | 0.420 | 0.111 | 0.806 | 0.195 | 0.106 | 0.187 | 13.63 | 0.378 |
| iforest | 0.145 ± 0.002 | 0.363 ± 0.038 | 0.180 ± 0.009 | 0.160 ± 0.003 | 0.176 ± 0.004 | 0.218 ± 0.037 | 0.268 ± 0.034 | 0.667 ± 0.028 | 0.382 ± 0.039 | 0.241 ± 0.036 | 0.354 ± 0.042 | 2.50 ± 0.14 | 0.245 ± 0.002 |

---

## 3. Channel-Level 95% Bootstrap CIs & Paired Differences (`scripts/bootstrap_cis.py`, Seed 0)

Resampling channels with replacement (`1,000` iterations) captures spatial uncertainty across channels, and **paired bootstrap differences** (`A - B` on the same resampled channels) compare detectors directly:

### SMAP (54 series, 68 true anomaly segments)

| Model | PW F1 (95% CI) | PA F1 (95% CI) | PA%20 F1 (95% CI) | PA%50 F1 (95% CI) | Ev F1 (95% CI) | wEv F1 (95% CI) | True hits | Pred hits |
|---|---|---|---|---|---|---|---:|---:|
| random | 0.011 [0.009, 0.013] | 0.958 [0.932, 0.973] | 0.011 [0.009, 0.013] | 0.011 [0.009, 0.013] | 0.218 [0.150, 0.294] | 0.218 [0.150, 0.294] | 35/68 | 317/2290 |
| positional | 0.020 [0.016, 0.025] | 0.952 [0.903, 0.980] | 0.020 [0.016, 0.025] | 0.020 [0.016, 0.025] | 0.370 [0.259, 0.484] | 0.370 [0.259, 0.484] | 46/68 | 590/2319 |
| always_on | 0.228 [0.167, 0.289] | 0.228 [0.167, 0.289] | 0.228 [0.167, 0.289] | 0.228 [0.167, 0.289] | 1.000 [1.000, 1.000] | 0.221 [0.162, 0.282] | 68/68 | 54/54 |
| late_only | 0.390 [0.283, 0.492] | 0.390 [0.283, 0.492] | 0.390 [0.283, 0.492] | 0.390 [0.283, 0.492] | 0.929 [0.870, 0.983] | 0.374 [0.271, 0.473] | 60/68 | 53/54 |
| persistence | 0.105 [0.041, 0.162] | 0.863 [0.757, 0.935] | 0.304 [0.076, 0.487] | 0.105 [0.042, 0.162] | 0.502 [0.357, 0.676] | 0.502 [0.357, 0.676] | 50/68 | 2050/5378 |
| zscore | 0.207 [0.061, 0.380] | 0.864 [0.747, 0.956] | 0.306 [0.080, 0.517] | 0.215 [0.067, 0.394] | 0.364 [0.222, 0.549] | 0.356 [0.213, 0.540] | 56/68 | 226/966 |
| ewma | 0.327 [0.151, 0.500] | 0.570 [0.389, 0.752] | 0.383 [0.190, 0.572] | 0.360 [0.175, 0.553] | 0.397 [0.157, 0.690] | 0.391 [0.150, 0.684] | 53/68 | 435/1631 |
| iforest | 0.168 [0.050, 0.299] | 0.497 [0.322, 0.671] | 0.257 [0.090, 0.416] | 0.180 [0.055, 0.324] | 0.225 [0.110, 0.400] | 0.221 [0.105, 0.398] | 36/68 | 212/1488 |

### MSL (27 series, 36 true anomaly segments)

| Model | PW F1 (95% CI) | PA F1 (95% CI) | PA%20 F1 (95% CI) | PA%50 F1 (95% CI) | Ev F1 (95% CI) | wEv F1 (95% CI) | True hits | Pred hits |
|---|---|---|---|---|---|---|---:|---:|
| random | 0.014 [0.010, 0.018] | 0.861 [0.729, 0.932] | 0.014 [0.010, 0.018] | 0.014 [0.010, 0.018] | 0.226 [0.129, 0.326] | 0.226 [0.129, 0.326] | 17/36 | 57/384 |
| positional | 0.016 [0.011, 0.021] | 0.855 [0.710, 0.930] | 0.016 [0.011, 0.021] | 0.016 [0.011, 0.021] | 0.260 [0.149, 0.378] | 0.260 [0.149, 0.378] | 18/36 | 66/375 |
| always_on | 0.191 [0.126, 0.271] | 0.191 [0.126, 0.271] | 0.191 [0.126, 0.271] | 0.191 [0.126, 0.271] | 1.000 [1.000, 1.000] | 0.215 [0.140, 0.292] | 36/36 | 27/27 |
| late_only | 0.280 [0.173, 0.400] | 0.301 [0.184, 0.427] | 0.301 [0.184, 0.427] | 0.282 [0.174, 0.404] | 0.798 [0.684, 0.905] | 0.310 [0.187, 0.429] | 27/36 | 23/27 |
| persistence | 0.077 [0.043, 0.116] | 0.623 [0.376, 0.912] | 0.095 [0.055, 0.149] | 0.082 [0.044, 0.119] | 0.239 [0.086, 0.650] | 0.236 [0.084, 0.650] | 30/36 | 237/1702 |
| zscore | 0.111 [0.044, 0.192] | 0.551 [0.328, 0.776] | 0.220 [0.051, 0.426] | 0.142 [0.049, 0.257] | 0.401 [0.195, 0.550] | 0.383 [0.175, 0.537] | 21/36 | 69/226 |
| ewma | 0.110 [0.066, 0.176] | 0.530 [0.323, 0.797] | 0.123 [0.078, 0.189] | 0.117 [0.072, 0.182] | 0.195 [0.067, 0.638] | 0.187 [0.061, 0.622] | 29/36 | 125/1130 |
| iforest | 0.145 [0.070, 0.270] | 0.321 [0.179, 0.531] | 0.189 [0.091, 0.336] | 0.161 [0.080, 0.291] | 0.345 [0.256, 0.424] | 0.314 [0.213, 0.392] | 23/36 | 57/241 |

### Paired Bootstrap Differences vs. `random` & `positional` (95% CI, same resampled channels)

| Comparison | SMAP PW F1 Diff [95% CI] | SMAP wEv F1 Diff [95% CI] | MSL PW F1 Diff [95% CI] | MSL wEv F1 Diff [95% CI] |
|---|---|---|---|---|
| persistence - random | +0.094 [+0.030, +0.152] | +0.284 [+0.148, +0.476] | +0.063 [+0.031, +0.100] | +0.011 [-0.143, +0.407] |
| zscore - random | +0.196 [+0.050, +0.369] | +0.138 [-0.008, +0.327] | +0.097 [+0.031, +0.179] | +0.158 [-0.078, +0.340] |
| ewma - random | +0.316 [+0.139, +0.489] | +0.173 [-0.084, +0.474] | +0.096 [+0.053, +0.162] | -0.039 [-0.161, +0.386] |
| iforest - random | +0.157 [+0.040, +0.287] | +0.003 [-0.119, +0.180] | +0.131 [+0.054, +0.261] | +0.088 [-0.045, +0.199] |
| persistence - positional | +0.084 [+0.022, +0.142] | +0.132 [-0.011, +0.342] | +0.061 [+0.027, +0.100] | -0.024 [-0.192, +0.372] |
| zscore - positional | +0.187 [+0.040, +0.360] | -0.013 [-0.175, +0.195] | +0.095 [+0.026, +0.175] | +0.123 [-0.121, +0.310] |
| ewma - positional | +0.307 [+0.128, +0.479] | +0.022 [-0.237, +0.328] | +0.094 [+0.050, +0.159] | -0.074 [-0.209, +0.362] |
| iforest - positional | +0.147 [+0.032, +0.280] | -0.149 [-0.287, +0.026] | +0.129 [+0.053, +0.258] | +0.054 [-0.090, +0.171] |

---

## 4. Circular-Shift Null-Model Audit (`scripts/run_null_audit.py`, 200 Shifts, Seed 0 Only)

> **Notes:**
> 1. **Seed 0 only:** Observed values are from **Seed 0** (not 3-seed means).
> 2. **P-value floor:** With `n_shifts = 200`, `p = 0.005` is the permutation floor `1 / (n_shifts + 1) = 1 / 201` (meaning 0 of 200 shifts exceeded observed, i.e., `p < 0.005`).
> 3. **Global vs. Local (`max_shift=500`) shifts:** Under global shifts, `positional` beats the null on SMAP (`p = 0.005`) and MSL `pw_f1`/`w_ev_f1` (`p = 0.010`), confirming that global circular shifts test positional alignment as well as signal. Under local shifts (`max_shift=500`), `positional` no longer beats the null on any metric (`p ≥ 0.055`), while all 4 real baselines (`persistence`, `zscore`, `ewma`, `iforest`) still beat the local null on `pw_f1` and `w_ev_f1` (`p ≤ 0.015`).

### Global Circular Shifts (`200` shifts, Seed 0)

| Dataset | Model | PW F1 (Obs / Null / p) | PA F1 (Obs / Null / p) | wEvent F1 (Obs / Null / p) |
|---|---|---|---|---|
| SMAP | random | 0.011 / 0.011 ± 0.001 / 0.313 | 0.958 / 0.960 ± 0.005 / 0.657 | 0.218 / 0.218 ± 0.011 / 0.512 |
| SMAP | positional | 0.020 / 0.011 ± 0.002 / 0.005 | 0.952 / 0.850 ± 0.051 / 0.005 | 0.370 / 0.208 ± 0.030 / 0.005 |
| SMAP | always_on | 0.228 / 0.228 ± 0.000 / 1.000 | 0.228 / 0.228 ± 0.000 / 1.000 | 0.221 / 0.221 ± 0.000 / 1.000 |
| SMAP | late_only | 0.390 / 0.206 ± 0.031 / 0.005 | 0.390 / 0.309 ± 0.025 / 0.005 | 0.374 / 0.208 ± 0.025 / 0.005 |
| SMAP | persistence | 0.105 / 0.067 ± 0.010 / 0.005 | 0.863 / 0.761 ± 0.042 / 0.005 | 0.502 / 0.302 ± 0.025 / 0.005 |
| SMAP | zscore | 0.207 / 0.071 ± 0.038 / 0.005 | 0.864 / 0.713 ± 0.058 / 0.005 | 0.356 / 0.194 ± 0.025 / 0.005 |
| SMAP | ewma | 0.327 / 0.123 ± 0.039 / 0.005 | 0.570 / 0.461 ± 0.049 / 0.010 | 0.391 / 0.144 ± 0.053 / 0.005 |
| SMAP | iforest | 0.168 / 0.140 ± 0.035 / 0.244 | 0.497 / 0.478 ± 0.050 / 0.383 | 0.221 / 0.145 ± 0.026 / 0.010 |
| MSL | random | 0.014 / 0.012 ± 0.001 / 0.060 | 0.861 / 0.855 ± 0.029 / 0.448 | 0.226 / 0.198 ± 0.023 / 0.119 |
| MSL | positional | 0.016 / 0.010 ± 0.002 / 0.010 | 0.855 / 0.750 ± 0.077 / 0.055 | 0.260 / 0.172 ± 0.034 / 0.010 |
| MSL | always_on | 0.191 / 0.191 ± 0.000 / 1.000 | 0.191 / 0.191 ± 0.000 / 1.000 | 0.215 / 0.215 ± 0.000 / 1.000 |
| MSL | late_only | 0.280 / 0.175 ± 0.029 / 0.005 | 0.301 / 0.250 ± 0.024 / 0.005 | 0.310 / 0.188 ± 0.032 / 0.005 |
| MSL | persistence | 0.077 / 0.047 ± 0.007 / 0.005 | 0.623 / 0.469 ± 0.059 / 0.005 | 0.236 / 0.121 ± 0.027 / 0.005 |
| MSL | zscore | 0.111 / 0.051 ± 0.015 / 0.005 | 0.551 / 0.569 ± 0.078 / 0.632 | 0.383 / 0.194 ± 0.078 / 0.005 |
| MSL | ewma | 0.110 / 0.060 ± 0.014 / 0.005 | 0.530 / 0.398 ± 0.047 / 0.005 | 0.187 / 0.123 ± 0.026 / 0.005 |
| MSL | iforest | 0.145 / 0.087 ± 0.019 / 0.005 | 0.321 / 0.279 ± 0.046 / 0.189 | 0.314 / 0.143 ± 0.038 / 0.005 |

### Local Circular Shifts (`max_shift=500`, `200` shifts, Seed 0)

| Dataset | Model | PW F1 (Obs / Null / p) | PA F1 (Obs / Null / p) | wEvent F1 (Obs / Null / p) |
|---|---|---|---|---|
| SMAP | random | 0.011 / 0.011 ± 0.000 / 0.786 | 0.958 / 0.959 ± 0.004 / 0.572 | 0.218 / 0.226 ± 0.006 / 0.910 |
| SMAP | positional | 0.020 / 0.020 ± 0.000 / 0.060 | 0.952 / 0.951 ± 0.002 / 0.408 | 0.370 / 0.356 ± 0.009 / 0.055 |
| SMAP | always_on | 0.228 / 0.228 ± 0.000 / 1.000 | 0.228 / 0.228 ± 0.000 / 1.000 | 0.221 / 0.221 ± 0.000 / 1.000 |
| SMAP | late_only | 0.390 / 0.377 ± 0.004 / 0.005 | 0.390 / 0.389 ± 0.003 / 0.100 | 0.374 / 0.268 ± 0.010 / 0.005 |
| SMAP | persistence | 0.105 / 0.095 ± 0.003 / 0.005 | 0.863 / 0.859 ± 0.008 / 0.308 | 0.502 / 0.382 ± 0.016 / 0.005 |
| SMAP | zscore | 0.207 / 0.177 ± 0.007 / 0.005 | 0.864 / 0.839 ± 0.023 / 0.174 | 0.356 / 0.267 ± 0.017 / 0.005 |
| SMAP | ewma | 0.327 / 0.298 ± 0.007 / 0.005 | 0.570 / 0.566 ± 0.023 / 0.547 | 0.391 / 0.297 ± 0.014 / 0.005 |
| SMAP | iforest | 0.168 / 0.152 ± 0.008 / 0.015 | 0.497 / 0.492 ± 0.043 / 0.478 | 0.221 / 0.175 ± 0.009 / 0.005 |
| MSL | random | 0.014 / 0.013 ± 0.001 / 0.174 | 0.861 / 0.861 ± 0.031 / 0.512 | 0.226 / 0.213 ± 0.020 / 0.289 |
| MSL | positional | 0.016 / 0.014 ± 0.002 / 0.129 | 0.855 / 0.829 ± 0.035 / 0.274 | 0.260 / 0.227 ± 0.026 / 0.109 |
| MSL | always_on | 0.191 / 0.191 ± 0.000 / 1.000 | 0.191 / 0.191 ± 0.000 / 1.000 | 0.215 / 0.215 ± 0.000 / 1.000 |
| MSL | late_only | 0.280 / 0.233 ± 0.017 / 0.005 | 0.301 / 0.280 ± 0.014 / 0.040 | 0.310 / 0.208 ± 0.019 / 0.005 |
| MSL | persistence | 0.077 / 0.053 ± 0.007 / 0.005 | 0.623 / 0.508 ± 0.054 / 0.005 | 0.236 / 0.151 ± 0.019 / 0.005 |
| MSL | zscore | 0.111 / 0.065 ± 0.014 / 0.005 | 0.551 / 0.538 ± 0.080 / 0.453 | 0.383 / 0.254 ± 0.050 / 0.005 |
| MSL | ewma | 0.110 / 0.080 ± 0.012 / 0.005 | 0.530 / 0.435 ± 0.042 / 0.005 | 0.187 / 0.136 ± 0.023 / 0.015 |
| MSL | iforest | 0.145 / 0.099 ± 0.016 / 0.005 | 0.321 / 0.266 ± 0.036 / 0.100 | 0.314 / 0.131 ± 0.036 / 0.005 |

![Null audit chart](null_audit_chart.png)

---

## 5. Earlier Kaggle PyTorch Run: `TelemanomLSTM` & Threshold-Policy Ablation (55 SMAP / 27 MSL Rows, `ddof=0`)

> **Protocol note:** These numbers are from the earlier Kaggle T4 GPU runs (`55` SMAP rows before union-dedup, `ddof=0`, in-sample calibration). They are kept separate from §1–§4 because `torch` DLLs are blocked by host policy on the local Windows machine.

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
1. **Telemanom under the unified protocol & `threshold_window` sweep:** Run `TelemanomLSTM` (with `threshold_window` sweep) and `khundman/telemanom` in a PyTorch-enabled environment under the unified `dedup_channels=True` / `calib_frac=0.2` / `ddof=1` protocol with `bootstrap_cis.py`.
2. **ESA-ADB Mission 1 Subset & official pipeline** (after `v0.2`).
