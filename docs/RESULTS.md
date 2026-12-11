# Results & Findings

> **Scope & Provenance:**
> - **Unified Protocol (§1–§3, §5):** All 9 models (`random`, `always_on`, `persistence`, `zscore`, `ewma`, `iforest`, `telemanom`, plus label-informed diagnostics `positional` and `late_only`) were run on **Google Colab T4 GPU** (Python `3.13.18`, PyTorch `2.14.1+cu130`, scikit-learn `1.6.1`, git commit `1761c76`) under one consistent protocol (`dedup_channels=True` → **54** SMAP / **27** MSL channels, `ddof=1` sample std across seeds `[0, 1, 2]`, `needs_heldout_calib=True` with `calib_frac=0.2` for `iforest` and `telemanom` in quantile mode). Machine-readable outputs are committed in [results/smap_unified/](results/smap_unified/), [results/msl_unified/](results/msl_unified/), [results/smap_quantile/](results/smap_quantile/), and [results/msl_quantile/](results/msl_quantile/).
> - **Null Audit (§4):** Run locally on `archive/` (`1,000` shifts, Seed 0) for the 8 non-PyTorch models (`scripts/run_null_audit.py`).
> - `ESA-ADB` runs are pending.

---

## 1. Headline Findings on Real NASA Data

1. **AUC-PR Lift Over Base Rate Is the Clearest Signal (`telemanom` Leads):**
   - **SMAP (54 unique channels, 435,826 test steps, 55,972 anomalous = 12.84% base rate, 68 segments; `scripts/dataset_stats.py`):** `telemanom` reaches **0.463 ± 0.008 AUC-PR** (`+0.387` skill over `always_on` = `0.124`, `+0.292` over `late_only` = `0.241`), ahead of `ewma` (**0.401**, `+0.316` / `+0.211`), while `zscore` (**0.253**), `iforest` (**0.228**), and `persistence` (**0.177**) sit closer to `late_only`.
   - **MSL (27 channels, 73,729 test steps, 7,766 anomalous = 10.53% base rate, 36 segments):** `telemanom` reaches **0.401 ± 0.004 AUC-PR** (`+0.320` skill over `always_on` = `0.120`, `+0.248` over `late_only` = `0.204`), ahead of `ewma` (**0.378**, `+0.293` / `+0.218`), while `iforest` (**0.245**), `zscore` (**0.237**), and `persistence` (**0.192**) sit near `late_only`.

2. **Point-Adjust Inverts `random`; Unweighted Event F1 Inverts `always_on`; `wEvent F1` Fixes Both Headlines:**
   - `random` gets **0.956 ± 0.006 PA-F1** vs. **0.010 ± 0.001 Point F1** on SMAP (**0.841 ± 0.023** vs. **0.013 ± 0.002** on MSL).
   - `always_on` (flagging every step) gets **1.000 Event F1** and **0.00 FA/1k** on both datasets, and beats most real detectors on **Point F1** (**0.228** SMAP, **0.191** MSL) and **PA%K AUC** (**0.228** SMAP, **0.191** MSL).
   - Overlap-weighted **wEvent F1** (`w_ev_precision` × `w_ev_recall`) removes the `1.000` Event F1 headline (`always_on` drops to **0.221** SMAP, **0.215** MSL) and crushes sparse random/positional alarms (`random` **0.008 / 0.010**, `positional` **0.020 / 0.019**).

3. **Threshold Policy Drives `telemanom`'s Deployed F1 More Than `threshold_window` (§5):**
   - Under default `dynamic_threshold` (`threshold_window=None`), `telemanom` has near-zero false alarms (**0.01 / 0.03 FA/1k**) and high `wEvent P` (**0.849 / 0.761**), but low `Event R` (**0.221 / 0.241**) and `wEvent F1` (**0.087 / 0.149**), trailing `always_on`. Note also that SMAP `PA-F1` (`0.142 ± 0.122`) is skewed by one seed flipping a long segment (per-seed values: `0.070`, `0.073`, `0.282`; median `0.073`).
   - Sweeping `threshold_window` (`2100`, `5000`) raises `Event R` partially (up to **0.392** on SMAP at `2100`, **0.296** on MSL at `5000`), but `Point F1` only moves from `0.017` to `0.027` and recall stays far below quantile mode (`0.902 / 0.824`). The likely cause is **alarm duration**: `wEvent R` is **~0.05** under the dynamic rule (covering ~5% of anomalous steps, emitting short bursts around error peaks), whereas mean true anomaly length is **~823 steps** on SMAP and **~216 steps** on MSL.
   - Under matched `q=0.995` quantile calibration (`calib_frac=0.2`), `telemanom` achieves the highest **Point F1** (**0.360 ± 0.015** SMAP, **0.211 ± 0.007** MSL), beating `always_on` on SMAP Point F1 (**+0.124 [+0.044, +0.218]**) while remaining indistinguishable from `always_on` on SMAP `wEvent F1` (**-0.020 [-0.103, +0.084]**) and on MSL (`+0.013 [-0.084, +0.131]` PW F1, `+0.131 [-0.052, +0.247]` wEv F1).

4. **Random Alarm-Rate Sweep (Pre-empting Threshold Luck):**
   **SMAP PA-F1 is ≥ 0.8 at every tested rate (`0.05%–5%`)**, while **MSL starts around `0.48` at `0.05%` and passes `0.8` at about `0.5%` (`q=0.995`)**:

   ![Random detector F1 vs. alarm rate](random_rate_curve.png)

   Reproduced with `python scripts/plot_random_rate_curve.py --data-root archive`.

---

## 2. Unified Results: SMAP (54 Channels) & MSL (27 Channels), Seeds `[0, 1, 2]`

Note: `always_on`, `late_only`, `persistence`, `zscore`, and `ewma` are deterministic (`std = 0` across seeds); channel-level uncertainty is reported in §3. `positional` and `late_only` are label-informed benchmark diagnostics, not deployable baselines.

### SMAP (54 unique channels, `435,826` test steps, `55,972` anomalous steps)

| Model | Point F1 | Point-adj F1 | PA%20 F1 | PA%50 F1 | PA%K AUC | Inflation | Event P | Event R | Event F1 | wEvent P | wEvent R | wEvent F1 | FA /1k | AUC-PR | wEv Skill(always_on) | AUC-PR Skill(always_on) | wEv Skill(late_only) | AUC-PR Skill(late_only) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 0.010 ± 0.001 | 0.956 ± 0.006 | 0.010 ± 0.001 | 0.010 ± 0.001 | 0.057 ± 0.001 | 0.946 ± 0.005 | 0.128 ± 0.015 | 0.564 ± 0.052 | 0.208 ± 0.020 | 0.128 ± 0.015 | 0.004 ± 0.001 | 0.008 ± 0.002 | 4.48 ± 0.18 | 0.125 | -0.273 | +0.001 | -0.585 | -0.153 |
| positional | 0.020 ± 0.001 | 0.953 ± 0.001 | 0.020 ± 0.001 | 0.020 ± 0.001 | 0.067 ± 0.001 | 0.933 ± 0.001 | 0.260 ± 0.007 | 0.681 ± 0.022 | 0.377 ± 0.010 | 0.260 ± 0.007 | 0.010 ± 0.001 | 0.020 ± 0.002 | 3.85 ± 0.16 | 0.243 | -0.259 | +0.135 | -0.567 | +0.002 |
| always_on | 0.228 | 0.228 | 0.228 | 0.228 | 0.228 | 0.000 | 1.000 | 1.000 | 1.000 | 0.124 | 1.000 | 0.221 | 0.00 | 0.124 | +0.000 | +0.000 | -0.245 | -0.154 |
| late_only | 0.390 | 0.390 | 0.390 | 0.390 | 0.390 | 0.000 | 0.981 | 0.882 | 0.929 | 0.238 | 0.882 | 0.374 | 0.00 | 0.241 | +0.197 | +0.134 | +0.000 | +0.000 |
| persistence | 0.105 | 0.863 | 0.304 | 0.105 | 0.191 | 0.758 | 0.381 | 0.735 | 0.502 | 0.381 | 0.051 | 0.090 | 7.64 | 0.177 | -0.168 | +0.060 | -0.454 | -0.085 |
| zscore | 0.207 | 0.864 | 0.306 | 0.215 | 0.275 | 0.656 | 0.234 | 0.824 | 0.364 | 0.227 | 0.145 | 0.177 | 1.70 | 0.253 | -0.056 | +0.147 | -0.315 | +0.016 |
| ewma | 0.327 | 0.570 | 0.383 | 0.360 | 0.371 | 0.243 | 0.267 | 0.779 | 0.397 | 0.261 | 0.295 | 0.277 | 2.74 | 0.401 | +0.072 | +0.316 | -0.155 | +0.211 |
| iforest | 0.173 ± 0.032 | 0.507 ± 0.013 | 0.230 ± 0.044 | 0.186 ± 0.034 | 0.219 ± 0.030 | 0.334 ± 0.041 | 0.178 ± 0.033 | 0.529 ± 0.029 | 0.265 ± 0.036 | 0.174 ± 0.033 | 0.134 ± 0.005 | 0.151 ± 0.013 | 2.27 ± 0.61 | 0.228 ± 0.002 | -0.090 | +0.118 | -0.357 | -0.018 |
| telemanom | 0.017 ± 0.001 | 0.142 ± 0.122 | 0.037 ± 0.011 | 0.019 ± 0.003 | 0.032 ± 0.008 | 0.125 ± 0.121 | 0.852 ± 0.039 | 0.221 ± 0.015 | 0.350 ± 0.018 | 0.849 ± 0.039 | 0.046 ± 0.003 | 0.087 ± 0.006 | 0.01 ± 0.00 | 0.463 ± 0.008 | -0.173 | +0.387 | -0.460 | +0.292 |

![SMAP inflation](smap_baselines_inflation.png)

### MSL (27 channels, `73,729` test steps, `7,766` anomalous steps)

| Model | Point F1 | Point-adj F1 | PA%20 F1 | PA%50 F1 | PA%K AUC | Inflation | Event P | Event R | Event F1 | wEvent P | wEvent R | wEvent F1 | FA /1k | AUC-PR | wEv Skill(always_on) | AUC-PR Skill(always_on) | wEv Skill(late_only) | AUC-PR Skill(late_only) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 0.013 ± 0.002 | 0.841 ± 0.023 | 0.013 ± 0.002 | 0.013 ± 0.002 | 0.054 ± 0.003 | 0.829 ± 0.022 | 0.134 ± 0.013 | 0.481 ± 0.016 | 0.210 ± 0.016 | 0.134 ± 0.013 | 0.005 | 0.010 ± 0.001 | 4.43 ± 0.15 | 0.124 ± 0.001 | -0.260 | +0.004 | -0.430 | -0.101 |
| positional | 0.017 ± 0.003 | 0.851 ± 0.022 | 0.017 ± 0.003 | 0.017 ± 0.003 | 0.059 ± 0.001 | 0.834 ± 0.025 | 0.174 ± 0.030 | 0.537 ± 0.032 | 0.262 ± 0.035 | 0.174 ± 0.030 | 0.010 ± 0.002 | 0.019 ± 0.003 | 4.53 ± 0.45 | 0.208 | -0.250 | +0.099 | -0.418 | +0.004 |
| always_on | 0.191 | 0.191 | 0.191 | 0.191 | 0.191 | 0.000 | 1.000 | 1.000 | 1.000 | 0.120 | 1.000 | 0.215 | 0.00 | 0.120 | +0.000 | +0.000 | -0.135 | -0.105 |
| late_only | 0.280 | 0.301 | 0.301 | 0.282 | 0.287 | 0.021 | 0.852 | 0.750 | 0.798 | 0.195 | 0.728 | 0.308 | 0.05 | 0.204 | +0.119 | +0.095 | +0.000 | +0.000 |
| persistence | 0.077 | 0.623 | 0.095 | 0.082 | 0.119 | 0.545 | 0.139 | 0.833 | 0.239 | 0.138 | 0.122 | 0.129 | 19.87 | 0.192 | -0.109 | +0.081 | -0.258 | -0.016 |
| zscore | 0.111 | 0.551 | 0.220 | 0.142 | 0.165 | 0.440 | 0.305 | 0.583 | 0.401 | 0.286 | 0.166 | 0.210 | 2.13 | 0.237 | -0.006 | +0.133 | -0.141 | +0.041 |
| ewma | 0.110 | 0.530 | 0.123 | 0.117 | 0.148 | 0.420 | 0.111 | 0.806 | 0.195 | 0.106 | 0.265 | 0.151 | 13.63 | 0.378 | -0.081 | +0.293 | -0.226 | +0.218 |
| iforest | 0.145 ± 0.002 | 0.363 ± 0.038 | 0.180 ± 0.009 | 0.160 ± 0.003 | 0.176 ± 0.004 | 0.218 ± 0.037 | 0.268 ± 0.034 | 0.667 ± 0.028 | 0.382 ± 0.039 | 0.241 ± 0.036 | 0.313 ± 0.002 | 0.272 ± 0.023 | 2.50 ± 0.14 | 0.245 ± 0.002 | +0.072 | +0.142 | -0.052 | +0.051 |
| telemanom | 0.108 ± 0.013 | 0.314 ± 0.051 | 0.169 ± 0.012 | 0.124 ± 0.013 | 0.145 ± 0.022 | 0.206 ± 0.041 | 0.789 ± 0.035 | 0.241 ± 0.016 | 0.369 ± 0.018 | 0.761 ± 0.034 | 0.083 ± 0.004 | 0.149 ± 0.006 | 0.03 ± 0.01 | 0.401 ± 0.004 | -0.083 | +0.320 | -0.229 | +0.248 |

![MSL inflation](msl_baselines_inflation.png)

---

## 3. Channel-Level 95% Bootstrap CIs & Paired Differences (`scripts/bootstrap_cis.py`, Seed 0)

Resampling channels with replacement (`1,000` iterations) captures spatial uncertainty across channels, and **paired bootstrap differences** (`A - B` on the same resampled channels) compare detectors directly:

### SMAP (54 series, 68 true anomaly segments, `threshold=auto`)

| Model | PW F1 (95% CI) | PA F1 (95% CI) | PA%20 F1 (95% CI) | PA%50 F1 (95% CI) | Ev F1 (95% CI) | wEv F1 (95% CI) | True hits | Pred hits |
|---|---|---|---|---|---|---|---:|---:|
| random | 0.011 [0.009, 0.013] | 0.958 [0.932, 0.973] | 0.011 [0.009, 0.013] | 0.011 [0.009, 0.013] | 0.218 [0.150, 0.294] | 0.006 [0.005, 0.008] | 35/68 | 317/2290 |
| positional | 0.020 [0.016, 0.025] | 0.952 [0.903, 0.980] | 0.020 [0.016, 0.025] | 0.020 [0.016, 0.025] | 0.370 [0.259, 0.484] | 0.018 [0.014, 0.023] | 46/68 | 590/2319 |
| always_on | 0.228 [0.167, 0.289] | 0.228 [0.167, 0.289] | 0.228 [0.167, 0.289] | 0.228 [0.167, 0.289] | 1.000 [1.000, 1.000] | 0.221 [0.162, 0.282] | 68/68 | 54/54 |
| late_only | 0.390 [0.283, 0.492] | 0.390 [0.283, 0.492] | 0.390 [0.283, 0.492] | 0.390 [0.283, 0.492] | 0.929 [0.870, 0.983] | 0.374 [0.271, 0.473] | 60/68 | 53/54 |
| persistence | 0.105 [0.041, 0.162] | 0.863 [0.757, 0.935] | 0.304 [0.076, 0.487] | 0.105 [0.042, 0.162] | 0.502 [0.357, 0.676] | 0.090 [0.051, 0.130] | 50/68 | 2050/5378 |
| zscore | 0.207 [0.061, 0.380] | 0.864 [0.747, 0.956] | 0.306 [0.080, 0.517] | 0.215 [0.067, 0.394] | 0.364 [0.222, 0.549] | 0.177 [0.113, 0.256] | 56/68 | 226/966 |
| ewma | 0.327 [0.151, 0.500] | 0.570 [0.389, 0.752] | 0.383 [0.190, 0.572] | 0.360 [0.175, 0.553] | 0.397 [0.157, 0.690] | 0.277 [0.129, 0.429] | 53/68 | 435/1631 |
| iforest | 0.168 [0.050, 0.299] | 0.497 [0.322, 0.671] | 0.257 [0.090, 0.416] | 0.180 [0.055, 0.324] | 0.225 [0.110, 0.400] | 0.136 [0.075, 0.204] | 36/68 | 212/1488 |
| telemanom (auto) | 0.016 [0.004, 0.040] | 0.070 [0.028, 0.132] | 0.028 [0.007, 0.072] | 0.023 [0.004, 0.067] | 0.354 [0.222, 0.485] | 0.091 [0.050, 0.148] | 15/68 | 17/19 |
| telemanom (quantile) | 0.352 [0.238, 0.474] | 0.462 [0.346, 0.586] | 0.400 [0.283, 0.528] | 0.396 [0.278, 0.524] | 0.236 [0.151, 0.353] | 0.201 [0.123, 0.306] | 61/68 | 264/1947 |

### MSL (27 series, 36 true anomaly segments, `threshold=auto`)

| Model | PW F1 (95% CI) | PA F1 (95% CI) | PA%20 F1 (95% CI) | PA%50 F1 (95% CI) | Ev F1 (95% CI) | wEv F1 (95% CI) | True hits | Pred hits |
|---|---|---|---|---|---|---|---:|---:|
| random | 0.014 [0.010, 0.018] | 0.861 [0.729, 0.932] | 0.014 [0.010, 0.018] | 0.014 [0.010, 0.018] | 0.226 [0.129, 0.326] | 0.010 [0.006, 0.014] | 17/36 | 57/384 |
| positional | 0.016 [0.011, 0.021] | 0.855 [0.710, 0.930] | 0.016 [0.011, 0.021] | 0.016 [0.011, 0.021] | 0.260 [0.149, 0.378] | 0.016 [0.008, 0.024] | 18/36 | 66/375 |
| always_on | 0.191 [0.126, 0.271] | 0.191 [0.126, 0.271] | 0.191 [0.126, 0.271] | 0.191 [0.126, 0.271] | 1.000 [1.000, 1.000] | 0.215 [0.140, 0.292] | 36/36 | 27/27 |
| late_only | 0.280 [0.173, 0.400] | 0.301 [0.184, 0.427] | 0.301 [0.184, 0.427] | 0.282 [0.174, 0.404] | 0.798 [0.684, 0.905] | 0.308 [0.186, 0.426] | 27/36 | 23/27 |
| persistence | 0.077 [0.043, 0.116] | 0.623 [0.376, 0.912] | 0.095 [0.055, 0.149] | 0.082 [0.044, 0.119] | 0.239 [0.086, 0.650] | 0.129 [0.059, 0.223] | 30/36 | 237/1702 |
| zscore | 0.111 [0.044, 0.192] | 0.551 [0.328, 0.776] | 0.220 [0.051, 0.426] | 0.142 [0.049, 0.257] | 0.401 [0.195, 0.550] | 0.210 [0.085, 0.316] | 21/36 | 69/226 |
| ewma | 0.110 [0.066, 0.176] | 0.530 [0.323, 0.797] | 0.123 [0.078, 0.189] | 0.117 [0.072, 0.182] | 0.195 [0.067, 0.638] | 0.151 [0.058, 0.362] | 29/36 | 125/1130 |
| iforest | 0.145 [0.070, 0.270] | 0.321 [0.179, 0.531] | 0.189 [0.091, 0.336] | 0.161 [0.080, 0.291] | 0.345 [0.256, 0.424] | 0.249 [0.167, 0.307] | 23/36 | 57/241 |
| telemanom (auto) | 0.123 [0.032, 0.270] | 0.363 [0.108, 0.613] | 0.183 [0.057, 0.370] | 0.139 [0.032, 0.308] | 0.375 [0.182, 0.565] | 0.156 [0.058, 0.281] | 9/36 | 9/12 |
| telemanom (quantile) | 0.204 [0.117, 0.342] | 0.314 [0.169, 0.520] | 0.290 [0.149, 0.489] | 0.250 [0.132, 0.434] | 0.428 [0.212, 0.602] | 0.345 [0.139, 0.490] | 28/36 | 85/288 |

### Paired Bootstrap Differences vs. `random`, `positional`, & `always_on` (95% CI, same resampled channels)

| Comparison | SMAP PW F1 Diff [95% CI] | SMAP wEv F1 Diff [95% CI] | MSL PW F1 Diff [95% CI] | MSL wEv F1 Diff [95% CI] |
|---|---|---|---|---|
| persistence - random | +0.094 [+0.030, +0.152] | +0.084 [+0.044, +0.123] | +0.063 [+0.031, +0.100] | +0.120 [+0.049, +0.216] |
| zscore - random | +0.196 [+0.050, +0.369] | +0.171 [+0.106, +0.250] | +0.097 [+0.031, +0.179] | +0.200 [+0.076, +0.308] |
| ewma - random | +0.316 [+0.139, +0.489] | +0.271 [+0.122, +0.422] | +0.096 [+0.053, +0.162] | +0.141 [+0.047, +0.354] |
| iforest - random | +0.157 [+0.040, +0.287] | +0.130 [+0.068, +0.198] | +0.131 [+0.054, +0.261] | +0.240 [+0.156, +0.297] |
| telemanom (auto) - random | +0.005 [-0.007, +0.030] | +0.085 [+0.043, +0.141] | +0.109 [+0.018, +0.262] | +0.146 [+0.048, +0.273] |
| telemanom (quantile) - random | +0.341 [+0.227, +0.464] | +0.195 [+0.116, +0.301] | +0.190 [+0.102, +0.328] | +0.336 [+0.129, +0.480] |
| ewma - positional | +0.307 [+0.128, +0.479] | +0.259 [+0.108, +0.410] | +0.094 [+0.050, +0.159] | +0.135 [+0.041, +0.346] |
| telemanom (auto) - positional | -0.005 [-0.018, +0.019] | +0.073 [+0.032, +0.130] | +0.107 [+0.013, +0.258] | +0.140 [+0.040, +0.270] |
| telemanom (quantile) - positional | +0.331 [+0.219, +0.454] | +0.183 [+0.105, +0.288] | +0.188 [+0.099, +0.328] | +0.329 [+0.123, +0.474] |
| persistence - always_on | -0.123 [-0.207, -0.042] | -0.131 [-0.204, -0.061] | -0.113 [-0.202, -0.036] | -0.085 [-0.193, +0.032] |
| zscore - always_on | -0.020 [-0.180, +0.171] | -0.044 [-0.129, +0.050] | -0.080 [-0.192, +0.033] | -0.005 [-0.162, +0.123] |
| ewma - always_on | +0.100 [-0.066, +0.259] | +0.056 [-0.098, +0.201] | -0.080 [-0.169, +0.011] | -0.064 [-0.163, +0.144] |
| iforest - always_on | -0.060 [-0.188, +0.079] | -0.085 [-0.168, -0.007] | -0.046 [-0.149, +0.081] | +0.035 [-0.074, +0.123] |
| telemanom (auto) - always_on | -0.212 [-0.277, -0.141] | -0.130 [-0.214, -0.042] | -0.067 [-0.199, +0.114] | -0.058 [-0.190, +0.100] |
| telemanom (quantile) - always_on | **+0.124 [+0.044, +0.218]** | -0.020 [-0.103, +0.084] | +0.013 [-0.084, +0.131] | +0.131 [-0.052, +0.247] |

---

## 4. Circular-Shift Null-Model Audit (`scripts/run_null_audit.py`, 1,000 Shifts, Seed 0 Only)

> **Notes:**
> 1. **Seed 0 only:** Observed values are from **Seed 0** (not 3-seed means), run on the 8 non-PyTorch models.
> 2. **P-value floor:** With `n_shifts = 1000`, `p = 0.001` is the permutation floor `1 / (n_shifts + 1) = 1 / 1001` (meaning 0 of 1,000 shifts exceeded observed, i.e., `p < 0.001`).
> 3. **Global vs. Local (`max_shift=500`) shifts:** Under global shifts, `positional` beats the null on SMAP (`p = 0.001`) and MSL `PW F1` (`p = 0.004`) / `PA F1` (`p = 0.042`), confirming that global circular shifts test positional alignment as well as signal. Under local shifts (`max_shift=500`), `positional` no longer beats the null on any metric (`p ≥ 0.052` SMAP, `p ≥ 0.097` MSL), while all 4 real baselines (`persistence`, `zscore`, `ewma`, `iforest`) still beat the local null on `pw_f1` (`p ≤ 0.019`) and `w_ev_f1` (`p ≤ 0.005`).

### Global Circular Shifts (`1,000` shifts, Seed 0)

| Dataset | Model | PW F1 (Obs / Null / p) | PA F1 (Obs / Null / p) | wEvent F1 (Obs / Null / p) |
|---|---|---|---|---|
| SMAP | random | 0.011 / 0.011 ± 0.001 / 0.289 | 0.958 / 0.960 ± 0.004 / 0.692 | 0.006 / 0.010 ± 0.002 / 0.999 |
| SMAP | positional | 0.020 / 0.011 ± 0.002 / 0.001 | 0.952 / 0.849 ± 0.049 / 0.001 | 0.018 / 0.010 ± 0.002 / 0.001 |
| SMAP | always_on | 0.228 / 0.228 ± 0.000 / 1.000 | 0.228 / 0.228 ± 0.000 / 1.000 | 0.221 / 0.221 ± 0.000 / 1.000 |
| SMAP | late_only | 0.390 / 0.204 ± 0.031 / 0.001 | 0.390 / 0.309 ± 0.025 / 0.001 | 0.374 / 0.199 ± 0.023 / 0.001 |
| SMAP | persistence | 0.105 / 0.068 ± 0.010 / 0.001 | 0.863 / 0.766 ± 0.040 / 0.001 | 0.090 / 0.033 ± 0.005 / 0.001 |
| SMAP | zscore | 0.207 / 0.075 ± 0.036 / 0.001 | 0.864 / 0.717 ± 0.057 / 0.001 | 0.177 / 0.033 ± 0.014 / 0.001 |
| SMAP | ewma | 0.327 / 0.128 ± 0.040 / 0.001 | 0.570 / 0.466 ± 0.048 / 0.008 | 0.277 / 0.100 ± 0.030 / 0.001 |
| SMAP | iforest | 0.168 / 0.143 ± 0.037 / 0.260 | 0.497 / 0.479 ± 0.048 / 0.368 | 0.136 / 0.076 ± 0.010 / 0.001 |
| MSL | random | 0.014 / 0.012 ± 0.002 / 0.066 | 0.861 / 0.855 ± 0.030 / 0.453 | 0.010 / 0.010 ± 0.003 / 0.501 |
| MSL | positional | 0.016 / 0.010 ± 0.002 / 0.004 | 0.855 / 0.747 ± 0.078 / 0.042 | 0.016 / 0.011 ± 0.003 / 0.058 |
| MSL | always_on | 0.191 / 0.191 ± 0.000 / 1.000 | 0.191 / 0.191 ± 0.000 / 1.000 | 0.215 / 0.215 ± 0.000 / 1.000 |
| MSL | late_only | 0.280 / 0.175 ± 0.032 / 0.003 | 0.301 / 0.248 ± 0.024 / 0.004 | 0.308 / 0.183 ± 0.030 / 0.001 |
| MSL | persistence | 0.077 / 0.048 ± 0.007 / 0.001 | 0.623 / 0.472 ± 0.058 / 0.001 | 0.129 / 0.071 ± 0.012 / 0.001 |
| MSL | zscore | 0.111 / 0.051 ± 0.015 / 0.001 | 0.551 / 0.572 ± 0.075 / 0.660 | 0.210 / 0.090 ± 0.027 / 0.001 |
| MSL | ewma | 0.110 / 0.061 ± 0.014 / 0.001 | 0.530 / 0.398 ± 0.045 / 0.001 | 0.151 / 0.095 ± 0.018 / 0.002 |
| MSL | iforest | 0.145 / 0.088 ± 0.018 / 0.001 | 0.321 / 0.279 ± 0.046 / 0.204 | 0.249 / 0.115 ± 0.027 / 0.001 |

### Local Circular Shifts (`max_shift=500`, `1,000` shifts, Seed 0)

| Dataset | Model | PW F1 (Obs / Null / p) | PA F1 (Obs / Null / p) | wEvent F1 (Obs / Null / p) |
|---|---|---|---|---|
| SMAP | random | 0.011 / 0.011 ± 0.000 / 0.781 | 0.958 / 0.959 ± 0.004 / 0.581 | 0.006 / 0.010 ± 0.001 / 0.998 |
| SMAP | positional | 0.020 / 0.020 ± 0.000 / 0.052 | 0.952 / 0.951 ± 0.002 / 0.410 | 0.018 / 0.018 ± 0.002 / 0.478 |
| SMAP | always_on | 0.228 / 0.228 ± 0.000 / 1.000 | 0.228 / 0.228 ± 0.000 / 1.000 | 0.221 / 0.221 ± 0.000 / 1.000 |
| SMAP | late_only | 0.390 / 0.377 ± 0.004 / 0.001 | 0.390 / 0.389 ± 0.003 / 0.104 | 0.374 / 0.268 ± 0.009 / 0.001 |
| SMAP | persistence | 0.105 / 0.095 ± 0.003 / 0.001 | 0.863 / 0.859 ± 0.008 / 0.282 | 0.090 / 0.046 ± 0.005 / 0.001 |
| SMAP | zscore | 0.207 / 0.177 ± 0.008 / 0.001 | 0.864 / 0.837 ± 0.024 / 0.165 | 0.177 / 0.080 ± 0.019 / 0.001 |
| SMAP | ewma | 0.327 / 0.297 ± 0.008 / 0.001 | 0.570 / 0.563 ± 0.023 / 0.483 | 0.277 / 0.203 ± 0.012 / 0.001 |
| SMAP | iforest | 0.168 / 0.152 ± 0.008 / 0.019 | 0.497 / 0.490 ± 0.044 / 0.453 | 0.136 / 0.096 ± 0.006 / 0.001 |
| MSL | random | 0.014 / 0.013 ± 0.001 / 0.194 | 0.861 / 0.861 ± 0.031 / 0.521 | 0.010 / 0.010 ± 0.002 / 0.575 |
| MSL | positional | 0.016 / 0.014 ± 0.002 / 0.097 | 0.855 / 0.825 ± 0.035 / 0.229 | 0.016 / 0.014 ± 0.003 / 0.225 |
| MSL | always_on | 0.191 / 0.191 ± 0.000 / 1.000 | 0.191 / 0.191 ± 0.000 / 1.000 | 0.215 / 0.215 ± 0.000 / 1.000 |
| MSL | late_only | 0.280 / 0.231 ± 0.019 / 0.005 | 0.301 / 0.277 ± 0.015 / 0.024 | 0.308 / 0.203 ± 0.020 / 0.001 |
| MSL | persistence | 0.077 / 0.053 ± 0.007 / 0.001 | 0.623 / 0.505 ± 0.054 / 0.002 | 0.129 / 0.079 ± 0.010 / 0.001 |
| MSL | zscore | 0.111 / 0.065 ± 0.015 / 0.001 | 0.551 / 0.542 ± 0.080 / 0.467 | 0.210 / 0.119 ± 0.025 / 0.001 |
| MSL | ewma | 0.110 / 0.078 ± 0.013 / 0.001 | 0.530 / 0.432 ± 0.045 / 0.001 | 0.151 / 0.106 ± 0.016 / 0.005 |
| MSL | iforest | 0.145 / 0.097 ± 0.016 / 0.001 | 0.321 / 0.266 ± 0.039 / 0.118 | 0.249 / 0.110 ± 0.028 / 0.001 |

![Null audit chart](null_audit_chart.png)

---

## 5. `TelemanomLSTM` Ablations: `threshold_window` Sweep & Quantile Mode (3 Seeds)

### `threshold_window` Sweep (`--threshold dynamic`, `prune_p=0.13`)

Per-batch `threshold_window` increases `Event R` and `PA-F1` compared to `threshold_window=None`, but does **not** recover quantile-mode recall (`0.902` SMAP / `0.824` MSL)—`wEvent R` remains ~`0.05` on SMAP (~5% of anomalous steps covered; mean true segment ~`823` steps on SMAP, ~`216` on MSL). (`threshold_window=10000` was also run as a no-op control and is identical to `None` because no test series exceeds 10,000 steps.)

| Dataset | `threshold_window` | Point F1 | Point-adj F1 | PA%K AUC | Event P | Event R | Event F1 | wEvent R | wEvent F1 | FA /1k | AUC-PR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SMAP | `None` (whole series) | 0.017 ± 0.001 | 0.142 ± 0.122 | 0.032 ± 0.008 | 0.852 ± 0.039 | 0.221 ± 0.015 | 0.350 ± 0.018 | 0.046 ± 0.003 | 0.087 ± 0.006 | 0.01 ± 0.00 | 0.463 ± 0.008 |
| SMAP | `5000` | 0.029 ± 0.005 | 0.309 ± 0.024 | 0.053 ± 0.010 | 0.456 ± 0.013 | 0.294 ± 0.015 | 0.357 ± 0.009 | 0.049 ± 0.004 | 0.089 ± 0.006 | 0.06 ± 0.01 | 0.463 ± 0.008 |
| SMAP | `2100` | 0.027 ± 0.007 | 0.358 ± 0.055 | 0.053 ± 0.012 | 0.454 ± 0.019 | **0.392 ± 0.017** | 0.420 ± 0.011 | 0.050 ± 0.006 | 0.090 ± 0.009 | 0.10 ± 0.00 | 0.463 ± 0.008 |
| MSL | `None` (whole series) | 0.108 ± 0.013 | 0.314 ± 0.051 | 0.145 ± 0.022 | 0.789 ± 0.035 | 0.241 ± 0.016 | 0.369 ± 0.018 | 0.083 ± 0.004 | 0.149 ± 0.006 | 0.03 ± 0.01 | 0.401 ± 0.004 |
| MSL | `5000` | **0.119 ± 0.012** | 0.350 ± 0.045 | **0.164 ± 0.020** | **0.822 ± 0.032** | **0.296 ± 0.016** | **0.435 ± 0.017** | **0.097 ± 0.004** | **0.169 ± 0.005** | 0.03 ± 0.01 | 0.401 ± 0.004 |
| MSL | `2100` | 0.108 ± 0.014 | **0.388 ± 0.069** | 0.148 ± 0.023 | 0.638 ± 0.045 | 0.278 ± 0.028 | 0.387 ± 0.035 | 0.083 ± 0.004 | 0.146 ± 0.008 | 0.08 ± 0.01 | 0.401 ± 0.004 |

### Matched Quantile Threshold (`--threshold quantile`, `q=0.995`, `calib_frac=0.2`)

| Dataset | Model | Point F1 | Point-adj F1 | PA%K AUC | Event P | Event R | Event F1 | wEvent F1 | FA /1k | AUC-PR | wEv Skill(always_on) | AUC-PR Skill(always_on) | wEv Skill(late_only) | AUC-PR Skill(late_only) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SMAP | `ewma` | 0.327 | 0.570 | 0.371 | 0.267 | 0.779 | 0.397 | 0.277 | 2.74 | 0.401 | +0.072 | +0.316 | -0.155 | +0.211 |
| SMAP | `telemanom` | **0.360 ± 0.015** | 0.456 ± 0.011 | **0.392 ± 0.015** | 0.135 ± 0.002 | **0.902 ± 0.008** | 0.235 ± 0.003 | 0.201 ± 0.002 | 3.78 ± 0.17 | **0.474 ± 0.008** | -0.027 | +0.399 | -0.278 | +0.307 |
| MSL | `ewma` | 0.110 | 0.530 | 0.148 | 0.111 | 0.806 | 0.195 | 0.151 | 13.63 | 0.378 | -0.081 | +0.293 | -0.226 | +0.218 |
| MSL | `telemanom` | **0.211 ± 0.007** | 0.373 ± 0.063 | **0.265 ± 0.013** | 0.311 ± 0.014 | **0.824 ± 0.058** | **0.451 ± 0.020** | **0.361 ± 0.013** | 2.83 ± 0.12 | **0.416 ± 0.003** | **+0.186** | +0.336 | **+0.076** | +0.266 |

---

## 6. Re-Implementation Scope & Pending Work

Our `TelemanomLSTM` is a PyTorch re-implementation of Hundman et al. (KDD 2018, `arXiv:1802.04431`), not a port of the reference Keras codebase (`1-step-ahead` prediction, `window=100`, `hidden=80`, `epochs=20`, `smooth_span=30`, `prune_p=0.13`, `merge_gap=10`).

### Pending Next Steps
1. **`prune_p` and `smooth_span` ablation:** Sweep `prune_p` (`0`, `0.05`, `0.13`) at `threshold_window=2100`, plus `smooth_span`, and compute paired bootstrap diffs against `late_only` and `ewma` (already wired into `scripts/bootstrap_cis.py` and `notebooks/colab_telemanom_unified.ipynb`).
2. **Reference `khundman/telemanom` comparison:** Run the original `khundman/telemanom` Keras codebase directly on SMAP/MSL and verify paper recall figures against `TelemanomLSTM`.
3. **ESA-ADB Mission 1 Subset & official pipeline** (after `v0.2`).
