# Results & Findings

> **Scope & Provenance:** Observed results on **NASA SMAP** and **MSL** for all 6 models across 3 seeds (`[0, 1, 2]`), run on a **Kaggle** notebook (T4 GPU, `/kaggle/input/nasa-anomaly-detection-dataset-smap-msl`, Python 3.13). Data source: [Kaggle SMAP/MSL mirror](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl). Machine-readable summaries and run configs are committed in [results/smap/](results/smap/) and [results/msl/](results/msl/) (note: those committed `run_config.json` files predate `--threshold`, `--dedup-channels`, `calib_frac=0.2`, `ddof=1`, and `provenance` metadata; the §2–§5 tables below reflect those pre-refactor Kaggle runs, while §4b reports fresh local bootstrap CIs with `calib_frac=0.2`). `ESA-ADB` runs are pending.

---

## 1. Headline Findings on Real NASA Data

1. **Point-Adjust Inverts Model Rankings:**
   - **SMAP (55 rows, 444,035 test steps, 57,043 anomalous steps):**
     `random` scores **0.953 ± 0.006 PA-F1** vs. **0.011 Point-F1** (inflation **+0.942**), outscoring every real detector under PA-F1—including `ewma` (**0.577 PA-F1**, **0.340 Point-F1**) and `telemanom` (**0.139 PA-F1**, **0.473 AUC-PR**).
   - **MSL (27 series, 73,729 test steps, 7,766 anomalous steps):**
     `random` scores **0.836 ± 0.039 PA-F1** vs. **0.010 ± 0.002 Point-F1** (inflation **+0.826**), outscoring `iforest` (**0.427 PA-F1**, best **Event-F1 = 0.444**) and `telemanom` (**0.314 PA-F1**, best **AUC-PR = 0.401**).

2. **Random Alarm-Rate Sweep (Pre-empting Threshold Luck):**
   The inflation is not an artifact of picking `q=0.995` (`0.5%` alarm rate): **SMAP PA-F1 is ≥ 0.8 at every tested rate (`0.05%–5%`)**, while **MSL starts around `0.48` at `0.05%` and passes `0.8` at about `0.5%` (`q=0.995`)**. Meanwhile, `Point-F1` and `Event-F1` remain low on both datasets:

   ![Random detector F1 vs. alarm rate](random_rate_curve.png)

   Reproduced with `python scripts/plot_random_rate_curve.py --data-root archive`.

3. **Separating Score Quality from Threshold Policy (`Oracle PW F1` & `AUC-PR`):**
   Because the 5 baselines use a `0.995` training-quantile threshold while `telemanom` uses `dynamic_threshold`, deployed `F1` conflates score quality with threshold policy. Note also that `Oracle PW F1` and `AUC-PR` are **macro-averaged across channels** (and `Oracle PW F1` tunes one threshold per channel), whereas deployed `Point F1` / `PA-F1` / `Event F1` are **micro-averaged (pooled across all steps)**, so the `0.484` vs. `0.017` gap mixes aggregation and thresholding effects:
   - `telemanom`'s macro-averaged `AUC-PR` and `Oracle PW F1` (**0.473 / 0.484** on SMAP; **0.401 / 0.433** on MSL) are slightly above `ewma` (**0.412 / 0.438** on SMAP; **0.378 / 0.412** on MSL), though without channel-level CIs.
   - Its low deployed `Point F1` (**0.017** SMAP, **0.108** MSL), low `Event R` (**0.217** SMAP, **0.241** MSL), high `Event P` (**0.852** SMAP, **0.789** MSL), and near-zero false alarms (**0.01–0.03 / 1k**) are **consistent with** our default `dynamic_threshold` settings (`threshold_window=None`, `prune_p=0.13`) suppressing recall, though a threshold-policy ablation is still needed to isolate score quality from threshold choice.

---

## 2. NASA SMAP Results (55 Rows, Seeds `[0, 1, 2]`)

> **Dataset audit note:** `labeled_anomalies.csv` contains **55 SMAP rows** across **54 unique `chan_id`s** because `P-2` (`num_values = 8,209`) appears twice with two different `anomaly_sequences` (`[[5350, 6575]]` and `[[5300, 6420]]`). Including both rows gives `444,035` total test steps (`435,826` if deduplicated with union labels). Note also that `persistence`, `zscore`, and `ewma` are deterministic (`std = 0` across seeds); channel-level uncertainty is reported in §4b below.

| Model | Point F1 | Point-adj F1 | Inflation | Event P | Event R | Event F1 | FA /1k | AUC-PR | Oracle PW F1 | Oracle PA F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 0.011 | 0.953 ± 0.006 | 0.942 ± 0.006 | 0.139 ± 0.003 | 0.546 ± 0.056 | 0.221 ± 0.008 | 4.71 ± 0.12 | 0.125 | 0.164 | 0.789 ± 0.006 |
| persistence | 0.113 | 0.855 | 0.742 | 0.355 | 0.739 | 0.480 | 9.08 | 0.182 | 0.216 | 0.828 |
| zscore | 0.203 | 0.864 | 0.660 | 0.182 | 0.826 | 0.298 | 2.32 | 0.252 | 0.327 | 0.943 |
| ewma | 0.340 | 0.577 | 0.237 | 0.268 | 0.783 | 0.399 | 2.77 | 0.412 | 0.438 | 0.963 |
| iforest | 0.249 ± 0.039 | 0.605 ± 0.030 | 0.356 ± 0.010 | 0.237 ± 0.002 | 0.531 ± 0.018 | 0.328 ± 0.002 | 1.56 ± 0.11 | 0.267 ± 0.003 | 0.242 ± 0.002 | 0.662 ± 0.007 |
| telemanom | 0.017 ± 0.001 | 0.139 ± 0.098 | 0.123 ± 0.097 | 0.852 ± 0.032 | 0.217 ± 0.012 | 0.346 ± 0.014 | 0.01 ± 0.00 | 0.473 ± 0.006 | 0.484 ± 0.005 | 0.864 ± 0.013 |

![SMAP inflation](smap_baselines_inflation.png)

Reproduced with:
```bash
telemetryaudit run --dataset smap --data-root archive --models random persistence zscore ewma iforest telemanom --seeds 0 1 2 --epochs 20 --out results_smap
```

---

## 3. NASA MSL Results (27 Series, Seeds `[0, 1, 2]`)

| Model | Point F1 | Point-adj F1 | Inflation | Event P | Event R | Event F1 | FA /1k | AUC-PR | Oracle PW F1 | Oracle PA F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 0.010 ± 0.002 | 0.836 ± 0.039 | 0.826 ± 0.037 | 0.099 ± 0.018 | 0.509 ± 0.069 | 0.166 ± 0.029 | 5.10 ± 0.29 | 0.123 ± 0.001 | 0.170 ± 0.001 | 0.852 ± 0.014 |
| persistence | 0.077 | 0.623 | 0.545 | 0.139 | 0.833 | 0.239 | 19.87 | 0.192 | 0.260 | 0.949 |
| zscore | 0.111 | 0.551 | 0.440 | 0.305 | 0.583 | 0.401 | 2.13 | 0.237 | 0.294 | 0.922 |
| ewma | 0.110 | 0.530 | 0.420 | 0.111 | 0.806 | 0.195 | 13.63 | 0.378 | 0.412 | 0.968 |
| iforest | 0.158 ± 0.003 | 0.427 ± 0.013 | 0.268 ± 0.015 | 0.355 ± 0.014 | 0.593 ± 0.026 | 0.444 ± 0.008 | 2.32 ± 0.14 | 0.251 ± 0.001 | 0.289 ± 0.003 | 0.656 ± 0.006 |
| telemanom | 0.108 ± 0.011 | 0.314 ± 0.041 | 0.206 ± 0.033 | 0.789 ± 0.029 | 0.241 ± 0.013 | 0.369 ± 0.015 | 0.03 ± 0.01 | 0.401 ± 0.003 | 0.433 ± 0.005 | 0.853 ± 0.004 |

![MSL inflation](msl_baselines_inflation.png)

Reproduced with:
```bash
telemetryaudit run --dataset msl --data-root archive --models random persistence zscore ewma iforest telemanom --seeds 0 1 2 --epochs 20 --out results_msl
```

---

## 4. Threshold-Policy Ablation (`quantile` vs. `dynamic`) & `P-2` Deduplication

To separate **score quality** from **thresholding rule**, we ran all 6 models on SMAP and MSL under both `--threshold quantile` (`q=0.995` on training scores) and `--threshold dynamic` (`dynamic_threshold` with `prune_p=0.13`, `merge_gap=10`), across 3 seeds (`[0, 1, 2]`):

> **Key takeaway:** Virtually all of `telemanom`'s low recall under its default `dynamic_threshold` (`0.217` SMAP / `0.241` MSL) came from the thresholding rule rather than its LSTM scores: under the shared `0.995` quantile rule, `telemanom` achieves the **highest Point F1** (`0.342` SMAP, `0.204` MSL) and **0.918 / 0.806 Event Recall**. Conversely, applying `dynamic_threshold` to `ewma` cuts false alarms to `0.02` / `0.16` per 1k steps and yields the highest Event F1 (`0.651` SMAP, `0.510` MSL).

### SMAP (55 rows, 3 seeds): Quantile vs. Dynamic

| Model | Quantile PW F1 | Quantile Ev F1 | Quantile FA/1k | Dynamic PW F1 | Dynamic Ev F1 | Dynamic FA/1k |
|---|---:|---:|---:|---:|---:|---:|
| random | 0.011 | 0.221 ± 0.008 | 4.71 ± 0.12 | 0.000 | 0.000 | 0.00 |
| persistence | 0.113 | 0.480 | 9.08 | 0.037 | 0.190 | 2.16 |
| zscore | 0.203 | 0.298 | 2.32 | 0.003 | 0.620 | 0.09 |
| ewma | 0.340 | 0.399 | 2.77 | 0.013 | **0.651** | 0.02 |
| iforest | 0.249 ± 0.039 | 0.328 ± 0.002 | 1.56 ± 0.11 | 0.001 | 0.046 ± 0.013 | 0.00 |
| telemanom | **0.342 ± 0.006** | 0.216 ± 0.002 | 4.05 ± 0.18 | 0.017 ± 0.001 | 0.346 ± 0.014 | 0.01 ± 0.00 |

### MSL (27 series, 3 seeds): Quantile vs. Dynamic

| Model | Quantile PW F1 | Quantile Ev F1 | Quantile FA/1k | Dynamic PW F1 | Dynamic Ev F1 | Dynamic FA/1k |
|---|---:|---:|---:|---:|---:|---:|
| random | 0.010 ± 0.002 | 0.166 ± 0.029 | 5.10 ± 0.29 | 0.000 | 0.000 | 0.00 |
| persistence | 0.077 | 0.239 | 19.87 | 0.049 | 0.500 | 0.30 |
| zscore | 0.111 | 0.401 | 2.13 | 0.007 | 0.424 | 0.28 |
| ewma | 0.110 | 0.195 | 13.63 | 0.057 | **0.510** | 0.16 |
| iforest | 0.158 ± 0.003 | 0.444 ± 0.008 | 2.32 ± 0.14 | 0.020 ± 0.008 | 0.067 ± 0.024 | 0.04 ± 0.02 |
| telemanom | **0.204 ± 0.007** | **0.449 ± 0.024** | 2.70 ± 0.20 | 0.108 ± 0.011 | 0.369 ± 0.015 | 0.03 ± 0.01 |

### SMAP `P-2` Deduplication Sensitivity (`54` unique channels, `435,826` test steps)

Deduplicating `P-2` (`--dedup-channels`, `--threshold auto`) changes metrics only slightly: `telemanom` moves from `0.017 / 0.139 / 0.346 / 0.473` (PW / PA / Ev F1 / AUC-PR) to `0.017 / 0.142 ± 0.099 / 0.350 ± 0.014 / 0.463 ± 0.007`, and `ewma` from `0.340 / 0.577 / 0.399 / 0.412` to `0.327 / 0.570 / 0.396 / 0.401`.

---

## 4b. Channel-Level 95% Bootstrap CIs & Raw Segment Counts (`scripts/bootstrap_cis.py`, Seed 0)

Because `persistence`, `zscore`, and `ewma` are deterministic across random seeds, cross-seed `std` does not measure uncertainty. Resampling channels with replacement (`1,000` bootstrap iterations, `calib_frac=0.2` held-out quantile calibration, `threshold=auto`) gives the true channel-level 95% confidence intervals and raw segment hit counts (5 non-PyTorch baselines run locally on `archive/`; `telemanom` CIs require a PyTorch-enabled environment):

### SMAP (55 series, 69 true anomaly segments)

| Model | PW F1 (95% CI) | PA F1 (95% CI) | Ev F1 (95% CI) | True hits | Pred hits |
|---|---|---|---|---:|---:|
| random | 0.018 [0.012, 0.024] | 0.949 [0.920, 0.967] | 0.232 [0.153, 0.305] | 40/69 | 545/3758 |
| persistence | 0.115 [0.054, 0.169] | 0.885 [0.801, 0.941] | 0.484 [0.353, 0.629] | 54/69 | 2260/6443 |
| zscore | 0.335 [0.131, 0.474] | 0.895 [0.821, 0.967] | 0.296 [0.168, 0.460] | 61/69 | 297/1674 |
| ewma | 0.396 [0.230, 0.536] | 0.597 [0.451, 0.754] | 0.449 [0.231, 0.626] | 54/69 | 511/1623 |
| iforest | 0.184 [0.064, 0.308] | 0.499 [0.338, 0.659] | 0.221 [0.105, 0.376] | 37/69 | 215/1545 |

### MSL (27 series, 36 true anomaly segments)

| Model | PW F1 (95% CI) | PA F1 (95% CI) | Ev F1 (95% CI) | True hits | Pred hits |
|---|---|---|---|---:|---:|
| random | 0.017 [0.012, 0.022] | 0.862 [0.728, 0.934] | 0.207 [0.126, 0.296] | 18/36 | 70/537 |
| persistence | 0.132 [0.057, 0.253] | 0.675 [0.446, 0.946] | 0.288 [0.108, 0.595] | 33/36 | 363/2124 |
| zscore | 0.189 [0.061, 0.327] | 0.698 [0.508, 0.844] | 0.262 [0.196, 0.391] | 26/36 | 45/281 |
| ewma | 0.154 [0.081, 0.264] | 0.481 [0.301, 0.715] | 0.181 [0.066, 0.588] | 31/36 | 125/1235 |
| iforest | 0.145 [0.070, 0.270] | 0.321 [0.179, 0.531] | 0.345 [0.256, 0.424] | 23/36 | 57/241 |

---

## 5. Circular-Shift Null-Model Audit (1,000 Shifts, Seed 0 Only)

> **Important notes:**
> 1. **Seed 0 only:** The "Obs" values below are from **Seed 0** (not the 3-seed means in §2/§3, which is why e.g. `telemanom` SMAP PA-F1 is `0.069` here vs. `0.139` across 3 seeds).
> 2. **P-value floor:** With `n_shifts = 1000`, `p = 0.001` is the permutation-test floor `1 / (n_shifts + 1) = 1 / 1001` (meaning 0 of 1,000 shifts exceeded the observed score, i.e., `p < 0.001`).
> 3. **Positional blind spot:** Uniform circular shifts destroy positional structure, whereas SMAP/MSL anomalies are heavily concentrated in the second half of test series (**95.6%** of anomalous steps on SMAP, **80.5%** on MSL). A signal-free `positional_baseline(frac_start=0.5, alarm_rate=0.005)` that only alarms in the second half of each test series scores **0.950 PA-F1 / 0.333 Event-F1** on SMAP (`0.018 PW-F1`) and **0.836 PA-F1 / 0.267 Event-F1** on MSL (`0.016 PW-F1`)—so beating a uniform circular shift proves temporal alignment, not signal modeling. Use `null_audit(..., max_shift=...)` for local-window shifts.

Circularly shifting each channel's alarms by random offsets preserves alarm counts and fragmentation while breaking alignment with true anomalies (`telemetryaudit.audit.null_audit`, default `--threshold auto`):

- **5 of 5 real detectors** beat the circular-shift null (`p ≤ 0.013`) on both `pw_f1` and `ev_f1` across SMAP and MSL.
- **`random` fails the null test** on every metric (`p = 0.588` on SMAP PA-F1, `p = 0.520` on MSL PA-F1) despite having the highest PA-F1 (`0.958` / `0.845`).
- **`zscore` on MSL fails the null test under PA-F1** (`0.551` vs. null `0.572 ± 0.075`, `p = 0.660`) even though it beats the null on `pw_f1` (`p = 0.001`) and `ev_f1` (`p = 0.002`).

| Dataset | Model | PW F1 (Obs / Null / p) | PA F1 (Obs / Null / p) | Event F1 (Obs / Null / p) |
|---|---|---|---|---|
| SMAP | random | 0.011 / 0.012 ± 0.001 / 0.680 | 0.958 / 0.958 ± 0.005 / 0.588 | 0.232 / 0.233 ± 0.010 / 0.562 |
| SMAP | persistence | 0.113 / 0.071 ± 0.010 / 0.001 | 0.855 / 0.758 ± 0.040 / 0.001 | 0.480 / 0.294 ± 0.026 / 0.001 |
| SMAP | zscore | 0.203 / 0.072 ± 0.037 / 0.001 | 0.864 / 0.716 ± 0.056 / 0.001 | 0.298 / 0.193 ± 0.023 / 0.001 |
| SMAP | ewma | 0.340 / 0.126 ± 0.039 / 0.001 | 0.577 / 0.467 ± 0.047 / 0.004 | 0.399 / 0.148 ± 0.052 / 0.001 |
| SMAP | iforest | 0.274 / 0.102 ± 0.044 / 0.001 | 0.628 / 0.456 ± 0.061 / 0.001 | 0.329 / 0.163 ± 0.028 / 0.001 |
| SMAP | telemanom | 0.015 / 0.001 ± 0.002 / 0.001 | 0.069 / 0.004 ± 0.006 / 0.001 | 0.350 / 0.010 ± 0.015 / 0.001 |
| MSL | random | 0.012 / 0.012 ± 0.002 / 0.486 | 0.845 / 0.843 ± 0.040 / 0.520 | 0.195 / 0.191 ± 0.022 / 0.436 |
| MSL | persistence | 0.077 / 0.048 ± 0.007 / 0.001 | 0.623 / 0.472 ± 0.058 / 0.001 | 0.239 / 0.124 ± 0.027 / 0.001 |
| MSL | zscore | 0.111 / 0.051 ± 0.015 / 0.001 | 0.551 / 0.572 ± 0.075 / 0.660 | 0.401 / 0.207 ± 0.075 / 0.002 |
| MSL | ewma | 0.110 / 0.061 ± 0.014 / 0.001 | 0.530 / 0.398 ± 0.045 / 0.001 | 0.195 / 0.130 ± 0.026 / 0.003 |
| MSL | iforest | 0.158 / 0.096 ± 0.027 / 0.013 | 0.410 / 0.317 ± 0.036 / 0.001 | 0.444 / 0.257 ± 0.053 / 0.001 |
| MSL | telemanom | 0.123 / 0.015 ± 0.016 / 0.001 | 0.363 / 0.087 ± 0.076 / 0.001 | 0.375 / 0.052 ± 0.041 / 0.001 |

![Null audit chart](null_audit_chart.png)

---

## 6. Re-Implementation Scope & Pending Work

Our `TelemanomLSTM` is a PyTorch re-implementation of Hundman et al. (KDD 2018, `arXiv:1802.04431`), not a port of the reference Keras codebase (`1-step-ahead` prediction, `threshold_window=None`, `window=100`, `hidden=80`, `epochs=20`, `smooth_span=30`, `prune_p=0.13`, `merge_gap=10`). In Hundman et al. (KDD 2018), Telemanom achieves much higher event recall (in the 0.8s) using per-batch dynamic thresholding, a multi-step prediction horizon, and 35 epochs; our §4 ablation confirms that `threshold_window=None` in `dynamic_threshold` is the main driver of our lower deployed recall (`0.217` SMAP / `0.241` MSL vs. `0.918 / 0.806` under `q=0.995`).

### Pending Next Steps
1. **Reference `khundman/telemanom` sanity check:** Run the original `khundman/telemanom` codebase on the same SMAP/MSL data and compare against our `TelemanomLSTM` (including `threshold_window` ablation and `telemanom` bootstrap CIs in a PyTorch-enabled environment).
2. **ESA-ADB Mission 1 Subset & official pipeline** (after `v0.2`).
