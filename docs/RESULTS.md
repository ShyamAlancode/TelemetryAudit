# Results & Findings

> **Scope of current results:** This document reports observed results on the **full NASA SMAP (55 channels)** and **MSL (27 channels)** datasets for all 6 models (`random`, `persistence`, `zscore`, `ewma`, `iforest`, and our re-implemented `telemanom` LSTM) across 3 seeds (`[0, 1, 2]`). `ESA-ADB` runs are pending execution.

---

## 1. Headline Findings on Real NASA Data

1. **Point-Adjust Inverts Model Rankings:**
   - **SMAP (55 channels, 444,035 test steps, 57,043 anomalous steps):**
     `random` scores **0.953 ± 0.006 PA-F1** vs. **0.011 Point-F1** (inflation **+0.942**), outscoring every real detector under PA-F1—including `ewma` (**0.577 PA-F1**, **0.340 Point-F1**, **0.412 AUC-PR**) and `telemanom` (**0.139 PA-F1**, **0.473 AUC-PR**).
   - **MSL (27 channels, 73,729 test steps, 7,766 anomalous steps):**
     `random` scores **0.836 ± 0.039 PA-F1** vs. **0.010 ± 0.002 Point-F1** (inflation **+0.826**), outscoring `iforest` (**0.427 PA-F1**, best **Event-F1 = 0.444**) and `telemanom` (**0.314 PA-F1**, best **AUC-PR = 0.401**).

2. **Why `TelemanomLSTM` Looks Worse Under PA-F1 Despite Having the Best Ranking & Precision:**
   - On both SMAP and MSL, `telemanom` achieves the **highest AUC-PR** (**0.473** on SMAP, **0.401** on MSL), the **highest Event Precision** (**0.852** on SMAP, **0.789** on MSL), and near-zero false alarms (**0.01/1k** on SMAP, **0.03/1k** on MSL).
   - However, its conservative nonparametric dynamic thresholding + sequence pruning (`prune_p=0.13`) suppresses weaker anomalies (**Event Recall = 0.217** on SMAP, **0.241** on MSL), so it misses many segments. Under PA-F1, missing a segment costs 100% of that segment's points, whereas `random` (`FA/1k = 4.71–5.10`) hits most long segments at least once and gets full-segment credit.

---

## 2. NASA SMAP Results (55 Series, Seeds `[0, 1, 2]`)

| Model | Point F1 | Point-adj F1 | Inflation (PA - PW) | Event P | Event R | Event F1 | False alarms /1k | AUC-PR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 0.011 | 0.953 ± 0.006 | 0.942 ± 0.006 | 0.139 ± 0.003 | 0.546 ± 0.056 | 0.221 ± 0.008 | 4.71 ± 0.12 | 0.125 |
| persistence | 0.113 | 0.855 | 0.742 | 0.355 | 0.739 | 0.480 | 9.08 | 0.182 |
| zscore | 0.203 | 0.864 | 0.660 | 0.182 | 0.826 | 0.298 | 2.32 | 0.252 |
| ewma | 0.340 | 0.577 | 0.237 | 0.268 | 0.783 | 0.399 | 2.77 | 0.412 |
| iforest | 0.249 ± 0.039 | 0.605 ± 0.030 | 0.356 ± 0.010 | 0.237 ± 0.002 | 0.531 ± 0.018 | 0.328 ± 0.002 | 1.56 ± 0.11 | 0.267 ± 0.003 |
| telemanom | 0.017 ± 0.001 | 0.139 ± 0.098 | 0.123 ± 0.097 | 0.852 ± 0.032 | 0.217 ± 0.012 | 0.346 ± 0.014 | 0.01 ± 0.00 | 0.473 ± 0.006 |

![SMAP inflation](smap_baselines_inflation.png)

Reproduced on Colab T4 GPU with:
```bash
telemetryaudit run --dataset smap --data-root archive --models random persistence zscore ewma iforest telemanom --seeds 0 1 2 --epochs 20 --out results_smap
```

---

## 3. NASA MSL Results (27 Series, Seeds `[0, 1, 2]`)

| Model | Point F1 | Point-adj F1 | Inflation (PA - PW) | Event P | Event R | Event F1 | False alarms /1k | AUC-PR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 0.010 ± 0.002 | 0.836 ± 0.039 | 0.826 ± 0.037 | 0.099 ± 0.018 | 0.509 ± 0.069 | 0.166 ± 0.029 | 5.10 ± 0.29 | 0.123 ± 0.001 |
| persistence | 0.077 | 0.623 | 0.545 | 0.139 | 0.833 | 0.239 | 19.87 | 0.192 |
| zscore | 0.111 | 0.551 | 0.440 | 0.305 | 0.583 | 0.401 | 2.13 | 0.237 |
| ewma | 0.110 | 0.530 | 0.420 | 0.111 | 0.806 | 0.195 | 13.63 | 0.378 |
| iforest | 0.158 ± 0.003 | 0.427 ± 0.013 | 0.268 ± 0.015 | 0.355 ± 0.014 | 0.593 ± 0.026 | 0.444 ± 0.008 | 2.32 ± 0.14 | 0.251 ± 0.001 |
| telemanom | 0.108 ± 0.011 | 0.314 ± 0.041 | 0.206 ± 0.033 | 0.789 ± 0.029 | 0.241 ± 0.013 | 0.369 ± 0.015 | 0.03 ± 0.01 | 0.401 ± 0.003 |

![MSL inflation](msl_baselines_inflation.png)

Reproduced on Colab T4 GPU with:
```bash
telemetryaudit run --dataset msl --data-root archive --models random persistence zscore ewma iforest telemanom --seeds 0 1 2 --epochs 20 --out results_msl
```

---

## 4. Comparison to Hundman et al. (KDD 2018) & Differences

Our `TelemanomLSTM` is a **re-implementation**, not an exact port of the reference Keras codebase. Key differences that explain why our thresholded recall (`0.217` SMAP / `0.241` MSL) is lower than the paper's headline event recall while `AUC-PR` (`0.473` / `0.401`) and `Event Precision` (`0.852` / `0.789`) are strong:
- **1-step-ahead prediction** vs. the reference model's multi-step prediction horizon (`n_predictions=10`).
- **Global test-series thresholding** (`threshold_window=None`) vs. per-batch windowed thresholding in the reference implementation.
- **Training budget & architecture**: `window=100`, `hidden=80`, `epochs=20` with early stopping (`patience=3`), `smooth_span=30`, `prune_p=0.13`, `merge_gap=10`.

---

## 5. Pending Runs

- **ESA-ADB Mission 1 Subset:** Download Mission 1 from Zenodo (`arXiv:2406.17826`), evaluate with `telemetryaudit run --dataset csv ...`, and run ESA-ADB's official evaluation pipeline separately for comparison.
