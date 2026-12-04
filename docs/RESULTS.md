# Results & Findings

> **Scope & Provenance:** Observed results on **NASA SMAP** and **MSL** for all 6 models across 3 seeds (`[0, 1, 2]`), run on Google Colab (T4 GPU, Python 3.13). Data source: [Kaggle SMAP/MSL mirror](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl). Machine-readable summaries and run configs are committed in [results/smap/](results/smap/) and [results/msl/](results/msl/). `ESA-ADB` runs are pending.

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

> **Dataset audit note:** `labeled_anomalies.csv` contains **55 SMAP rows** across **54 unique `chan_id`s** because `P-2` (`num_values = 8,209`) appears twice with two different `anomaly_sequences` (`[[5350, 6575]]` and `[[5300, 6420]]`). Including both rows gives `444,035` total test steps (`435,826` if deduplicated).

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

## 4. Re-Implementation Scope & Planned Ablations

Our `TelemanomLSTM` is a PyTorch re-implementation of Hundman et al. (KDD 2018, `arXiv:1802.04431`), not a port of the reference Keras codebase. Deliberate differences in the current run:
- **1-step-ahead prediction** vs. multi-step prediction horizon in the reference model.
- **Full-series dynamic thresholding** (`threshold_window=None`) vs. per-batch windowed thresholding.
- **Training & thresholding hyperparameters:** `window=100`, `hidden=80`, `epochs=20` with early stopping (`patience=3`), `smooth_span=30`, `prune_p=0.13`, `merge_gap=10`.

### Pending Next Experiments
1. **Threshold-policy ablation:** Run `dynamic_threshold` on the baselines' scores as well, so scores and thresholds are compared independently.
2. **Dynamic-threshold sensitivity grid:** Sweep `threshold_window`, `prune_p`, and `merge_gap` and report the full grid (without cherry-picking on test labels).
3. **Uncertainty & segment counts:** Add channel-level bootstrap confidence intervals alongside seed std, and report raw `ev_true_hit / ev_true_total` and `ev_pred_hit / ev_pred_total` counts.
4. **ESA-ADB Mission 1 Subset:** Download Mission 1 from Zenodo (`arXiv:2406.17826`), evaluate with `telemetryaudit run --dataset csv ...`, and run ESA-ADB's official evaluation pipeline separately for comparison.
