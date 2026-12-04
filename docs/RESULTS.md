# Results & Findings

> **Scope of current results:** This document reports observed results on the **full NASA SMAP (55 channels)** and **MSL (27 channels)** datasets for the five non-deep-learning baselines across 3 seeds (`[0, 1, 2]`). `TelemanomLSTM` and `ESA-ADB` runs are pending execution in an environment with working PyTorch / ESA-ADB data and are marked explicitly below.

---

## 1. Headline Finding: Point-Adjust Inverts Rankings on Real NASA Data

Under the standard point-adjust (PA) protocol, a **uniform random scorer** (`RandomScorer`, thresholded at the 0.995 training quantile) achieves state-of-the-art-looking F1 scores on both spacecraft datasets while having near-zero point-wise F1 and high false-alarm rates:

- **SMAP (55 channels, 444,035 test steps, 57,043 anomalous steps):**
  `random` scores **0.953 ± 0.006 PA-F1** vs. **0.011 Point-F1** (inflation **+0.942**), outranking `ewma` (**0.577 PA-F1**) even though `ewma` has **30× higher Point-F1 (0.340)** and **3.3× higher AUC-PR (0.412 vs. 0.125)**.
- **MSL (27 channels, 73,729 test steps, 7,766 anomalous steps):**
  `random` scores **0.836 ± 0.039 PA-F1** vs. **0.010 ± 0.002 Point-F1** (inflation **+0.826**), outranking `iforest` (**0.427 PA-F1**) even though `iforest` achieves the highest **Point-F1 (0.158)** and highest **Event-F1 (0.444)**.

### Why this happens
SMAP and MSL contain long contiguous anomaly segments. A detector that fires scattered, uncorrelated points (at ~0.5% rate) has a high probability of hitting at least one step inside each long segment; point-adjust then credits the *entire* segment as true positives. Meanwhile, more conservative detectors (`iforest`, `ewma`) that miss a few segments—or fire fewer stray spikes—are penalized heavily under PA-F1 despite much better precision, event-level F1, and AUC-PR.

---

## 2. NASA SMAP Results (55 Series, Seeds `[0, 1, 2]`)

| Model | Point F1 | Point-adj F1 | Inflation (PA - PW) | Event P | Event R | Event F1 | False alarms /1k | AUC-PR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 0.011 | 0.953 ± 0.006 | 0.942 ± 0.006 | 0.139 ± 0.003 | 0.546 ± 0.056 | 0.221 ± 0.008 | 4.71 ± 0.12 | 0.125 |
| persistence | 0.113 | 0.855 | 0.742 | 0.355 | 0.739 | 0.480 | 9.08 | 0.182 |
| zscore | 0.203 | 0.864 | 0.660 | 0.182 | 0.826 | 0.298 | 2.32 | 0.252 |
| ewma | 0.340 | 0.577 | 0.237 | 0.268 | 0.783 | 0.399 | 2.77 | 0.412 |
| iforest | 0.249 ± 0.039 | 0.607 ± 0.028 | 0.358 ± 0.012 | 0.237 ± 0.002 | 0.536 ± 0.012 | 0.329 | 1.56 ± 0.11 | 0.267 ± 0.003 |
| telemanom *(pending)* | — | — | — | — | — | — | — | — |

![SMAP baseline inflation](smap_baselines_inflation.png)

Reproduced with:
```bash
telemetryaudit run --dataset smap --data-root archive --models random persistence zscore ewma iforest --seeds 0 1 2 --out results_smap_baselines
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
| telemanom *(pending)* | — | — | — | — | — | — | — | — |

![MSL baseline inflation](msl_baselines_inflation.png)

Reproduced with:
```bash
telemetryaudit run --dataset msl --data-root archive --models random persistence zscore ewma iforest --seeds 0 1 2 --out results_msl_baselines
```

---

## 4. Pending Runs & Paper Comparison

1. **TelemanomLSTM (SMAP & MSL):**
   - Run with PyTorch enabled (`--models random persistence zscore ewma iforest telemanom --seeds 0 1 2 --epochs 20`).
   - Report as *"re-implemented"* and document differences from Hundman et al. (KDD 2018): 1-step-ahead prediction vs. multi-step horizon, default `window=100` / `epochs=20`, and full-series dynamic thresholding by default (`threshold_window=None`).
2. **ESA-ADB Mission 1 Subset:**
   - Download Mission 1 from Zenodo (`arXiv:2406.17826`), evaluate with `telemetryaudit run --dataset csv ...`, and run ESA-ADB's official evaluation pipeline separately for comparison.
