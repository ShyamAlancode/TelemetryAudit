# TelemetryAudit

**A re-evaluation harness for spacecraft telemetry anomaly detection.**
It re-implements a Telemanom-style LSTM (NASA JPL, Hundman et al., KDD 2018), adds trivial
baselines, and scores every method under both *inflated* (point-adjust) and *honest*
(point-wise, event-wise, false-alarm) metrics, so you can see how much of a headline score
survives.

> This is a re-evaluation study, not a new model. The headline question is:
> *"What does a random detector score under point-adjust?"*

![inflation demo](docs/synthetic_inflation_demo.png)

*Above: **synthetic data**, 8 channels, 3 seeds, produced by `telemetryaudit demo`. It shows the
mechanism (random alarms look good only under point-adjust), not a result about NASA data.*

## Status: read this first

| Part | State |
|---|---|
| Metrics (point, point-adjust, event-wise, false alarms/1k, AUC-PR, oracle F1) | Implemented, unit-tested |
| Baselines: random, persistence, rolling z-score, EWMA residual, Isolation Forest | Implemented, tested |
| Dynamic thresholding + pruning (from the paper's description) | Implemented, tested on synthetic errors |
| Telemanom-style LSTM (PyTorch) | Implemented, **verified** (`pytest` + `toy_sine_lstm.py` + full SMAP & MSL on Colab T4 GPU) |
| SMAP/MSL loader | Implemented, **verified on real Kaggle archive** (55 SMAP rows / 54 unique channels + 27 MSL channels) |
| ESA-ADB | Only a generic CSV/Parquet loader + `events_to_labels`. **No official pipeline, real layout not verified.** |
| VUS-PR / affiliation | Not implemented |
| Results on real SMAP/MSL | **All 6 models run on SMAP (55 rows, 54 unique) & MSL (27 ch), 3 seeds** — see [docs/RESULTS.md](docs/RESULTS.md). ESA-ADB still pending. |

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pip install torch            # only needed for the LSTM (CPU build is fine for small runs)
pytest -q
```

## Key Observed Results (Real SMAP & MSL)

Full tables, threshold-policy ablations, channel-level 95% bootstrap CIs, paired bootstrap differences, and dataset audit notes are in [docs/RESULTS.md](docs/RESULTS.md).

- **Point-adjust inflates random & positional alarms above every real detector:** Under the unified protocol (`dedup_channels=True`: **54** SMAP / **27** MSL channels, 3 seeds `[0, 1, 2]`, `ddof=1`), uniform `random` gets **0.956 ± 0.006 PA-F1** vs. **0.010 ± 0.001 Point F1** on SMAP (**0.841 ± 0.023** vs. **0.013 ± 0.002** on MSL). **PA%K** (`k=0.2, 0.5`) eliminates this inflation: `random` drops to **0.010 PA%20 F1** on SMAP (**0.013** on MSL), while `ewma` retains **0.383 PA%20 F1** on SMAP and `zscore` retains **0.220 PA%20 F1** on MSL.
- **Positional concentration alone rivals baselines on Event F1:** Because **95.6%** of SMAP and **80.5%** of MSL anomalous steps occur in the second half of test series, a signal-free `positional` baseline (random alarms only in the second half) scores **0.377 ± 0.010 Event F1** on SMAP and **0.262 ± 0.035** on MSL. Under a paired channel-level bootstrap, **none** of the 4 real baselines beat `positional` on SMAP Event F1 at 95% confidence, whereas **all 4** beat both `random` and `positional` on Point-wise F1.
- **Matched thresholds matter for Telemanom (earlier Kaggle PyTorch run):** Under the shared `q=0.995` training-quantile rule, `telemanom` ties `ewma` on SMAP Point F1 (**0.342 ± 0.006** vs. **0.340**; `0.204 ± 0.007` on MSL) with high Event Recall (**0.918** SMAP, **0.806** MSL) but low Event Precision (**~0.12** SMAP, **~0.31** MSL; **0.216** SMAP Event F1). Under its default whole-series `dynamic_threshold` (`threshold_window=None`, `prune_p=0.13`), recall drops to **0.217 / 0.241** (**0.139 ± 0.098 PA-F1** SMAP, **0.314 ± 0.041 PA-F1** MSL; **0.473 / 0.401 AUC-PR**). `TelemanomLSTM` is a 1-step-ahead PyTorch re-implementation rather than a port of `khundman/telemanom` (see [docs/RESULTS.md](docs/RESULTS.md) §6).
- **Circular-shift null audit ([audit.py](src/telemetryaudit/audit.py)):** Reproducible via `scripts/run_null_audit.py` (1,000 shifts, Seed 0) or `telemetryaudit run --save-preds` + `telemetryaudit audit`. Uniform circular shifts catch `random` (`p = 0.692` SMAP PA-F1, `p = 0.453` MSL PA-F1) and `iforest` (`p = 0.260` SMAP PW-F1), but `positional` beats the uniform null on every metric (`p ≤ 0.042`), motivating `max_shift` local shifts.

![Random detector vs alarm rate](docs/random_rate_curve.png)

![SMAP baseline inflation](docs/smap_baselines_inflation.png)

## Quick start (no downloads, no torch)

```bash
telemetryaudit demo                      # synthetic data, 5 baselines, 3 seeds -> results/
telemetryaudit replay --dataset synthetic --channel 1 --model ewma --plot replay.png
```

## On real data

```bash
bash scripts/download_smap_msl.sh        # check the URL inside first
telemetryaudit run --dataset smap --data-root data \
    --models random persistence zscore ewma iforest telemanom --seeds 0 1 2 --epochs 20
telemetryaudit run --dataset msl  --data-root data --models random zscore ewma telemanom
```

Start with `--limit 5` to check everything works before the full run (82 channels, one LSTM each).

For your own multi-channel table (e.g. a prepared ESA-ADB mission subset):

```bash
telemetryaudit run --dataset csv --csv channel_group.csv \
    --label-col label --time-col timestamp --train-frac 0.3 --models random zscore ewma iforest
```

Outputs in `results/`: `results.md` (the inflation table), `results_summary.csv`,
`results_raw.csv` (per seed), `inflation.png`, `run_config.json`.

## Python API

```python
from telemetryaudit.data import make_synthetic_dataset
from telemetryaudit.evaluate import run_experiment, aggregate
from telemetryaudit.models import RollingZScore, RandomScorer
from telemetryaudit.report import to_markdown

data = make_synthetic_dataset(n_channels=6)
df = run_experiment(data, {"zscore": lambda s: RollingZScore(seed=s),
                           "random": lambda s: RandomScorer(seed=s)}, seeds=[0, 1, 2])
print(to_markdown(aggregate(df)))
```

### Add your own model
Subclass `telemetryaudit.models.Detector`, implement `score(X, context=None)` (higher =
more anomalous, one value per row), optionally `_fit(train)` and `predict(...)`, and pass a
`seed -> detector` factory to `run_experiment`.

## Layout

```
src/telemetryaudit/
  metrics.py            point / point-adjust / PA%K / event-wise / false alarms / AUC-PR / oracle
  audit.py              circular-shift null-model audit & positional baseline
  models/baselines.py   random, persistence, z-score, EWMA, Isolation Forest
  models/telemanom.py   LSTM predictor + smoothing + dynamic thresholding
  models/thresholding.py  Hundman-style nonparametric thresholding and pruning
  data/                 synthetic, SMAP/MSL, generic table (ESA-ADB-style) loaders
  evaluate.py report.py replay.py cli.py
tests/                  metric correctness (incl. random-scorer inflation & PA%K), audit, thresholding, data, baselines
docs/METHODOLOGY.md     protocol, threshold policy, limitations
scripts/                download script, bootstrap CIs, null/rate plots, toy sine-wave LSTM
```

## Roadmap (suggested order)
1. Run the tests; run `telemetryaudit demo`.
2. `scripts/toy_sine_lstm.py` to confirm the LSTM trains.
3. SMAP/MSL with `--limit 5`, then the full run with 3+ seeds.
4. Compare to the paper; document differences, never tune until numbers match.
5. ESA-ADB subset: prepare a table, run the same models, then run ESA-ADB's own pipeline separately.
6. Add VUS-PR / affiliation (validate against reference code), write up.

## Related work

This repository is a **re-evaluation study** that replicates a known critique of point-adjust evaluation on spacecraft telemetry rather than proposing a new detector or discovering a new metric flaw:

* **Telemanom & SMAP/MSL:** Hundman et al., *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*, KDD 2018 (`arXiv:1802.04431`).
* **Point-adjust & PA%K critique:** Kim et al., *Towards a Rigorous Evaluation of Time-Series Anomaly Detection*, AAAI 2022 — showed that point-adjust inflates random and trivial detectors to state-of-the-art F1 and proposed `PA%K` (`point_adjust_k` in `metrics.py`); our SMAP/MSL results replicate this inflation effect.
* **SMAP/MSL benchmark flaws:** Wu & Keogh, *Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress*, IEEE TKDE 2021 — critiques SMAP/MSL triviality, unrealistic anomaly density, and label quality.
* **Comprehensive benchmark & metric taxonomies:** Schmidl et al., *Anomaly Detection in Time Series: A Comprehensive Evaluation* (TimeEval), VLDB 2022; Tatbul et al., *Precision and Recall for Time Series*, NeurIPS 2018; Garg et al., *An Evaluation of Anomaly Detection and Diagnosis in Multivariate Time Series*, IEEE TKDE 2022; Paparrizos et al., *Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection* (VUS-PR), VLDB 2022.
* **Spacecraft benchmarks & OIPR:** Kotelnikov et al. / ESA-ADB benchmark paper (`arXiv:2406.17826`), which critiques SMAP/MSL's small size and label density and introduces OIPR / event-based evaluation on ESA satellite telemetry.

## License
MIT. Datasets keep their own licenses (ESA-ADB: CC BY 3.0 IGO).
