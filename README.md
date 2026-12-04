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
| Telemanom-style LSTM (PyTorch) | Implemented, **not yet run** (generated in an environment without PyTorch). Tests exist in `tests/test_telemanom.py` and skip without torch. Run them first. |
| SMAP/MSL loader | Implemented, **verified on real Kaggle archive** (55 SMAP + 27 MSL channels) |
| ESA-ADB | Only a generic CSV/Parquet loader + `events_to_labels`. **No official pipeline, real layout not verified.** |
| VUS-PR / affiliation | Not implemented |
| Results on real SMAP/MSL | **5 baselines run on full SMAP (55 ch) & MSL (27 ch), 3 seeds** — see [docs/RESULTS.md](docs/RESULTS.md). `TelemanomLSTM` and ESA-ADB still pending. |

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pip install torch            # only needed for the LSTM (CPU build is fine for small runs)
pytest -q
```

## Key Observed Results (Real SMAP & MSL Baselines)

Full tables and plots are in [docs/RESULTS.md](docs/RESULTS.md). On the real NASA datasets (3 seeds, 0.995 training-quantile threshold):

- **SMAP (55 channels):** A uniform `random` scorer gets **0.953 ± 0.006 Point-adj F1** vs. **0.011 Point F1** (inflation **+0.942**), outscoring `ewma` (**0.577 PA-F1**) despite `ewma` having **0.340 Point F1** and **0.412 AUC-PR** (vs. `0.125` for random).
- **MSL (27 channels):** A uniform `random` scorer gets **0.836 ± 0.039 Point-adj F1** vs. **0.010 ± 0.002 Point F1** (inflation **+0.826**), outscoring `iforest` (**0.427 PA-F1**) despite `iforest` having the best **Point F1 (0.158)** and **Event F1 (0.444)**.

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
  metrics.py            point / point-adjust / event-wise / false alarms / AUC-PR / oracle
  models/baselines.py   random, persistence, z-score, EWMA, Isolation Forest
  models/telemanom.py   LSTM predictor + smoothing + dynamic thresholding
  models/thresholding.py  Hundman-style nonparametric thresholding and pruning
  data/                 synthetic, SMAP/MSL, generic table (ESA-ADB-style) loaders
  evaluate.py report.py replay.py cli.py
tests/                  metric correctness (incl. random-scorer inflation), thresholding, data, baselines
docs/METHODOLOGY.md     protocol, threshold policy, limitations
scripts/                download script, toy sine-wave LSTM
```

## Roadmap (suggested order)
1. Run the tests; run `telemetryaudit demo`.
2. `scripts/toy_sine_lstm.py` to confirm the LSTM trains.
3. SMAP/MSL with `--limit 5`, then the full run with 3+ seeds.
4. Compare to the paper; document differences, never tune until numbers match.
5. ESA-ADB subset: prepare a table, run the same models, then run ESA-ADB's own pipeline separately.
6. Add VUS-PR / affiliation (validate against reference code), write up.

## References
* Hundman et al., *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*, KDD 2018, arXiv:1802.04431.
* Kotelnikov / ESA-ADB benchmark paper, arXiv:2406.17826 (verify citation details yourself).
* Read at least one published critique of point-adjust evaluation before writing up.

## License
MIT. Datasets keep their own licenses (ESA-ADB: CC BY 3.0 IGO).
