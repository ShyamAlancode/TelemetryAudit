# Methodology

## Protocol
For each channel: fit a fresh detector on `train`, score `test` (the last training rows
are given as context so the first test points get a score), threshold, evaluate against
`labels`. Counts are summed across channels (micro-average), then metrics are derived.
`auc_pr`, `oracle_pw_f1`, and `oracle_pa_f1` are macro-averaged across channels that contain
anomalies (and oracle F1 tunes a separate threshold per channel), so they are not directly
comparable to pooled micro-averaged F1.
Repeat for several seeds; report mean ± sample std (`ddof=1` in `aggregate()`). Note that deterministic baselines (`persistence`, `zscore`, `ewma`) have zero seed variance (`std = 0`); real uncertainty is across channels, quantified via `bootstrap_channel_ci` (`scripts/bootstrap_cis.py`).

## Dataset notes (SMAP/MSL)
* `load_smap_msl` iterates over rows in `labeled_anomalies.csv`.
  * **SMAP:** `55` rows across `54` unique `chan_id`s (`444,035` total test steps, `57,043` anomalous steps = `12.85%`, `69` anomaly segments; `95.6%` of anomalous steps fall in the second half of test series). `P-2` (`8,209` test steps) appears twice with two different `anomaly_sequences` (`[[5350, 6575]]` and `[[5300, 6420]]`); passing `--dedup-channels` merges duplicate `chan_id` rows into a union label vector (`54` series, `435,826` test steps).
  * **MSL:** `27` unique channels (`73,729` total test steps, `7,766` anomalous steps = `10.53%`, `36` anomaly segments; `80.5%` of anomalous steps fall in the second half of test series).

## Thresholding policy (important for fairness)
* All baselines share one label-free rule: alarm when score > the `alert_quantile`
  (default 0.995) of calibration scores. To avoid in-sample bias for fitted models
  (`iforest`, `telemanom` in quantile mode), `Detector.fit` holds out the trailing
  `calib_frac=0.2` of `series.train` for threshold calibration whenever `train` is
  sufficiently long (`n_cal >= 50` and `n_fit >= 100`).
* Telemanom uses its own nonparametric dynamic thresholding + pruning on the smoothed
  prediction errors (`models/thresholding.py`).
* `oracle_*_f1` columns use labels to pick the best threshold. They are upper bounds, not
  deployable results, and exist to separate "bad scores" from "bad thresholds".

## Metrics (see `metrics.py` docstring for definitions)
point-wise F1, point-adjusted F1, PA%K F1 (`point_adjust_k` / `pa_k_f1`), event precision / recall / F1, false alarms per 1,000 test steps, AUC-PR (threshold-free), oracle F1.

Event precision counts a predicted segment as correct if it overlaps any true segment, so
it is sensitive to how alarms fragment; read it together with false alarms per 1k steps.

## Null-model audit (`audit.py`)
`null_audit` compares observed metrics against `n_shifts` random circular shifts of each channel's binary predictions (`p_value` floor is `1 / (n_shifts + 1)`, e.g. `0.0010` for 1,000 shifts). Because SMAP/MSL anomalies are heavily concentrated late in the test series, `null_audit` also supports `max_shift` (local shifts) and `positional_baseline` (late-only random alarms).

## What is NOT implemented yet
* VUS-PR / affiliation metrics (validate against the authors' reference code if you add them).
* ESA-ADB's official evaluation pipeline. `data/esa_adb.py` is a generic table loader; the
  real ESA-ADB file layout was not available when this was written.
* Per-batch dynamic thresholding is supported (`threshold_window`) but untuned.
* Multi-step-ahead prediction as in the reference Telemanom code (`khundman/telemanom`).

## Honest-reporting checklist
- [x] Say "re-implemented" unless numbers match the paper closely.
- [x] Report seeds and std (and channel-level bootstrap CIs for deterministic models).
- [x] Report the threshold rule used for every model.
- [x] Verify dataset statistics (anomaly counts, sizes) against `labeled_anomalies.csv` before quoting them.
