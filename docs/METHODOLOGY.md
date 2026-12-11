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
* `load_smap_msl` defaults to `dedup_channels=True` (pass `--no-dedup-channels` to keep raw CSV rows).
  * **SMAP:** `54` unique `chan_id`s (`435,826` total test steps, `55,972` anomalous steps = `12.84%`, `68` anomaly segments; `95.5%` of anomalous steps fall in the second half of test series; reproduced by `scripts/dataset_stats.py`). In `labeled_anomalies.csv`, `P-2` (`8,209` test steps) appears twice with overlapping `anomaly_sequences` (`[[5350, 6575]]` and `[[5300, 6420]]`), which `dedup_channels=True` merges into a single union label vector (`55` rows / `444,035` steps / `69` segments / `95.6%` late if `--no-dedup-channels` is passed).
  * **MSL:** `27` unique channels (`73,729` total test steps, `7,766` anomalous steps = `10.53%`, `36` anomaly segments; `80.5%` of anomalous steps fall in the second half of test series).

## Thresholding policy (important for fairness)
* All baselines share one label-free rule: alarm when score > the `alert_quantile`
  (default 0.995) of calibration scores. Models that fit parameters on `train`
  (`needs_heldout_calib = True` on `IsolationForestDetector` and `TelemanomLSTM`) hold
  out the trailing `calib_frac=0.2` of `series.train` for quantile calibration so they
  do not calibrate on in-sample scores. Non-fitted models (`random`, `positional`,
  `persistence`, `zscore`, `ewma`) calibrate on full `series.train` so finite-sample
  quantile variance does not inflate their alarm rate above `1 - alert_quantile`.
* Telemanom uses its own nonparametric dynamic thresholding + pruning on the smoothed
  prediction errors (`models/thresholding.py`).
* `oracle_*_f1` columns use labels to pick the best threshold. They are upper bounds, not
  deployable results, and exist to separate "bad scores" from "bad thresholds".

## Metrics (see `metrics.py` docstring for definitions)
point-wise F1, point-adjusted F1, PA%K F1 (`point_adjust_k` / `pa_k_f1`), PA%K AUC (`pa_k_auc`), event precision / recall / F1, overlap-weighted event precision / recall / F1 (`w_ev_precision`, `w_ev_recall`, `w_ev_f1`), skill score `(score - ref) / (1 - ref)` against `always_on` and `late_only`, false alarms per 1,000 test steps, AUC-PR (threshold-free), oracle F1.

Unweighted event precision counts a predicted segment as correct if it overlaps any true segment, so a single all-1s alarm (`always_on`) gets `Event F1 = 1.0` with `0` false alarms. `w_ev_precision` weights each predicted segment by its true-anomaly overlap fraction, and `w_ev_recall` weights each true segment by its flagged fraction, penalizing both over-long alarms (`always_on`) and sparse single-point hits (`random`, `positional`). Note also that `positional` and `late_only` are **benchmark diagnostics** informed by the dataset's late-anomaly skew, not deployable baselines.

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
