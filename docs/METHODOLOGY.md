# Methodology

## Protocol
For each channel: fit a fresh detector on `train`, score `test` (the last training rows
are given as context so the first test points get a score), threshold, evaluate against
`labels`. Counts are summed across channels (micro-average), then metrics are derived.
`auc_pr`, `oracle_pw_f1`, and `oracle_pa_f1` are macro-averaged across channels that contain
anomalies (and oracle F1 tunes a separate threshold per channel), so they are not directly
comparable to pooled micro-averaged F1.
Repeat for several seeds; report mean ± std.

## Dataset notes (SMAP/MSL)
* `load_smap_msl` iterates over rows in `labeled_anomalies.csv`. In the released SMAP CSV,
  `P-2` (`8,209` test steps) appears twice with two different `anomaly_sequences`
  (`[[5350, 6575]]` and `[[5300, 6420]]`), giving 55 rows across 54 unique `chan_id`s
  (`444,035` total test steps; `435,826` if deduplicated once; `427,617` if `P-2` is dropped).
  Checking sensitivity with `P-2` deduplicated/dropped is pending.

## Thresholding policy (important for fairness)
* All baselines share one label-free rule: alarm when score > the `alert_quantile`
  (default 0.995) of that model's own **training** scores.
* Telemanom uses its own nonparametric dynamic thresholding + pruning on the smoothed
  prediction errors (`models/thresholding.py`).
* `oracle_*_f1` columns use labels to pick the best threshold. They are upper bounds, not
  deployable results, and exist to separate "bad scores" from "bad thresholds".

## Metrics (see `metrics.py` docstring for definitions)
point-wise F1, point-adjusted F1, event precision / recall / F1, false alarms per 1,000
test steps, AUC-PR (threshold-free), oracle F1.

Event precision counts a predicted segment as correct if it overlaps any true segment, so
it is sensitive to how alarms fragment; read it together with false alarms per 1k steps.

## What is NOT implemented yet
* VUS-PR / affiliation metrics (validate against the authors' reference code if you add them).
* ESA-ADB's official evaluation pipeline. `data/esa_adb.py` is a generic table loader; the
  real ESA-ADB file layout was not available when this was written.
* Per-batch dynamic thresholding is supported (`threshold_window`) but untuned.
* Multi-step-ahead prediction as in the reference Telemanom code.

## Honest-reporting checklist
- [ ] Say "re-implemented" unless numbers match the paper closely.
- [ ] Report seeds and std.
- [ ] Report the threshold rule used for every model.
- [ ] Verify dataset statistics (anomaly counts, sizes) against the original papers before quoting them.
