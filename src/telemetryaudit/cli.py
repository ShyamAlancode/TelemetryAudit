"""Command-line runner.

Examples
--------
telemetryaudit demo
telemetryaudit run --dataset synthetic --models random zscore ewma persistence iforest
telemetryaudit run --dataset smap --data-root data/ --models random zscore telemanom --seeds 0 1 2
telemetryaudit run --dataset csv --csv my_channel.csv --label-col label --time-col timestamp
telemetryaudit replay --dataset synthetic --channel 0 --model zscore --plot replay.png
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from pathlib import Path

from .audit import audit_to_markdown, null_audit
from .data import (
    load_smap_msl,
    load_table_series,
    make_synthetic_dataset,
)
from .evaluate import aggregate, run_experiment
from .models import MODEL_REGISTRY, torch_available
from .replay import replay
from .report import plot_inflation, plot_replay, to_markdown

DEFAULT_MODELS = [
    "random", "positional", "always_on", "late_only",
    "persistence", "zscore", "ewma", "iforest",
]


def _load(args):
    if args.dataset == "synthetic":
        return make_synthetic_dataset(n_channels=args.n_channels, seed=args.data_seed)
    if args.dataset in {"smap", "msl", "smap_msl"}:
        sc = {"smap": "SMAP", "msl": "MSL"}.get(args.dataset)
        return load_smap_msl(
            args.data_root,
            spacecraft=sc,
            limit=args.limit,
            dedup_channels=not args.no_dedup_channels,
        )
    if args.dataset == "csv":
        if not args.csv or not args.label_col:
            raise SystemExit("--dataset csv needs --csv and --label-col")
        return [
            load_table_series(c, label_col=args.label_col, time_col=args.time_col,
                              train_frac=args.train_frac)
            for c in args.csv
        ]
    raise SystemExit(f"unknown dataset {args.dataset}")


def _factories(names, args):
    facs = {}
    for n in names:
        if n not in MODEL_REGISTRY:
            raise SystemExit(f"unknown model '{n}'. choices: {sorted(MODEL_REGISTRY)}")
        if n == "telemanom" and not torch_available():
            print("! skipping 'telemanom': PyTorch is not installed (pip install torch)")
            continue
        cls = MODEL_REGISTRY[n]
        kw = {"alert_quantile": args.alert_quantile, "threshold_mode": args.threshold}
        if n == "telemanom":
            kw.update(
                epochs=args.epochs,
                window=args.window,
                threshold_window=args.threshold_window,
                verbose=False,
            )
        facs[n] = (lambda seed, cls=cls, kw=kw: cls(seed=seed, **kw))
    if not facs:
        raise SystemExit("no runnable models selected")
    return facs


def cmd_run(args):
    series = _load(args)
    print(f"Loaded {len(series)} series "
          f"({sum(len(s.test) for s in series)} test steps, "
          f"{int(sum(s.labels.sum() for s in series))} anomalous steps)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = run_experiment(
        series,
        _factories(args.models, args),
        seeds=args.seeds,
        save_preds_root=out if getattr(args, "save_preds", False) else None,
    )
    agg = aggregate(df)
    df.to_csv(out / "results_raw.csv", index=False)
    agg.to_csv(out / "results_summary.csv", index=False)
    md = to_markdown(agg, f"{args.dataset}: {len(series)} series, seeds={list(args.seeds)}")
    (out / "results.md").write_text(md)
    plot_inflation(agg, out / "inflation.png", f"{args.dataset}: F1 under three metrics")
    cfg = {k: v for k, v in vars(args).items() if k != "func"}
    cfg["provenance"] = _provenance()
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    print("\n" + md)
    print(f"Saved to {out}/ (results.md, results_summary.csv, results_raw.csv, inflation.png)")


def cmd_demo(args):
    args.dataset, args.models, args.seeds = "synthetic", DEFAULT_MODELS, [0, 1, 2]
    cmd_run(args)


def cmd_replay(args):
    series = _load(args)
    s = series[args.channel]
    det = _factories([args.model], args)[args.model](0)
    det.fit(s)
    replay(s, det, delay=args.delay, max_events=args.max_events)
    if args.plot:
        scores = det.score(s.test, context=s.train)
        plot_replay(s, scores, det.predict(s, scores), args.plot)
        print(f"Plot saved to {args.plot}")


def _provenance() -> dict[str, str | None]:
    import numpy as np
    import sklearn

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    torch_ver = None
    if torch_available():
        import torch

        torch_ver = torch.__version__
    return {
        "git_commit": commit,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch_ver,
    }


def _load_vec(path: str):
    import numpy as np

    if path.endswith(".npy"):
        return np.load(path).ravel()
    return np.loadtxt(path, delimiter=",").ravel()


def cmd_audit(args):
    if len(args.labels) != len(args.preds):
        raise SystemExit("--labels and --preds must have the same number of files")
    y_trues = [_load_vec(p) for p in args.labels]
    y_preds = [_load_vec(p) for p in args.preds]
    res = null_audit(
        y_trues, y_preds, n_shifts=args.n_shifts, seed=args.seed, max_shift=args.max_shift
    )
    print(audit_to_markdown(res, f"Circular-shift null audit ({args.n_shifts} shifts)"))


def _common(p):
    p.add_argument("--dataset", default="synthetic",
                   choices=["synthetic", "smap", "msl", "smap_msl", "csv"])
    p.add_argument("--data-root", default="data", help="SMAP/MSL folder")
    p.add_argument("--limit", type=int, default=None, help="max number of channels")
    p.add_argument("--no-dedup-channels", action="store_true",
                   help="keep duplicate chan_id rows in SMAP/MSL (e.g. P-2) instead of merging")
    p.add_argument("--n-channels", type=int, default=8, help="synthetic channels")
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--csv", nargs="+", help="csv/parquet table(s) for --dataset csv")
    p.add_argument("--label-col")
    p.add_argument("--time-col")
    p.add_argument("--train-frac", type=float, default=0.3)
    p.add_argument("--threshold", default="auto", choices=["auto", "quantile", "dynamic"],
                   help="thresholding rule: auto (model default), quantile, or dynamic")
    p.add_argument("--alert-quantile", type=float, default=0.995,
                   help="shared label-free threshold rule for quantile mode")
    p.add_argument("--epochs", type=int, default=20, help="Telemanom LSTM epochs")
    p.add_argument("--window", type=int, default=100, help="Telemanom LSTM input window")
    p.add_argument("--threshold-window", type=int, default=None,
                   help="per-batch window for dynamic_threshold (None = whole series)")
    p.add_argument("--out", default="results")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="telemetryaudit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="evaluate models under all metrics")
    _common(r)
    r.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    r.add_argument("--seeds", nargs="+", type=int, default=[0])
    r.add_argument("--save-preds", action="store_true",
                   help="save labels/ and preds/ .npy vectors under --out for `telemetryaudit audit`")
    r.set_defaults(func=cmd_run)

    d = sub.add_parser("demo", help="quick run on synthetic data (no downloads, no torch)")
    _common(d)
    d.set_defaults(func=cmd_demo)

    p = sub.add_parser("replay", help="stream one channel and print alerts")
    _common(p)
    p.add_argument("--channel", type=int, default=0, help="index into the loaded series list")
    p.add_argument("--model", default="zscore")
    p.add_argument("--delay", type=float, default=0.0, help="seconds per time step")
    p.add_argument("--max-events", type=int, default=None)
    p.add_argument("--plot", default=None, help="save a PNG of signal/alarms/scores")
    p.set_defaults(func=cmd_replay)

    a = sub.add_parser("audit", help="circular-shift null-model audit on saved predictions")
    a.add_argument("--labels", nargs="+", required=True, help=".npy/.csv label vector file(s)")
    a.add_argument("--preds", nargs="+", required=True, help=".npy/.csv prediction vector file(s)")
    a.add_argument("--n-shifts", type=int, default=1000, help="number of random circular shifts")
    a.add_argument("--max-shift", type=int, default=None,
                   help="restrict shifts to [-max_shift, max_shift] for local null audit")
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(func=cmd_audit)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
