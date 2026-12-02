"""Command line: python -m stationwatch.cli sweep"""

import argparse
from pathlib import Path

from stationwatch.config import ConfigError, load_config
from stationwatch.data import load_data, split_data
from stationwatch.tracking import read_runs, runs_table
from stationwatch.train import run_sweep

SHOW = [
    "run_id",
    "model_type",
    "logreg_c",
    "forest_n_estimators",
    "forest_max_depth",
    "valid_f1",
    "valid_recall",
    "valid_precision",
    "valid_avg_precision",
]


def build_parser():
    parser = argparse.ArgumentParser(prog="stationwatch")
    sub = parser.add_subparsers(dest="command", required=True)
    sweep = sub.add_parser("sweep", help="run the baseline and the sweep")
    sweep.add_argument("--config", default="configs/base.yaml")
    sweep.add_argument("--seed", type=int)
    sweep.add_argument("--runs-dir")
    sweep.add_argument("--reports-dir")
    return parser


def cmd_sweep(args):
    overrides = {
        "seed": args.seed,
        "runs_dir": args.runs_dir,
        "reports_dir": args.reports_dir,
    }
    cfg = load_config(args.config, overrides=overrides)
    log_file = Path(cfg.runs_dir) / "runs.jsonl"
    if log_file.exists():
        log_file.unlink()  # start a fresh log so the sweep can be repeated
    train, valid, _ = split_data(load_data(), cfg.split_seed)
    run_sweep(cfg, train, valid)
    table = runs_table(read_runs(cfg.runs_dir))
    out_dir = Path(cfg.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "results.csv", index=False)
    print(table[SHOW].round(4).to_string(index=False))


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "sweep":
            cmd_sweep(args)
    except ConfigError as error:
        raise SystemExit(f"Config error: {error}") from None


if __name__ == "__main__":
    main()
