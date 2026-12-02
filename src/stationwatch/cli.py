"""Command line: python -m stationwatch.cli sweep | release"""

import argparse
import json
from pathlib import Path

from bike_data import FEATURES, TARGET
from stationwatch.card import make_card
from stationwatch.choose import choose, repeat_over_seeds, summarise, top_candidates
from stationwatch.config import Config, ConfigError, load_config
from stationwatch.data import fingerprint, load_data, split_data
from stationwatch.registry import list_versions, save_version
from stationwatch.tracking import code_version, read_runs, runs_table
from stationwatch.train import fit_model, run_baseline, run_sweep, score_model

CHOOSE_ON_TEXT = "F1 for the 'runs empty' class"
SHOW = [
    "run_id",
    "model_type",
    "seed",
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

    sweep = sub.add_parser("sweep", help="run the baseline, sweep, seeds, final")
    sweep.add_argument("--config", default="configs/base.yaml")
    sweep.add_argument("--seed", type=int)
    sweep.add_argument("--runs-dir")
    sweep.add_argument("--reports-dir")

    release = sub.add_parser("release", help="save the model versions")
    release.add_argument("--config", default="configs/base.yaml")
    release.add_argument("--registry-dir")
    release.add_argument("--reports-dir")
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
    train, valid, test = split_data(load_data(), cfg.split_seed)
    run_sweep(cfg, train, valid)

    candidates = top_candidates(read_runs(cfg.runs_dir))
    summaries = [
        summarise(settings, repeat_over_seeds(settings, train, valid))
        for settings in candidates
    ]
    choice = choose(summaries)

    # The choice is made. Only now are the test rows scored, for one model.
    chosen_cfg = Config(**choice["chosen"]["settings"])
    chosen_model = fit_model(chosen_cfg, train)
    test_metrics = score_model(chosen_model, test, chosen_cfg.threshold, "test")
    final = {
        "model_type": chosen_cfg.model_type,
        "settings": choice["chosen"]["settings"],
        "scored_on": "test rows, once, for the chosen model only",
        "test_metrics": test_metrics,
    }

    out_dir = Path(cfg.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = runs_table(read_runs(cfg.runs_dir))
    table.to_csv(out_dir / "results.csv", index=False)
    (out_dir / "choice.json").write_text(json.dumps(choice, indent=2) + "\n")
    (out_dir / "final.json").write_text(json.dumps(final, indent=2) + "\n")
    print(table[SHOW].round(4).to_string(index=False))
    print()
    print("Chosen:", choice["chosen"]["model_type"])
    print(choice["reason"])


def cmd_release(args):
    cfg = load_config(
        args.config,
        overrides={"registry_dir": args.registry_dir, "reports_dir": args.reports_dir},
    )
    existing = list_versions(cfg.registry_dir)
    if existing:
        raise SystemExit(
            f"The registry {cfg.registry_dir!r} already has versions "
            f"({', '.join(existing)}). Versions are never overwritten. "
            "Use --registry-dir to save into a different folder."
        )
    reports = Path(cfg.reports_dir)
    choice = json.loads((reports / "choice.json").read_text())
    final = json.loads((reports / "final.json").read_text())

    df = load_data()
    train, valid, test = split_data(df, cfg.split_seed)
    chosen = choice["chosen"]
    runner_up = next(
        c for c in choice["candidates"] if c["model_type"] != chosen["model_type"]
    )
    jobs = [
        (runner_up, "Runner-up in the sweep. Saved for comparison, not shipped.", None),
        (chosen, "Shipped version.", final["test_metrics"]),
    ]
    for candidate, role, test_metrics in jobs:
        model_cfg = Config(**candidate["settings"])
        model = fit_model(model_cfg, train)
        meta = {
            "role": role,
            "settings": candidate["settings"],
            "features": FEATURES,
            "code_version": code_version(),
            "data_fingerprint": fingerprint(train),
            "split_sizes": {
                "train": len(train),
                "valid": len(valid),
                "test": len(test),
            },
            "base_rate": float(df[TARGET].mean()),
            "choose_on": CHOOSE_ON_TEXT,
            "baseline_metrics": run_baseline(model_cfg, train, valid, log=False),
            "valid_metrics": score_model(model, valid, model_cfg.threshold, "valid"),
            "seed_summary": {
                "seeds": candidate["seeds"],
                "f1_mean": candidate["f1_mean"],
                "f1_min": candidate["f1_min"],
                "f1_max": candidate["f1_max"],
            },
            "selection_note": choice["reason"],
        }
        if test_metrics is not None:
            meta["test_metrics"] = test_metrics
        name = save_version(cfg.registry_dir, model, meta, make_card)
        print(f"Saved {name}: {model_cfg.model_type}. {role}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "sweep":
            cmd_sweep(args)
        elif args.command == "release":
            cmd_release(args)
    except ConfigError as error:
        raise SystemExit(f"Config error: {error}") from None


if __name__ == "__main__":
    main()
