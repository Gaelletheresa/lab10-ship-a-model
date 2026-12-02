"""Choose the model on the validation rows, using several seeds."""

from dataclasses import replace

import numpy as np

from stationwatch.config import Config
from stationwatch.train import CHOOSE_ON, run_experiment

SEEDS = (1, 2, 3)
PREFERRED_WHEN_TIED = "logreg"


def top_candidates(runs):
    """The best sweep run of each model type, by validation F1.

    Ties on F1 are broken by validation average precision.
    """
    best = {}
    for run in runs:
        kind = run["settings"]["model_type"]
        if kind == "baseline":
            continue
        metrics = run["metrics"]
        key = (metrics[CHOOSE_ON], metrics["valid_avg_precision"])
        if kind not in best or key > best[kind][0]:
            best[kind] = (key, run["settings"])
    return [settings for _, settings in best.values()]


def repeat_over_seeds(settings, train, valid):
    """Repeat one set of settings on each seed. The split does not change."""
    base = Config(**settings)
    all_metrics = []
    for seed in SEEDS:
        _, metrics = run_experiment(replace(base, seed=seed), train, valid)
        all_metrics.append(metrics)
    return all_metrics


def summarise(settings, all_metrics):
    """Mean and range of validation F1 over the seeds."""
    f1 = [m[CHOOSE_ON] for m in all_metrics]
    ap = [m["valid_avg_precision"] for m in all_metrics]
    return {
        "model_type": settings["model_type"],
        "settings": settings,
        "seeds": list(SEEDS),
        "f1_per_seed": f1,
        "f1_mean": float(np.mean(f1)),
        "f1_min": float(min(f1)),
        "f1_max": float(max(f1)),
        "f1_range": float(max(f1) - min(f1)),
        "avg_precision_mean": float(np.mean(ap)),
    }


def choose(summaries):
    """Pick one summary. If the top two are tied, prefer the simpler model."""
    ordered = sorted(summaries, key=lambda s: s["f1_mean"], reverse=True)
    top, other = ordered[0], ordered[1]
    gap = top["f1_mean"] - other["f1_mean"]
    spread = max(top["f1_range"], other["f1_range"])
    tied = gap <= spread
    if tied:
        picked = next(s for s in ordered if s["model_type"] == PREFERRED_WHEN_TIED)
        reason = (
            f"The mean F1 gap ({gap:.4f}) is within the seed range "
            f"({spread:.4f}), so the top candidates are tied. "
            f"Tie broken in favour of {PREFERRED_WHEN_TIED}: simpler and faster."
        )
    else:
        picked = top
        reason = (
            f"The mean F1 gap ({gap:.4f}) is larger than the seed range "
            f"({spread:.4f}), so the higher mean wins."
        )
    return {
        "chosen": picked,
        "tied": bool(tied),
        "gap": float(gap),
        "spread": float(spread),
        "reason": reason,
        "candidates": ordered,
    }
