"""A simple run log: one JSON line per run, written as the run happens."""

import json
import subprocess
from pathlib import Path

import pandas as pd


def code_version():
    """The short Git commit of the code, or 'unknown' if it can't be found."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def _log_path(runs_dir):
    return Path(runs_dir) / "runs.jsonl"


def log_run(runs_dir, settings, data_fingerprint, metrics):
    """Append one run to the log and return the record that was written."""
    path = _log_path(runs_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": len(read_runs(runs_dir)) + 1,
        "settings": settings,
        "data_fingerprint": data_fingerprint,
        "code_version": code_version(),
        "metrics": metrics,
    }
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    return record


def read_runs(runs_dir):
    """Return every logged run, oldest first (an empty list if none)."""
    path = _log_path(runs_dir)
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def best_run(runs, metric):
    """The run with the highest value of the given metric."""
    if not runs:
        raise ValueError("There are no runs to choose from.")
    return max(runs, key=lambda run: run["metrics"][metric])


DIR_SETTINGS = ("runs_dir", "registry_dir", "reports_dir")


def runs_table(runs):
    """Flatten the logged runs into a table, one row per run."""
    rows = []
    for run in runs:
        row = {"run_id": run["run_id"]}
        row.update({k: v for k, v in run["settings"].items() if k not in DIR_SETTINGS})
        row["data_fingerprint"] = run["data_fingerprint"]
        row["code_version"] = run["code_version"]
        row.update(run["metrics"])
        rows.append(row)
    return pd.DataFrame(rows)
