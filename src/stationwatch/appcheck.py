"""Write reports/app_check.txt: evidence that the app runs.

Run from the repository root: python -m stationwatch.appcheck
"""

import os
import subprocess
import sys
from pathlib import Path

from stationwatch.registry import load_version
from stationwatch.serve import make_predict_fn

STATION = {
    "hour": 8,
    "weekday": 2,
    "temp_c": 12.0,
    "rain_mm": 0.0,
    "capacity": 23,
    "bikes_now": 2,
    "event_nearby": 0,
    "minutes_since_restock": 300,
}
OUT_OF_RANGE = {**STATION, "hour": 30}
REPORT = Path("reports") / "app_check.txt"


def _serve_command(version):
    env = dict(os.environ, MODEL_ROOT="registry", MODEL_VERSION=version)
    command = [sys.executable, "-m", "stationwatch.serve"]
    return command, env


def start_line(version):
    """Start the real app and return the line it prints when it starts."""
    command, env = _serve_command(version)
    proc = subprocess.Popen(
        command,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for line in proc.stdout:
            if line.startswith("stationwatch starting"):
                return line.strip()
        return "The app did not print a start line."
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def missing_version_message(version):
    """Start the app with a version that does not exist; return what it says."""
    command, env = _serve_command(version)
    result = subprocess.run(
        command, env=env, capture_output=True, text=True, timeout=120
    )
    return (result.stdout + result.stderr).strip()


def main():
    version = os.environ.get("MODEL_VERSION", "v0002")
    model, meta = load_version("registry", version)
    predict = make_predict_fn(model, meta["settings"]["threshold"])
    order = list(STATION)

    lines = [
        "App check for stationwatch",
        "",
        f"1. Start line (MODEL_ROOT=registry, MODEL_VERSION={version}):",
        start_line(version),
        "",
        "2. One prediction for a station I chose.",
        "Inputs: " + ", ".join(f"{k}={v}" for k, v in STATION.items()),
        predict(*[STATION[k] for k in order]),
        "",
        "3. Clear message for an out-of-range input (hour=30):",
        predict(*[OUT_OF_RANGE[k] for k in order]),
        "",
        "4. Clear message when the app starts with MODEL_VERSION=v9999:",
        missing_version_message("v9999"),
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
