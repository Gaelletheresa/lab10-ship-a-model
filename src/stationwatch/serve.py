"""The Gradio app: python -m stationwatch.serve"""

import math
import os

import pandas as pd

from bike_data import FEATURES
from stationwatch.registry import (
    ModelIntegrityError,
    ModelNotFoundError,
    load_version,
)

PORT = 7860

# name: (label, lowest allowed, highest allowed, must be a whole number)
INPUT_RULES = {
    "hour": ("Hour of the day", 5, 22, True),
    "weekday": ("Day of the week (0 to 6)", 0, 6, True),
    "temp_c": ("Temperature (°C)", -40, 50, False),
    "rain_mm": ("Rain (mm)", 0, 100, False),
    "capacity": ("Docks at the station", 1, 60, True),
    "bikes_now": ("Bikes present now", 0, 60, True),
    "event_nearby": ("Event nearby (0 = no, 1 = yes)", 0, 1, True),
    "minutes_since_restock": ("Minutes since last restock", 0, 1440, True),
}


class InputError(ValueError):
    """Raised when an input is missing, not a number, or out of range."""


def check_inputs(values):
    """Return clean inputs, or raise InputError with a clear message."""
    clean = {}
    for name, (label, low, high, whole) in INPUT_RULES.items():
        value = values.get(name)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            raise InputError(f"{label} is missing. Please enter a value.")
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise InputError(f"{label} must be a number, got {value!r}.") from None
        if not low <= value <= high:
            raise InputError(
                f"{label} must be between {low} and {high}, got {value:g}."
            )
        if whole and value != int(value):
            raise InputError(f"{label} must be a whole number, got {value:g}.")
        clean[name] = int(value) if whole else value
    if clean["bikes_now"] > clean["capacity"]:
        raise InputError(
            f"Bikes present now ({clean['bikes_now']}) cannot be more than "
            f"the docks at the station ({clean['capacity']})."
        )
    return clean


def predict_chance(model, values):
    """The chance (0 to 1) that the station runs out of bikes in the next hour."""
    clean = check_inputs(values)
    row = pd.DataFrame([clean], columns=FEATURES)
    return float(model.predict_proba(row)[0, 1])


def make_predict_fn(model, threshold):
    """The function the app calls. It never shows a raw error to the user."""

    def predict(*args):
        values = dict(zip(FEATURES, args, strict=True))
        try:
            chance = predict_chance(model, values)
        except InputError as error:
            return f"Input problem: {error}"
        text = f"Chance this station runs out of bikes next hour: {chance * 100:.1f}%"
        if chance >= threshold:
            return text + ". Warning: consider sending a van."
        return text + ". Below the warning threshold."

    return predict


def build_app(model, threshold, version):
    import gradio as gr

    inputs = [gr.Number(label=INPUT_RULES[name][0]) for name in FEATURES]
    return gr.Interface(
        fn=make_predict_fn(model, threshold),
        inputs=inputs,
        outputs=gr.Textbox(label="Result"),
        title=f"stationwatch {version}: will this station run out of bikes?",
    )


def main():
    root = os.environ.get("MODEL_ROOT", "registry")
    version = os.environ.get("MODEL_VERSION", "latest")
    try:
        model, meta = load_version(root, version)
    except (ModelNotFoundError, ModelIntegrityError) as error:
        raise SystemExit(f"stationwatch cannot start: {error}") from None
    print(
        f"stationwatch starting: serving {meta['version']} from {root!r} "
        f"(model hash {meta['model_sha256'][:12]})",
        flush=True,
    )
    threshold = meta["settings"]["threshold"]
    app = build_app(model, threshold, meta["version"])
    app.launch(server_name="127.0.0.1", server_port=PORT)


if __name__ == "__main__":
    main()
