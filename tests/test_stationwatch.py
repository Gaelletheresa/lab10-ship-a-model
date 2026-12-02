"""Tests for stationwatch. Run from the repository root: python -m pytest"""

from dataclasses import asdict

import pytest

from bike_data import FEATURES
from stationwatch.card import make_card
from stationwatch.config import Config, ConfigError, load_config
from stationwatch.data import fingerprint, load_data, split_data
from stationwatch.registry import (
    MODEL_FILE,
    ModelIntegrityError,
    ModelNotFoundError,
    file_hash,
    list_versions,
    load_version,
    save_version,
)
from stationwatch.serve import (
    InputError,
    check_inputs,
    make_predict_fn,
    predict_chance,
)
from stationwatch.tracking import best_run, log_run, read_runs
from stationwatch.train import fit_model, run_baseline, run_experiment

GOOD_INPUT = {
    "hour": 8,
    "weekday": 2,
    "temp_c": 12.0,
    "rain_mm": 0.0,
    "capacity": 23,
    "bikes_now": 2,
    "event_nearby": 0,
    "minutes_since_restock": 300,
}


@pytest.fixture(scope="module")
def df():
    return load_data()


@pytest.fixture(scope="module")
def parts(df):
    return split_data(df, 0)


@pytest.fixture(scope="module")
def logreg_model(parts):
    return fit_model(Config(), parts[0])


# 1. Configuration precedence: file, then environment, then override.
@pytest.mark.parametrize(
    ("env", "override", "expected"),
    [
        ({}, None, 3),
        ({"STATIONWATCH_SEED": "5"}, None, 5),
        ({"STATIONWATCH_SEED": "5"}, 7, 7),
    ],
    ids=["file only", "environment beats file", "override beats environment"],
)
def test_config_precedence(tmp_path, env, override, expected):
    path = tmp_path / "settings.yaml"
    path.write_text("seed: 3\n")
    cfg = load_config(path, overrides={"seed": override}, environ=env)
    assert cfg.seed == expected


def test_defaults_are_used_when_nothing_else_is_set():
    assert load_config(None, environ={}) == Config()


# 2. Invalid settings and misspelled settings stop with a clear message.
@pytest.mark.parametrize(
    ("overrides", "word"),
    [
        ({"threshold": 3}, "threshold"),
        ({"model_type": "svm"}, "model_type"),
        ({"seed": -1}, "seed"),
        ({"logreg_c": 0}, "logreg_c"),
        ({"seed": "abc"}, "seed"),
        ({"sead": 1}, "Unknown setting 'sead'"),
    ],
)
def test_invalid_overrides_stop_with_a_clear_message(overrides, word):
    with pytest.raises(ConfigError, match=word):
        load_config(None, overrides=overrides, environ={})


def test_misspelled_setting_in_file_or_environment_is_refused(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("sead: 1\n")
    with pytest.raises(ConfigError, match="Unknown setting 'sead'"):
        load_config(path, environ={})
    with pytest.raises(ConfigError, match="Unknown setting 'sead'"):
        load_config(None, environ={"STATIONWATCH_SEAD": "1"})


# 3. The split has the right sizes and the three parts do not overlap.
def test_split_sizes_and_no_overlap(df, parts):
    train, valid, test = parts
    assert (len(train), len(valid), len(test)) == (3600, 1200, 1200)
    ids = [set(train.index), set(valid.index), set(test.index)]
    assert not ids[0] & ids[1]
    assert not ids[0] & ids[2]
    assert not ids[1] & ids[2]
    assert ids[0] | ids[1] | ids[2] == set(df.index)
    for part in parts:
        assert part["runs_empty"].mean() == pytest.approx(0.25, abs=0.01)


# 4. Same configuration: identical metrics and fingerprint. Other seed: new one.
def test_same_config_gives_identical_metrics_and_fingerprint(df, parts):
    train, valid, _ = parts
    cfg = Config(model_type="forest", forest_n_estimators=20, forest_max_depth=6)
    _, first = run_experiment(cfg, train, valid, log=False)
    _, second = run_experiment(cfg, train, valid, log=False)
    assert first == second
    assert fingerprint(train) == fingerprint(split_data(df, 0)[0])
    assert fingerprint(train) != fingerprint(split_data(df, 1)[0])


# 5. The chosen kind of model beats the baseline on the chosen measure.
def test_model_beats_the_most_common_label_baseline(parts):
    train, valid, _ = parts
    baseline = run_baseline(Config(), train, valid, log=False)
    _, model = run_experiment(Config(), train, valid, log=False)
    assert baseline["valid_f1"] == 0.0
    assert baseline["valid_accuracy"] > 0.7  # accuracy alone flatters it
    assert model["valid_f1"] > baseline["valid_f1"] + 0.5


# 6. The run log records a run and can find the best one.
def test_run_log_records_runs_and_finds_the_best(tmp_path):
    runs_dir = tmp_path / "runs"
    log_run(runs_dir, {"model_type": "logreg"}, "abc123", {"valid_f1": 0.4})
    log_run(runs_dir, {"model_type": "forest"}, "abc123", {"valid_f1": 0.6})
    log_run(runs_dir, {"model_type": "logreg"}, "abc123", {"valid_f1": 0.5})
    runs = read_runs(runs_dir)
    assert len(runs) == 3
    assert runs[0]["data_fingerprint"] == "abc123"
    assert runs[0]["code_version"]
    assert runs[0]["settings"] == {"model_type": "logreg"}
    assert best_run(runs, "valid_f1")["settings"]["model_type"] == "forest"


# 7. Two saves give two versions and never overwrite; load by name and latest.
def test_two_saves_never_overwrite_and_load_by_name_and_latest(tmp_path):
    root = tmp_path / "registry"
    first = save_version(root, {"value": 1}, {"note": "one"}, lambda m: "card 1")
    hash_before = file_hash(root / first / MODEL_FILE)
    second = save_version(root, {"value": 2}, {"note": "two"}, lambda m: "card 2")
    assert (first, second) == ("v0001", "v0002")
    assert list_versions(root) == ["v0001", "v0002"]
    assert file_hash(root / first / MODEL_FILE) == hash_before
    assert (root / "v0001" / "MODEL_CARD.md").read_text() == "card 1"
    assert load_version(root, "v0001")[0] == {"value": 1}
    assert load_version(root, "latest")[0] == {"value": 2}
    assert load_version(root)[1]["version"] == "v0002"
    with pytest.raises(ModelNotFoundError, match="v0001, v0002"):
        load_version(root, "v9999")


# 8. A damaged model file is refused when it is loaded.
def test_damaged_model_file_is_refused(tmp_path):
    root = tmp_path / "registry"
    name = save_version(root, {"value": 1}, {}, lambda m: "card")
    with (root / name / MODEL_FILE).open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(ModelIntegrityError, match="does not match"):
        load_version(root, name)


# 9. The model card has the required headings and shows the baseline.
def _metrics(prefix, f1, caught, missed, alarms):
    return {
        f"{prefix}_f1": f1,
        f"{prefix}_recall": 0.5,
        f"{prefix}_precision": 0.5,
        f"{prefix}_accuracy": 0.8,
        f"{prefix}_avg_precision": 0.6,
        f"{prefix}_caught": caught,
        f"{prefix}_missed": missed,
        f"{prefix}_false_alarms": alarms,
    }


def _meta(with_test):
    meta = {
        "version": "v0001",
        "role": "Test version.",
        "settings": asdict(Config()),
        "features": FEATURES,
        "code_version": "abc1234",
        "libraries": {"python": "3.12.0"},
        "model_sha256": "f" * 64,
        "data_fingerprint": "0123456789abcdef",
        "split_sizes": {"train": 3600, "valid": 1200, "test": 1200},
        "base_rate": 0.25,
        "choose_on": "F1 for the 'runs empty' class",
        "baseline_metrics": _metrics("valid", 0.0, 0, 300, 0),
        "valid_metrics": _metrics("valid", 0.66, 190, 110, 80),
        "seed_summary": {
            "seeds": [1, 2, 3],
            "f1_mean": 0.66,
            "f1_min": 0.65,
            "f1_max": 0.67,
        },
        "selection_note": "Tied, so the simpler model was chosen.",
    }
    if with_test:
        meta["test_metrics"] = _metrics("test", 0.7, 200, 100, 60)
    return meta


def test_model_card_has_required_headings_and_shows_the_baseline():
    card = make_card(_meta(with_test=True))
    for heading in ["Intended use", "Model", "Data", "Results", "Limits"]:
        assert f"\n## {heading}\n" in card
    assert "Baseline" in card
    assert "0.000" in card  # the baseline F1 appears in the table
    assert "scored once" in card
    assert "misses 100 of the 300" in card
    assert "60 false alarms" in card
    assert "test rows were not scored" in make_card(_meta(with_test=False))


# 10. The app gives a probability for good input and clear errors otherwise.
def test_app_gives_a_probability_for_good_input(logreg_model):
    chance = predict_chance(logreg_model, GOOD_INPUT)
    assert 0.0 <= chance <= 1.0
    predict = make_predict_fn(logreg_model, 0.5)
    result = predict(*[GOOD_INPUT[name] for name in FEATURES])
    assert result.startswith("Chance this station runs out of bikes")


@pytest.mark.parametrize(
    ("field", "value", "word"),
    [
        ("hour", None, "missing"),
        ("hour", 30, "between 5 and 22"),
        ("rain_mm", -1, "between 0 and 100"),
        ("event_nearby", 2, "between 0 and 1"),
        ("hour", "abc", "must be a number"),
        ("bikes_now", 40, "cannot be more than"),
    ],
)
def test_app_gives_a_clear_message_for_bad_input(logreg_model, field, value, word):
    values = {**GOOD_INPUT, field: value}
    with pytest.raises(InputError, match=word):
        check_inputs(values)
    predict = make_predict_fn(logreg_model, 0.5)
    result = predict(*[values[name] for name in FEATURES])
    assert result.startswith("Input problem:")
    assert word in result
