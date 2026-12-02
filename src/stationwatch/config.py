"""Settings for stationwatch, checked when the Config is built."""

import os
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

ENV_PREFIX = "STATIONWATCH_"
MODEL_TYPES = ("logreg", "forest")


class ConfigError(ValueError):
    """Raised when a setting is misspelled or has an invalid value."""


@dataclass(frozen=True)
class Config:
    seed: int = 0
    split_seed: int = 0
    model_type: str = "logreg"
    logreg_c: float = 1.0
    forest_n_estimators: int = 200
    forest_max_depth: int = 8
    threshold: float = 0.5
    runs_dir: str = "runs"
    registry_dir: str = "registry"
    reports_dir: str = "reports"

    def __post_init__(self):
        if self.seed < 0:
            raise ConfigError(f"seed must be 0 or more, got {self.seed}")
        if self.split_seed < 0:
            raise ConfigError(f"split_seed must be 0 or more, got {self.split_seed}")
        if self.model_type not in MODEL_TYPES:
            raise ConfigError(
                f"model_type must be one of {MODEL_TYPES}, got {self.model_type!r}"
            )
        if self.logreg_c <= 0:
            raise ConfigError(f"logreg_c must be above 0, got {self.logreg_c}")
        if self.forest_n_estimators < 1:
            raise ConfigError(
                f"forest_n_estimators must be 1 or more, got {self.forest_n_estimators}"
            )
        if self.forest_max_depth < 1:
            raise ConfigError(
                f"forest_max_depth must be 1 or more, got {self.forest_max_depth}"
            )
        if not 0 < self.threshold < 1:
            raise ConfigError(
                f"threshold must be between 0 and 1, got {self.threshold}"
            )


def _known_settings():
    return {f.name: f.type for f in fields(Config)}


def _check_names(source, names):
    known = _known_settings()
    for name in names:
        if name not in known:
            raise ConfigError(
                f"Unknown setting {name!r} in {source}. Valid settings: {sorted(known)}"
            )


def _coerce(name, value, kind):
    """Turn a value (maybe a string from the environment) into the right type."""
    if kind is int and isinstance(value, float) and not value.is_integer():
        raise ConfigError(f"{name} must be a whole number, got {value!r}")
    if isinstance(value, bool):
        raise ConfigError(f"{name} must be a {kind.__name__}, got {value!r}")
    try:
        return kind(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} must be a {kind.__name__}, got {value!r}") from None


def _read_yaml(path):
    text = Path(path).read_text()
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain 'name: value' lines")
    _check_names(str(path), data)
    return data


def _read_env(environ):
    data = {}
    for key, value in environ.items():
        if key.startswith(ENV_PREFIX):
            data[key[len(ENV_PREFIX) :].lower()] = value
    _check_names("the STATIONWATCH_* environment variables", data)
    return data


def load_config(path=None, overrides=None, environ=None):
    """Build a Config. Order, weakest first: defaults, file, environment, overrides."""
    environ = os.environ if environ is None else environ
    values = {}
    if path is not None:
        values.update(_read_yaml(path))
    values.update(_read_env(environ))
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    _check_names("the command-line overrides", overrides)
    values.update(overrides)
    known = _known_settings()
    clean = {name: _coerce(name, v, known[name]) for name, v in values.items()}
    return Config(**clean)
