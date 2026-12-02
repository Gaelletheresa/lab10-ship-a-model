"""Versioned model storage: registry/v0001, v0002, ... never overwritten."""

import hashlib
import json
import platform
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
CARD_FILE = "MODEL_CARD.md"
VERSION_PATTERN = re.compile(r"^v\d{4}$")


class ModelNotFoundError(LookupError):
    """Raised when a version (or any version) does not exist."""


class ModelIntegrityError(RuntimeError):
    """Raised when a model file does not match its recorded hash."""


def file_hash(path):
    """The SHA-256 hash of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def library_versions():
    """The versions of the libraries the model depends on."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "PyYAML": yaml.__version__,
    }


def list_versions(root):
    """The version names in the registry, oldest first."""
    root = Path(root)
    if not root.is_dir():
        return []
    names = [
        p.name for p in root.iterdir() if p.is_dir() and VERSION_PATTERN.match(p.name)
    ]
    return sorted(names)


def save_version(root, model, metadata, make_card):
    """Save a model as the next version and return its name.

    make_card(metadata) must return the text of the model card.
    An existing version is never touched: the new folder must not exist yet.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    versions = list_versions(root)
    number = int(versions[-1][1:]) + 1 if versions else 1
    name = f"v{number:04d}"
    folder = root / name
    folder.mkdir()  # raises FileExistsError rather than overwrite

    joblib.dump(model, folder / MODEL_FILE)
    full = {
        **metadata,
        "version": name,
        "libraries": library_versions(),
        "model_file": MODEL_FILE,
        "model_sha256": file_hash(folder / MODEL_FILE),
    }
    (folder / METADATA_FILE).write_text(json.dumps(full, indent=2) + "\n")
    (folder / CARD_FILE).write_text(make_card(full))
    return name


def load_version(root, version="latest"):
    """Load a model and its metadata by version name, or 'latest'.

    The hash is checked BEFORE the file is loaded, because joblib files are
    pickles and loading a damaged or swapped file could run code.
    """
    versions = list_versions(root)
    if version == "latest":
        if not versions:
            raise ModelNotFoundError(f"No model versions found in {str(root)!r}.")
        version = versions[-1]
    if version not in versions:
        available = ", ".join(versions) if versions else "none"
        raise ModelNotFoundError(
            f"Model version {version!r} not found in {str(root)!r}. "
            f"Available versions: {available}."
        )
    folder = Path(root) / version
    metadata = json.loads((folder / METADATA_FILE).read_text())
    model_path = folder / MODEL_FILE
    actual = file_hash(model_path)
    if actual != metadata["model_sha256"]:
        raise ModelIntegrityError(
            f"The model file for {version} does not match its recorded hash, "
            "so it was not loaded. It may be damaged or changed."
        )
    return joblib.load(model_path), metadata
