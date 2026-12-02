"""Load the data, split it once and fingerprint the training rows."""

import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split

from bike_data import FEATURES, TARGET, make_station_hours


def load_data():
    """Return the given station-hour table, made with the default arguments."""
    return make_station_hours()


def split_data(df, seed):
    """Stratified 60/20/20 split into train, validation and test rows."""
    train, rest = train_test_split(
        df, test_size=0.4, stratify=df[TARGET], random_state=seed
    )
    valid, test = train_test_split(
        rest, test_size=0.5, stratify=rest[TARGET], random_state=seed
    )
    return train, valid, test


def fingerprint(df):
    """A short hash of the rows (and their row numbers) in df."""
    row_hashes = pd.util.hash_pandas_object(df, index=True).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()[:16]


def features_and_label(df):
    """Split a table into the model inputs and the label."""
    return df[FEATURES], df[TARGET]
