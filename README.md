# stationwatch: will this station run out of bikes?

Model card: [registry/v0002/MODEL_CARD.md](registry/v0002/MODEL_CARD.md)

Run: `MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve`

## What it does

stationwatch estimates the chance that a Lakeshore Bike Share station runs out of bikes in the next hour, so a van can be sent early. It is trained on invented station-hour records (`bike_data.py`, 6,000 rows, given and unchanged). It is a course exercise and is not meant for real dispatching.

## How to run it (conda, the sweep, the app, pytest)

Run every command from the repository root.

```
conda env create -f environment.yml
conda activate lab10-ship-a-model
python -m stationwatch.cli sweep       # baseline, sweep, seeds, reports/
python -m stationwatch.cli release     # saves v0001 and v0002 into registry/
python -m stationwatch.appcheck        # writes reports/app_check.txt
python -m stationwatch.serve           # starts the app (see Running the app)
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

`release` refuses to run if `registry/` already has versions, because versions are never overwritten. To rebuild, delete `registry/` first or use `--registry-dir` to save somewhere else.

## Configuration (the order of precedence, and .env.example)

Settings are read in this order, weakest first:

1. defaults in `src/stationwatch/config.py`
2. a YAML file (`configs/base.yaml`, `configs/forest.yaml`)
3. `STATIONWATCH_*` environment variables (for example `STATIONWATCH_SEED=5`)
4. values passed on the command line (for example `--seed 5`)

The result is one frozen `Config` object, checked when it is built. A misspelled or invalid setting stops the run with a clear message. `.env.example` names the settings without secret values. Copy it to `.env` if you want one; `.env` is ignored by Git.

## Data and split

The data comes from `make_station_hours()` with its default arguments. About 25% of rows are labelled `runs_empty = 1`. The rows are split once, stratified, 60/20/20 into 3,600 training, 1,200 validation and 1,200 test rows, with `split_seed = 0`. The split seed is separate from the model seed, so changing the model seed never moves rows between parts. Every run stores a fingerprint (hash) of the training rows: `339f18e762758490`.

## Experiments (what you tried, how you chose, the seeds)

- Baseline: always answers "no" (most common label). Validation accuracy 0.748, F1 0.
- Sweep: 8 runs, logistic regression with C = 0.01, 0.1, 1, 10 and random forests with 4 settings of trees and depth. Every run is logged with its settings, data fingerprint, Git commit and validation metrics. The table is `reports/results.csv`.
- Chosen on: validation F1 for the "runs empty" class, because accuracy flatters a model that never warns.
- Seeds: the best run of each model type was repeated on seeds 1, 2 and 3. Logistic regression: mean F1 0.661, range 0 (it uses no randomness). Forest: mean 0.660, range 0.009.
- The two are tied (gap 0.001, inside the seed range). The tie was broken in favour of logistic regression: simpler and faster. The rule was written in `choose.py` before the seed results were seen.
- The test rows were scored once, for the chosen model only, after the choice. Scores are in `reports/final.json`.

## Versions (what each version is, and the pickle warning)

- `v0001`: the runner-up random forest (200 trees, depth 8). Saved for comparison. Not shipped. No test scores.
- `v0002`: the logistic regression (C = 1.0). **This is the version shipped.**

Each version has `model.joblib`, `metadata.json` (settings, metrics, data fingerprint, library versions, model-file hash) and `MODEL_CARD.md`. A save never overwrites an earlier version, and loading refuses a model file whose hash does not match.

**Pickle warning:** model files saved with joblib are pickles, and loading a pickle can run any code stored inside it. Only load files that this project saved itself. Never load a model file from another person.

## Running the app (environment variables, which version you ship)

The app reads `MODEL_ROOT` and `MODEL_VERSION` from the environment:

```
MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve
```

Then open http://127.0.0.1:7860. **The shipped version is v0002.** The app serves whatever `MODEL_VERSION` says, so if a new version is saved and this variable is not changed, it keeps serving the old one. A missing or out-of-range input gives a clear message. A version that does not exist (for example v9999) stops the app with a message naming the versions that are available. Evidence is in `reports/app_check.txt`.

## Tests

`python -m pytest` runs 25 tests in about a second. They cover configuration precedence and bad settings, the split sizes and no overlap, repeatable metrics and fingerprints, beating the baseline, the run log, versioned saving (never overwriting), refusing a damaged model file, the model card, and the app's good and bad inputs.

## Limitations

- The data is invented. The model has not seen real stations, riders or vans.
- It has only seen hours 5 to 22 and stations with 15, 19, 23, 27 or 35 docks.
- On the test rows it misses 102 of 302 empty stations and raises 67 false alarms.
- The warning threshold (0.5) was not tuned.
- Holidays, broken bikes and van arrivals are not inputs.