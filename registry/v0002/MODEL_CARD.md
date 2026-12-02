# Model card: stationwatch v0002

## Intended use

Estimate the chance that a Lakeshore Bike Share station runs out of bikes in the next hour, so a van can be sent early. It is a course exercise built on invented data and is not meant for real dispatching.

## Model

- Kind: logistic regression (C = 1.0)
- Warning threshold: 0.5
- Seed: 0
- Inputs: hour, weekday, temp_c, rain_mm, capacity, bikes_now, event_nearby, minutes_since_restock
- Role: Shipped version.
- Code version: 34256f1
- Libraries: python 3.12.16, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, joblib 1.6.0, PyYAML 6.0.4
- Model file hash (SHA-256): a9296122eb79b88e01670caae498fd2613d348ae507f42033074d555c492537b

## Data

Invented station-hour records from `bike_data.py` (6000 rows). A stratified split with seed 0 gave 3600 training, 1200 validation and 1200 test rows. About 25% of rows are labelled 'runs empty'. Fingerprint of the training rows: 339f18e762758490.

## Results

The model was chosen on validation F1 for the 'runs empty' class, because about one row in four is labelled 'runs empty' and accuracy alone flatters a model that never warns. The baseline always answers 'no'.

| Measure | Baseline (validation) | This model (validation) | This model (test, scored once) |
|---|---|---|---|
| F1 (runs empty) | 0.000 | 0.661 | 0.703 |
| Recall (empty stations found) | 0.000 | 0.626 | 0.662 |
| Precision (warnings that were right) | 0.000 | 0.700 | 0.749 |
| Accuracy | 0.748 | 0.838 | 0.859 |
| Average precision | 0.252 | 0.743 | 0.794 |
| Empty stations caught | 0 | 189 | 200 |
| Empty stations missed | 302 | 113 | 102 |
| False alarms | 0 | 81 | 67 |

Repeated on seeds 1, 2, 3, the mean validation F1 was 0.661 (lowest 0.661, highest 0.661).
The mean F1 gap (0.0008) is within the seed range (0.0093), so the top candidates are tied. Tie broken in favour of logreg: simpler and faster.

The test rows were scored once, for this model only, after it was chosen on the validation rows.

On the test rows, the model does worst on two counts. It misses 102 of the 302 stations that really ran empty, and it raises 67 false alarms.

## Limits

- The data is invented. The model has not seen real stations, real riders or real vans.
- It has only seen hours 5 to 22 and station sizes of 15, 19, 23, 27 and 35 docks.
- It uses only the inputs listed above. Holidays, broken bikes and van arrivals are not inputs.
- The threshold is fixed. A lower one finds more empty stations but raises more false alarms.
- Its output is a chance, not a certainty.
