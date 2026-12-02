# Hand-over note: stationwatch

**What it is.** A logistic regression (C = 1.0) that estimates the chance a Lakeshore station runs out of bikes in the next hour. I ship version v0002. Start the app with:
`MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve`

**How I chose it.** About 25% of station-hours are labelled "runs empty", so I chose on F1 for that class on the validation rows, not on accuracy. The baseline, which always answers "no", scored F1 0. I ran 8 settings of two kinds of model. The top two, logistic regression and a 200-tree forest, were tied: mean validation F1 0.661 and 0.660, a gap of 0.001 inside the forest's seed range of 0.009. I broke the tie for logistic regression because it is simpler and faster.

**What it scores.** Over seeds 1 to 3, validation F1 has mean 0.661 and range 0 (logistic regression uses no randomness, so the seeds agree). On the test rows, scored once, F1 is 0.703, recall 0.662 and precision 0.749. The figure accuracy hides: the baseline is 74.8% accurate on validation yet finds none of the 302 empty stations. The test scores are higher than the validation scores. With 1,200 rows per part I treat that as chance, not proof that the model is better than validated.

**Trace and repeat.** Settings, the data fingerprint (339f18e762758490) and the Git commit are in reports/results.csv and in each version's metadata.json, which also holds library versions and the model-file hash. To recreate reports/, run `python -m stationwatch.cli sweep`, then `python -m stationwatch.appcheck`.

**Where it fails.** On the test rows the model misses 102 of 302 empty stations (about one in three) and raises 67 false alarms. I did not test real stations, holidays, broken bikes, hours outside 5 to 22, other station sizes, or a different warning threshold. A lower threshold would catch more empty stations but send more vans for nothing. The data is invented, so do not use this for real dispatching.