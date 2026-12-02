"""Write the model card from the saved metadata. Every claim comes from it."""

TABLE_ROWS = [
    ("F1 (runs empty)", "f1", "{:.3f}"),
    ("Recall (empty stations found)", "recall", "{:.3f}"),
    ("Precision (warnings that were right)", "precision", "{:.3f}"),
    ("Accuracy", "accuracy", "{:.3f}"),
    ("Average precision", "avg_precision", "{:.3f}"),
    ("Empty stations caught", "caught", "{}"),
    ("Empty stations missed", "missed", "{}"),
    ("False alarms", "false_alarms", "{}"),
]


def _settings_text(settings):
    if settings["model_type"] == "logreg":
        return f"logistic regression (C = {settings['logreg_c']})"
    return (
        f"random forest ({settings['forest_n_estimators']} trees, "
        f"maximum depth {settings['forest_max_depth']})"
    )


def _results_table(meta):
    test = meta.get("test_metrics")
    head = ["Measure", "Baseline (validation)", "This model (validation)"]
    if test:
        head.append("This model (test, scored once)")
    lines = [
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    for label, key, fmt in TABLE_ROWS:
        cells = [
            label,
            fmt.format(meta["baseline_metrics"][f"valid_{key}"]),
            fmt.format(meta["valid_metrics"][f"valid_{key}"]),
        ]
        if test:
            cells.append(fmt.format(test[f"test_{key}"]))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _worst_text(meta):
    test = meta.get("test_metrics")
    if test:
        where, prefix, metrics = "test rows", "test", test
    else:
        where, prefix, metrics = "validation rows", "valid", meta["valid_metrics"]
    missed = metrics[f"{prefix}_missed"]
    caught = metrics[f"{prefix}_caught"]
    alarms = metrics[f"{prefix}_false_alarms"]
    return (
        f"On the {where}, the model does worst on two counts. It misses "
        f"{missed} of the {missed + caught} stations that really ran empty, "
        f"and it raises {alarms} false alarms."
    )


def _seed_text(meta):
    seeds = meta["seed_summary"]
    listed = ", ".join(str(s) for s in seeds["seeds"])
    return (
        f"Repeated on seeds {listed}, the mean validation F1 was "
        f"{seeds['f1_mean']:.3f} (lowest {seeds['f1_min']:.3f}, "
        f"highest {seeds['f1_max']:.3f})."
    )


def make_card(meta):
    """Return the text of MODEL_CARD.md for one version's metadata."""
    settings = meta["settings"]
    sizes = meta["split_sizes"]
    libs = ", ".join(f"{name} {ver}" for name, ver in meta["libraries"].items())
    features = ", ".join(meta["features"])
    if meta.get("test_metrics"):
        test_line = (
            "The test rows were scored once, for this model only, after it "
            "was chosen on the validation rows."
        )
    else:
        test_line = (
            "The test rows were not scored for this version. "
            "They were scored once, for the shipped version only."
        )

    parts = [
        f"# Model card: stationwatch {meta['version']}",
        "",
        "## Intended use",
        "",
        "Estimate the chance that a Lakeshore Bike Share station runs out of "
        "bikes in the next hour, so a van can be sent early. It is a course "
        "exercise built on invented data and is not meant for real dispatching.",
        "",
        "## Model",
        "",
        f"- Kind: {_settings_text(settings)}",
        f"- Warning threshold: {settings['threshold']}",
        f"- Seed: {settings['seed']}",
        f"- Inputs: {features}",
        f"- Role: {meta['role']}",
        f"- Code version: {meta['code_version']}",
        f"- Libraries: {libs}",
        f"- Model file hash (SHA-256): {meta['model_sha256']}",
        "",
        "## Data",
        "",
        "Invented station-hour records from `bike_data.py` (6000 rows). "
        f"A stratified split with seed {settings['split_seed']} gave "
        f"{sizes['train']} training, {sizes['valid']} validation and "
        f"{sizes['test']} test rows. About "
        f"{meta['base_rate'] * 100:.0f}% of rows are labelled "
        "'runs empty'. "
        f"Fingerprint of the training rows: {meta['data_fingerprint']}.",
        "",
        "## Results",
        "",
        f"The model was chosen on validation {meta['choose_on']}, because "
        "about one row in four is labelled 'runs empty' and accuracy alone "
        "flatters a model that never warns. The baseline always answers "
        "'no'.",
        "",
        _results_table(meta),
        "",
        _seed_text(meta),
        meta["selection_note"],
        "",
        test_line,
        "",
        _worst_text(meta),
        "",
        "## Limits",
        "",
        "- The data is invented. The model has not seen real stations, "
        "real riders or real vans.",
        "- It has only seen hours 5 to 22 and station sizes of 15, 19, 23, "
        "27 and 35 docks.",
        "- It uses only the inputs listed above. Holidays, broken bikes and "
        "van arrivals are not inputs.",
        "- The threshold is fixed. A lower one finds more empty stations "
        "but raises more false alarms.",
        "- Its output is a chance, not a certainty.",
        "",
    ]
    return "\n".join(parts)
