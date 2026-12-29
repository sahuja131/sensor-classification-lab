"""Select using validation devices; evaluate the selected pipeline on test devices."""
from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import CLASSES, generate, split_groups
from .features import extract


def metrics(y, pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 6),
        "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 6),
    }


def pipelines(seed: int):
    """Each candidate's imputer is fitted exclusively on training windows."""
    return {
        "majority": (False, Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("classifier", DummyClassifier(strategy="most_frequent")),
        ])),
        "mean_logistic": (False, Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=500, random_state=seed)),
        ])),
        "temporal_forest": (True, Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("classifier", RandomForestClassifier(n_estimators=80, max_depth=12,
                                                 random_state=seed, n_jobs=1)),
        ])),
    }


def run(seed: int = 42, split_seed: int = 17, devices: int = 32,
        windows_per_class: int = 14, missing_rate: float = 0.04) -> dict:
    data = generate(seed, devices, windows_per_class, missing_rate=missing_rate)
    parts = split_groups(data.groups, split_seed)
    train, val, test = (parts[k] for k in ("train", "validation", "test"))
    scores, fitted = {}, {}
    for name, (rich, model) in pipelines(seed).items():
        # The test array is not passed into preprocessing or selection.
        X_train = extract(data.signals[train], rich)
        X_val = extract(data.signals[val], rich)
        model.fit(X_train, data.labels[train])
        scores[name] = metrics(data.labels[val], model.predict(X_val))
        fitted[name] = (rich, model)
    # Fixed tie-break in the order supplied by pipelines().
    selected = max(scores, key=lambda name: scores[name]["macro_f1"])
    rich, model = fitted[selected]
    pred = model.predict(extract(data.signals[test], rich))
    test_y = data.labels[test]
    return {
        "dataset": "fully synthetic device-state windows; not real-world evidence",
        "parameters": {"seed": seed, "split_seed": split_seed, "devices": devices,
                       "windows_per_class": windows_per_class, "missing_rate": missing_rate},
        "partition_summary": {name: {
            "windows": len(indices),
            "group_ids": np.unique(data.groups[indices]).tolist(),
        } for name, indices in parts.items()},
        "validation": scores,
        "selected_by_validation_macro_f1": selected,
        "held_out_test": metrics(test_y, pred),
        "confusion_matrix_label_order": list(CLASSES),
        "held_out_confusion_matrix": confusion_matrix(test_y, pred, labels=CLASSES).tolist(),
    }
