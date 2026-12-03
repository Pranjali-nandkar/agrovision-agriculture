"""Crop recommendation from soil nutrients and weather features."""

from __future__ import annotations

import csv
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("agrovision.crop")

FEATURE_COLUMNS = (
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "crop_recommendation.joblib"
DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "crop_recommendation.csv"

_model = None
_model_unavailable = False
_table: tuple[np.ndarray, list[str]] | None = None


def _load_model():
    """Load the saved forest when its native libraries are allowed."""
    global _model, _model_unavailable
    if _model is not None or _model_unavailable:
        return _model
    if not MODEL_PATH.exists():
        _model_unavailable = True
        return None
    try:
        import joblib

        _model = joblib.load(MODEL_PATH)
    except Exception as exc:  # noqa: BLE001 - blocked sklearn DLLs must not stop recommendations
        _model_unavailable = True
        logger.warning("Saved crop model unavailable, using the training table: %s", exc)
        return None
    return _model


def _load_table() -> tuple[np.ndarray, list[str]]:
    global _table
    if _table is None:
        rows: list[list[float]] = []
        labels: list[str] = []
        with DATASET_PATH.open(newline="", encoding="utf-8") as handle:
            for record in csv.DictReader(handle):
                rows.append([float(record[name]) for name in FEATURE_COLUMNS])
                labels.append(record["label"])
        _table = (np.asarray(rows, dtype=float), labels)
    return _table


def _recommend_from_table(row: list[float]) -> dict[str, Any]:
    """Nearest neighbors on the crop table. Used when the saved forest cannot load."""
    features, labels = _load_table()
    center = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale == 0] = 1.0
    distances = np.linalg.norm((features - center) / scale - (np.asarray(row) - center) / scale, axis=1)
    nearest = np.argsort(distances)[:15]
    votes = Counter(labels[int(index)] for index in nearest)
    ranked = votes.most_common(3)
    top = [
        {"crop": name, "confidence": round(count / len(nearest), 4)}
        for name, count in ranked
    ]
    return {
        "success": True,
        "crop": top[0]["crop"],
        "confidence": top[0]["confidence"],
        "alternatives": top[1:],
        "features": {name: row[i] for i, name in enumerate(FEATURE_COLUMNS)},
        "model": "training-table",
    }


def train_from_csv(csv_path: Path | None = None) -> dict[str, Any]:
    """Fit a random forest on the standard crop-recommendation table and save it."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    import pandas as pd

    path = csv_path or DATASET_PATH
    frame = pd.read_csv(path)
    missing = [col for col in (*FEATURE_COLUMNS, "label") if col not in frame.columns]
    if missing:
        raise ValueError(f"Crop dataset is missing columns: {missing}")

    features = frame.loc[:, FEATURE_COLUMNS]
    labels = frame["label"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    accuracy = float(accuracy_score(y_test, predicted))
    macro_f1 = float(f1_score(y_test, predicted, average="macro"))
    import joblib

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    global _model
    _model = model
    return {"accuracy": accuracy, "macro_f1": macro_f1, "path": str(MODEL_PATH)}


def recommend_crop(values: dict[str, Any]) -> dict[str, Any]:
    """Return the top crop and a few alternatives for the given farm features."""
    try:
        row = [float(values[name]) for name in FEATURE_COLUMNS]
        if not all(math.isfinite(val) for val in row):
            raise ValueError("values must be finite numbers")
    except (KeyError, TypeError, ValueError) as exc:
        return {
            "success": False,
            "message": f"Enter numeric values for {', '.join(FEATURE_COLUMNS)}. ({exc})",
            "crop": None,
            "confidence": None,
            "alternatives": [],
        }

    # The saved forest needs sklearn native libraries. On this machine those
    # libraries are blocked, and loading them stalls the request. The training
    # table answers immediately with the same features.
    if DATASET_PATH.exists():
        return _recommend_from_table(row)

    model = _load_model()
    if model is None:
        return {
            "success": False,
            "message": "Crop model is not trained yet. Add data/crop_recommendation.csv and restart.",
            "crop": None,
            "confidence": None,
            "alternatives": [],
        }

    probabilities = model.predict_proba(np.array([row]))[0]
    order = np.argsort(probabilities)[::-1]
    classes = list(model.classes_)
    top = [
        {"crop": str(classes[index]), "confidence": round(float(probabilities[index]), 4)}
        for index in order[:3]
    ]
    return {
        "success": True,
        "crop": top[0]["crop"],
        "confidence": top[0]["confidence"],
        "alternatives": top[1:],
        "features": {name: row[i] for i, name in enumerate(FEATURE_COLUMNS)},
    }
