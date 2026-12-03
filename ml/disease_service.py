"""Leaf-image disease classification using the trained YOLO weights."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("agrovision.disease")

WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "best.pt"
_model = None
_load_error: str | None = None


def _get_model():
    global _model, _load_error
    if _model is not None or _load_error is not None:
        return _model
    if not WEIGHTS.exists():
        _load_error = f"Weights not found at {WEIGHTS.name}."
        return None
    try:
        from ultralytics import YOLO

        _model = YOLO(str(WEIGHTS))
    except Exception as exc:  # noqa: BLE001 - missing torch must not stop the app
        _load_error = str(exc)
        logger.warning("Disease model unavailable: %s", exc)
    return _model


def predict_disease(image_path: str | Path) -> dict[str, Any]:
    """Classify one leaf image. Returns a degraded result if the model cannot load."""
    model = _get_model()
    if model is None:
        return {
            "success": False,
            "available": False,
            "disease": None,
            "confidence": None,
            "alternatives": [],
            "message": (
                "The leaf model could not be loaded. "
                "Install PyTorch and ultralytics, then restart the app. "
                f"Detail: {_load_error}"
            ),
        }
    try:
        results = model.predict(source=str(image_path), imgsz=224, verbose=False)
    except Exception as exc:  # noqa: BLE001 - invalid images must return JSON, not 500
        logger.warning("Disease prediction failed for %s: %s", image_path, exc)
        return {
            "success": False,
            "available": True,
            "disease": None,
            "confidence": None,
            "alternatives": [],
            "message": f"Could not classify this image: {exc}",
        }
    pred = results[0]
    if pred.probs is None:
        return {
            "success": False,
            "available": True,
            "disease": None,
            "confidence": None,
            "alternatives": [],
            "message": "The model did not return class probabilities for this image.",
        }
    top_indexes = pred.probs.top5
    top_scores = pred.probs.top5conf.tolist()
    names = pred.names
    ranked = [
        {
            "disease": str(names[int(index)]),
            "confidence": round(float(score), 4),
        }
        for index, score in zip(top_indexes, top_scores)
    ]
    best = ranked[0]
    return {
        "success": True,
        "available": True,
        "disease": best["disease"],
        "confidence": best["confidence"],
        "alternatives": ranked[1:],
        "message": f"Predicted {best['disease']}.",
    }
