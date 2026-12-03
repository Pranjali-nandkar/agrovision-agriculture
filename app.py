"""AgroVision AI Flask application."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request

import config
from llm.generator import generate_agricultural_advisory
from ml.crop_service import FEATURE_COLUMNS, recommend_crop
from ml.disease_service import predict_disease
from ml.soil_pdf_service import SoilReportExtractor
from ml.weather_service import current_weather

app = Flask(__name__)
app.config["SECRET_KEY"] = config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

UPLOADS = Path(config.BASE_DIR) / "uploads"
UPLOADS.mkdir(exist_ok=True)

_soil_extractor = SoilReportExtractor()


def _json_or_form() -> dict:
    raw = request.get_json(silent=True)
    if isinstance(raw, dict):
        return raw
    return request.form


def _form_features() -> dict[str, str]:
    source = request.form if request.form else _json_or_form()
    return {name: source.get(name, "") for name in FEATURE_COLUMNS}


def _save_upload(file_storage, suffix: str) -> Path:
    name = f"{uuid.uuid4().hex}{suffix}"
    path = UPLOADS / name
    file_storage.save(path)
    return path


def _advisory_payload(result) -> dict:
    data = result.to_dict() if hasattr(result, "to_dict") else dict(result)
    data["success"] = True
    data["response"] = {key: data[key] for key in (
        "crop",
        "predicted_disease",
        "confidence",
        "alternative_predictions",
        "explanation",
        "symptoms",
        "cause",
        "why_it_may_occur",
        "treatment",
        "prevention",
        "crop_management",
        "uncertainty",
        "evidence",
        "validation_status",
    ) if key in data}
    return data


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/api/crop")
def api_crop():
    payload = _json_or_form()
    return jsonify(recommend_crop(payload))


@app.post("/api/disease")
def api_disease():
    image = request.files.get("image")
    if image is None or not image.filename:
        return jsonify({"success": False, "message": "Choose a leaf image first."}), 400
    suffix = Path(image.filename).suffix or ".jpg"
    path = _save_upload(image, suffix)
    return jsonify(predict_disease(path))


@app.post("/api/soil")
def api_soil():
    pdf = request.files.get("pdf") or request.files.get("file")
    if pdf is None or not pdf.filename:
        return jsonify({"success": False, "message": "Choose a soil-report PDF first."}), 400
    return jsonify(_soil_extractor.extract_from_pdf(pdf.read()))


@app.post("/api/weather")
def api_weather():
    payload = _json_or_form()
    try:
        latitude = float(payload.get("latitude", 19.076))
        longitude = float(payload.get("longitude", 72.8777))
    except (TypeError, ValueError):
        return jsonify({"success": False, "message": "Latitude and longitude must be numbers."}), 400
    return jsonify(current_weather(latitude, longitude))


@app.post("/api/generate")
def api_generate():
    raw = request.get_json(silent=True)
    body = raw if isinstance(raw, dict) else {}
    result = generate_agricultural_advisory(
        user_query=body.get("query") or body.get("user_question"),
        ml_prediction=body.get("ml_prediction"),
        verified_context=body.get("verified_context"),
    )
    return jsonify(_advisory_payload(result))


@app.post("/api/advisory")
def api_advisory():
    body = _json_or_form()
    crop = (body.get("crop") or body.get("current_crop") or "Unknown").strip() or "Unknown"
    disease = body.get("predicted_disease") or body.get("disease") or None
    question = body.get("query") or body.get("user_question") or "What should I do for this crop?"
    verified = body.get("verified_context") or {
        "status": "insufficient_evidence",
        "verified_evidence": [],
        "rejected_evidence": [],
        "conflicts": [],
        "validation_summary": {
            "total_candidates": 0,
            "verified_count": 0,
            "rejected_count": 0,
            "conflict_count": 0,
        },
    }
    result = generate_agricultural_advisory(
        user_query=question,
        ml_prediction={
            "crop": crop,
            "predicted_disease": disease,
            "confidence": body.get("confidence"),
            "farm_context": {
                "soil": body.get("soil") or "",
                "weather": body.get("weather") or "",
            },
        },
        verified_context=verified,
    )
    return jsonify(_advisory_payload(result))


@app.post("/api/analyze")
def api_analyze():
    started = time.perf_counter()
    image = request.files.get("image")
    if image is None or not image.filename:
        return jsonify({"success": False, "message": "A leaf image is required."}), 400

    suffix = Path(image.filename).suffix or ".jpg"
    image_path = _save_upload(image, suffix)
    features = _form_features()
    crop_result = recommend_crop(features)
    disease_result = predict_disease(image_path)

    degraded_components = []
    if not crop_result.get("success"):
        degraded_components.append("crop_recommendation")
    if not disease_result.get("success"):
        degraded_components.append("disease_detection")

    question = request.form.get("user_question") or request.form.get("query") or (
        "What is the disease on this leaf and how should I manage it?"
    )
    crop_name = crop_result.get("crop") or request.form.get("current_crop") or "Unknown"
    ml_prediction = {
        "crop": crop_name,
        "predicted_disease": disease_result.get("disease"),
        "confidence": disease_result.get("confidence"),
        "alternative_predictions": [
            {"disease": item["disease"], "confidence": item["confidence"]}
            for item in disease_result.get("alternatives") or []
        ],
        "farm_context": {name: features.get(name) for name in FEATURE_COLUMNS},
    }
    verified = {
        "status": "insufficient_evidence",
        "verified_evidence": [],
        "rejected_evidence": [],
        "conflicts": [],
        "validation_summary": {
            "total_candidates": 0,
            "verified_count": 0,
            "rejected_count": 0,
            "conflict_count": 0,
        },
    }
    degraded_components.append("retrieval")
    advisory = generate_agricultural_advisory(
        user_query=question,
        ml_prediction=ml_prediction,
        verified_context=verified,
    )
    advisory_data = advisory.to_dict() if hasattr(advisory, "to_dict") else dict(advisory)

    elapsed = (time.perf_counter() - started) * 1000.0
    return jsonify(
        {
            "success": True,
            "degraded": bool(degraded_components),
            "degraded_components": degraded_components,
            "verified_evidence": [],
            "crop_recommendation": crop_result,
            "disease_detection": disease_result,
            "retrieval": {"success": False, "chunks": []},
            "advisory": advisory_data,
            "latency_ms": round(elapsed, 2),
        }
    )


@app.post("/api/retrieval/crag")
def api_crag():
    body = request.get_json(silent=True) or {}
    try:
        from llm.rag_service import get_rag_service

        result = get_rag_service().retrieve(
            query=body.get("query") or "",
            crop=body.get("crop"),
        )
    except Exception as exc:  # noqa: BLE001 - retrieval is optional at runtime
        return jsonify({"success": False, "message": str(exc), "chunks": []}), 503
    if not result.get("success"):
        return jsonify(result), 503
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
