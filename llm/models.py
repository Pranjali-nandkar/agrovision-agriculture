"""Shared data models for agricultural advisory responses."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TreatmentItem:
    treatment: str = ""
    chemical: str | None = None
    dosage: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceReference:
    source: str = ""
    document_id: str | None = None
    page: int | None = None
    content: str = ""
    source_type: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MLPredictionContext:
    crop: str = "Unknown"
    predicted_disease: str | None = None
    confidence: float | None = None
    alternative_predictions: list[dict[str, Any]] = field(default_factory=list)
    farm_context: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MLPredictionContext:
        crop = (
            data.get("crop")
            or data.get("current_crop")
            or data.get("recommended_crop")
            or "Unknown"
        )
        disease = data.get("predicted_disease", data.get("disease"))
        farm = data.get("farm_context")
        if not isinstance(farm, dict):
            farm = {
                key: data[key]
                for key in (
                    "N",
                    "P",
                    "K",
                    "temperature",
                    "humidity",
                    "ph",
                    "rainfall",
                    "soil",
                    "weather",
                )
                if key in data
            }
        return cls(
            crop=str(crop),
            predicted_disease=None if disease in (None, "") else str(disease),
            confidence=_as_float(data.get("confidence")),
            alternative_predictions=list(data.get("alternative_predictions") or []),
            farm_context=dict(farm),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "crop": self.crop,
            "predicted_disease": self.predicted_disease,
            "confidence": self.confidence,
            "alternative_predictions": self.alternative_predictions,
            "farm_context": self.farm_context,
        }


@dataclass
class StructuredAgriculturalResponse:
    crop: str
    predicted_disease: str | None = None
    confidence: float | None = None
    alternative_predictions: list[Any] = field(default_factory=list)
    explanation: str = ""
    symptoms: list[Any] = field(default_factory=list)
    cause: str | None = None
    why_it_may_occur: str = ""
    treatment: list[Any] = field(default_factory=list)
    prevention: list[Any] = field(default_factory=list)
    crop_management: list[Any] = field(default_factory=list)
    uncertainty: str = ""
    evidence: list[Any] = field(default_factory=list)
    validation_status: str = "grounded"
    latency_ms: float = 0.0
    errors: dict[str, Any] = field(default_factory=dict)
    raw_generation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
