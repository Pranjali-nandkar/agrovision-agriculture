"""Advisory service that turns verified evidence into a structured response."""

from __future__ import annotations

from typing import Any

from llm.generator import LLMResponseGenerator, generate_agricultural_advisory
from llm.models import StructuredAgriculturalResponse


class AgriculturalAdvisoryService:
    """Thin wrapper around the evidence-grounded generator."""

    def __init__(self, generator: LLMResponseGenerator | None = None) -> None:
        self.generator = generator or LLMResponseGenerator()

    def generate_advisory(
        self,
        query: str | None,
        ml_predictions: dict[str, Any] | None,
        verified_context: dict[str, Any] | None,
    ) -> dict[str, Any]:
        result = generate_agricultural_advisory(
            user_query=query,
            ml_prediction=ml_predictions,
            verified_context=verified_context,
            generator=self.generator,
        )
        if isinstance(result, StructuredAgriculturalResponse):
            payload = result.to_dict()
            status = result.validation_status
            latency = result.latency_ms
        else:
            payload = dict(result)
            status = payload.get("validation_status", "grounded")
            latency = payload.get("latency_ms", 0.0)
        payload["metadata"] = {
            "validation_status": status,
            "latency_ms": latency,
        }
        return payload


def get_advisory_service() -> AgriculturalAdvisoryService:
    return AgriculturalAdvisoryService()
