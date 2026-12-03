"""
LLM Response Generator for AgroVision AI Evidence Synthesis.

Orchestrates prompt building, LLM inference, closed-world response validation,
bounded error-correction retries, latency instrumentation, and safe fallbacks.
Exposes generate_agricultural_advisory as the conceptual target LLM interface (Phase 11).
"""

from __future__ import annotations

import logging
import time
from typing import Any

import config
from llm.models import MLPredictionContext, StructuredAgriculturalResponse
from llm.prompts import SYSTEM_PROMPT, build_synthesis_prompt
from llm.provider import BaseLLMProvider, get_llm_provider
from llm.response_validator import ResponseValidator

logger = logging.getLogger("agrovision.llm.generator")


class LLMResponseGenerator:
    """
    Coordinates end-to-end evidence synthesis using validated context and ML predictions.
    """

    def __init__(
        self,
        provider: BaseLLMProvider | None = None,
        validator: ResponseValidator | None = None,
        max_attempts: int | None = None,
    ) -> None:
        self.provider = provider or get_llm_provider()
        self.validator = validator or ResponseValidator()
        self.max_attempts = (
            max_attempts
            if max_attempts is not None
            else getattr(config, "LLM_MAX_VALIDATION_ATTEMPTS", 2)
        )

    def generate(
        self,
        ml_context: MLPredictionContext | dict[str, Any],
        verified_context: dict[str, Any],
        user_query: str | None = None,
    ) -> StructuredAgriculturalResponse:
        """
        Synthesize a structured, evidence-grounded agricultural advisory response.

        Args:
            ml_context: Upstream ML predictions (crop, disease, confidence, alts, farm).
            verified_context: Phase 9 VerifiedContext dictionary.
            user_query: Natural language query or user inquiry (untrusted).

        Returns:
            StructuredAgriculturalResponse: Validated advisory response.
        """
        start_time = time.perf_counter()

        if isinstance(ml_context, dict):
            ml_context = MLPredictionContext.from_dict(ml_context)

        base_prompt = build_synthesis_prompt(
            ml_context=ml_context,
            verified_context=verified_context,
            user_query=user_query,
        )
        current_prompt = base_prompt

        last_raw_response: str = ""
        last_errors: list[str] = []

        # Normalize the configured retry count. Validation retries are bounded;
        # provider failures below always stop immediately (especially HTTP 429).
        attempts = max(1, min(int(self.max_attempts), 2))

        # Deterministic offline providers (e.g. the local advisory engine) always
        # produce the same grounded output, so a single pass is sufficient and a
        # request can never trigger more than one advisory-generation operation.
        if getattr(self.provider, "single_shot", False) is True:
            attempts = 1

        for attempt in range(1, attempts + 1):
            logger.info("LLM synthesis attempt %d of %d", attempt, attempts)
            try:
                raw_response = self.provider.generate(
                    prompt=current_prompt,
                    system_prompt=SYSTEM_PROMPT,
                    agrovision_context={
                        "user_query": user_query,
                        "ml_context": ml_context.to_dict(),
                        "verified_context": verified_context,
                    },
                )
                last_raw_response = raw_response

            except TimeoutError as exc:
                logger.error(
                    "LLM provider timeout on attempt %d; stopping retries: %s",
                    attempt,
                    exc,
                )
                last_errors = [f"Provider timeout error: {exc}"]
                break
            except Exception as exc:
                # Do not immediately retry rate limits, authentication errors,
                # quota failures, or other provider-side errors.
                logger.error(
                    "LLM provider failure on attempt %d; stopping retries: %s",
                    attempt,
                    exc,
                )
                last_errors = [f"Provider execution error: {exc}"]
                break

            try:
                is_valid, errors, data = self.validator.validate(
                    raw_response=raw_response,
                    verified_context=verified_context,
                    ml_prediction=ml_context.to_dict(),
                )
            except Exception as exc:
                logger.exception("Response validation raised an exception")
                last_errors = [f"Response validation error: {exc}"]
                break

            if is_valid and data is not None:
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                logger.info(
                    "LLM synthesis successful on attempt %d (%.2f ms)",
                    attempt,
                    elapsed_ms,
                )
                return self._build_successful_response(data, elapsed_ms, raw_response)

            last_errors = list(errors or ["Response validation failed"])
            logger.warning(
                "LLM response validation failed on attempt %d: %s",
                attempt,
                last_errors,
            )

            # Retry only if the provider returned a response but validation failed.
            if attempt < attempts:
                current_prompt = (
                    f"{base_prompt}\n\n"
                    "=== CORRECTION REQUIRED: PREVIOUS ATTEMPT FAILED VALIDATION ===\n"
                    f"Your previous output had {len(last_errors)} validation failure(s):\n"
                    + "\n".join(f"- {err}" for err in last_errors)
                    + "\n\nPlease rectify these errors strictly. Use only verified evidence; "
                    "do not invent treatments, dosages, or pathogens, and follow the JSON schema."
                )

        # Return a safe fallback without making another provider request.
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        logger.warning(
            "LLM synthesis ended without a valid response after at most %d attempt(s). "
            "Returning safe fallback response.",
            attempts,
        )
        return self._build_fallback_response(
            ml_context=ml_context,
            verified_context=verified_context,
            errors=last_errors,
            raw_text=last_raw_response,
            latency_ms=elapsed_ms,
        )

    def _build_successful_response(
        self,
        data: dict[str, Any],
        latency_ms: float,
        raw_generation: str,
    ) -> StructuredAgriculturalResponse:
        """Construct StructuredAgriculturalResponse from validated dictionary."""
        return StructuredAgriculturalResponse(
            crop=data.get("crop", "Unknown"),
            predicted_disease=data.get("predicted_disease"),
            confidence=data.get("confidence"),
            alternative_predictions=data.get("alternative_predictions") or [],
            explanation=data.get("explanation") or "",
            symptoms=data.get("symptoms") or [],
            cause=data.get("cause"),
            why_it_may_occur=data.get("why_it_may_occur") or "",
            treatment=data.get("treatment") or [],
            prevention=data.get("prevention") or [],
            crop_management=data.get("crop_management") or [],
            uncertainty=data.get("uncertainty", ""),
            evidence=data.get("evidence") or [],
            validation_status="grounded",
            latency_ms=latency_ms,
            errors={},
            raw_generation=raw_generation,
        )

    def _build_fallback_response(
        self,
        ml_context: MLPredictionContext,
        verified_context: dict[str, Any],
        errors: list[str],
        raw_text: str | None = None,
        latency_ms: float = 0.0,
    ) -> StructuredAgriculturalResponse:
        """
        Construct a conservative fallback response ensuring safety and zero hallucination.
        """
        raw_evidence = verified_context.get("verified_evidence") or []
        fallback_evidence = [
            {
                "source": item.get("source", "Knowledge Base"),
                "document_id": item.get("document_id"),
                "page": item.get("page"),
                "content": item.get("content", ""),
                "source_type": item.get("source_type", ["verified"]),
            }
            for item in raw_evidence[:5]
        ]

        uncertainty_msg = (
            "Response generated via safety fallback because LLM synthesis failed validation. "
            "No unverified treatments, dosages, or pathogens are provided."
        )
        if errors:
            uncertainty_msg += f" (Validation errors: {'; '.join(errors[:2])})"

        return StructuredAgriculturalResponse(
            crop=ml_context.crop,
            predicted_disease=ml_context.predicted_disease,
            confidence=ml_context.confidence,
            alternative_predictions=ml_context.alternative_predictions,
            explanation="",
            symptoms=[],
            cause=None,
            why_it_may_occur="",
            treatment=[],
            prevention=[],
            crop_management=[],
            uncertainty=uncertainty_msg,
            evidence=fallback_evidence,
            validation_status="fallback",
            latency_ms=latency_ms,
            errors={"validation_errors": "; ".join(errors)},
            raw_generation=raw_text,
        )


def generate_agricultural_advisory(
    user_query: str | dict[str, Any] | None = None,
    ml_prediction: MLPredictionContext | dict[str, Any] | None = None,
    verified_context: dict[str, Any] | None = None,
    generator: LLMResponseGenerator | None = None,
) -> StructuredAgriculturalResponse:
    """
    Target Conceptual LLM Interface (Phase 11):
    Synthesizes an agricultural advisory strictly grounded in verified evidence.

    Consumes pre-validated VerifiedContext rather than performing retrieval itself.

    Args:
        user_query: Untrusted natural language query or structured dictionary.
        ml_prediction: Crop and disease predictions from upstream ML models.
        verified_context: Audited evidence dictionary produced by Evidence Validation.
        generator: Optional LLMResponseGenerator instance.

    Returns:
        StructuredAgriculturalResponse: Validated, evidence-grounded response.
    """
    if generator is None:
        generator = LLMResponseGenerator()

    # Normalize user query
    query_str = ""
    if isinstance(user_query, dict):
        query_str = str(user_query.get("user_question") or user_query.get("query") or "")
    elif isinstance(user_query, str):
        query_str = user_query

    # Normalize ML prediction
    if ml_prediction is None:
        ml_ctx = MLPredictionContext(crop="Unknown")
    elif isinstance(ml_prediction, MLPredictionContext):
        ml_ctx = ml_prediction
    elif isinstance(ml_prediction, dict):
        ml_ctx = MLPredictionContext.from_dict(ml_prediction)
    else:
        ml_ctx = MLPredictionContext(crop="Unknown")

    # Normalize VerifiedContext
    v_dict: dict[str, Any] = {}
    if verified_context is None:
        v_dict = {
            "status": "insufficient_evidence",
            "verified_evidence": [],
            "rejected_evidence": [],
            "conflicts": [],
        }
    elif hasattr(verified_context, "to_dict"):
        v_dict = verified_context.to_dict()
    elif isinstance(verified_context, dict):
        v_dict = verified_context
    else:
        v_dict = dict(verified_context)

    return generator.generate(
        ml_context=ml_ctx,
        verified_context=v_dict,
        user_query=query_str,
    )

