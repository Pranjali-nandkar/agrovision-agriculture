"""
LLM Evidence Synthesis and Structured Response Generation Package for AgroVision AI.

Phase 11: Grounded LLM Generation Layer adhering strictly to
upstream verified evidence, model predictions, and zero-hallucination policies.
"""

from __future__ import annotations

from llm.advisory_service import AgriculturalAdvisoryService, get_advisory_service
from llm.generator import LLMResponseGenerator, generate_agricultural_advisory
from llm.local_advisory_engine import (
    LocalAdvisoryEngine,
    LocalAdvisoryProvider,
    detect_intent,
)
from llm.models import (
    EvidenceReference,
    MLPredictionContext,
    StructuredAgriculturalResponse,
    TreatmentItem,
)
from llm.prompts import SYSTEM_PROMPT, build_synthesis_prompt
from llm.provider import (
    BaseLLMProvider,
    GoogleGenAIProvider,
    GroqProvider,
    LLMProvider,
    MockLLMProvider,
    OllamaProvider,
    OpenRouterProvider,
    get_llm_provider,
)
from llm.response_validator import ResponseValidator

__all__ = [
    "LLMProvider",
    "BaseLLMProvider",
    "GoogleGenAIProvider",
    "OpenRouterProvider",
    "GroqProvider",
    "MockLLMProvider",
    "OllamaProvider",
    "LocalAdvisoryProvider",
    "LocalAdvisoryEngine",
    "detect_intent",
    "get_llm_provider",

    "ResponseValidator",
    "LLMResponseGenerator",
    "generate_agricultural_advisory",
    "AgriculturalAdvisoryService",
    "get_advisory_service",
    "TreatmentItem",
    "EvidenceReference",
    "MLPredictionContext",
    "StructuredAgriculturalResponse",
    "SYSTEM_PROMPT",
    "build_synthesis_prompt",
]
