"""
Offline agricultural advisory tests for AgroVision AI.

Verifies that the assistant produces grounded agricultural guidance with NO
external LLM API access:

- local mode never initialises a cloud provider and needs no API key
- no outbound LLM request is made and no external SDK client is constructed
- 13 query categories are handled with distinct, non-generic answers
- retrieved verified evidence drives the answer and its citations
- missing evidence is reported honestly (nothing invented)
- missing soil/weather values are never fabricated
- /api/analyze keeps its response contract and generates at most one advisory
- /api/retrieval/crag never triggers advisory generation
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

import config
from llm.generator import LLMResponseGenerator, generate_agricultural_advisory
from llm.local_advisory_engine import (
    INTENT_CROP_CULTIVATION,
    INTENT_CROP_RECOMMENDATION,
    INTENT_DISEASE_IDENTIFICATION,
    INTENT_DISEASE_MANAGEMENT,
    INTENT_DISEASE_PREVENTION,
    INTENT_DISEASE_SYMPTOMS,
    INTENT_FERTILIZER,
    INTENT_FOLLOW_UP,
    INTENT_GENERAL,
    INTENT_IRRIGATION,
    INTENT_NUTRIENT_MANAGEMENT,
    INTENT_SOIL_HEALTH,
    INTENT_UNSUPPORTED,
    INTENT_WEATHER_GUIDANCE,
    LocalAdvisoryEngine,
    LocalAdvisoryProvider,
    detect_intent,
)
from llm.models import MLPredictionContext
from llm.provider import (
    GoogleGenAIProvider,
    GroqProvider,
    MockLLMProvider,
    OllamaProvider,
    OpenRouterProvider,
    get_llm_provider,
)

SAMPLE_IMAGE_PATH = Path(__file__).resolve().parent.parent / "uploads" / "test_leaf.jpg"

#: Complete, in-range farm feature set for /api/analyze (all 20 FEATURE_COLUMNS,
#: matching what the integrated-analysis frontend form submits).
ANALYZE_FORM: dict[str, str] = {
    "N": "90",
    "P": "42",
    "K": "43",
    "temperature": "25.5",
    "humidity": "80",
    "ph": "6.5",
    "rainfall": "200",
    "total_npk": "175",
    "npk_balance_index": "50",
    "soil_moisture_pct": "22",
    "organic_carbon_g_kg": "8",
    "electrical_conductivity_dS_m": "0.4",
    "soil_temperature_c": "24",
    "temperature_min_c": "18",
    "temperature_max_c": "32",
    "wind_speed_m_s": "2.5",
    "solar_radiation_MJ_m2_day": "18",
    "vpd_kPa": "1.2",
    "reference_et0_mm_day": "5.0",
    "soil_fertility_index": "0.4",
    "current_crop": "Tomato",
}


def _analyze_payload(user_question: str) -> dict[str, Any]:
    """Build multipart form data for /api/analyze with an uploaded leaf image."""
    payload: dict[str, Any] = {
        "image": (io.BytesIO(SAMPLE_IMAGE_PATH.read_bytes()), "leaf.jpg"),
        **ANALYZE_FORM,
        "user_question": user_question,
    }
    return payload

RESPONSE_KEYS = (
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
)


def _verified_context(status: str = "verified") -> dict[str, Any]:
    """VerifiedContext mirroring the shape produced by Evidence Validation."""
    if status == "insufficient_evidence":
        return {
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
    evidence = [
        {
            "candidate_id": "cand_1",
            "source": "pop-vegetable.pdf",
            "document_id": "doc_69b1fe431995422c",
            "page": 33,
            "content": (
                "Tomato Early Blight is caused by Alternaria solani. "
                "Spray Mancozeb 75 WP at 2.5 g/L when symptoms first appear."
            ),
            "source_type": ["vector", "bm25"],
            "potential_conflict": False,
        },
        {
            "candidate_id": "cand_2",
            "source": "pop-vegetable.pdf",
            "document_id": "doc_69b1fe431995422c",
            "page": 34,
            "content": (
                "Symptoms include dark brown spots with concentric target-like rings "
                "on foliage. High humidity favours disease development."
            ),
            "source_type": ["graph"],
            "potential_conflict": False,
        },
        {
            "candidate_id": "cand_3",
            "source": "soil-handbook.pdf",
            "document_id": "doc_aabbccddeeff0011",
            "page": 12,
            "content": (
                "Tomato grows best in a soil pH between 6.0 and 6.8. "
                "Apply nitrogen in split doses and maintain adequate soil moisture."
            ),
            "source_type": ["vector"],
            "potential_conflict": False,
        },
    ]
    return {
        "status": status,
        "verified_evidence": evidence,
        "rejected_evidence": [],
        "conflicts": [],
        "validation_summary": {
            "total_candidates": len(evidence),
            "verified_count": len(evidence),
            "rejected_count": 0,
            "conflict_count": 0,
        },
    }


def _ml_context(**overrides: Any) -> MLPredictionContext:
    payload = {
        "crop": "Tomato",
        "predicted_disease": "Early Blight",
        "confidence": 0.88,
        "alternative_predictions": [{"disease": "Late Blight", "confidence": 0.10}],
        "farm_context": {"soil": "Clay Loam", "weather": "Humid"},
    }
    payload.update(overrides)
    return MLPredictionContext.from_dict(payload)


@pytest.fixture(autouse=True)
def _force_local_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test in this module runs in fully offline local mode."""
    monkeypatch.setattr(config, "LLM_PROVIDER", "local")


@pytest.fixture
def client():
    from app import app

    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# A. Provider selection — offline by construction
# ---------------------------------------------------------------------------
class TestOfflineProviderSelection:
    def test_local_provider_is_offline_and_not_a_cloud_provider(self) -> None:
        provider = get_llm_provider(provider_name="local")
        assert isinstance(provider, LocalAdvisoryProvider)
        assert not isinstance(provider, (GoogleGenAIProvider, OpenRouterProvider, GroqProvider))

    def test_local_mode_works_with_all_api_keys_absent(self, monkeypatch) -> None:
        for key in (
            "LLM_API_KEY",
            "GROQ_API_KEY",
            "GOOGLE_API_KEY",
            "GEMINI_API_KEY",
            "OPENROUTER_API_KEY",
            "OPENAI_API_KEY",
        ):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setattr(config, "LLM_API_KEY", "")
        monkeypatch.setattr(config, "GROQ_API_KEY", "")
        monkeypatch.setattr(config, "GOOGLE_API_KEY", "")
        monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")

        provider = get_llm_provider(provider_name="local", api_key="")
        assert isinstance(provider, LocalAdvisoryProvider)

        response = generate_agricultural_advisory(
            user_query="How do I treat early blight on tomato?",
            ml_prediction=_ml_context(),
            verified_context=_verified_context(),
        )
        assert response["validation_status"] == "grounded"

    def test_local_provider_is_single_shot(self) -> None:
        assert getattr(LocalAdvisoryProvider(), "single_shot", False) is True
        assert getattr(LocalAdvisoryEngine(), "single_shot", False) is True

    def test_ingestion_purpose_avoids_generative_provider(self) -> None:
        provider = get_llm_provider(provider_name="local", purpose="graph_extraction")
        assert isinstance(provider, MockLLMProvider)
        assert not isinstance(provider, LocalAdvisoryProvider)

    def test_unknown_provider_purpose_still_local_for_ingestion(self) -> None:
        # Ingestion must never instantiate a cloud provider in offline mode.
        assert isinstance(
            get_llm_provider(provider_name="local", purpose="graph_extraction"),
            MockLLMProvider,
        )


# ---------------------------------------------------------------------------
# B. No external LLM client is constructed or contacted
# ---------------------------------------------------------------------------
class TestNoExternalLLMClients:
    def test_generation_never_instantiates_a_cloud_provider(self, monkeypatch) -> None:
        def _boom(*_args, **_kwargs):
            raise AssertionError("A cloud LLM provider was initialised in local mode!")

        monkeypatch.setattr(GoogleGenAIProvider, "__init__", _boom)
        monkeypatch.setattr(OpenRouterProvider, "__init__", _boom)
        monkeypatch.setattr(GroqProvider, "__init__", _boom)

        generator = LLMResponseGenerator()
        response = generator.generate(
            ml_context=_ml_context(),
            verified_context=_verified_context(),
            user_query="What should I do about early blight?",
        )
        assert response["validation_status"] == "grounded"

    def test_no_cloud_sdk_client_is_created(self, monkeypatch) -> None:
        import llm.generator as generator_module

        created: list[str] = []

        original = get_llm_provider

        def spy(*args, **kwargs):
            result = original(*args, **kwargs)
            created.append(type(result).__name__)
            return result

        # LLMResponseGenerator resolves get_llm_provider from its own module
        # namespace, so the spy must be installed there.
        monkeypatch.setattr(generator_module, "get_llm_provider", spy)
        generator = LLMResponseGenerator()
        generator.generate(
            ml_context=_ml_context(),
            verified_context=_verified_context(),
            user_query="How do I prevent early blight?",
        )
        assert created == ["LocalAdvisoryProvider"]


# ---------------------------------------------------------------------------
# C. Intent detection and per-question relevance
# ---------------------------------------------------------------------------
class TestIntentCoverage:
    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("What disease is on this leaf?", INTENT_DISEASE_IDENTIFICATION),
            ("What are the symptoms of early blight?", INTENT_DISEASE_SYMPTOMS),
            ("How do I treat this disease?", INTENT_DISEASE_MANAGEMENT),
            ("How can I prevent this disease?", INTENT_DISEASE_PREVENTION),
            ("What is the ideal soil pH?", INTENT_SOIL_HEALTH),
            ("How much nitrogen and phosphorus is needed?", INTENT_NUTRIENT_MANAGEMENT),
            ("How should I irrigate the crop?", INTENT_IRRIGATION),
            ("What fertilizer should I apply?", INTENT_FERTILIZER),
            ("How do I cultivate tomato?", INTENT_CROP_CULTIVATION),
            ("What does the weather mean for my crop?", INTENT_WEATHER_GUIDANCE),
            ("Which crop should I plant?", INTENT_CROP_RECOMMENDATION),
            ("Tell me more about that", INTENT_FOLLOW_UP),
            ("Who won the cricket match?", INTENT_UNSUPPORTED),
        ],
    )
    def test_intent_detection(self, query: str, expected: str) -> None:
        assert detect_intent(query, predicted_disease="Early Blight") == expected

    def test_blank_question_falls_back_to_ml_context(self) -> None:
        assert detect_intent("", predicted_disease="Early Blight") == INTENT_DISEASE_MANAGEMENT
        assert detect_intent("", recommended_crop="Rice") == INTENT_CROP_CULTIVATION
        assert detect_intent("", predicted_disease=None) == INTENT_GENERAL

    def test_each_question_type_produces_a_distinct_answer(self) -> None:
        questions = [
            "What disease is on this leaf?",
            "What are the symptoms of early blight?",
            "How do I treat this disease?",
            "How can I prevent this disease?",
            "What is the ideal soil pH?",
            "How much nitrogen is needed?",
            "How should I irrigate the crop?",
            "What fertilizer should I apply?",
            "How do I cultivate tomato?",
            "What does the weather mean for my crop?",
            "Tell me about agriculture.",
        ]
        rendered = set()
        for question in questions:
            response = generate_agricultural_advisory(
                user_query=question,
                ml_prediction=_ml_context(),
                verified_context=_verified_context(),
            )
            rendered.add(
                json.dumps({k: response.get(k) for k in ("explanation", "crop_management", "symptoms", "treatment")}, sort_keys=True)
            )
        assert len(rendered) == len(questions)

    def test_unsupported_question_produces_no_agricultural_guidance(self) -> None:
        response = generate_agricultural_advisory(
            user_query="What is the capital of France?",
            ml_prediction=_ml_context(),
            verified_context=_verified_context(),
        )
        assert response["treatment"] == []
        assert response["symptoms"] == []
        assert response["cause"] is None
        assert response["crop_management"] == []
        assert response["evidence"] == []
        assert "outside that scope" in response["explanation"]


# ---------------------------------------------------------------------------
# D. Grounding, evidence influence and citation integrity
# ---------------------------------------------------------------------------
class TestEvidenceGrounding:
    def test_citations_map_back_to_verified_evidence(self) -> None:
        verified = _verified_context()
        response = generate_agricultural_advisory(
            user_query="How do I treat early blight?",
            ml_prediction=_ml_context(),
            verified_context=verified,
        )
        sources = {item["source"] for item in verified["verified_evidence"]}
        doc_ids = {item["document_id"] for item in verified["verified_evidence"]}
        assert response["evidence"], "expected citations from verified evidence"
        for citation in response["evidence"]:
            assert citation["source"] in sources
            assert citation["document_id"] in doc_ids

    def test_chemical_and_dosage_only_come_from_evidence(self) -> None:
        response = generate_agricultural_advisory(
            user_query="How do I treat early blight?",
            ml_prediction=_ml_context(),
            verified_context=_verified_context(),
        )
        assert response["treatment"], "expected a treatment drawn from the evidence"
        for item in response["treatment"]:
            assert item["chemical"] in (None, "Mancozeb")
            if item["chemical"]:
                assert item["dosage"] == "2.5 g/L"

    def test_dosage_is_marked_unstated_when_evidence_has_none(self) -> None:
        verified = _verified_context()
        verified["verified_evidence"] = [
            {
                "candidate_id": "cand_9",
                "source": "manual.pdf",
                "document_id": "doc_manual0000000001",
                "page": 4,
                "content": (
                    "Alternaria solani causes Early Blight in tomato. "
                    "Protective fungicide sprays are applied to control the disease."
                ),
                "source_type": ["vector"],
            }
        ]
        response = generate_agricultural_advisory(
            user_query="How do I treat early blight?",
            ml_prediction=_ml_context(),
            verified_context=verified,
        )
        assert response["treatment"], "expected a treatment sentence from the evidence"
        for item in response["treatment"]:
            assert item["dosage"] == "Not specified in verified evidence"

    def test_changing_the_evidence_changes_the_answer(self) -> None:
        soil_query = "What is the ideal soil pH for tomato?"
        tomatoes = generate_agricultural_advisory(
            user_query=soil_query,
            ml_prediction=_ml_context(),
            verified_context=_verified_context(),
        )
        assert any("ph" in item.lower() for item in tomatoes["crop_management"])

        verified = _verified_context()
        verified["verified_evidence"] = [
            {
                "candidate_id": "cand_5",
                "source": "drainage.pdf",
                "document_id": "doc_drainage000000001",
                "page": 7,
                "content": (
                    "Provide drainage and adequate soil moisture so the crop is not "
                    "waterlogged during the monsoon season."
                ),
                "source_type": ["bm25"],
            }
        ]
        drained = generate_agricultural_advisory(
            user_query=soil_query,
            ml_prediction=_ml_context(),
            verified_context=verified,
        )
        assert drained["crop_management"] != tomatoes["crop_management"]

    def test_low_confidence_disease_prediction_is_flagged_as_hypothesis(self) -> None:
        response = generate_agricultural_advisory(
            user_query="What are the symptoms of this disease?",
            ml_prediction=_ml_context(confidence=0.55),
            verified_context=_verified_context(),
        )
        uncertainty = response["uncertainty"].lower()
        assert "below 0.70" in uncertainty or "hypothesis" in uncertainty
        assert response["confidence"] == pytest.approx(0.55)

    def test_missing_model_confidence_is_not_fabricated(self) -> None:
        response = generate_agricultural_advisory(
            user_query="What are the symptoms of this disease?",
            ml_prediction=_ml_context(confidence=None),
            verified_context=_verified_context(),
        )
        assert response["confidence"] is None


# ---------------------------------------------------------------------------
# E. Insufficient evidence is reported honestly
# ---------------------------------------------------------------------------
class TestInsufficientEvidence:
    def test_missing_evidence_produces_no_invented_content(self) -> None:
        response = generate_agricultural_advisory(
            user_query="How do I treat early blight?",
            ml_prediction=_ml_context(),
            verified_context=_verified_context("insufficient_evidence"),
        )
        assert response["treatment"] == []
        assert response["symptoms"] == []
        assert response["cause"] is None
        assert response["prevention"] == []
        assert response["crop_management"] == []
        assert response["evidence"] == []
        assert "insufficient" in response["uncertainty"].lower()

    def test_insufficient_evidence_response_passes_the_validator(self) -> None:
        from llm.response_validator import ResponseValidator

        ml = _ml_context()
        verified = _verified_context("insufficient_evidence")
        engine = LocalAdvisoryEngine()
        raw = engine.generate(
            prompt="",
            agrovision_context={
                "user_query": "How do I treat early blight?",
                "ml_context": ml.to_dict(),
                "verified_context": verified,
            },
        )
        is_valid, errors, _ = ResponseValidator().validate(
            raw_response=raw,
            verified_context=verified,
            ml_prediction=ml.to_dict(),
        )
        assert is_valid, errors

    def test_missing_soil_and_weather_are_not_fabricated(self) -> None:
        response = generate_agricultural_advisory(
            user_query="What is the ideal soil pH for my field?",
            ml_prediction=_ml_context(farm_context={}),
            verified_context=_verified_context(),
        )
        uncertainty = response["uncertainty"].lower()
        assert "no soil" in uncertainty or "no weather" in uncertainty
        assert "no site-specific values are assumed" in uncertainty


# ---------------------------------------------------------------------------
# F. Endpoints keep their contract and never double-generate
# ---------------------------------------------------------------------------
class TestEndpoints:
    def test_generate_endpoint_returns_full_schema(self, client) -> None:
        response = client.post(
            "/api/generate",
            json={
                "query": "How do I treat early blight?",
                "ml_prediction": _ml_context().to_dict(),
                "verified_context": _verified_context(),
            },
        )
        assert response.status_code == 200
        payload = response.get_json()
        # /api/generate exposes the advisory fields at the top level ...
        for key in RESPONSE_KEYS:
            assert key in payload, f"missing advisory key '{key}'"
        assert payload["crop"] == "Tomato"
        assert payload["validation_status"] == "grounded"
        assert payload["success"] is True
        # ... and mirrors them under 'response' for backward compatibility.
        assert payload["response"]["crop"] == "Tomato"
        assert payload["evidence"]

    def test_analyze_generates_at_most_one_advisory(self, client, monkeypatch) -> None:
        calls = {"n": 0}
        original = LocalAdvisoryProvider.generate

        def counting(self, *args, **kwargs):
            calls["n"] += 1
            return original(self, *args, **kwargs)

        monkeypatch.setattr(LocalAdvisoryProvider, "generate", counting)

        response = client.post(
            "/api/analyze",
            data=_analyze_payload("How do I treat this leaf condition?"),
            content_type="multipart/form-data",
        )
        assert response.status_code == 200
        assert calls["n"] <= 1, f"advisory generated {calls['n']} times"

    def test_analyze_response_contract(self, client) -> None:
        response = client.post(
            "/api/analyze",
            data=_analyze_payload(
                "What are the recommended treatments for this leaf condition?"
            ),
            content_type="multipart/form-data",
        )
        assert response.status_code == 200
        payload = response.get_json()
        assert payload["success"] is True
        for key in (
            "degraded",
            "degraded_components",
            "verified_evidence",
            "crop_recommendation",
            "disease_detection",
            "retrieval",
            "advisory",
            "latency_ms",
        ):
            assert key in payload, f"missing analyze key '{key}'"

        advisory = payload["advisory"]
        if advisory is not None:
            for key in RESPONSE_KEYS:
                assert key in advisory, f"missing advisory key '{key}'"

    def test_analyze_rejects_missing_image(self, client) -> None:
        response = client.post("/api/analyze", data={}, content_type="multipart/form-data")
        assert response.status_code == 400
        assert response.get_json()["success"] is False

    def test_crag_endpoint_never_generates_an_advisory(self, client, monkeypatch) -> None:
        calls = {"n": 0}
        original = LocalAdvisoryProvider.generate

        def counting(self, *args, **kwargs):
            calls["n"] += 1
            return original(self, *args, **kwargs)

        monkeypatch.setattr(LocalAdvisoryProvider, "generate", counting)

        response = client.post(
            "/api/retrieval/crag",
            json={"query": "tomato early blight treatment", "crop": "Tomato"},
        )
        assert response.status_code in (200, 503)
        assert calls["n"] == 0, "retrieval-only endpoint must not generate an advisory"

    def test_offline_mode_does_not_break_other_routes(self, client) -> None:
        assert client.get("/").status_code == 200


# ---------------------------------------------------------------------------
# G. Optional local generative model (Ollama) — never mandatory
# ---------------------------------------------------------------------------
class TestOptionalOllamaProvider:
    def test_ollama_provider_needs_no_api_key(self) -> None:
        provider = get_llm_provider(provider_name="ollama")
        assert isinstance(provider, OllamaProvider)

    def test_ollama_unavailable_degrades_to_offline_engine(self) -> None:
        provider = OllamaProvider(base_url="http://127.0.0.1:1")
        assert provider.is_available() is False
        raw = provider.generate(prompt="", system_prompt=None, agrovision_context={
            "user_query": "How do I treat early blight?",
            "ml_context": _ml_context().to_dict(),
            "verified_context": _verified_context(),
        })
        data = json.loads(raw)
        assert data["crop"] == "Tomato"
        assert data["treatment"]
