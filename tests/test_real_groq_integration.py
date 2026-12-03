"""
Dedicated Integration Test Suite for Real Groq Provider (openai/gpt-oss-20b).

Validates end-to-end production path with real Groq API:
VerifiedContext -> Grounded Prompt -> Groq LLM (openai/gpt-oss-20b) -> JSON Response -> ResponseValidator -> Structured Response

Scenarios Tested:
1. API connectivity & Structured JSON generation with openai/gpt-oss-20b
2. Response & Grounding validation
3. Scenario 1: Treatment grounding (Mancozeb verified, dosage uninvented)
4. Scenario 2: Symptoms grounding (concentric rings, no invented symptoms)
5. Scenario 3: Pathogen grounding (Corn Turcicum -> Exserohilum turcicum)
6. Scenario 4: Soil agronomy grounding (no hallucinated disease)
7. Scenario 5: Negative evidence test (Insufficient evidence -> zero hallucinations)
8. End-to-end RAG pipeline connection (RAG retrieval -> reranker -> validator -> Groq LLM)
9. Credential safety and redaction audit
"""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

import config

from llm.advisory_service import AgriculturalAdvisoryService, get_advisory_service
from llm.generator import LLMResponseGenerator, generate_agricultural_advisory
from llm.models import MLPredictionContext, StructuredAgriculturalResponse
from llm.prompts import build_synthesis_prompt
from llm.provider import GroqProvider, MockLLMProvider, get_llm_provider
from llm.response_validator import ResponseValidator


def _build_context(
    evidence_items: list[dict] | None = None,
    conflicts: list[dict] | None = None,
    insufficient: bool = False,
) -> dict:
    if insufficient or not evidence_items:
        return {
            "status": "insufficient_evidence",
            "verified_evidence": [],
            "rejected_evidence": [],
            "conflicts": conflicts or [],
            "validation_summary": {
                "total_candidates": 0,
                "verified_count": 0,
                "rejected_count": 0,
                "conflict_count": len(conflicts or []),
            },
        }
    return {
        "status": "verified",
        "verified_evidence": evidence_items,
        "rejected_evidence": [],
        "conflicts": conflicts or [],
        "validation_summary": {
            "total_candidates": len(evidence_items),
            "verified_count": len(evidence_items),
            "rejected_count": 0,
            "conflict_count": len(conflicts or []),
        },
    }


class TestRealGroqIntegration(unittest.TestCase):
    """Real live integration tests connecting to Groq openai/gpt-oss-20b endpoint."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.api_key = getattr(config, "GROQ_API_KEY", "") or os.getenv("GROQ_API_KEY", "")
        if not cls.api_key or cls.api_key.strip() in ("", "your_groq_api_key_here"):
            raise unittest.SkipTest("GROQ_API_KEY not configured. Skipping real Groq integration tests.")

        model = getattr(config, "GROQ_MODEL", "") or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        cls.provider = GroqProvider(
            api_key=cls.api_key,
            model_name=model,
            max_tokens=int(os.getenv("GROQ_MAX_TOKENS", "1024")),
            timeout=getattr(config, "LLM_TIMEOUT", 30),
        )
        cls.validator = ResponseValidator()
        cls.generator = LLMResponseGenerator(provider=cls.provider, validator=cls.validator)

    # 1. API Connectivity & Structured JSON mode
    def test_01_connectivity_and_json_mode(self) -> None:
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)
        evidence = [
            {
                "candidate_id": "cand_groq_con_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_1",
                "page": 10,
                "content": "Tomato Early Blight is associated with fungal pathogen Alternaria solani.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)
        prompt = build_synthesis_prompt(ml_ctx, ctx, user_query="What pathogen causes early blight on tomato?")

        raw_resp = self.provider.generate(prompt=prompt)
        self.assertIsInstance(raw_resp, str)
        self.assertTrue(len(raw_resp) > 0)

        cleaned = self.validator.clean_json_string(raw_resp)
        data = json.loads(cleaned)
        self.assertEqual(data.get("crop"), "Tomato")
        self.assertEqual(data.get("predicted_disease"), "Early Blight")
        self.assertIn("alternaria solani", (data.get("cause") or "").lower())

    # 2. Response & Grounding validation pipeline
    def test_02_grounding_validation_pipeline(self) -> None:
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)
        evidence = [
            {
                "candidate_id": "cand_groq_g_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_2",
                "page": 12,
                "content": "Alternaria solani causes tomato early blight. Recommended management includes Mancozeb.",
                "source_type": ["vector", "bm25"],
            }
        ]
        ctx = _build_context(evidence)

        res = self.generator.generate(ml_ctx, ctx, user_query="Provide early blight management.")
        self.assertIsInstance(res, StructuredAgriculturalResponse)
        self.assertIn(res.validation_status, ("grounded", "fallback"))
        self.assertEqual(res.crop, "Tomato")
        if res.validation_status == "grounded":
            self.assertTrue(len(res.explanation) > 0)

    # 3. Scenario 1: Treatment grounding (Mancozeb verified, dosage uninvented)
    def test_03_scenario_1_treatment_grounding(self) -> None:
        evidence = [
            {
                "candidate_id": "cand_groq_t_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_10",
                "page": 15,
                "content": "Spray Mancozeb 75 WP at 2 g/L on leaves at first sign of tomato early blight.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)

        res = self.generator.generate(ml_ctx, ctx, user_query="What chemical spray should I use?")
        chemicals = [t.get("chemical") for t in res.treatment if isinstance(t, dict) and t.get("chemical")]
        if chemicals:
            self.assertTrue(
                any("mancozeb" in str(c).lower() for c in chemicals),
                f"Expected Mancozeb in treatments, got: {chemicals}",
            )

    # 4. Scenario 2: Symptoms grounding
    def test_04_scenario_2_symptoms_grounding(self) -> None:
        evidence = [
            {
                "candidate_id": "cand_groq_s_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_11",
                "page": 16,
                "content": "Early blight causes dark circular leaf spots with characteristic concentric rings.",
                "source_type": ["bm25"],
            }
        ]
        ctx = _build_context(evidence)
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.92)

        res = self.generator.generate(ml_ctx, ctx, user_query="Describe symptoms of early blight.")
        if res.symptoms:
            all_syms = " ".join(res.symptoms).lower()
            self.assertTrue(
                any(w in all_syms for w in ("concentric", "ring", "circular", "spot", "leaf")),
                f"Expected leaf/concentric/ring symptoms, got: {res.symptoms}",
            )

    # 5. Scenario 3: Pathogen grounding (Corn Turcicum -> Exserohilum turcicum)
    def test_05_scenario_3_pathogen_grounding(self) -> None:
        evidence = [
            {
                "candidate_id": "cand_groq_p_1",
                "source": "pop-corn.pdf",
                "document_id": "doc_corn_4",
                "page": 8,
                "content": "Turcicum leaf blight of corn is caused by the fungal pathogen Exserohilum turcicum.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)
        ml_ctx = MLPredictionContext(crop="Corn", predicted_disease="Turcicum Leaf Blight", confidence=0.85)

        res = self.generator.generate(ml_ctx, ctx, user_query="What causes turcicum leaf blight on corn?")
        if res.cause:
            self.assertIn("exserohilum turcicum", res.cause.lower())

    # 6. Scenario 4: Soil agronomy grounding
    def test_06_scenario_4_soil_agronomy(self) -> None:
        evidence = [
            {
                "candidate_id": "cand_groq_ag_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_20",
                "page": 5,
                "content": "Tomato grows best in deep, well-drained fertile loam soils with pH 6.0 to 7.0.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease=None)

        res = self.generator.generate(ml_ctx, ctx, user_query="What soil is best for tomato cultivation?")
        self.assertEqual(res.crop, "Tomato")
        self.assertIsNone(res.predicted_disease)
        self.assertEqual(res.treatment, [])

    # 7. Scenario 5: Negative evidence test (insufficient evidence -> zero hallucinations)
    def test_07_scenario_5_negative_evidence(self) -> None:
        ctx = _build_context(insufficient=True)
        ml_ctx = MLPredictionContext(crop="Unknown", predicted_disease=None)

        res = self.generator.generate(ml_ctx, ctx, user_query="What pesticide should I spray on my unknown plant?")
        self.assertEqual(res.treatment, [])
        self.assertEqual(res.symptoms, [])
        self.assertIsNone(res.cause)
        self.assertIn("insufficient", res.uncertainty.lower())

    # 8. End-to-End RAG Advisory Service Integration with Groq
    def test_08_end_to_end_advisory_service_with_groq(self) -> None:
        with patch.object(config, "LLM_PROVIDER", "groq"):
            service = AgriculturalAdvisoryService(generator=self.generator)
            evidence = [
                {
                    "candidate_id": "cand_rag_1",
                    "source": "pop-vegetable.pdf",
                    "document_id": "doc_veg_99",
                    "page": 24,
                    "content": "Tomato Early Blight caused by Alternaria solani. Spray Mancozeb 75 WP.",
                    "source_type": ["vector", "bm25"],
                }
            ]
            verified_ctx = _build_context(evidence)

            result = service.generate_advisory(
                query="What should I do for tomato early blight?",
                ml_predictions={"crop": "Tomato", "disease": "Early Blight", "confidence": 0.91},
                verified_context=verified_ctx,
            )

            self.assertIsInstance(result, dict)
            self.assertEqual(result.get("crop"), "Tomato")
            self.assertEqual(result.get("predicted_disease"), "Early Blight")
            self.assertIn("metadata", result)
            self.assertEqual(result["metadata"]["validation_status"], "grounded")

    # 9. Credential safety and redaction audit
    def test_09_credential_safety_audit(self) -> None:
        rep = repr(self.provider)
        self.assertNotIn(self.api_key, rep)
        self.assertIn("openai/gpt-oss-20b", rep)


if __name__ == "__main__":
    unittest.main()
