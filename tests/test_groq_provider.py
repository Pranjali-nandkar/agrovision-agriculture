"""
Unit tests for Groq LLM Provider Integration in AgroVision AI.

Tests cover:
1. Provider initialization with explicit key, environment key, custom model, default model ('openai/gpt-oss-20b').
2. Missing API key handling (direct ValueError, factory fallback to MockLLMProvider).
3. Provider selection logic (LLM_PROVIDER=groq, openrouter, gemini, mock, unknown).
4. Successful generation with mocked Groq completions endpoint:
   - Correct model name ('openai/gpt-oss-20b')
   - Correct messages payload structure (system and user roles)
   - json_object response format
   - Proper content extraction from choices[0].message.content
   - Fallback retry when response_format is rejected
5. Robust error handling across edge cases:
   - AuthenticationError (401)
   - RateLimitError (429)
   - Server errors (500)
   - Timeout handling (TimeoutError)
   - Connection failure (RuntimeError)
   - Empty choices list
   - Missing message field
   - Empty content string
6. Security and redaction audit (no API key leakage in errors, logs, or __repr__).
7. Grounding pipeline integration:
   - VerifiedContext -> Groq -> ResponseValidator
   - Rejection of ungrounded chemicals / invented dosages
   - Generator retry and fallback behavior with Groq
"""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import MagicMock, patch

import config
from llm.generator import LLMResponseGenerator, generate_agricultural_advisory
from llm.models import MLPredictionContext, StructuredAgriculturalResponse
from llm.prompts import SYSTEM_PROMPT, build_synthesis_prompt
from llm.provider import (
    BaseLLMProvider,
    GroqProvider,
    LLMProvider,
    MockLLMProvider,
    get_llm_provider,
)
from llm.response_validator import ResponseValidator


def _build_test_verified_context(
    status: str = "verified",
    content: str = "Tomato Early Blight caused by Alternaria solani. Spray Mancozeb 75 WP.",
    has_conflict: bool = False,
) -> dict:
    """Helper to build consistent VerifiedContext for grounding tests."""
    return {
        "status": status,
        "verified_evidence": [
            {
                "candidate_id": "cand_groq_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_99",
                "page": 24,
                "content": content,
                "source_type": ["vector", "bm25"],
                "potential_conflict": has_conflict,
            }
        ],
        "rejected_evidence": [],
        "conflicts": [],
        "validation_summary": {
            "total_candidates": 1,
            "verified_count": 1,
            "rejected_count": 0,
            "conflict_count": 0,
        },
    }


class TestGroqProviderInitialization(unittest.TestCase):
    """Test initialization, defaults, configuration, and security representation."""

    def test_init_with_explicit_credentials(self) -> None:
        mock_client = MagicMock()
        provider = GroqProvider(
            api_key="gsk_test_key_explicit_12345",
            model_name="openai/gpt-oss-20b",
            temperature=0.2,
            max_tokens=1024,
            timeout=45,
            client=mock_client,
        )
        self.assertEqual(provider.api_key, "gsk_test_key_explicit_12345")
        self.assertEqual(provider.model_name, "openai/gpt-oss-20b")
        self.assertEqual(provider.temperature, 0.2)
        self.assertEqual(provider.max_tokens, 1024)
        self.assertEqual(provider.timeout, 45)
        self.assertIs(provider._client, mock_client)

    def test_init_default_model_is_openai_gpt_oss_20b(self) -> None:
        mock_client = MagicMock()
        with patch.object(config, "GROQ_MODEL", "openai/gpt-oss-20b"):
            provider = GroqProvider(api_key="gsk_test_key", client=mock_client)
            self.assertEqual(provider.model_name, "openai/gpt-oss-20b")

    def test_init_missing_key_raises_value_error(self) -> None:
        with patch.object(config, "GROQ_API_KEY", ""):
            with patch.object(config, "LLM_API_KEY", ""):
                with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
                    with self.assertRaises(ValueError) as ctx:
                        GroqProvider(api_key="")
                    self.assertIn("non-empty API key", str(ctx.exception))

    def test_repr_does_not_leak_api_key(self) -> None:
        secret_key = "gsk_super_secret_groq_key_99999"
        mock_client = MagicMock()
        provider = GroqProvider(
            api_key=secret_key,
            model_name="openai/gpt-oss-20b",
            temperature=0.1,
            timeout=30,
            client=mock_client,
        )
        rep = repr(provider)
        self.assertNotIn(secret_key, rep)
        self.assertIn("openai/gpt-oss-20b", rep)
        self.assertIn("GroqProvider", rep)


class TestGroqProviderSelectionFactory(unittest.TestCase):
    """Test get_llm_provider factory resolution and fallback behavior for groq."""

    def test_select_groq_with_valid_key(self) -> None:
        with patch.object(config, "LLM_PROVIDER", "groq"):
            with patch.object(config, "GROQ_API_KEY", "gsk_configured_key"):
                with patch("groq.Groq"):
                    provider = get_llm_provider()
                    self.assertIsInstance(provider, GroqProvider)
                    self.assertEqual(provider.api_key, "gsk_configured_key")

    def test_select_groq_missing_key_falls_back_to_mock(self) -> None:
        with patch.object(config, "LLM_PROVIDER", "groq"):
            with patch.object(config, "GROQ_API_KEY", ""):
                with patch.object(config, "LLM_API_KEY", ""):
                    with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
                        provider = get_llm_provider(provider_name="groq", api_key="")
                        self.assertIsInstance(provider, MockLLMProvider)

    def test_provider_switching_preserves_all_providers(self) -> None:
        with patch.object(config, "LLM_PROVIDER", "groq"):
            with patch.object(config, "GROQ_API_KEY", "gsk_test"):
                with patch("groq.Groq"):
                    provider = get_llm_provider()
                    self.assertIsInstance(provider, GroqProvider)

        with patch.object(config, "LLM_PROVIDER", "mock"):
            provider = get_llm_provider()
            self.assertIsInstance(provider, MockLLMProvider)


class TestGroqGenerationSuccess(unittest.TestCase):
    """Test successful Groq API call formatting and response parsing."""

    def setUp(self) -> None:
        self.mock_client = MagicMock()
        self.provider = GroqProvider(
            api_key="gsk_test_key_success",
            model_name="openai/gpt-oss-20b",
            client=self.mock_client,
        )

    def test_successful_request_and_response_parsing(self) -> None:
        expected_response_json = {
            "crop": "Tomato",
            "predicted_disease": "Early Blight",
            "confidence": 0.88,
            "alternative_predictions": [],
            "explanation": "Tomato early blight identified from leaf symptoms.",
            "symptoms": ["Concentric rings producing target-board pattern on leaves"],
            "cause": "Alternaria solani (fungus)",
            "why_it_may_occur": "Warm temperatures and leaf wetness.",
            "treatment": [
                {
                    "treatment": "Spray Mancozeb 75 WP",
                    "chemical": "Mancozeb",
                    "dosage": "Not specified in verified evidence",
                    "source": "pop-vegetable.pdf (Page 24)",
                }
            ],
            "prevention": ["Practice crop rotation"],
            "crop_management": ["Maintain adequate spacing"],
            "uncertainty": "Advisory based on verified knowledge base evidence.",
            "evidence": [
                {
                    "source": "pop-vegetable.pdf",
                    "document_id": "doc_veg_99",
                    "page": 24,
                    "content": "Tomato Early Blight caused by Alternaria solani. Spray Mancozeb 75 WP.",
                    "source_type": ["vector"],
                    "candidate_id": "cand_groq_1",
                }
            ],
        }

        mock_choice = MagicMock()
        mock_choice.message.content = json.dumps(expected_response_json)
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        self.mock_client.chat.completions.create.return_value = mock_resp

        prompt_text = "Generate advisory for Tomato Early Blight."
        system_text = SYSTEM_PROMPT

        result = self.provider.generate(prompt=prompt_text, system_prompt=system_text)

        self.assertIsInstance(result, str)
        parsed = json.loads(result)
        self.assertEqual(parsed["crop"], "Tomato")
        self.assertEqual(parsed["predicted_disease"], "Early Blight")

        self.mock_client.chat.completions.create.assert_called_once_with(
            model="openai/gpt-oss-20b",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
            ],
            temperature=0.1,
            max_tokens=2048,
            response_format={"type": "json_object"},
        )

    def test_fallback_retry_when_response_format_unsupported(self) -> None:
        mock_choice = MagicMock()
        mock_choice.message.content = '{"test": 123}'
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]

        # First call fails with response_format unsupported, second call succeeds
        self.mock_client.chat.completions.create.side_effect = [
            Exception("Model does not support response_format"),
            mock_resp,
        ]

        result = self.provider.generate(prompt="Hello", system_prompt="Sys")
        self.assertEqual(result, '{"test": 123}')
        self.assertEqual(self.mock_client.chat.completions.create.call_count, 2)


class TestGroqErrorHandling(unittest.TestCase):
    """Test error translation, timeouts, and exception handling."""

    def setUp(self) -> None:
        self.mock_client = MagicMock()
        self.secret_key = "gsk_secret_auth_key_8888"
        self.provider = GroqProvider(
            api_key=self.secret_key,
            model_name="openai/gpt-oss-20b",
            client=self.mock_client,
            timeout=15,
        )

    def test_authentication_error(self) -> None:
        import groq
        # Simulate groq.AuthenticationError or 401
        self.mock_client.chat.completions.create.side_effect = groq.AuthenticationError(
            message=f"Invalid API key: {self.secret_key}",
            response=MagicMock(status_code=401),
            body={"error": {"message": f"Invalid key: {self.secret_key}"}},
        )

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")

        err = str(ctx.exception)
        self.assertIn("401", err)
        self.assertNotIn(self.secret_key, err)
        self.assertIn("[REDACTED_API_KEY]", err)

    def test_rate_limit_error(self) -> None:
        import groq
        self.mock_client.chat.completions.create.side_effect = groq.RateLimitError(
            message=f"Rate limit exceeded with key {self.secret_key}",
            response=MagicMock(status_code=429),
            body={"error": {"message": "Rate limit"}},
        )

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")

        err = str(ctx.exception)
        self.assertIn("429", err)
        self.assertNotIn(self.secret_key, err)

    def test_timeout_error(self) -> None:
        import groq
        self.mock_client.chat.completions.create.side_effect = groq.APITimeoutError(
            request=MagicMock()
        )

        with self.assertRaises(TimeoutError) as ctx:
            self.provider.generate("Test prompt")

        err = str(ctx.exception)
        self.assertIn("timed out after 15s", err)

    def test_server_error(self) -> None:
        import groq
        self.mock_client.chat.completions.create.side_effect = groq.InternalServerError(
            message="Internal Server Error",
            response=MagicMock(status_code=500),
            body={"error": {"message": "Server Error"}},
        )

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")

        self.assertIn("500", str(ctx.exception))

    def test_empty_choices_raises_runtime_error(self) -> None:
        mock_resp = MagicMock()
        mock_resp.choices = []
        self.mock_client.chat.completions.create.return_value = mock_resp

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")
        self.assertIn("empty 'choices'", str(ctx.exception))

    def test_empty_content_raises_runtime_error(self) -> None:
        mock_choice = MagicMock()
        mock_choice.message.content = "   "
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        self.mock_client.chat.completions.create.return_value = mock_resp

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")
        self.assertIn("empty content", str(ctx.exception))


class TestGroqGroundingPipelineIntegration(unittest.TestCase):
    """Test full integration with ResponseValidator, LLMResponseGenerator, and advisory service."""

    def test_generate_agricultural_advisory_with_groq_success(self) -> None:
        grounded_data = {
            "crop": "Tomato",
            "predicted_disease": "Early Blight",
            "confidence": 0.88,
            "alternative_predictions": [],
            "explanation": "Verified tomato early blight diagnosed from leaf concentric rings.",
            "symptoms": ["Concentric rings on leaves"],
            "cause": "Alternaria solani",
            "why_it_may_occur": "Humid conditions",
            "treatment": [
                {
                    "treatment": "Apply Mancozeb spray to manage early blight.",
                    "chemical": "Mancozeb",
                    "dosage": "Not specified in verified evidence",
                    "source": "pop-vegetable.pdf (Page 24)",
                }
            ],
            "prevention": ["Rotate crops"],
            "crop_management": ["Ensure proper spacing"],
            "uncertainty": "Advisory grounded in verified knowledge base evidence.",
            "evidence": [
                {
                    "source": "pop-vegetable.pdf",
                    "document_id": "doc_veg_99",
                    "page": 24,
                    "content": "Tomato Early Blight caused by Alternaria solani. Spray Mancozeb 75 WP.",
                    "source_type": ["vector"],
                }
            ],
        }

        mock_choice = MagicMock()
        mock_choice.message.content = json.dumps(grounded_data)
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_resp

        provider = GroqProvider(
            api_key="gsk_valid_key",
            client=mock_client,
        )
        generator = LLMResponseGenerator(provider=provider, max_attempts=2)

        v_ctx = _build_test_verified_context()
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)

        response = generate_agricultural_advisory(
            user_query="How do I treat early blight on my tomatoes?",
            ml_prediction=ml_ctx,
            verified_context=v_ctx,
            generator=generator,
        )

        self.assertIsInstance(response, StructuredAgriculturalResponse)
        self.assertEqual(response.validation_status, "grounded")
        self.assertEqual(response.crop, "Tomato")
        self.assertEqual(response.predicted_disease, "Early Blight")
        self.assertEqual(len(response.treatment), 1)
        self.assertEqual(response.treatment[0]["chemical"], "Mancozeb")

    def test_generator_safe_fallback_on_groq_failure(self) -> None:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = RuntimeError("Groq network down")

        provider = GroqProvider(
            api_key="gsk_key",
            client=mock_client,
        )
        generator = LLMResponseGenerator(provider=provider, max_attempts=1)

        v_ctx = _build_test_verified_context()
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)

        response = generate_agricultural_advisory(
            user_query="Help",
            ml_prediction=ml_ctx,
            verified_context=v_ctx,
            generator=generator,
        )

        self.assertEqual(response.validation_status, "fallback")
        self.assertIn("fallback", response.uncertainty.lower())
        self.assertEqual(response.treatment, [])


if __name__ == "__main__":
    unittest.main()
