"""
LLM Provider Abstraction and Implementations for AgroVision AI.

Provides LLMProvider / BaseLLMProvider interface, GoogleGenAIProvider for live Gemini inference,
and deterministic closed-world MockLLMProvider for offline testing, CI, and validation.
"""

from __future__ import annotations

import abc
import json
import logging
import os
import re
from typing import Any

import config


logger = logging.getLogger("agrovision.llm.provider")


class LLMProvider(abc.ABC):
    """Abstract base class for all LLM synthesis providers."""

    @abc.abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Generate a text response given a prompt and optional system prompt.

        Args:
            prompt: User-level synthesis prompt containing ML context and evidence.
            system_prompt: System-level instruction specifying closed-world constraints.
            **kwargs: Provider-specific options.

        Returns:
            str: Raw text/JSON response string.
        """
        raise NotImplementedError


# Backward-compatible alias
BaseLLMProvider = LLMProvider


class GoogleGenAIProvider(LLMProvider):
    """
    Live LLM provider backed by Google Gemini via google.generativeai.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: int | None = None,
    ) -> None:
        self.api_key = api_key or getattr(config, "LLM_API_KEY", "") or getattr(config, "GOOGLE_API_KEY", "")
        raw_model = model_name or getattr(config, "LLM_MODEL", "gemini-3.6-flash")
        # In Google Generative AI v1beta (2026), legacy 1.5/2.5 models are deprecated; route to active release
        if raw_model in ("gemini-1.5-pro", "gemini-1.5-flash", "gemini-2.5-flash", "gemini-2.5-pro"):
            self.model_name = "gemini-3.6-flash"
        else:
            self.model_name = raw_model
        self.temperature = temperature if temperature is not None else getattr(config, "LLM_TEMPERATURE", 0.1)
        self.max_tokens = max_tokens if max_tokens is not None else getattr(config, "LLM_MAX_TOKENS", 2048)
        self.timeout = timeout if timeout is not None else getattr(config, "LLM_TIMEOUT", 30)

        if not self.api_key:
            raise ValueError("GoogleGenAIProvider requires a non-empty API key.")

        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self._genai = genai
        except ImportError as exc:
            raise ImportError(
                "The 'google-generativeai' package is required for GoogleGenAIProvider. "
                "Install it via pip install google-generativeai."
            ) from exc

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Call Google Gemini API to generate structured content."""
        # Support alternative signature generate(system_prompt, user_prompt)
        user_prompt = kwargs.get("user_prompt") or prompt
        sys_prompt = kwargs.get("system_prompt") or system_prompt

        models_to_try = [self.model_name]
        for fallback in ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash"):
            if fallback not in models_to_try:
                models_to_try.append(fallback)

        last_clean_err = ""
        for m_name in models_to_try:
            try:
                model_kwargs: dict[str, Any] = {"model_name": m_name}
                if sys_prompt:
                    model_kwargs["system_instruction"] = sys_prompt

                model = self._genai.GenerativeModel(**model_kwargs)

                generation_config = self._genai.types.GenerationConfig(
                    temperature=self.temperature,
                    max_output_tokens=self.max_tokens,
                    response_mime_type="application/json",
                )

                response = model.generate_content(
                    user_prompt,
                    generation_config=generation_config,
                    request_options={"timeout": self.timeout},
                )

                if response and response.text:
                    if self.model_name != m_name:
                        self.model_name = m_name
                    return response.text.strip()
                return ""

            except TimeoutError as texc:
                logger.error("Google Gemini request timed out after %s seconds", self.timeout)
                raise TimeoutError(f"Gemini API request timed out after {self.timeout}s") from texc
            except Exception as exc:
                clean_err = str(exc)
                if self.api_key and self.api_key in clean_err:
                    clean_err = clean_err.replace(self.api_key, "[REDACTED_API_KEY]")
                last_clean_err = clean_err

                # If model is not found, deprecated, or quota exceeded, try next fallback candidate
                if any(phrase in clean_err.lower() for phrase in ("404", "not found", "no longer available", "deprecated", "429", "quota exceeded")):
                    logger.warning("Gemini model '%s' unavailable/exhausted; attempting fallback candidate...", m_name)
                    continue

                logger.error("Google Gemini generation failed: %s", clean_err)
                raise RuntimeError(f"Gemini generation error: {clean_err}") from None

        logger.error("Google Gemini generation failed across all candidate models: %s", last_clean_err)
        raise RuntimeError(f"Gemini generation error: {last_clean_err}") from None

    def __repr__(self) -> str:
        return f"GoogleGenAIProvider(model={self.model_name}, temp={self.temperature}, timeout={self.timeout})"


class OpenRouterProvider(LLMProvider):
    """
    Live LLM provider backed by OpenRouter via its OpenAI-compatible chat completions API.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: int | None = None,
        http_referer: str | None = None,
        x_title: str | None = None,
    ) -> None:
        self.api_key = (
            api_key
            or getattr(config, "OPENROUTER_API_KEY", "")
            or getattr(config, "LLM_API_KEY", "")
        )
        self.model_name = (
            model_name
            or getattr(config, "OPENROUTER_MODEL", "")
            or "openai/gpt-5"
        )
        self.base_url = (
            base_url
            or getattr(config, "OPENROUTER_BASE_URL", "")
            or "https://openrouter.ai/api/v1/chat/completions"
        )
        self.temperature = (
            temperature
            if temperature is not None
            else getattr(config, "LLM_TEMPERATURE", 0.1)
        )
        self.max_tokens = (
            max_tokens
            if max_tokens is not None
            else getattr(config, "LLM_MAX_TOKENS", 2048)
        )
        self.timeout = (
            timeout
            if timeout is not None
            else getattr(config, "LLM_TIMEOUT", 30)
        )
        self.http_referer = (
            http_referer
            if http_referer is not None
            else getattr(config, "OPENROUTER_HTTP_REFERER", "")
        )
        self.x_title = (
            x_title
            if x_title is not None
            else getattr(config, "OPENROUTER_X_TITLE", "AgroVision AI")
        )

        if not self.api_key:
            raise ValueError("OpenRouterProvider requires a non-empty API key.")

    def _redact_key(self, text: str) -> str:
        """Redact API key from any error message or log string."""
        if self.api_key and self.api_key in text:
            return text.replace(self.api_key, "[REDACTED_API_KEY]")
        return text

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Call OpenRouter chat completions API to generate structured content.

        Args:
            prompt: User synthesis prompt.
            system_prompt: Optional system prompt with closed-world constraints.
            **kwargs: Extra parameters (user_prompt, system_prompt).

        Returns:
            str: Raw text/JSON response string.
        """
        import requests

        user_prompt = kwargs.get("user_prompt") or prompt
        sys_prompt = kwargs.get("system_prompt") or system_prompt

        messages: list[dict[str, str]] = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({"role": "user", "content": user_prompt})

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }

        headers: dict[str, str] = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.http_referer:
            headers["HTTP-Referer"] = self.http_referer
        if self.x_title:
            headers["X-Title"] = self.x_title

        try:
            response = requests.post(
                self.base_url,
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
            # If model rejects response_format (some models return 400), retry without it
            if response.status_code == 400 and "response_format" in response.text.lower():
                logger.info(
                    "OpenRouter model '%s' does not support response_format; retrying without it.",
                    self.model_name,
                )
                payload_no_rf = dict(payload)
                payload_no_rf.pop("response_format", None)
                response = requests.post(
                    self.base_url,
                    json=payload_no_rf,
                    headers=headers,
                    timeout=self.timeout,
                )
        except requests.exceptions.Timeout as texc:
            logger.error("OpenRouter request timed out after %s seconds", self.timeout)
            raise TimeoutError(f"OpenRouter API request timed out after {self.timeout}s") from texc
        except requests.exceptions.ConnectionError as cexc:
            clean_err = self._redact_key(str(cexc))
            logger.error("OpenRouter connection failed: %s", clean_err)
            raise RuntimeError(f"OpenRouter connection failed: {clean_err}") from cexc
        except requests.exceptions.RequestException as rexc:
            clean_err = self._redact_key(str(rexc))
            logger.error("OpenRouter request failed: %s", clean_err)
            raise RuntimeError(f"OpenRouter request failed: {clean_err}") from rexc

        # Handle HTTP error status codes
        if response.status_code != 200:
            clean_body = self._redact_key(response.text[:300])
            logger.error("OpenRouter returned HTTP %d: %s", response.status_code, clean_body)

            if response.status_code == 401:
                raise RuntimeError(
                    f"OpenRouter authentication failed (401): Invalid or missing API key. {clean_body}"
                )
            if response.status_code == 402:
                raise RuntimeError(
                    f"OpenRouter payment required (402): Insufficient account credits or token budget exceeded. {clean_body}"
                )
            if response.status_code == 403:
                raise RuntimeError(
                    f"OpenRouter access forbidden (403): Check model permissions or account limits. {clean_body}"
                )
            if response.status_code == 429:
                raise RuntimeError(
                    f"OpenRouter rate limit exceeded (429): Quota exhausted or rate limited. {clean_body}"
                )
            if response.status_code >= 500:
                raise RuntimeError(
                    f"OpenRouter server error ({response.status_code}): Service temporarily unavailable. {clean_body}"
                )
            raise RuntimeError(
                f"OpenRouter API error ({response.status_code}): {clean_body}"
            )

        # Parse JSON response
        try:
            data = response.json()
        except Exception as jexc:
            clean_text = self._redact_key(response.text[:200])
            logger.error("OpenRouter returned malformed JSON: %s", clean_text)
            raise RuntimeError(f"OpenRouter returned malformed JSON: {clean_text}") from jexc

        if not isinstance(data, dict):
            raise RuntimeError("OpenRouter returned non-dictionary JSON response.")

        if "error" in data and data["error"]:
            err_msg = self._redact_key(str(data["error"]))
            raise RuntimeError(f"OpenRouter returned error: {err_msg}")

        if "choices" not in data:
            raise RuntimeError("OpenRouter response missing 'choices' field.")

        choices = data["choices"]
        if not isinstance(choices, list) or len(choices) == 0:
            raise RuntimeError("OpenRouter response contains empty 'choices' list.")

        choice = choices[0]
        if not isinstance(choice, dict):
            raise RuntimeError("OpenRouter choice item is not a dictionary.")

        if "message" not in choice:
            raise RuntimeError("OpenRouter response missing 'message' in choice.")

        message = choice["message"]
        if not isinstance(message, dict):
            raise RuntimeError("OpenRouter message item is not a dictionary.")

        if "content" not in message:
            raise RuntimeError("OpenRouter response missing 'content' in message.")

        content = message["content"]
        if content is None or not str(content).strip():
            raise RuntimeError("OpenRouter response contains empty content.")

        return str(content).strip()

    def __repr__(self) -> str:
        return f"OpenRouterProvider(model={self.model_name}, temp={self.temperature}, timeout={self.timeout})"


class GroqProvider(LLMProvider):
    """
    Live LLM provider backed by Groq via the official groq SDK (default model: openai/gpt-oss-20b).
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: int | None = None,
        client: Any | None = None,
    ) -> None:
        self.api_key = (
            api_key
            or getattr(config, "GROQ_API_KEY", "")
            or getattr(config, "LLM_API_KEY", "")
            or os.getenv("GROQ_API_KEY", "")
        )
        self.model_name = (
            model_name
            or getattr(config, "GROQ_MODEL", "")
            or "openai/gpt-oss-20b"
        )
        self.temperature = (
            temperature
            if temperature is not None
            else getattr(config, "LLM_TEMPERATURE", 0.1)
        )
        self.max_tokens = (
            max_tokens
            if max_tokens is not None
            else getattr(config, "LLM_MAX_TOKENS", 1024)
        )
        self.timeout = (
            timeout
            if timeout is not None
            else getattr(config, "LLM_TIMEOUT", 30)
        )

        if not self.api_key:
            raise ValueError("GroqProvider requires a non-empty API key.")

        if client is not None:
            self._client = client
        else:
            try:
                from groq import Groq
                # Disable SDK-level automatic retries so 429s do not trigger hidden
                # repeat requests that consume additional rate-limit capacity.
                self._client = Groq(
                    api_key=self.api_key,
                    timeout=self.timeout,
                    max_retries=0,
                )
            except ImportError as exc:
                raise ImportError(
                    "The 'groq' package is required for GroqProvider. "
                    "Install it via pip install groq."
                ) from exc

    def _redact_key(self, text: str) -> str:
        """Redact API key from any error message or log string."""
        if self.api_key and self.api_key in text:
            return text.replace(self.api_key, "[REDACTED_API_KEY]")
        return text

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Generate a response with Groq and return validated JSON text.

        Groq JSON mode can occasionally fail with ``json_validate_failed``.
        In that case, retry once without JSON mode and explicitly instruct the
        model to return a JSON object. The fallback is not retried indefinitely.
        """
        try:
            import groq
        except ImportError:
            groq = None

        user_prompt = kwargs.get("user_prompt") or prompt
        sys_prompt = kwargs.get("system_prompt") or system_prompt

        messages: list[dict[str, str]] = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({"role": "user", "content": user_prompt})

        def _request(request_messages: list[dict[str, str]], *, json_mode: bool):
            request_args: dict[str, Any] = {
                "model": self.model_name,
                "messages": request_messages,
                "temperature": self.temperature if json_mode else 0,
                "max_tokens": self.max_tokens,
            }
            if json_mode:
                request_args["response_format"] = {"type": "json_object"}
            return self._client.chat.completions.create(**request_args)

        json_instruction = (
            "Return exactly one syntactically valid JSON object. "
            "Do not use Markdown fences, comments, or prose outside the JSON. "
            "Escape quotation marks and special characters correctly. "
            "Preserve the requested response fields and do not invent evidence."
        )

        # gpt-oss-20b has been returning Groq JSON-validation failures in this
        # application. For that model, skip JSON mode and request JSON explicitly.
        # Other models try JSON mode once and get one non-JSON-mode fallback only
        # for a genuine JSON-mode/validation error.
        use_json_mode = "gpt-oss" not in self.model_name.lower()
        request_messages = [dict(message) for message in messages]
        if not use_json_mode:
            system_index = next(
                (i for i, message in enumerate(request_messages)
                 if message.get("role") == "system"),
                None,
            )
            if system_index is not None:
                request_messages[system_index]["content"] += (
                    "\n\n" + json_instruction
                )
            else:
                request_messages.insert(
                    0, {"role": "system", "content": json_instruction}
                )

        response = None
        try:
            try:
                response = _request(request_messages, json_mode=use_json_mode)
            except Exception as first_exc:
                error_text = str(first_exc).lower()
                retryable_json_error = use_json_mode and any(
                    marker in error_text
                    for marker in (
                        "response_format",
                        "json_validate_failed",
                        "failed to validate json",
                        "json mode",
                    )
                )

                if not retryable_json_error:
                    raise

                logger.warning(
                    "Groq JSON-mode request failed for model '%s' (%s); "
                    "retrying once without JSON mode.",
                    self.model_name,
                    type(first_exc).__name__,
                )

                retry_messages = [dict(message) for message in messages]
                system_index = next(
                    (i for i, message in enumerate(retry_messages)
                     if message.get("role") == "system"),
                    None,
                )
                if system_index is not None:
                    existing = retry_messages[system_index].get("content", "")
                    retry_messages[system_index]["content"] = (
                        existing + "\n\n" + json_instruction
                    )
                else:
                    retry_messages.insert(
                        0, {"role": "system", "content": json_instruction}
                    )

                # One fallback attempt only. Errors from this call are handled below.
                response = _request(retry_messages, json_mode=False)

        except Exception as exc:
            clean_err = self._redact_key(str(exc))
            is_timeout = bool(
                (groq and isinstance(exc, (groq.APITimeoutError, TimeoutError)))
                or "timed out" in clean_err.lower()
                or "timeout" in clean_err.lower()
            )
            if is_timeout:
                logger.error("Groq request timed out after %s seconds", self.timeout)
                raise TimeoutError(
                    f"Groq API request timed out after {self.timeout}s"
                ) from exc

            is_auth = bool(
                (groq and isinstance(exc, groq.AuthenticationError))
                or "401" in clean_err
                or "unauthorized" in clean_err.lower()
                or "invalid api key" in clean_err.lower()
            )
            if is_auth:
                logger.error("Groq authentication failed (401): %s", clean_err)
                raise RuntimeError(
                    f"Groq authentication failed (401): Invalid or missing API key. {clean_err}"
                ) from exc

            is_rate_limit = bool(
                (groq and isinstance(exc, groq.RateLimitError))
                or "429" in clean_err
                or "rate limit" in clean_err.lower()
                or "quota" in clean_err.lower()
            )
            if is_rate_limit:
                logger.error("Groq rate limit exceeded (429): %s", clean_err)
                raise RuntimeError(
                    f"Groq rate limit exceeded (429): Quota exhausted or rate limited. {clean_err}"
                ) from exc

            is_conn = bool(
                (groq and isinstance(exc, groq.APIConnectionError))
                or "connection" in clean_err.lower()
            )
            if is_conn:
                logger.error("Groq connection failed: %s", clean_err)
                raise RuntimeError(f"Groq connection failed: {clean_err}") from exc

            is_server = bool(
                (groq and isinstance(exc, groq.InternalServerError))
                or any(code in clean_err for code in ("500", "502", "503"))
            )
            if is_server:
                logger.error("Groq server error: %s", clean_err)
                raise RuntimeError(
                    f"Groq server error: Service temporarily unavailable. {clean_err}"
                ) from exc

            logger.error("Groq generation failed: %s", clean_err)
            raise RuntimeError(f"Groq generation error: {clean_err}") from exc

        if not response:
            raise RuntimeError("Groq response is empty or None.")

        choices = getattr(response, "choices", None)
        if choices is None and isinstance(response, dict):
            choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("Groq response contains an empty or missing 'choices' list.")

        choice = choices[0]
        message = getattr(choice, "message", None)
        if message is None and isinstance(choice, dict):
            message = choice.get("message")
        if message is None:
            raise RuntimeError("Groq response is missing 'message' in the first choice.")

        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content")
        if content is None or not str(content).strip():
            raise RuntimeError("Groq returned empty content.")

        content = str(content).strip()
        # Validate JSON before returning it to downstream AgroVision components.
        try:
            parsed_content = json.loads(content)
        except json.JSONDecodeError as exc:
            logger.error(
                "Groq returned invalid JSON (line %s, column %s).",
                exc.lineno,
                exc.colno,
            )
            raise RuntimeError(
                "Groq returned malformed JSON after the fallback attempt. "
                "Check the synthesis prompt, response length, and model output."
            ) from exc

        if not isinstance(parsed_content, dict):
            raise RuntimeError("Groq response must be a JSON object, not an array or scalar.")

        return content

    def __repr__(self) -> str:
        return f"GroqProvider(model={self.model_name}, temp={self.temperature}, timeout={self.timeout})"


class MockLLMProvider(LLMProvider):
    """
    Deterministic, closed-world grounded Mock LLM provider for offline testing, CI, and validation.
    Parses synthesis prompts and synthesizes strictly grounded JSON responses adhering
    to closed-world constraints.
    """

    def __init__(
        self,
        custom_response: str | None = None,
        simulate_error: Exception | None = None,
        simulate_timeout: bool = False,
    ) -> None:
        self.custom_response: str | None = custom_response
        self.simulate_error: Exception | None = simulate_error
        self.simulate_timeout: bool = simulate_timeout
        self.call_count: int = 0
        self.last_prompt: str | None = None
        self.last_system_prompt: str | None = None

    def set_response(self, response_str: str | None) -> None:
        """Set a fixed custom response (e.g. for testing invalid JSON or hallucination)."""
        self.custom_response = response_str

    def set_error(self, error: Exception | None) -> None:
        """Set an exception to raise during generate() (for testing API failure)."""
        self.simulate_error = error

    def set_timeout(self, timeout: bool) -> None:
        """Configure provider to simulate timeout."""
        self.simulate_timeout = timeout

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Generate deterministic grounded response adhering strictly to prompt contents."""
        self.call_count += 1
        self.last_prompt = prompt
        self.last_system_prompt = system_prompt

        if self.simulate_timeout:
            raise TimeoutError("Mock provider simulated timeout error")

        if self.simulate_error is not None:
            raise self.simulate_error

        if self.custom_response is not None:
            return self.custom_response

        # Parse Prompt Sections
        crop_match = re.search(r"Target Crop:\s*([^\n]+)", prompt)
        crop = crop_match.group(1).strip() if crop_match else "Unknown"

        disease_match = re.search(r"Predicted Disease:\s*([^(\n]+)(?:\(Model Confidence:\s*([0-9.]+)\))?", prompt)
        predicted_disease = None
        confidence = None
        if disease_match:
            d_val = disease_match.group(1).strip()
            if d_val and d_val.lower() != "none":
                predicted_disease = d_val
            c_val = disease_match.group(2)
            if c_val:
                try:
                    confidence = float(c_val.strip())
                except ValueError:
                    pass

        # Check alternative predictions
        alt_preds: list[dict[str, Any]] = []
        alts_match = re.search(r"Model Alternative Predictions:\s*([^\n]+)", prompt)
        if alts_match:
            alts_raw = alts_match.group(1).strip()
            if alts_raw and alts_raw.lower() != "none provided":
                for part in alts_raw.split(","):
                    if ":" in part:
                        d_name, d_conf = part.split(":", 1)
                        try:
                            alt_preds.append({
                                "disease": d_name.strip(),
                                "confidence": round(float(d_conf.strip()), 4),
                            })
                        except ValueError:
                            pass

        # Check evidence availability
        is_insufficient = (
            "NO VERIFIED EVIDENCE AVAILABLE" in prompt
            or "Evidence Validation Status: insufficient_evidence" in prompt
        )

        if is_insufficient:
            response_dict = {
                "crop": crop,
                "predicted_disease": predicted_disease,
                "confidence": confidence,
                "alternative_predictions": alt_preds,
                "explanation": "",
                "symptoms": [],
                "cause": None,
                "why_it_may_occur": "",
                "treatment": [],
                "prevention": [],
                "crop_management": [],
                "uncertainty": "Insufficient verified evidence is available to provide a grounded agricultural recommendation.",
                "evidence": [],
            }
            return json.dumps(response_dict, indent=2)

        # Extract verified evidence items from Section B
        # Format: [1] Candidate ID: ... | Source: source (Page X, Doc: doc)
        #             Content: "..."
        evidence_pattern = re.compile(
            r"\[(\d+)\]\s*Candidate ID:\s*([^|\n]+)\|\s*Source:\s*([^(]+)\((?:Page\s*([^,\n]+))?,\s*Doc:\s*([^)]+)\)(?:[^\n]*)\n\s*Content:\s*\"([^\"]+)\"",
            re.MULTILINE,
        )

        extracted_evidence: list[dict[str, Any]] = []
        combined_text = ""

        for m in evidence_pattern.finditer(prompt):
            cand_id = m.group(2).strip()
            source = m.group(3).strip()
            page_raw = m.group(4).strip() if m.group(4) else None
            page = int(page_raw) if page_raw and page_raw.isdigit() else None
            doc_id = m.group(5).strip()
            content = m.group(6).strip()

            combined_text += " " + content
            extracted_evidence.append({
                "source": source,
                "document_id": doc_id if doc_id != "N/A" else None,
                "page": page,
                "content": content,
                "source_type": ["vector", "bm25"] if "vector" in cand_id or "bm25" in cand_id else ["graph"],
                "candidate_id": cand_id,
            })

        combined_lower = combined_text.lower()

        # Grounded cause extraction: ONLY if evidence explicitly mentions causal organism
        cause = None
        if "alternaria solani" in combined_lower:
            cause = "Alternaria solani (fungus)"
        elif "exserohilum turcicum" in combined_lower or "turcicum" in combined_lower:
            cause = "Exserohilum turcicum (fungus)"
        elif "bipolaris oryzae" in combined_lower:
            cause = "Bipolaris oryzae (fungus)"
        elif any(k in combined_lower for k in ("pathogen", "caused by", "causal agent", "fungus", "fungal")):
            if "fungus" in combined_lower or "fungal" in combined_lower:
                cause = "Fungal pathogen"
            elif "bacterium" in combined_lower or "bacterial" in combined_lower:
                cause = "Bacterial pathogen"

        # Grounded symptoms extraction: ONLY if evidence mentions symptoms
        symptoms: list[str] = []
        has_symptom_evidence = any(
            k in combined_lower for k in ("symptom", "target", "ring", "spot", "lesion", "blight", "yellow", "chlorotic")
        )
        if has_symptom_evidence:
            if "target" in combined_lower or "concentric" in combined_lower:
                symptoms.append("Concentric rings producing target-board pattern on leaves")
            if "brown spot" in combined_lower or "dark spot" in combined_lower:
                symptoms.append("Dark brown circular to irregular foliar spots")
            if "lesion" in combined_lower:
                symptoms.append("Elongated elliptical grayish-green or tan lesions")
            if "yellow" in combined_lower or "chlorotic" in combined_lower:
                symptoms.append("Yellow chlorotic halos surrounding lesions")
            if not symptoms and "leaf" in combined_lower:
                symptoms.append("Foliar symptoms visible on lower and older leaves")

        # Grounded treatments extraction: ONLY if evidence mentions treatments/chemicals
        treatments: list[dict[str, Any]] = []
        has_treatment_evidence = any(
            k in combined_lower
            for k in ("spray", "mancozeb", "chlorothalonil", "copper", "fungicide", "treated_with", "treatment", "chemical")
        )

        doc_source_ref = extracted_evidence[0]["source"] if extracted_evidence else "Verified Agricultural Knowledge Base"
        doc_page_ref = f" (Page {extracted_evidence[0]['page']})" if extracted_evidence and extracted_evidence[0].get("page") else ""

        if has_treatment_evidence:
            if "mancozeb" in combined_lower:
                # Check dosage strictly in evidence text
                dose_m = re.search(r"(\d+(?:\.\d+)?\s*(?:g|kg|ml|l|%|grams)(?:\/[^\s.,;]+)?)", combined_text, re.IGNORECASE)
                dose_str = dose_m.group(1).strip() if dose_m else "Not specified in verified evidence"
                treatments.append({
                    "treatment": "Foliar fungicide application with protective contact fungicide Mancozeb",
                    "chemical": "Mancozeb",
                    "dosage": dose_str,
                    "source": f"{doc_source_ref}{doc_page_ref}",
                })

            if "chlorothalonil" in combined_lower:
                dose_m = re.search(r"(\d+(?:\.\d+)?\s*(?:g|kg|ml|l|%|grams)(?:\/[^\s.,;]+)?)", combined_text, re.IGNORECASE)
                dose_str = dose_m.group(1).strip() if dose_m else "Not specified in verified evidence"
                treatments.append({
                    "treatment": "Apply broad-spectrum protectant fungicide Chlorothalonil",
                    "chemical": "Chlorothalonil",
                    "dosage": dose_str,
                    "source": f"{doc_source_ref}{doc_page_ref}",
                })

            if "copper" in combined_lower:
                treatments.append({
                    "treatment": "Apply copper-based fungicide spray",
                    "chemical": "Copper oxychloride",
                    "dosage": "Not specified in verified evidence",
                    "source": f"{doc_source_ref}{doc_page_ref}",
                })

            if not treatments and any(k in combined_lower for k in ("fungicide", "spray", "treatment")):
                treatments.append({
                    "treatment": "Apply approved fungicidal spray as specified in field guidelines",
                    "chemical": None,
                    "dosage": "Not specified in verified evidence",
                    "source": f"{doc_source_ref}{doc_page_ref}",
                })

        # Grounded prevention & crop management
        prevention: list[str] = []
        if any(k in combined_lower for k in ("rotation", "resistant", "debris", "sanitation")):
            if "rotation" in combined_lower:
                prevention.append("Practice 2 to 3 year crop rotation with non-solanaceous crops")
            if "resistant" in combined_lower:
                prevention.append("Plant resistant or tolerant certified seed varieties")
            if "debris" in combined_lower or "sanitation" in combined_lower:
                prevention.append("Collect and destroy infected crop residues after harvest")

        crop_mgmt: list[str] = []
        if any(k in combined_lower for k in ("spacing", "air", "mulch", "soil", "drainage", "irrigation", "ph")):
            if "spacing" in combined_lower or "air" in combined_lower:
                crop_mgmt.append("Maintain adequate plant spacing to ensure good air circulation")
            if "mulch" in combined_lower:
                crop_mgmt.append("Apply organic or plastic mulch to prevent soil splashing onto foliage")
            if "soil" in combined_lower or "drainage" in combined_lower or "ph" in combined_lower:
                crop_mgmt.append("Ensure well-drained loamy soil with optimal pH for crop cultivation")

        # Explanation & why it may occur
        explanation = ""
        if combined_text.strip():
            if predicted_disease:
                explanation = f"Foliar infection affecting {crop} documented in verified agricultural evidence."
            else:
                explanation = f"Agronomic management and cultivation guidelines for {crop} documented in verified evidence."

        why_it_may_occur = ""
        if any(k in combined_lower for k in ("warm", "humid", "moist", "rain", "temperature", "wetness")):
            why_it_may_occur = "Pathogen thrives under warm temperatures and prolonged leaf wetness or high relative humidity."

        # Uncertainty: check confidence, evidence sufficiency, and conflict
        uncertainty_parts: list[str] = []
        if confidence is not None and confidence < 0.70:
            uncertainty_parts.append(
                f"Model prediction confidence ({confidence:.2f}) is below 0.70; preliminary diagnostic hypothesis requires field validation."
            )
        elif predicted_disease:
            uncertainty_parts.append("Diagnosis based on verified knowledge base evidence.")
        else:
            uncertainty_parts.append("Advisory based on verified knowledge base evidence.")

        # Check conflicts in Section C
        if "potential conflict(s) detected" in prompt or "CRITICAL:" in prompt:
            uncertainty_parts.append(
                "The verified evidence contains conflicting information for this recommendation. "
                "Consult local agricultural extension services."
            )

        response_dict = {
            "crop": crop,
            "predicted_disease": predicted_disease,
            "confidence": confidence,
            "alternative_predictions": alt_preds,
            "explanation": explanation,
            "symptoms": symptoms,
            "cause": cause,
            "why_it_may_occur": why_it_may_occur,
            "treatment": treatments,
            "prevention": prevention,
            "crop_management": crop_mgmt,
            "uncertainty": " ".join(uncertainty_parts),
            "evidence": extracted_evidence,
        }

        return json.dumps(response_dict, indent=2)

    def __repr__(self) -> str:
        return f"MockLLMProvider(calls={self.call_count})"


class OllamaProvider(LLMProvider):
    """
    Optional local generative provider backed by an Ollama server on localhost.

    This provider is strictly opt-in (``LLM_PROVIDER=ollama``). It never
    downloads models, never contacts a remote service, and never prevents the
    application from starting when Ollama is not installed or running — if the
    local server or model is unavailable it transparently returns the output of
    the deterministic :class:`LocalAdvisoryProvider` instead.
    """

    #: The advisory engine is always available as a local safety net.
    def __init__(
        self,
        base_url: str | None = None,
        model_name: str | None = None,
        timeout: int | None = None,
        temperature: float | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        ).rstrip("/")
        self.model_name = model_name or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.timeout = timeout if timeout is not None else int(os.getenv("OLLAMA_TIMEOUT", "60"))
        self.temperature = (
            temperature if temperature is not None else float(os.getenv("OLLAMA_TEMPERATURE", "0.1"))
        )
        self._fallback: LLMProvider | None = None

    def _local_fallback(self) -> LLMProvider:
        if self._fallback is None:
            from llm.local_advisory_engine import LocalAdvisoryProvider

            self._fallback = LocalAdvisoryProvider()
        return self._fallback

    def is_available(self) -> bool:
        """Probe the local Ollama server without raising or blocking startup."""
        try:
            import urllib.request

            request = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
            with urllib.request.urlopen(request, timeout=2) as response:  # noqa: S310 - localhost only
                return response.status == 200
        except Exception:  # noqa: BLE001 - availability probe must never raise
            return False

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Generate via the local Ollama HTTP API, falling back to the offline engine."""
        payload: dict[str, Any] = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": self.temperature},
        }
        if system_prompt:
            payload["system"] = system_prompt

        try:
            import urllib.request

            body = json.dumps(payload).encode("utf-8")
            request = urllib.request.Request(
                f"{self.base_url}/api/generate",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310 - localhost only
                data = json.loads(response.read().decode("utf-8"))
            text = data.get("response")
            if isinstance(text, str) and text.strip():
                return text
            logger.warning("Ollama returned an empty response; using offline advisory engine.")
        except Exception as exc:  # noqa: BLE001 - degrade to the offline engine
            logger.warning(
                "Ollama unavailable (%s); using the offline advisory engine instead.", exc
            )

        return self._local_fallback().generate(prompt, system_prompt=system_prompt, **kwargs)

    def __repr__(self) -> str:
        return f"OllamaProvider(base_url={self.base_url}, model={self.model_name})"


def get_llm_provider(
    provider_name: str | None = None,
    api_key: str | None = None,
    model_name: str | None = None,
    timeout: int | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    purpose: str = "advisory",
) -> LLMProvider:
    """
    Factory to obtain the configured LLM synthesis provider.

    Args:
        provider_name: Override provider ('local', 'google', 'gemini', 'openrouter', 'groq', 'mock').
        api_key: Override API key.
        model_name: Override model name.
        timeout: Override request timeout in seconds.
        temperature: Override generation temperature.
        max_tokens: Override max output tokens.
        purpose: Intended use. 'advisory' uses the configured provider; other
            values (for example 'graph_extraction') receive a purpose-appropriate
            implementation when the configured provider cannot serve that purpose.

    Returns:
        LLMProvider: Configured provider instance.
    """
    selected = (provider_name or getattr(config, "LLM_PROVIDER", "google")).strip().lower()

    # Fully offline mode: no API key, no network calls, no external fallback.
    if selected in ("local", "offline"):
        if purpose != "advisory":
            # The local engine only synthesises advisories. Ingestion graph
            # extraction keeps its existing deterministic rule-based path.
            logger.info(
                "LLM_PROVIDER=local: '%s' uses the deterministic rule-based path "
                "(no generative model required).",
                purpose,
            )
            return MockLLMProvider()
        logger.info(
            "Initializing LocalAdvisoryProvider (offline deterministic advisory engine)."
        )
        from llm.local_advisory_engine import LocalAdvisoryProvider

        return LocalAdvisoryProvider()

    # Optional local generative model (Ollama on localhost). Opt-in only; it
    # needs no API key and degrades to the offline engine when unavailable.
    if selected in ("ollama", "local_llm", "local-llm"):
        if purpose != "advisory":
            logger.info(
                "LLM_PROVIDER=%s: '%s' uses the deterministic rule-based path.",
                selected,
                purpose,
            )
            return MockLLMProvider()
        logger.info(
            "Initializing OllamaProvider (local model '%s' at %s); "
            "falls back to the offline advisory engine if unavailable.",
            os.getenv("OLLAMA_MODEL", "llama3.2"),
            os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
        return OllamaProvider(model_name=model_name, timeout=timeout, temperature=temperature)

    resolved_key = api_key if api_key is not None else (getattr(config, "LLM_API_KEY", "") or getattr(config, "GOOGLE_API_KEY", ""))

    if selected in ("google", "gemini"):
        if resolved_key:
            logger.info("Initializing GoogleGenAIProvider with configured API key.")
            return GoogleGenAIProvider(
                api_key=resolved_key,
                model_name=model_name,
                timeout=timeout,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            logger.info(
                "LLM_API_KEY / GOOGLE_API_KEY not found in environment; falling back to MockLLMProvider for offline execution."
            )
            return MockLLMProvider()

    if selected == "openrouter":
        openrouter_key = (
            api_key
            if api_key is not None
            else (getattr(config, "OPENROUTER_API_KEY", "") or getattr(config, "LLM_API_KEY", ""))
        )
        if openrouter_key:
            logger.info("Initializing OpenRouterProvider with configured API key.")
            return OpenRouterProvider(
                api_key=openrouter_key,
                model_name=model_name or getattr(config, "OPENROUTER_MODEL", "openai/gpt-5"),
                timeout=timeout,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            logger.info(
                "OPENROUTER_API_KEY not found in environment; falling back to MockLLMProvider for offline execution."
            )
            return MockLLMProvider()

    if selected == "groq":
        groq_key = (
            api_key
            if api_key is not None
            else (getattr(config, "GROQ_API_KEY", "") or getattr(config, "LLM_API_KEY", "") or os.getenv("GROQ_API_KEY", ""))
        )
        if groq_key:
            logger.info("Initializing GroqProvider with configured API key.")
            return GroqProvider(
                api_key=groq_key,
                model_name=model_name or getattr(config, "GROQ_MODEL", "openai/gpt-oss-20b"),
                timeout=timeout,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            logger.info(
                "GROQ_API_KEY not found in environment; falling back to MockLLMProvider for offline execution."
            )
            return MockLLMProvider()

    if selected == "mock":
        return MockLLMProvider()

    logger.warning("Unrecognized LLM provider '%s'; defaulting to MockLLMProvider.", selected)
    return MockLLMProvider()


