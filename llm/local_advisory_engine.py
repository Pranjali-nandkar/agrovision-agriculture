"""
Local (fully offline) Agricultural Advisory Engine for AgroVision AI.

Provides a deterministic, context-aware response engine that synthesises
farmer-friendly agricultural guidance using ONLY:

  * the user's question,
  * the upstream ML prediction context (crop / disease / confidence),
  * the Phase 9 VerifiedContext (evidence validated by the RAG pipeline),
  * the farm context supplied with the request (soil / weather / location).

No external LLM API, API key, network call, or paid service is used.
The engine never invents citations, soil or weather values, model outputs,
pesticide names, or dosages: it only summarises and quotes verified evidence.

The module exposes two public entry points:

  * ``LocalAdvisoryEngine.generate(prompt, system_prompt, **kwargs) -> str``
    Provider-compatible method returning the JSON string expected by
    ``llm.response_validator.ResponseValidator``.
  * ``LocalAdvisoryEngine.build_response(...) -> dict``
    Direct structured API for programmatic use and tests.

``LocalAdvisoryProvider`` adapts the engine to the existing ``LLMProvider``
interface so ``LLM_PROVIDER=local`` works with the current generator pipeline.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from llm.provider import LLMProvider

logger = logging.getLogger("agrovision.llm.local")


# ---------------------------------------------------------------------------
# Supported intent identifiers
# ---------------------------------------------------------------------------
INTENT_CROP_RECOMMENDATION = "crop_recommendation"
INTENT_DISEASE_IDENTIFICATION = "disease_identification"
INTENT_DISEASE_SYMPTOMS = "disease_symptoms"
INTENT_DISEASE_MANAGEMENT = "disease_management"
INTENT_DISEASE_PREVENTION = "disease_prevention"
INTENT_SOIL_HEALTH = "soil_health"
INTENT_NUTRIENT_MANAGEMENT = "nutrient_management"
INTENT_IRRIGATION = "irrigation"
INTENT_FERTILIZER = "fertilizer"
INTENT_CROP_CULTIVATION = "crop_cultivation"
INTENT_WEATHER_GUIDANCE = "weather_guidance"
INTENT_GENERAL = "general_agriculture"
INTENT_FOLLOW_UP = "follow_up"
INTENT_UNSUPPORTED = "unsupported"

DISEASE_INTENTS = frozenset(
    {
        INTENT_DISEASE_IDENTIFICATION,
        INTENT_DISEASE_SYMPTOMS,
        INTENT_DISEASE_MANAGEMENT,
        INTENT_DISEASE_PREVENTION,
    }
)

SOIL_INTENTS = frozenset(
    {
        INTENT_SOIL_HEALTH,
        INTENT_NUTRIENT_MANAGEMENT,
        INTENT_FERTILIZER,
        INTENT_IRRIGATION,
        INTENT_WEATHER_GUIDANCE,
    }
)


# ---------------------------------------------------------------------------
# Intent detection patterns (ordered: specific -> general)
# ---------------------------------------------------------------------------
_INTENT_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        INTENT_DISEASE_IDENTIFICATION,
        (
            "what disease", "which disease", "identify", "identification",
            "diagnos", "is my plant infected", "is my crop infected",
            "what is affecting", "what's affecting", "what is wrong with my",
            "what's wrong with my", "what is this disease", "what's this disease",
        ),
    ),
    (
        INTENT_DISEASE_SYMPTOMS,
        (
            "symptom", "look like", "looks like", "sign of", "signs of",
            "appearance", "how to tell", "how do i know",
        ),
    ),
    (
        INTENT_DISEASE_MANAGEMENT,
        (
            "treat", "cure", "control", "spray", "fungicide", "bactericide",
            "pesticide", "insecticide", "chemical", "management of",
            "manage the", "remedy", "combat", "get rid of", "kill the",
        ),
    ),
    (
        INTENT_DISEASE_PREVENTION,
        ("prevent", "prevention", "avoid", "protect", "prophyla", "sanitation"),
    ),
    (
        INTENT_SOIL_HEALTH,
        (
            "soil health", "soil test", "soil ph", "ph of", "acidity",
            "alkalin", "organic carbon", "soil type", "soil fertility",
            "salinity", "electrical conductivity", "soil texture",
            "soil moisture", "improve the soil",
        ),
    ),
    (
        INTENT_NUTRIENT_MANAGEMENT,
        (
            "nitrogen", "phosphorus", "potassium", "npk", "n-p-k",
            "deficien", "micronutrient", "nutrient",
        ),
    ),
    (
        INTENT_FERTILIZER,
        (
            "fertiliz", "fertilis", "manure", "compost", "urea", "dap",
            "mop", "gypsum", "lime", "amendment",
        ),
    ),
    (
        INTENT_IRRIGATION,
        (
            "irrigat", "watering", "water requirement", "water schedule",
            "drip", "sprinkler", "drought", "moisture stress",
            "how often should i water",
        ),
    ),
    (
        INTENT_WEATHER_GUIDANCE,
        (
            "weather", "rainfall", "humidity", "temperature", "climate",
            "frost", "monsoon", "heat wave", "wind speed",
        ),
    ),
    (
        INTENT_CROP_CULTIVATION,
        (
            "cultivat", "how to grow", "growing", "planting", "sowing",
            "transplant", "nursery", "variet", "harvest", "yield",
            "seed rate", "spacing", "propagation", "when to plant",
        ),
    ),
    (
        INTENT_CROP_RECOMMENDATION,
        (
            "recommend", "which crop", "what crop", "suitable crop",
            "best crop", "crop for my", "alternative crop", "crop selection",
            "what should i plant",
        ),
    ),
)

# Explicitly non-agricultural requests, kept deliberately conservative.
_OFF_TOPIC_MARKERS: tuple[str, ...] = (
    "stock market", "share price", "cryptocurrency", "bitcoin",
    "cricket match", "football match", "song lyrics", "movie",
    "prime minister", "president of", "election result",
    "write code", "javascript", "python code", "sql query",
    "mobile phone", "laptop price",
)

# Per-intent keyword sets used for evidence sentence selection.
_SOIL_KEYWORDS: tuple[str, ...] = (
    "soil", "ph", "organic carbon", "organic matter", "moisture",
    "salinity", "electrical conductivity", "texture", "loam", "clay",
    "sandy", "fertility",
)
_NUTRIENT_KEYWORDS: tuple[str, ...] = (
    "nitrogen", "phosphorus", "potassium", "npk", "n-p-k", "deficien",
    "micronutrient", "zinc", "iron", "boron", "nutrient",
)
_FERTILIZER_KEYWORDS: tuple[str, ...] = (
    "fertiliz", "fertilis", "manure", "compost", "urea", "dap", "mop",
    "gypsum", "lime", "amendment", "organic manure",
)
_IRRIGATION_KEYWORDS: tuple[str, ...] = (
    "irrigat", "water", "moisture", "drip", "sprinkler", "rainfall",
    "drought", "watering",
)
_WEATHER_KEYWORDS: tuple[str, ...] = (
    "temperature", "humidity", "rainfall", "weather", "climate", "frost",
    "heat", "monsoon", "season", "wind",
)
_CULTIVATION_KEYWORDS: tuple[str, ...] = (
    "cultivat", "grow", "planting", "sowing", "transplant", "nursery",
    "variet", "seed rate", "spacing", "harvest", "yield", "propagation",
)

_SYMPTOM_KEYWORDS: tuple[str, ...] = (
    "symptom", "lesion", "spot", "ring", "blight", "yellow", "chlorot",
    "rot", "target", "foliar", "mosaic", "necros", "wilt", "curl",
    "canker", "rust", "mildew", "pustul", "discolor",
)
# Words the downstream ResponseValidator recognises as symptom documentation.
_CORE_SYMPTOM_WORDS: tuple[str, ...] = (
    "symptom", "lesion", "spot", "ring", "blight", "yellow", "chlorot",
    "rot", "target", "leaf", "foliar",
)
_CAUSE_KEYWORDS: tuple[str, ...] = (
    "caused by", "causal", "pathogen", "fungus", "fungal", "bacteri",
    "virus", "viral", "nematode", "oomycete", "phytoplasma", "mycoplasma",
)
_TREATMENT_KEYWORDS: tuple[str, ...] = (
    "spray", "fungicide", "bactericide", "pesticide", "insecticide",
    "chemical", "seed treatment", "treatment", "control measure",
    "mancozeb", "chlorothalonil", "copper", "carbendazim",
)
_PREVENTION_KEYWORDS: tuple[str, ...] = (
    "prevent", "rotation", "resistant", "tolerant", "sanitation", "debris",
    "certified seed", "quarantine", "hygiene", "avoid",
)
_MANAGEMENT_KEYWORDS: tuple[str, ...] = (
    "spacing", "air circulation", "mulch", "drainage", "irrigation", "ph",
    "soil", "fertiliz", "nutrient", "sowing", "planting", "harvest",
    "weed", "pruning", "training", "trellis", "organic matter", "compost",
)
_ENVIRONMENT_KEYWORDS: tuple[str, ...] = (
    "warm", "humid", "moist", "rain", "temperature", "wetness", "humidity",
    "cool", "dry", "overcast", "monsoon",
)

# Chemical/biological agents recognised ONLY when they literally occur in the
# verified evidence text (never introduced from memory).
_CHEMICAL_TOKENS: tuple[str, ...] = (
    "mancozeb", "chlorothalonil", "copper oxychloride", "copper hydroxide",
    "bordeaux mixture", "carbendazim", "propiconazole", "azoxystrobin",
    "difenoconazole", "hexaconazole", "tebuconazole", "metalaxyl", "captan",
    "thiophanate", "tricyclazole", "kasugamycin", "validamycin",
    "streptocycline", "streptomycin", "neem oil", "trichoderma",
    "bacillus subtilis", "pseudomonas fluorescens", "sulphur", "sulfur",
)

_DOSAGE_PATTERN = re.compile(
    r"\d+(?:\.\d+)?\s*(?:g|kg|ml|l|%|ppm|grams|liters|litres)"
    r"(?:\s*/\s*(?:l|ha|litre|liter|acre|plant|100\s*l))?",
    re.IGNORECASE,
)
_BINOMIAL_PATTERN = re.compile(r"\b([A-Z][a-z]{3,}\s+[a-z]{4,})\b")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

_INSUFFICIENT_PHRASES: tuple[str, ...] = (
    "insufficient", "no verified", "lacks", "unavailable", "not available",
)

# Broad agricultural vocabulary. When a query matches no intent pattern and
# contains none of these terms it is treated as out of scope rather than being
# answered from the ML context (prevents irrelevant advice for off-topic asks).
_AGRICULTURAL_TERMS: tuple[str, ...] = tuple(
    dict.fromkeys(
        _SOIL_KEYWORDS
        + _NUTRIENT_KEYWORDS
        + _FERTILIZER_KEYWORDS
        + _IRRIGATION_KEYWORDS
        + _WEATHER_KEYWORDS
        + _CULTIVATION_KEYWORDS
        + _SYMPTOM_KEYWORDS
        + _CAUSE_KEYWORDS
        + _TREATMENT_KEYWORDS
        + _PREVENTION_KEYWORDS
        + _MANAGEMENT_KEYWORDS
        + _ENVIRONMENT_KEYWORDS
        + (
            "crop", "plant", "farm", "field", "agricultur", "leaf", "leaves",
            "seed", "disease", "pest", "garden", "fruit", "vegetable", "grain",
            "cereal", "pulses", "orchard", "greenhouse", "livestock", "cattle",
            "poultry", "dairy", "insect", "weed", "fungus", "yield", "horticultur",
            "agronom", "spray", "pesticide", "paddy", "wheat", "rice", "maize",
            "tomato", "potato", "onion", "cotton", "sugarcane", "soybean",
            "groundnut", "mustard", "banana", "mango", "grape", "citrus", "chili",
        )
    )
)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def normalize_text(text: str | None) -> str:
    """Lower-case, collapse whitespace and strip trailing punctuation."""
    if not text:
        return ""
    cleaned = str(text).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip(" \t\r\n?.,!;:")


def _format_confidence(value: Any) -> str:
    """Render a confidence value in a human-readable form."""
    if value is None:
        return "not available"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "not available"


def _crop_phrase(crop: str | None) -> str:
    """Return a natural-language crop reference that never fabricates a crop."""
    if crop and str(crop).strip() and str(crop).strip().lower() != "unknown":
        return str(crop).strip()
    return "your crop"


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _render_farm_values(context: dict[str, Any] | None) -> list[str]:
    """Render supplied soil/weather measurements; never invents values."""
    if not isinstance(context, dict):
        return []
    rendered: list[str] = []
    for key, label in (
        ("N", "N"), ("P", "P"), ("K", "K"), ("ph", "pH"),
        ("temperature", "temperature"), ("humidity", "humidity"),
        ("rainfall", "rainfall"),
    ):
        value = context.get(key)
        if value in (None, "", {}):
            continue
        rendered.append(f"{label}={value}")
    return rendered


def _split_sentences(text: str) -> list[str]:
    """Split evidence content into clean, usable sentences."""
    if not text:
        return []
    parts = _SENTENCE_SPLIT.split(str(text).replace("\n", " ").strip())
    out: list[str] = []
    for part in parts:
        cleaned = re.sub(r"\s+", " ", part).strip()
        if len(cleaned) >= 20:
            out.append(cleaned)
    return out


def _truncate(text: str, limit: int = 300) -> str:
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# Intent detection
# ---------------------------------------------------------------------------
def detect_intent(
    user_query: str | None,
    predicted_disease: str | None = None,
    recommended_crop: str | None = None,
) -> str:
    """
    Deterministically infer the agricultural intent of a user question.

    Falls back to the supplied ML context when the question is absent or vague,
    so follow-up questions still receive a context-appropriate answer.
    """
    query = normalize_text(user_query)

    if query and any(marker in query for marker in _OFF_TOPIC_MARKERS):
        return INTENT_UNSUPPORTED

    if query:
        for intent, keywords in _INTENT_PATTERNS:
            if any(keyword in query for keyword in keywords):
                return intent
        if _is_vague_follow_up(query):
            return INTENT_FOLLOW_UP
        # No agricultural signal at all: treat as out of scope instead of
        # answering an unrelated question from the ML context.
        if not any(term in query for term in _AGRICULTURAL_TERMS):
            return INTENT_UNSUPPORTED
        # Agricultural topic without a specific aspect: answer generically
        # rather than borrowing the disease-management template.
        return INTENT_GENERAL

    # Blank or empty question: fall back to the supplied ML context so
    # follow-up and auto-generated queries still receive context-appropriate
    # guidance.
    has_disease = bool(
        predicted_disease and str(predicted_disease).strip().lower() not in ("", "healthy", "unknown")
    )
    if has_disease:
        return INTENT_DISEASE_MANAGEMENT
    if recommended_crop:
        return INTENT_CROP_CULTIVATION
    return INTENT_GENERAL


def _is_vague_follow_up(query: str) -> bool:
    """Detect short, context-dependent follow-up questions."""
    if not query:
        return False
    if query.startswith(("and ", "so ", "then ", "what about", "how about", "more about", "tell me more")):
        return True
    words = query.split()
    if len(words) <= 4 and any(
        token in words for token in ("it", "this", "that", "them", "those", "its", "they", "more", "why", "how")
    ):
        return True
    return False


# ---------------------------------------------------------------------------
# Synthesis input container
# ---------------------------------------------------------------------------
@dataclass
class AdvisoryRequest:
    """Normalised inputs required to synthesise an advisory response."""

    user_query: str = ""
    crop: str = "Unknown"
    predicted_disease: str | None = None
    confidence: float | None = None
    alternative_predictions: list[dict[str, Any]] = field(default_factory=list)
    farm_context: dict[str, Any] = field(default_factory=dict)
    verified_evidence: list[dict[str, Any]] = field(default_factory=list)
    verified_status: str = "insufficient_evidence"
    conflicts: list[dict[str, Any]] = field(default_factory=list)

    @property
    def has_evidence(self) -> bool:
        return bool(self.verified_evidence)

    @property
    def is_insufficient(self) -> bool:
        if not self.verified_evidence:
            return True
        return str(self.verified_status or "").strip().lower() == "insufficient_evidence"


# ---------------------------------------------------------------------------
# Local advisory engine
# ---------------------------------------------------------------------------
class LocalAdvisoryEngine:
    """
    Deterministic, offline agricultural advisory engine.

    Consumes the same information the external LLM would receive (user query,
    ML prediction context, VerifiedContext) and produces a structured response
    that satisfies ``ResponseValidator`` closed-world constraints.
    """

    #: Signals to the generator that one pass is always sufficient.
    single_shot = True

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Provider-compatible entry point returning a JSON response string.

        When ``agrovision_context`` is supplied by the generator, structured
        inputs are used directly; otherwise the synthesis prompt is parsed as a
        fallback so direct ``provider.generate(prompt)`` calls still work.
        """
        structured = kwargs.get("agrovision_context")
        if isinstance(structured, dict) and structured:
            request = self._request_from_structured(structured)
        else:
            request = self._request_from_prompt(prompt)

        response = self.synthesize(request)
        return json.dumps(response, indent=2, ensure_ascii=False)

    def build_response(
        self,
        user_query: str | None = None,
        ml_context: dict[str, Any] | None = None,
        verified_context: dict[str, Any] | None = None,
        farm_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Direct structured API used by tests and programmatic callers."""
        request = self._request_from_structured(
            {
                "user_query": user_query or "",
                "ml_context": ml_context or {},
                "verified_context": verified_context or {},
                "farm_context": farm_context or {},
            }
        )
        return self.synthesize(request)

    # -- input normalisation -------------------------------------------------
    def _request_from_structured(self, payload: dict[str, Any]) -> AdvisoryRequest:
        ml = payload.get("ml_context") or {}
        if not isinstance(ml, dict):
            ml = {}
        verified = payload.get("verified_context") or {}
        if not isinstance(verified, dict):
            verified = {}

        farm: dict[str, Any] = {}
        if isinstance(payload.get("farm_context"), dict):
            farm.update(payload["farm_context"])
        if isinstance(ml.get("farm_context"), dict):
            farm.update(ml["farm_context"])

        query = payload.get("user_query") or ""
        if not str(query).strip():
            query = farm.get("user_question") or verified.get("query") or ""

        return AdvisoryRequest(
            user_query=str(query or "").strip(),
            crop=str(ml.get("crop") or ml.get("current_crop") or "Unknown"),
            predicted_disease=ml.get("predicted_disease") or ml.get("disease"),
            confidence=_as_float(ml.get("confidence")),
            alternative_predictions=self._normalize_alternatives(
                ml.get("alternative_predictions") or []
            ),
            farm_context=farm,
            verified_evidence=list(verified.get("verified_evidence") or []),
            verified_status=str(verified.get("status") or "insufficient_evidence"),
            conflicts=list(verified.get("conflicts") or []),
        )

    def _request_from_prompt(self, prompt: str) -> AdvisoryRequest:
        """Parse the closed-world synthesis prompt produced by ``build_synthesis_prompt``."""
        prompt = prompt or ""

        def _search(pattern: str) -> str | None:
            match = re.search(pattern, prompt)
            return match.group(1).strip() if match else None

        crop = _search(r"Target Crop:\s*([^\n]+)") or "Unknown"
        disease_raw = _search(r"Predicted Disease:\s*([^(\n]+)(?:\(Model Confidence:\s*[0-9.]+\))?")
        predicted_disease = None
        if disease_raw and disease_raw.lower() not in ("none", "unknown"):
            predicted_disease = disease_raw

        confidence = None
        conf_match = re.search(r"Model Confidence:\s*([0-9.]+)", prompt)
        if conf_match:
            confidence = _as_float(conf_match.group(1))

        alternatives: list[dict[str, Any]] = []
        alts_raw = _search(r"Model Alternative Predictions:\s*([^\n]+)")
        if alts_raw and alts_raw.lower() != "none provided":
            for part in alts_raw.split(","):
                if ":" in part:
                    name, _, conf = part.partition(":")
                    alternatives.append(
                        {"disease": name.strip(), "confidence": _as_float(conf.strip())}
                    )

        evidence: list[dict[str, Any]] = []
        pattern = re.compile(
            r"\[(\d+)\]\s*Candidate ID:\s*([^|\n]+)\|\s*Source:\s*([^(]+)"
            r"\((?:Page\s*([^,\n]+))?,\s*Doc:\s*([^)]+)\)(?:[^\n]*)\n\s*Content:\s*\"([^\"]+)\"",
            re.MULTILINE,
        )
        for match in pattern.finditer(prompt):
            page_raw = match.group(4).strip() if match.group(4) else None
            evidence.append(
                {
                    "candidate_id": match.group(2).strip(),
                    "source": match.group(3).strip(),
                    "page": int(page_raw) if page_raw and page_raw.isdigit() else None,
                    "document_id": match.group(5).strip() or None,
                    "content": match.group(6).strip(),
                    "source_type": ["verified"],
                }
            )

        status = _search(r"Evidence Validation Status:\s*([^\n]+)") or (
            "verified" if evidence else "insufficient_evidence"
        )
        conflicts: list[dict[str, Any]] = []
        if "potential conflict(s) detected" in prompt or "CRITICAL:" in prompt:
            conflicts.append({"conflict_type": "unspecified", "evidence_ids": [], "reason": "Detected in prompt"})

        topic = _search(r"User Query:\s*([^\n]+)")
        if topic and topic.lower().startswith("none provided"):
            topic = ""

        return AdvisoryRequest(
            user_query=topic or "",
            crop=crop,
            predicted_disease=predicted_disease,
            confidence=confidence,
            alternative_predictions=self._normalize_alternatives(alternatives),
            farm_context={},
            verified_evidence=evidence,
            verified_status=status,
            conflicts=conflicts,
        )

    @staticmethod
    def _normalize_alternatives(items: Any) -> list[dict[str, Any]]:
        """Normalise alternative predictions to {disease, confidence} in [0, 1]."""
        normalized: list[dict[str, Any]] = []
        if not isinstance(items, list):
            return normalized
        for item in items:
            if not isinstance(item, dict):
                continue
            disease = item.get("disease") or item.get("label")
            confidence = _as_float(item.get("confidence"))
            if confidence is not None and confidence > 1.0:
                confidence = confidence / 100.0
            if confidence is not None and not (0.0 <= confidence <= 1.0):
                confidence = None
            entry: dict[str, Any] = {"disease": disease}
            if confidence is not None:
                entry["confidence"] = round(confidence, 4)
            normalized.append(entry)
        return normalized

    # -- synthesis -----------------------------------------------------------
    def synthesize(self, request: AdvisoryRequest) -> dict[str, Any]:
        """Build a validator-compliant, evidence-grounded advisory response."""
        intent = detect_intent(
            request.user_query,
            predicted_disease=request.predicted_disease,
            recommended_crop=request.farm_context.get("recommended_crop"),
        )

        base: dict[str, Any] = {
            "crop": request.crop or "Unknown",
            "predicted_disease": request.predicted_disease,
            "confidence": request.confidence,
            "alternative_predictions": request.alternative_predictions,
        }

        # ── Insufficient evidence: never synthesise unsupported content ─────
        if request.is_insufficient:
            return {
                **base,
                "explanation": "",
                "symptoms": [],
                "cause": None,
                "why_it_may_occur": "",
                "treatment": [],
                "prevention": [],
                "crop_management": [],
                "uncertainty": self._insufficient_uncertainty(request, intent),
                "evidence": [],
            }

        # ── Out-of-scope question: no agricultural advisory is produced ─────
        if intent == INTENT_UNSUPPORTED:
            return {
                **base,
                "explanation": (
                    "This assistant provides agricultural guidance on crops, plant "
                    "diseases, soil, nutrients, irrigation, fertilizer, cultivation and "
                    "weather. The submitted question is outside that scope, so no "
                    "agricultural advisory is produced."
                ),
                "symptoms": [],
                "cause": None,
                "why_it_may_occur": "",
                "treatment": [],
                "prevention": [],
                "crop_management": [],
                "uncertainty": (
                    "The question is not related to agriculture or crop management, so no "
                    "knowledge-base evidence was applied and no recommendation is given."
                ),
                "evidence": [],
            }

        sentences = self._collect_sentences(request.verified_evidence)
        corpus = " ".join(
            str(item.get("content") or "") for item in request.verified_evidence
        ).lower()
        used: set[str] = set()

        # ── Grounded cause (disease intents only) ───────────────────────────
        cause: str | None = None
        if intent in DISEASE_INTENTS:
            cause = self._extract_cause(sentences, corpus, used)

        # ── Grounded symptom extraction ─────────────────────────────────────
        # Note: treatment sentences are extracted first (below) because a
        # management sentence such as "… apply X when symptoms first appear"
        # mentions the word "symptom"; claiming it as a symptom would starve
        # the treatment list and drop the actionable recommendation.
        has_core_symptom = any(word in corpus for word in _CORE_SYMPTOM_WORDS)

        # ── Intent-specific guidance collections ────────────────────────────
        symptoms: list[str] = []
        if intent in DISEASE_INTENTS:
            treatment = self._extract_treatments(
                self._select_sentences(sentences, _TREATMENT_KEYWORDS, used, limit=4),
                request,
            )
            symptoms = (
                [
                    _truncate(s["text"])
                    for s in self._select_sentences(
                        sentences, _SYMPTOM_KEYWORDS, used, limit=6
                    )
                ]
                if has_core_symptom
                else []
            )
            prevention = [
                _truncate(s["text"])
                for s in self._select_sentences(sentences, _PREVENTION_KEYWORDS, used, limit=5)
            ]
            crop_management = [
                _truncate(s["text"])
                for s in self._select_sentences(sentences, _MANAGEMENT_KEYWORDS, used, limit=5)
            ]
        else:
            treatment = []
            prevention = []
            crop_management = [
                _truncate(s["text"])
                for s in self._select_sentences(
                    sentences, self._primary_keywords(intent), used, limit=8
                )
            ]
            if not crop_management:
                crop_management = [
                    _truncate(s["text"])
                    for s in self._select_sentences(
                        sentences, _MANAGEMENT_KEYWORDS, used, limit=5
                    )
                ]

        why_it_may_occur = self._extract_environmental_link(sentences, used)

        gap = self._aspect_gap(intent, symptoms, treatment, prevention, crop_management)

        explanation = self._build_explanation(request, intent, gap)

        return {
            **base,
            "explanation": explanation,
            "symptoms": symptoms,
            "cause": cause,
            "why_it_may_occur": why_it_may_occur,
            "treatment": treatment,
            "prevention": prevention,
            "crop_management": crop_management,
            "uncertainty": self._build_uncertainty(
                request, intent, gap=gap, has_core_symptom=has_core_symptom
            ),
            "evidence": self._build_citations(request.verified_evidence),
        }

    # -- evidence helpers ----------------------------------------------------
    @staticmethod
    def _collect_sentences(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sentences: list[dict[str, Any]] = []
        for item in items:
            content = item.get("content") or item.get("text") or item.get("fact") or ""
            for text in _split_sentences(content):
                sentences.append({"text": text, "lower": text.lower(), "item": item})
        return sentences

    @staticmethod
    def _select_sentences(
        sentences: list[dict[str, Any]],
        keywords: tuple[str, ...],
        used: set[str],
        limit: int,
    ) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        for sentence in sentences:
            if sentence["text"] in used:
                continue
            if any(keyword in sentence["lower"] for keyword in keywords):
                used.add(sentence["text"])
                selected.append(sentence)
                if len(selected) >= limit:
                    break
        return selected

    @staticmethod
    def _primary_keywords(intent: str) -> tuple[str, ...]:
        mapping: dict[str, tuple[str, ...]] = {
            INTENT_SOIL_HEALTH: _SOIL_KEYWORDS,
            INTENT_NUTRIENT_MANAGEMENT: _NUTRIENT_KEYWORDS,
            INTENT_FERTILIZER: _FERTILIZER_KEYWORDS,
            INTENT_IRRIGATION: _IRRIGATION_KEYWORDS,
            INTENT_WEATHER_GUIDANCE: _WEATHER_KEYWORDS,
            INTENT_CROP_CULTIVATION: _CULTIVATION_KEYWORDS,
            INTENT_CROP_RECOMMENDATION: _CULTIVATION_KEYWORDS + _SOIL_KEYWORDS,
            INTENT_FOLLOW_UP: _MANAGEMENT_KEYWORDS,
            INTENT_GENERAL: _MANAGEMENT_KEYWORDS,
            INTENT_UNSUPPORTED: (),
        }
        return mapping.get(intent, _MANAGEMENT_KEYWORDS)

    @staticmethod
    def _extract_cause(
        sentences: list[dict[str, Any]],
        corpus: str,
        used: set[str],
    ) -> str | None:
        """Return a causal organism only when it is documented in the evidence."""
        candidate_sentences = [
            s for s in sentences if any(k in s["lower"] for k in _CAUSE_KEYWORDS)
        ]
        for sentence in candidate_sentences:
            if sentence["text"] in used:
                continue
            used.add(sentence["text"])
            binomial = _BINOMIAL_PATTERN.findall(sentence["text"])
            for name in binomial:
                if all(token.lower() in corpus for token in name.split()):
                    return name
            if "fungal" in sentence["lower"] or "fungus" in sentence["lower"]:
                return "Fungal pathogen"
            if "bacteri" in sentence["lower"]:
                return "Bacterial pathogen"
            if "viral" in sentence["lower"] or "virus" in sentence["lower"]:
                return "Viral pathogen"
            if "nematode" in sentence["lower"]:
                return "Nematode"
            if "phytoplasma" in sentence["lower"] or "mycoplasma" in sentence["lower"]:
                return "Phytoplasma"
        return None

    def _extract_treatments(
        self,
        sentences: list[dict[str, Any]],
        request: AdvisoryRequest,
    ) -> list[dict[str, Any]]:
        """Build treatment items strictly from verified evidence sentences."""
        treatments: list[dict[str, Any]] = []
        for sentence in sentences:
            text = sentence["text"]
            lower = sentence["lower"]
            chemical = next(
                (name for name in _CHEMICAL_TOKENS if name in lower), None
            )
            dosage_match = _DOSAGE_PATTERN.search(text)
            dosage = (
                dosage_match.group(0).strip()
                if dosage_match
                else "Not specified in verified evidence"
            )
            item = sentence["item"]
            source = item.get("source") or "Verified Agricultural Knowledge Base"
            page = item.get("page")
            source_ref = f"{source} (Page {page})" if page not in (None, "") else str(source)
            treatments.append(
                {
                    "treatment": _truncate(text, 240),
                    "chemical": chemical.title() if chemical else None,
                    "dosage": dosage,
                    "source": source_ref,
                }
            )
        return treatments

    @staticmethod
    def _extract_environmental_link(
        sentences: list[dict[str, Any]],
        used: set[str],
    ) -> str:
        for sentence in sentences:
            if sentence["text"] in used:
                continue
            if any(keyword in sentence["lower"] for keyword in _ENVIRONMENT_KEYWORDS):
                used.add(sentence["text"])
                return _truncate(sentence["text"], 280)
        return ""

    @staticmethod
    def _build_citations(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        citations: list[dict[str, Any]] = []
        for item in items:
            citations.append(
                {
                    "source": item.get("source") or "Knowledge Base",
                    "document_id": item.get("document_id"),
                    "page": item.get("page"),
                    "content": _truncate(item.get("content") or item.get("text") or "", 400),
                    "source_type": item.get("source_type") or ["verified"],
                    "candidate_id": item.get("candidate_id"),
                }
            )
        return citations

    # -- narrative helpers ---------------------------------------------------
    @staticmethod
    def _aspect_gap(
        intent: str,
        symptoms: list[str],
        treatment: list[dict[str, Any]],
        prevention: list[str],
        crop_management: list[str],
    ) -> bool:
        """True when the knowledge base has no specific evidence for the asked aspect."""
        if intent in DISEASE_INTENTS:
            return not (symptoms or treatment or prevention or crop_management)
        if intent == INTENT_UNSUPPORTED:
            return True
        return not crop_management

    def _build_explanation(
        self,
        request: AdvisoryRequest,
        intent: str,
        gap: bool,
    ) -> str:
        crop = _crop_phrase(request.crop)
        source_count = len(request.verified_evidence)
        parts: list[str] = []

        if intent in DISEASE_INTENTS:
            disease = request.predicted_disease or "the detected condition"
            parts.append(
                f"The disease-detection model classified the submitted leaf image as "
                f"{disease} on {crop} (model confidence {_format_confidence(request.confidence)})."
            )
            aspect = {
                INTENT_DISEASE_IDENTIFICATION: "identifying the likely disease",
                INTENT_DISEASE_SYMPTOMS: "the symptoms to look for",
                INTENT_DISEASE_MANAGEMENT: "treating and controlling the condition",
                INTENT_DISEASE_PREVENTION: "preventing the condition from recurring",
            }[intent]
            parts.append(
                f"This is a preliminary machine-learning prediction, not a confirmed "
                f"diagnosis; the guidance below addresses {aspect} and is restricted to "
                "the verified knowledge-base evidence listed under Sources."
            )
        elif intent == INTENT_CROP_RECOMMENDATION:
            recommended = request.farm_context.get("recommended_crop")
            if recommended:
                parts.append(
                    f"The crop recommendation model suggests growing {recommended} "
                    "for the supplied soil and weather conditions."
                )
            parts.append(
                f"The following agronomic guidance for {crop} is drawn from "
                f"{source_count} verified knowledge-base source(s)."
            )
        elif intent == INTENT_SOIL_HEALTH:
            rendered = _render_farm_values(request.farm_context.get("soil"))
            if rendered:
                parts.append("Values supplied with this request: " + ", ".join(rendered) + ".")
            parts.append(
                f"Soil health and pH guidance for {crop}, limited to the {source_count} "
                "verified knowledge-base source(s) retrieved for this question."
            )
        elif intent == INTENT_NUTRIENT_MANAGEMENT:
            parts.append(
                f"Nutrient (nitrogen, phosphorus and potassium) guidance for {crop}, "
                f"limited to the {source_count} verified knowledge-base source(s) "
                "retrieved for this question."
            )
        elif intent == INTENT_FERTILIZER:
            parts.append(
                f"Fertilizer and soil-amendment guidance for {crop}, limited to the "
                f"{source_count} verified knowledge-base source(s) retrieved for this question."
            )
        elif intent == INTENT_IRRIGATION:
            rendered = _render_farm_values(request.farm_context.get("weather"))
            if rendered:
                parts.append("Values supplied with this request: " + ", ".join(rendered) + ".")
            parts.append(
                f"Irrigation and water-management guidance for {crop}, limited to the "
                f"{source_count} verified knowledge-base source(s) retrieved for this question."
            )
        elif intent == INTENT_WEATHER_GUIDANCE:
            rendered = _render_farm_values(request.farm_context.get("weather"))
            if rendered:
                parts.append("Values supplied with this request: " + ", ".join(rendered) + ".")
            parts.append(
                f"Weather-related guidance for {crop}, limited to the {source_count} "
                "verified knowledge-base source(s) retrieved for this question."
            )
        elif intent == INTENT_CROP_CULTIVATION:
            parts.append(
                f"Cultivation and crop-management guidance for {crop} from "
                f"{source_count} verified knowledge-base source(s)."
            )
        elif intent == INTENT_FOLLOW_UP:
            parts.append(
                f"Continuing the previous agricultural topic for {crop}, using the "
                f"{source_count} verified knowledge-base source(s) retrieved for this question."
            )
        else:
            parts.append(
                f"General agricultural guidance for {crop} summarised from {source_count} "
                "verified knowledge-base source(s)."
            )

        if gap:
            parts.append(
                "The retrieved evidence does not specifically cover the aspect asked about, "
                "so no unsupported recommendation is given."
            )
        return " ".join(parts)

    def _build_uncertainty(
        self,
        request: AdvisoryRequest,
        intent: str,
        gap: bool,
        has_core_symptom: bool,
    ) -> str:
        parts: list[str] = []

        if gap:
            parts.append(
                "The knowledge base does not contain enough specific verified evidence "
                "for this aspect, so a reliable detailed answer is not available."
            )

        confidence = request.confidence
        if (
            request.predicted_disease
            and confidence is not None
            and confidence < 0.70
        ):
            parts.append(
                f"The disease prediction confidence ({confidence:.2f}) is below 0.70, "
                "so the diagnosis should be treated as a preliminary hypothesis and "
                "confirmed in the field or by a local agricultural extension officer."
            )
        elif request.predicted_disease:
            parts.append(
                "The machine-learning disease prediction is a probabilistic classification "
                "and is not proof of infection."
            )

        if request.conflicts:
            parts.append(
                "The verified sources contain potentially conflicting information; the "
                "differing points are preserved rather than resolved."
            )
        elif any(item.get("potential_conflict") for item in request.verified_evidence):
            parts.append(
                "At least one retrieved source is flagged as potentially conflicting, "
                "so conflicting statements have been left unresolved."
            )

        if intent in DISEASE_INTENTS and not has_core_symptom:
            parts.append(
                "The retrieved evidence does not document foliar symptoms for this "
                "condition, so no symptom list is provided."
            )

        if intent in SOIL_INTENTS:
            soil = request.farm_context.get("soil")
            weather = request.farm_context.get("weather")
            missing = []
            if not soil:
                missing.append("soil")
            if not weather:
                missing.append("weather")
            if missing:
                parts.append(
                    "No " + " or ".join(missing) + " measurements were provided with this request, "
                    "so no site-specific values are assumed."
                )
            else:
                parts.append(
                    "Soil and weather values used above were supplied with the request; "
                    "no additional measurements were estimated."
                )

        parts.append(
            "This advisory was generated offline by AgroVision's local deterministic engine "
            "from the verified knowledge base; no external LLM API was contacted."
        )
        return " ".join(parts)

    @staticmethod
    def _insufficient_uncertainty(request: AdvisoryRequest, intent: str) -> str:
        crop = _crop_phrase(request.crop)
        return (
            f"Insufficient verified evidence is available in the knowledge base to give a reliable "
            f"specific answer for {crop}. No treatments, dosages, pathogens, symptoms, soil or weather "
            "values have been invented; only the ML prediction context above is reported. "
            "Consult your local agricultural extension service for confirmation."
        )


# ---------------------------------------------------------------------------
# Provider adapter
# ---------------------------------------------------------------------------
class LocalAdvisoryProvider(LLMProvider):
    """
    Offline ``LLMProvider`` implementation backed by ``LocalAdvisoryEngine``.

    Requires no API key, performs no network I/O, and never falls back to an
    external provider.
    """

    #: Marks the provider as deterministic so the generator performs one pass.
    single_shot = True

    def __init__(self, engine: LocalAdvisoryEngine | None = None) -> None:
        self.engine = engine or LocalAdvisoryEngine()

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> str:
        return self.engine.generate(prompt=prompt, system_prompt=system_prompt, **kwargs)

    def __repr__(self) -> str:
        return "LocalAdvisoryProvider(offline=True, deterministic=True)"


__all__ = [
    "LocalAdvisoryEngine",
    "LocalAdvisoryProvider",
    "AdvisoryRequest",
    "detect_intent",
    "normalize_text",
    "INTENT_CROP_RECOMMENDATION",
    "INTENT_DISEASE_IDENTIFICATION",
    "INTENT_DISEASE_SYMPTOMS",
    "INTENT_DISEASE_MANAGEMENT",
    "INTENT_DISEASE_PREVENTION",
    "INTENT_SOIL_HEALTH",
    "INTENT_NUTRIENT_MANAGEMENT",
    "INTENT_IRRIGATION",
    "INTENT_FERTILIZER",
    "INTENT_CROP_CULTIVATION",
    "INTENT_WEATHER_GUIDANCE",
    "INTENT_GENERAL",
    "INTENT_FOLLOW_UP",
    "INTENT_UNSUPPORTED",
]
