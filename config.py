"""Application configuration."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

SECRET_KEY = os.getenv("SECRET_KEY", "dev-agrovision-secret")
DEBUG = os.getenv("FLASK_DEBUG", "true").lower() == "true"

VECTOR_DB = BASE_DIR / "vector_db"
KNOWLEDGE_BASE = BASE_DIR / "data" / "knowledge_base"
MODELS_DIR = BASE_DIR / "models"

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Neo4j Graph Database Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

# Retrieval Fusion Configuration
FUSION_VECTOR_WEIGHT = float(os.getenv("FUSION_VECTOR_WEIGHT", "0.45"))
FUSION_BM25_WEIGHT = float(os.getenv("FUSION_BM25_WEIGHT", "0.30"))
FUSION_GRAPH_WEIGHT = float(os.getenv("FUSION_GRAPH_WEIGHT", "0.25"))

# Cross-Encoder Reranker Configuration
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANKER_DEVICE = os.getenv("RERANKER_DEVICE", None)
RERANKER_BATCH_SIZE = int(os.getenv("RERANKER_BATCH_SIZE", "16"))
RERANKER_CANDIDATE_K = int(os.getenv("RERANKER_CANDIDATE_K", "20"))
RERANKER_FINAL_K = int(os.getenv("RERANKER_FINAL_K", "5"))

# ---------------------------------------------------------------------------
# Centralized compute device selection (single source of truth: CPU vs CUDA)
# ---------------------------------------------------------------------------
_CUDA_AVAILABLE: bool | None = None


def is_cuda_available() -> bool:
    """
    Return True when a usable CUDA device is present.

    Detection is cached and never raises: if PyTorch is unavailable or CUDA
    initialisation fails, the process is reported as CPU-only so that every
    component can transparently fall back.
    """
    global _CUDA_AVAILABLE
    if _CUDA_AVAILABLE is None:
        try:
            import torch

            _CUDA_AVAILABLE = bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001 - missing/failed CUDA must not break startup
            _CUDA_AVAILABLE = False
    return _CUDA_AVAILABLE


def get_torch_device() -> str:
    """Return the default torch device string for this machine."""
    return "cuda" if is_cuda_available() else "cpu"


# Embedding / reranking devices. Explicit env overrides win; otherwise the
# device is chosen from CUDA availability with a guaranteed CPU fallback.
DEFAULT_EMBEDDING_DEVICE = (
    os.getenv("EMBEDDING_DEVICE", "").strip().lower() or get_torch_device()
)
DEFAULT_RERANKER_DEVICE = (
    (RERANKER_DEVICE or "").strip().lower() or get_torch_device()
)

# EasyOCR GPU flag. Combined with is_cuda_available() at the call site.
OCR_ENABLE_GPU = os.getenv("OCR_ENABLE_GPU", "true").strip().lower() == "true"

# Ingestion embedding batch sizes: larger on GPU, conservative on CPU.
EMBEDDING_BATCH_SIZE_GPU = int(os.getenv("EMBEDDING_BATCH_SIZE_GPU", "512"))
EMBEDDING_BATCH_SIZE_CPU = int(os.getenv("EMBEDDING_BATCH_SIZE_CPU", "100"))


def get_embedding_batch_size(device: str | None = None) -> int:
    """Return an embedding batch size appropriate for the resolved device."""
    override = os.getenv("EMBEDDING_BATCH_SIZE", "").strip()
    if override.isdigit():
        return int(override)
    resolved = (device or DEFAULT_EMBEDDING_DEVICE or "cpu").strip().lower()
    if resolved.startswith("cuda") and is_cuda_available():
        return EMBEDDING_BATCH_SIZE_GPU
    return EMBEDDING_BATCH_SIZE_CPU

# Corrective RAG (CRAG) Configuration
CRAG_RELEVANCE_THRESHOLD = float(os.getenv("CRAG_RELEVANCE_THRESHOLD", "0.60"))
CRAG_MAX_ATTEMPTS = int(os.getenv("CRAG_MAX_ATTEMPTS", "2"))

CRAG_WEIGHT_QUERY = float(os.getenv("CRAG_WEIGHT_QUERY", "0.25"))
CRAG_WEIGHT_CROP = float(os.getenv("CRAG_WEIGHT_CROP", "0.25"))
CRAG_WEIGHT_DISEASE = float(os.getenv("CRAG_WEIGHT_DISEASE", "0.20"))
CRAG_WEIGHT_CONTEXT = float(os.getenv("CRAG_WEIGHT_CONTEXT", "0.10"))
CRAG_WEIGHT_SOURCE = float(os.getenv("CRAG_WEIGHT_SOURCE", "0.10"))
CRAG_WEIGHT_RERANKER = float(os.getenv("CRAG_WEIGHT_RERANKER", "0.10"))

# Evidence Validation Configuration
EVIDENCE_MIN_RELEVANCE = float(os.getenv("EVIDENCE_MIN_RELEVANCE", "0.45"))
EVIDENCE_REQUIRE_PROVENANCE = os.getenv("EVIDENCE_REQUIRE_PROVENANCE", "true").lower() == "true"
EVIDENCE_REQUIRE_CROP_CONSISTENCY = os.getenv("EVIDENCE_REQUIRE_CROP_CONSISTENCY", "true").lower() == "true"
EVIDENCE_REQUIRE_DISEASE_CONSISTENCY = os.getenv("EVIDENCE_REQUIRE_DISEASE_CONSISTENCY", "true").lower() == "true"


# LLM Evidence Synthesis Configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "local").strip().lower()

# Provider-specific configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()

# Generic key for backward compatibility
LLM_API_KEY = (
    os.getenv("LLM_API_KEY", "").strip()
    or (GROQ_API_KEY if LLM_PROVIDER == "groq" else "")
    or (GOOGLE_API_KEY if LLM_PROVIDER in ("google", "gemini") else "")
    or (OPENROUTER_API_KEY if LLM_PROVIDER == "openrouter" else "")
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    GROQ_MODEL if LLM_PROVIDER == "groq" else "gemini-1.5-flash",
).strip()

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").strip()
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "30"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))
LLM_MAX_VALIDATION_ATTEMPTS = int(
    os.getenv("LLM_MAX_VALIDATION_ATTEMPTS", "2")
)

# OpenRouter Configuration
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-5").strip()
OPENROUTER_BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL",
    "https://openrouter.ai/api/v1/chat/completions",
).strip()
OPENROUTER_HTTP_REFERER = os.getenv("OPENROUTER_HTTP_REFERER", "").strip()
OPENROUTER_X_TITLE = os.getenv("OPENROUTER_X_TITLE", "AgroVision AI").strip()
