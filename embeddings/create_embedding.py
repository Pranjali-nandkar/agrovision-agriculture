<<<<<<< Updated upstream
import os
import hashlib
=======
"""
Knowledge Base PDF Ingestion Pipeline for AgroVision AI.
Maintains backward compatibility while delegating to the unified ingestion engine.
"""

from __future__ import annotations

import gc
import hashlib
import threading
from pathlib import Path
from typing import Any
>>>>>>> Stashed changes

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ==========================================
# Configuration
# ==========================================

KNOWLEDGE_BASE = "data/knowledge_base"
VECTOR_DB = "vector_db"

COLLECTION_NAME = "agricultural_knowledge"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ==========================================
# Shared / Lazy Singleton Embedding Model
# ==========================================
# Prevents the duplicate-VRAM problem where ChromaSynchronizer and RAGService
# would each load their own separate copy of all-MiniLM-L6-v2 (~90MB each).
# Thread-safe lazy initialization with explicit device resolution.
_embedding_model_instance = None
_embedding_model_device: str | None = None
_embedding_model_lock = threading.Lock()


def _resolve_embedding_device(requested_device: str | None = None) -> str:
    """Resolve embedding device with safe fallbacks. Never raises."""
    from config import DEFAULT_EMBEDDING_DEVICE, is_cuda_available

    dev = (requested_device or DEFAULT_EMBEDDING_DEVICE or "").strip().lower()
    if not dev or dev == "auto":
        dev = DEFAULT_EMBEDDING_DEVICE or "cpu"
    if dev.startswith("cuda"):
        if not is_cuda_available():
            dev = "cpu"
    return dev


def get_embedding_model(
    requested_device: str | None = None,
    model_name: str = EMBEDDING_MODEL_NAME,
):
    """
    Return the shared SentenceTransformer embedding model singleton.

    Parameters
    ----------
    requested_device : optional device string override
        If not given, the centralized DEFAULT_EMBEDDING_DEVICE is used.
    model_name : override model name (should normally be the default all-MiniLM-L6-v2)

    Thread-safe. Lazy: the model is only loaded on first call.
    If a previous model exists but on the wrong device, it is unloaded and recreated
    (with a warning — this scenario should not occur in normal operation).
    """
    global _embedding_model_instance, _embedding_model_device
    target_device = _resolve_embedding_device(requested_device)

    with _embedding_model_lock:
        if (
            _embedding_model_instance is not None
            and _embedding_model_device == target_device
        ):
            return _embedding_model_instance

        # If we need a different device, unload the previous instance first
        if _embedding_model_instance is not None:
            try:
                import torch as _torch

                _embedding_model_instance.to("cpu")
            except Exception:
                pass
            del _embedding_model_instance
            _embedding_model_instance = None
            _embedding_model_device = None
            gc.collect()
            try:
                import torch as _torch
                if _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
            except Exception:
                pass

        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device=target_device)
        _embedding_model_instance = model
        _embedding_model_device = target_device
        try:
            from logging import getLogger

            getLogger("AgroVision.Embedding").info(
                "Shared embedding model loaded on device=%s (shared singleton)",
                target_device,
            )
        except Exception:
            pass
        return _embedding_model_instance


def get_embedding_device() -> str | None:
    """Return the device of the currently-loaded singleton, or None if not loaded."""
    return _embedding_model_device


def encode_texts(
    texts: list[str],
    *,
    requested_device: str | None = None,
    batch_size: int = 100,
    show_progress_bar: bool = False,
    normalize_embeddings: bool = False,
    **kwargs,
):
    """
    Encode a list of texts using the shared singleton embedding model.

    Convenience wrapper that ensures the correct device is used both for the
    model itself and for the encode() call, and safely handles CUDA OOM by
    retrying with a smaller batch size once.
    """
    model = get_embedding_model(requested_device=requested_device)
    device = _embedding_model_device or _resolve_embedding_device(requested_device)
    # ChromaDB expects float32 numpy arrays — match previous behavior exactly.
    kwargs.pop("convert_to_numpy", None)
    kwargs.pop("device", None)

    try:
        return model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=normalize_embeddings,
            convert_to_numpy=True,
            device=device,
            **kwargs,
        )
    except RuntimeError as exc:
        # Retry once with halved batch size on CUDA OOM
        msg = str(exc).lower()
        if device.startswith("cuda") and ("out of memory" in msg or "oom" in msg):
            try:
                import torch as _torch
                _torch.cuda.empty_cache()
            except Exception:
                pass
            smaller_bs = max(8, batch_size // 2)
            try:
                from logging import getLogger

                getLogger("AgroVision.Embedding").warning(
                    "Embedding CUDA OOM at bs=%d; retrying at bs=%d", batch_size, smaller_bs
                )
            except Exception:
                pass
            return model.encode(
                texts,
                batch_size=smaller_bs,
                show_progress_bar=show_progress_bar,
                normalize_embeddings=normalize_embeddings,
                convert_to_numpy=True,
                device=device,
                **kwargs,
            )
        raise


# ==========================================
# Load Embedding Model
# ==========================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded.")


# ==========================================
# Connect to ChromaDB
# ==========================================

client = chromadb.PersistentClient(
    path=VECTOR_DB
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


# ==========================================
# Extract PDF Text
# ==========================================

def extract_pdf_text(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# ==========================================
# Split Text
# ==========================================

def split_text(text):

    chunks = []

    start = 0

    while start < len(text):

        end = start + CHUNK_SIZE

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# ==========================================
# Generate Unique ID
# ==========================================

def generate_id(file_path, chunk_number):

    unique_string = f"{file_path}_{chunk_number}"

    return hashlib.md5(
        unique_string.encode()
    ).hexdigest()


# ==========================================
# Process PDFs
# ==========================================

new_chunks = []
new_metadata = []
new_ids = []


for root, dirs, files in os.walk(KNOWLEDGE_BASE):

    for file in files:

        if not file.lower().endswith(".pdf"):
            continue

        pdf_path = os.path.join(root, file)

        print(f"\nChecking: {pdf_path}")

        # Extract text
        text = extract_pdf_text(pdf_path)

        if not text.strip():

            print("No text found. Skipping.")

            continue

        # Split
        chunks = split_text(text)

        print(f"Chunks found: {len(chunks)}")


        for chunk_number, chunk in enumerate(chunks):

            chunk_id = generate_id(
                pdf_path,
                chunk_number
            )

            # Check whether chunk already exists
            existing = collection.get(
                ids=[chunk_id]
            )

            if existing["ids"]:

                continue

            # New chunk
            new_chunks.append(chunk)

            new_metadata.append({

                "source": file,

                "path": pdf_path,

                "chunk": chunk_number

            })

            new_ids.append(chunk_id)


# ==========================================
# Add New Data
# ==========================================

if not new_chunks:

    print("\nNo new documents/chunks found.")

else:

    print(
        f"\nNew chunks to add: {len(new_chunks)}"
    )

    print("\nGenerating embeddings...")

    embeddings = embedding_model.encode(
        new_chunks,
        show_progress_bar=True
    )

    print("Adding to ChromaDB...")

    collection.add(

        ids=new_ids,

        documents=new_chunks,

        embeddings=embeddings.tolist(),

        metadatas=new_metadata

    )

    print("\nNew knowledge successfully added!")


# ==========================================
# Database Statistics
# ==========================================

print("\n================================")
print("Vector Database Status")
print("================================")

print(
    f"Total stored chunks: {collection.count()}"
)

print(
    f"Database location: {VECTOR_DB}"
)