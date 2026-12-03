"""RAG service using the existing ChromaDB vector store."""

from __future__ import annotations

import os
from typing import Any

try:
    import chromadb
except ImportError:  # pragma: no cover - optional at runtime
    chromadb = None


VECTOR_DB = "vector_db"
COLLECTION_NAME = "agricultural_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Canonical crop aliases to map query input terms to normalized knowledge base labels
CROP_ALIASES: dict[str, str] = {
    "maize": "corn",
    "tapioca": "cassava",
    "chilli": "chili",
    "capsicum": "chili",
    "bellpepper": "chili",
    "pepper bell": "chili",
}


def normalize_crop_name(crop: str | None) -> str | None:
    """Normalize crop name to canonical lowercase knowledge base representation."""
    if not crop:
        return None
    cleaned = crop.strip().lower()
    return CROP_ALIASES.get(cleaned, cleaned)


class RAGService:
    """Retrieve agricultural knowledge chunks for a generated query.

    GPU-aware: the embedding model is the shared singleton from
    embeddings.create_embedding so both ingestion and retrieval reuse the
    same in-memory (VRAM) copy. Device selection comes from centralized config.
    """

    def __init__(self) -> None:
        self.client = None
        self.collection = None
        self.embedding_model = None
        self._embedding_device: str | None = None
        self.available = False
        self._initialize()

    def _initialize(self) -> None:
        if chromadb is None:
            return
        if not os.path.isdir(VECTOR_DB):
            return
        try:
            from config import DEFAULT_EMBEDDING_DEVICE

            self.client = chromadb.PersistentClient(path=VECTOR_DB)
            self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)
            if self.collection.count() == 0:
                self.available = False
                return
            # Use the shared singleton embedding model — no duplicate load.
            from embeddings.create_embedding import get_embedding_model

            self._embedding_device = DEFAULT_EMBEDDING_DEVICE
            self.embedding_model = get_embedding_model(
                requested_device=self._embedding_device,
                model_name=EMBEDDING_MODEL,
            )
            self.available = True
        except Exception:
            self.available = False

    def refresh(self) -> bool:
        """Re-check collection availability and reload embedding model if new data was added."""
        self._initialize()
        return self.available

    def retrieve(self, query: str, crop: str | None = None, n_results: int = 4) -> dict[str, Any]:
        # If not initially available, attempt refresh in case ingestion was just completed
        if not self.available:
            self.refresh()

        if not self.available or self.collection is None or self.embedding_model is None:
            return {
                "success": False,
                "message": (
                    "Vector database is empty or unavailable. "
                    "Run embeddings/create_embedding.py to index knowledge base PDFs."
                ),
                "chunks": [],
            }

        from embeddings.create_embedding import encode_texts

        # Single query — encode with explicit device on the shared singleton.
        # normalize_embeddings=False keeps output numerically identical to
        # previous encode() call semantics (no change to retrieval results).
        embedding = encode_texts(
            [query],
            requested_device=self._embedding_device,
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=False,
        )[0].tolist()
        canonical_crop = normalize_crop_name(crop)
        where_filter = {"crop": canonical_crop} if canonical_crop else None

        results = None
        if where_filter:
            try:
                filtered_results = self.collection.query(
                    query_embeddings=[embedding],
                    n_results=n_results,
                    where=where_filter,
                )
                # Check if filtered results returned any documents
                if filtered_results.get("documents", [[]])[0]:
                    results = filtered_results
            except Exception:
                pass

        # Fallback to general semantic retrieval if crop filter yields no results or was None
        if results is None:
            results = self.collection.query(
                query_embeddings=[embedding],
                n_results=n_results,
            )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]

        chunks = []
        for chunk_id, doc, meta, distance in zip(ids, documents, metadatas, distances):
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": doc,
                    "metadata": meta,
                    "distance": distance,
                }
            )

        return {
            "success": True,
            "query": query,
            "crop_filter": canonical_crop,
            "chunks": chunks,
            "chunk_count": len(chunks),
        }


_rag_service: RAGService | None = None


def get_rag_service() -> RAGService:
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service
