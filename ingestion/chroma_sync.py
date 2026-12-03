"""
Incremental ChromaDB synchronizer for AgroVision AI.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ingestion.chunker import DocumentChunk

logger = logging.getLogger("AgroVision.Ingestion.ChromaSync")

DEFAULT_VECTOR_DB = "vector_db"
DEFAULT_COLLECTION = "agricultural_knowledge"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# NOTE: actual effective batch size is now device-aware via config.get_embedding_batch_size()
# unless an explicit batch_size is passed to the constructor.
DEFAULT_BATCH_SIZE = 100


class ChromaSynchronizer:
    """Manages incremental upserts, deletions, and embeddings in ChromaDB."""

    def __init__(
        self,
        vector_db_path: str | Path = DEFAULT_VECTOR_DB,
        collection_name: str = DEFAULT_COLLECTION,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        batch_size: int | None = None,
        embedding_device: str | None = None,
    ) -> None:
        from config import get_embedding_batch_size, DEFAULT_EMBEDDING_DEVICE

        self.vector_db_path = str(vector_db_path)
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name
        # Use explicit device if provided; otherwise fall back to centralized config
        self._embedding_device = (
            embedding_device.strip().lower() if embedding_device else None
        ) or DEFAULT_EMBEDDING_DEVICE
        # Use explicit batch size if provided; otherwise pick device-appropriate default
        self.batch_size: int = int(batch_size) if batch_size is not None else int(
            get_embedding_batch_size(self._embedding_device)
        )

        self._client = None
        self._collection = None
        # NOTE: self._embedding_model now references the SHARED singleton via
        # embeddings.create_embedding.get_embedding_model() — no more duplicate load.
        self._embedding_model = None

    def _get_client(self):
        if self._client is None:
            import chromadb

            Path(self.vector_db_path).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=self.vector_db_path)
        return self._client

    def _get_collection(self):
        if self._collection is None:
            client = self._get_client()
            self._collection = client.get_or_create_collection(name=self.collection_name)
        return self._collection

    def _get_embedding_model(self):
        """Return the shared singleton embedding model on the configured device."""
        if self._embedding_model is None:
            from embeddings.create_embedding import get_embedding_model

            logger.info(
                "Obtaining shared embedding model '%s' on device=%s (batch_size=%d)...",
                self.embedding_model_name,
                self._embedding_device,
                self.batch_size,
            )
            self._embedding_model = get_embedding_model(
                requested_device=self._embedding_device,
                model_name=self.embedding_model_name,
            )
        return self._embedding_model

    def get_collection_count(self) -> int:
        """Return total records in ChromaDB collection."""
        try:
            return self._get_collection().count()
        except Exception as exc:
            logger.warning("Could not read ChromaDB count: %s", exc)
            return 0

    def delete_document_chunks(self, document_id: str | None = None, relative_path: str | None = None) -> int:
        """
        Delete all chunks belonging to a document_id or relative_path.
        Used when documents are modified or deleted from the knowledge base.
        """
        collection = self._get_collection()
        initial_count = collection.count()
        try:
            if relative_path:
                collection.delete(where={"path": relative_path})
            elif document_id:
                collection.delete(where={"document_id": document_id})
            else:
                return 0
            after_count = collection.count()
            deleted_count = initial_count - after_count
            logger.info(
                "Deleted %d ChromaDB chunks for path='%s' / doc_id='%s'",
                deleted_count,
                relative_path,
                document_id,
            )
            return deleted_count
        except Exception as exc:
            logger.warning("Error deleting ChromaDB chunks for '%s' / '%s': %s", relative_path, document_id, exc)
            return 0

    def sync_chunks(
        self,
        chunks_to_index: list[DocumentChunk],
    ) -> dict[str, Any]:
        """
        Incrementally embed and insert new chunks into ChromaDB.
        Skips chunks that already exist in the collection.
        """
        if not chunks_to_index:
            return {"inserted": 0, "skipped": 0, "total": 0}

        collection = self._get_collection()
        candidate_ids = [c.chunk_id for c in chunks_to_index]

        # 1. Query existing IDs in batches
        existing_ids = set()
        for i in range(0, len(candidate_ids), 200):
            batch_ids = candidate_ids[i : i + 200]
            try:
                records = collection.get(ids=batch_ids)
                if records and records.get("ids"):
                    existing_ids.update(records["ids"])
            except Exception as exc:
                logger.debug("Existing chunk check note: %s", exc)

        new_chunks = [c for c in chunks_to_index if c.chunk_id not in existing_ids]
        skipped_count = len(chunks_to_index) - len(new_chunks)

        if not new_chunks:
            logger.info("All %d candidate chunks are already up-to-date in ChromaDB", len(chunks_to_index))
            return {"inserted": 0, "skipped": skipped_count, "total": len(chunks_to_index)}

        # 2. Embed and insert new chunks in batches (use shared singleton with explicit device)
        from embeddings.create_embedding import encode_texts

        model = self._get_embedding_model()
        logger.info(
            "Embedding and inserting %d new chunks into ChromaDB (device=%s, bs=%d)...",
            len(new_chunks),
            self._embedding_device,
            self.batch_size,
        )

        for i in range(0, len(new_chunks), self.batch_size):
            batch = new_chunks[i : i + self.batch_size]
            batch_ids = [c.chunk_id for c in batch]
            batch_texts = [c.text for c in batch]
            batch_metadatas = [c.metadata for c in batch]

            embeddings = encode_texts(
                batch_texts,
                requested_device=self._embedding_device,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=False,
            ).tolist()

            collection.add(
                ids=batch_ids,
                documents=batch_texts,
                embeddings=embeddings,
                metadatas=batch_metadatas,
            )

        logger.info("Successfully inserted %d new chunks into ChromaDB", len(new_chunks))
        return {
            "inserted": len(new_chunks),
            "skipped": skipped_count,
            "total": len(chunks_to_index),
        }
