from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


class ChromaOfferStore:
    """Base vectorielle ChromaDB pour stocker et rechercher des offres d'emploi."""

    def __init__(
        self,
        collection_name: str = "job_offers",
        persist_directory: str | Path | None = "data/chromadb",
        embedding_model: Any | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.persist_directory = str(persist_directory) if persist_directory else None
        self._embedding_model = embedding_model

        if self.persist_directory:
            self.client = chromadb.PersistentClient(path=self.persist_directory)
        else:
            self.client = chromadb.EphemeralClient()

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _get_model(self) -> Any:
        if self._embedding_model is None:
            self._embedding_model = SentenceTransformer(DEFAULT_MODEL_NAME)
        return self._embedding_model

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._get_model().encode(texts)
        return [
            v.tolist() if hasattr(v, "tolist") else list(v)
            for v in vectors
        ]

    def add_offers(self, offers: list[dict[str, Any]]) -> int:
        """Ajoute ou met à jour une liste d'offres dans ChromaDB."""
        if not offers:
            return 0

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for offer in offers:
            offer_id = str(offer.get("id", "")).strip()
            text = str(offer.get("text", "")).strip()
            if not offer_id or not text:
                raise ValueError("Chaque offre doit contenir 'id' et 'text' non vides.")

            ids.append(offer_id)
            documents.append(text)
            metadatas.append(dict(offer.get("metadata") or {}))

        embeddings = self._embed(documents)

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(ids)

    def search(
        self,
        query: str,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Recherche les top_k offres les plus proches sémantiquement de la requête."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("La requête de recherche ne peut pas être vide.")
        if top_k <= 0:
            raise ValueError("top_k doit être strictement positif.")

        total = self.collection.count()
        if total == 0:
            return []

        n_results = min(top_k, total)
        query_embedding = self._embed([query])[0]

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        raw = self.collection.query(**query_kwargs)

        ids = raw.get("ids", [[]])[0]
        documents = raw.get("documents", [[]])[0]
        metadatas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        results: list[dict[str, Any]] = []
        for offer_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
            results.append(
                {
                    "id": offer_id,
                    "text": doc,
                    "metadata": meta or {},
                    "distance": float(dist),
                    "score": round(1.0 - float(dist), 4),
                }
            )
        return results

    def count(self) -> int:
        """Retourne le nombre d'offres stockées dans la collection."""
        return self.collection.count()
