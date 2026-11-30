import os
import re
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors

from src.vectordb import ChromaOfferStore
from .chunker import chunk_text

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9\+#]+", text.lower()) if len(t) >= 2}


def _keyword_overlap_score(query: str, document: str) -> float:
    query_tokens = _tokenize(query)
    if not query_tokens:
        return 0.0
    doc_tokens = _tokenize(document)
    matches = query_tokens & doc_tokens
    return len(matches) / len(query_tokens)


class RAGPipeline:
    """Pipeline RAG : Chunking -> Indexation ChromaDB -> Retrieval Hybride + Reranking -> Génération Gemini."""

    def __init__(
        self,
        vector_store: ChromaOfferStore | None = None,
        llm_client: Any | None = None,
        model_name: str = DEFAULT_GEMINI_MODEL,
        chunk_size: int = 400,
        overlap: int = 50,
    ) -> None:
        self.vector_store = vector_store or ChromaOfferStore(collection_name="rag_offers")
        self._llm_client = llm_client
        self.model_name = model_name
        self.chunk_size = chunk_size
        self.overlap = overlap

    def _get_llm_client(self) -> Any:
        if self._llm_client is None:
            load_dotenv()
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("Clé API Gemini introuvable.")
            self._llm_client = genai.Client(api_key=api_key)
        return self._llm_client

    def index_offers(self, offers: list[dict[str, Any]]) -> int:
        """Découpe les offres en chunks et les indexe dans ChromaDB."""
        if not offers:
            return 0

        chunk_records: list[dict[str, Any]] = []
        for offer in offers:
            offer_id = str(offer.get("id", "")).strip()
            text = str(offer.get("text", "")).strip()
            if not offer_id or not text:
                raise ValueError("Chaque offre doit contenir 'id' et 'text' non vides.")

            base_meta = dict(offer.get("metadata") or {})
            chunks = chunk_text(text, chunk_size=self.chunk_size, overlap=self.overlap)

            for idx, chunk in enumerate(chunks):
                meta = {**base_meta, "offer_id": offer_id, "chunk_index": idx}
                chunk_records.append(
                    {
                        "id": f"{offer_id}__chunk_{idx}",
                        "text": chunk,
                        "metadata": meta,
                    }
                )

        return self.vector_store.add_offers(chunk_records)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        candidate_k: int | None = None,
        where: dict[str, Any] | None = None,
        semantic_weight: float = 0.7,
    ) -> list[dict[str, Any]]:
        """Récupère les chunks pertinents via recherche hybride (sémantique + mots-clés) et reranking."""
        if not 0.0 <= semantic_weight <= 1.0:
            raise ValueError("semantic_weight doit être compris entre 0.0 et 1.0.")

        fetch_k = candidate_k if candidate_k is not None else max(top_k * 3, top_k)
        candidates = self.vector_store.search(query=query, top_k=fetch_k, where=where)

        if not candidates:
            return []

        reranked: list[dict[str, Any]] = []
        for item in candidates:
            kw_score = _keyword_overlap_score(query, item["text"])
            hybrid_score = (
                semantic_weight * item["score"]
                + (1.0 - semantic_weight) * kw_score
            )
            reranked.append(
                {
                    **item,
                    "keyword_score": round(kw_score, 4),
                    "hybrid_score": round(hybrid_score, 4),
                }
            )

        reranked.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return reranked[:top_k]

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
        candidate_context: str | None = None,
    ) -> str:
        """Génère une réponse avec Gemini en s'appuyant uniquement sur les chunks récupérés."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("La question ne peut pas être vide.")

        if not retrieved_chunks:
            return "Aucune offre pertinente trouvée dans la base pour répondre à cette question."

        context_blocks = []
        for i, chunk in enumerate(retrieved_chunks, start=1):
            meta = chunk.get("metadata") or {}
            offer_id = meta.get("offer_id", chunk["id"])
            company = meta.get("company", "Entreprise inconnue")
            context_blocks.append(
                f"[Source {i} | Offre: {offer_id} | Entreprise: {company}]\n{chunk['text']}"
            )
        context_text = "\n\n".join(context_blocks)

        candidate_section = (
            f"\nPROFIL DU CANDIDAT :\n{candidate_context.strip()}\n"
            if candidate_context and candidate_context.strip()
            else ""
        )

        prompt = f"""Tu es un assistant carrière spécialisé dans l'analyse d'offres d'emploi et de stage.

Réponds à la question de l'utilisateur en te basant UNIQUEMENT sur les sources fournies ci-dessous.
Si l'information n'est pas présente dans les sources, dis-le clairement sans rien inventer.
Cite les offres ou entreprises pertinentes dans ta réponse.
{candidate_section}
SOURCES :
{context_text}

QUESTION :
{question}
"""

        client = self._get_llm_client()
        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )
        except errors.ClientError as e:
            if e.code == 429:
                raise RuntimeError(
                    "Quota Gemini dépassé. Réessaie après la réinitialisation du quota."
                ) from e
            raise
        except errors.ServerError as e:
            raise RuntimeError(
                "Le serveur Gemini rencontre un problème temporaire. Réessaie plus tard."
            ) from e

        if not response.text:
            raise ValueError("Gemini n'a retourné aucun contenu.")

        return response.text.strip()

    def ask(
        self,
        question: str,
        top_k: int = 3,
        where: dict[str, Any] | None = None,
        candidate_context: str | None = None,
    ) -> dict[str, Any]:
        """Exécute le pipeline RAG complet : Retrieval + Generation."""
        sources = self.retrieve(query=question, top_k=top_k, where=where)
        answer = self.generate_answer(
            question=question,
            retrieved_chunks=sources,
            candidate_context=candidate_context,
        )
        return {"answer": answer, "sources": sources}
