from types import SimpleNamespace
import uuid
import pytest
from google.genai import errors

from src.rag import RAGPipeline, chunk_text
from src.vectordb import ChromaOfferStore


class FakeEmbeddingModel:
    """Modèle d'embeddings déterministe pour tester le RAG en local."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            t = text.lower()
            vec = [
                1.0 if any(k in t for k in ("python", "ia", "machine learning", "docker")) else 0.0,
                1.0 if any(k in t for k in ("web", "react", "frontend")) else 0.0,
                1.0 if any(k in t for k in ("data", "sql")) else 0.0,
            ]
            if sum(vec) == 0.0:
                vec = [0.1, 0.1, 0.1]
            vectors.append(vec)
        return vectors


class FakeLLMClient:
    """Client Gemini simulé pour tester la génération RAG sans appel réseau."""

    def __init__(self, response_text: str = "L'offre AI Labs demande Python et Docker."):
        self.last_prompt = ""
        self.models = SimpleNamespace(generate_content=self._generate_content)
        self._response_text = response_text

    def _generate_content(self, model: str, contents: str):
        self.last_prompt = contents
        return SimpleNamespace(text=self._response_text)


# --- Tests du Chunker ---

def test_chunk_text_short_text():
    chunks = chunk_text("Offre Python IA", chunk_size=100, overlap=20)
    assert chunks == ["Offre Python IA"]


def test_chunk_text_with_overlap():
    text = "A" * 50 + "B" * 50 + "C" * 50
    chunks = chunk_text(text, chunk_size=60, overlap=10)

    assert len(chunks) == 3
    # Vérifier le chevauchement de 10 caractères entre chunks consécutifs
    assert chunks[0][-10:] == chunks[1][:10]
    assert chunks[1][-10:] == chunks[2][:10]


def test_chunk_text_empty_and_validation():
    assert chunk_text("   ") == []
    with pytest.raises(TypeError):
        chunk_text(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=10)


# --- Tests du Pipeline RAG ---

def _build_pipeline(llm_client=None, chunk_size=120, overlap=20):
    store = ChromaOfferStore(
        collection_name=f"test_rag_{uuid.uuid4().hex}",
        persist_directory=None,
        embedding_model=FakeEmbeddingModel(),
    )
    return RAGPipeline(
        vector_store=store,
        llm_client=llm_client or FakeLLMClient(),
        chunk_size=chunk_size,
        overlap=overlap,
    )


def test_index_and_retrieve_hybrid_reranking():
    pipeline = _build_pipeline(chunk_size=80, overlap=10)

    offers = [
        {
            "id": "offer-ai",
            "text": (
                "Stage en Intelligence Artificielle chez AI Labs. "
                "Compétences requises : Python, Machine Learning, Docker et FastAPI. "
                "Durée : 4 à 6 mois à Tunis."
            ),
            "metadata": {"company": "AI Labs", "contract": "stage"},
        },
        {
            "id": "offer-web",
            "text": "Développeur Frontend React et TypeScript chez WebCorp.",
            "metadata": {"company": "WebCorp", "contract": "cdi"},
        },
    ]

    total_chunks = pipeline.index_offers(offers)
    assert total_chunks >= 2

    results = pipeline.retrieve("Python Docker", top_k=2)
    assert len(results) == 2
    assert results[0]["metadata"]["offer_id"] == "offer-ai"
    assert "hybrid_score" in results[0]
    assert "keyword_score" in results[0]


def test_ask_full_rag_pipeline_with_candidate_context():
    fake_llm = FakeLLMClient("Tu corresponds bien à l'offre AI Labs grâce à Python et Docker.")
    pipeline = _build_pipeline(llm_client=fake_llm)

    pipeline.index_offers([
        {
            "id": "offer-ai",
            "text": "Stage IA chez AI Labs : Python, Docker, Machine Learning.",
            "metadata": {"company": "AI Labs"},
        }
    ])

    result = pipeline.ask(
        question="Est-ce que cette offre demande Python et Docker ?",
        top_k=1,
        candidate_context="Compétences candidat : Python, Docker, Flask",
    )

    assert "AI Labs" in result["answer"]
    assert len(result["sources"]) == 1
    assert "AI Labs" in fake_llm.last_prompt
    assert "Compétences candidat" in fake_llm.last_prompt


def test_ask_when_database_is_empty():
    pipeline = _build_pipeline()
    result = pipeline.ask("Quelles offres demandent Python ?")

    assert "Aucune offre pertinente" in result["answer"]
    assert result["sources"] == []


def test_generate_answer_handles_quota_429():
    def raise_429(model: str, contents: str):
        raise errors.ClientError(429, {"error": {"message": "Quota exceeded"}})

    broken_llm = SimpleNamespace(models=SimpleNamespace(generate_content=raise_429))
    pipeline = _build_pipeline(llm_client=broken_llm)
    pipeline.index_offers([
        {"id": "o1", "text": "Stage Python IA", "metadata": {"company": "AI Labs"}}
    ])

    with pytest.raises(RuntimeError, match="Quota Gemini dépassé"):
        pipeline.ask("Offres Python ?")
