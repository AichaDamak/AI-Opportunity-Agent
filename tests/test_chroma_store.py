import pytest
from src.vectordb.chroma_store import ChromaOfferStore


class FakeEmbeddingModel:
    """Modèle d'embeddings déterministe pour tester ChromaDB rapidement en local."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            t = text.lower()
            vec = [
                1.0 if any(k in t for k in ("python", "ia", "machine learning")) else 0.0,
                1.0 if any(k in t for k in ("web", "react", "django", "frontend")) else 0.0,
                1.0 if any(k in t for k in ("data", "sql", "analytics")) else 0.0,
            ]
            if sum(vec) == 0.0:
                vec = [0.1, 0.1, 0.1]
            vectors.append(vec)
        return vectors


SAMPLE_OFFERS = [
    {
        "id": "offer-1",
        "text": "Stage en Intelligence Artificielle et Machine Learning avec Python.",
        "metadata": {"company": "AI Labs", "contract": "stage", "location": "Tunis"},
    },
    {
        "id": "offer-2",
        "text": "Développeur Web Frontend avec React et TypeScript.",
        "metadata": {"company": "WebCorp", "contract": "cdi", "location": "Paris"},
    },
    {
        "id": "offer-3",
        "text": "Stage Data Analytics avec SQL et visualisation.",
        "metadata": {"company": "DataFlow", "contract": "stage", "location": "Remote"},
    },
]


def test_add_offers_and_count():
    store = ChromaOfferStore(
        collection_name="test_add",
        persist_directory=None,
        embedding_model=FakeEmbeddingModel(),
    )

    added = store.add_offers(SAMPLE_OFFERS)
    assert added == 3
    assert store.count() == 3


def test_upsert_does_not_duplicate():
    store = ChromaOfferStore(
        collection_name="test_upsert",
        persist_directory=None,
        embedding_model=FakeEmbeddingModel(),
    )

    store.add_offers(SAMPLE_OFFERS)
    store.add_offers([
        {
            "id": "offer-1",
            "text": "Stage avancé en Machine Learning et Python.",
            "metadata": {"company": "AI Labs", "contract": "stage", "location": "Tunis"},
        }
    ])

    assert store.count() == 3


def test_search_top_k_ranking():
    store = ChromaOfferStore(
        collection_name="test_search",
        persist_directory=None,
        embedding_model=FakeEmbeddingModel(),
    )
    store.add_offers(SAMPLE_OFFERS)

    results = store.search("Je cherche un stage en Python et Machine Learning", top_k=2)

    assert len(results) == 2
    assert results[0]["id"] == "offer-1"
    assert results[0]["metadata"]["company"] == "AI Labs"
    assert results[0]["score"] >= results[1]["score"]


def test_search_with_metadata_filter():
    store = ChromaOfferStore(
        collection_name="test_filter",
        persist_directory=None,
        embedding_model=FakeEmbeddingModel(),
    )
    store.add_offers(SAMPLE_OFFERS)

    results = store.search(
        "Développeur web ou data",
        top_k=5,
        where={"contract": "stage"},
    )

    assert len(results) == 2
    assert all(r["metadata"]["contract"] == "stage" for r in results)


def test_persistence_on_disk(tmp_path):
    db_dir = tmp_path / "chroma_db"
    fake_model = FakeEmbeddingModel()

    store1 = ChromaOfferStore(
        collection_name="persistent_offers",
        persist_directory=db_dir,
        embedding_model=fake_model,
    )
    store1.add_offers(SAMPLE_OFFERS)
    assert store1.count() == 3

    store2 = ChromaOfferStore(
        collection_name="persistent_offers",
        persist_directory=db_dir,
        embedding_model=fake_model,
    )
    assert store2.count() == 3
    results = store2.search("Python IA", top_k=1)
    assert results[0]["id"] == "offer-1"


def test_search_empty_collection():
    store = ChromaOfferStore(
        collection_name="empty_collection",
        persist_directory=None,
        embedding_model=FakeEmbeddingModel(),
    )
    assert store.search("Python", top_k=3) == []


def test_validation_errors():
    store = ChromaOfferStore(
        collection_name="validation_errors",
        persist_directory=None,
        embedding_model=FakeEmbeddingModel(),
    )

    with pytest.raises(ValueError):
        store.add_offers([{"id": "", "text": "Offre sans id"}])

    with pytest.raises(ValueError):
        store.search("   ")

    with pytest.raises(ValueError):
        store.search("Python", top_k=0)
