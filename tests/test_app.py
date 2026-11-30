import asyncio
import uuid

import httpx
from langchain_core.messages import AIMessage

from src.agent import AgentContext, OpportunityAgent
from src.app import AppDatabase, create_app
from src.matching import IntelligentMatcher, JobOffer
from src.profile_analysis.candidate_schema import CandidateProfile
from src.rag import RAGPipeline
from src.vectordb import ChromaOfferStore


class FakeEmbeddingModel:
    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            t = text.lower()
            vec = [
                1.0 if any(k in t for k in ("python", "ia", "machine learning", "docker")) else 0.0,
                1.0 if any(k in t for k in ("react", "web", "frontend")) else 0.0,
            ]
            if sum(vec) == 0.0:
                vec = [0.1, 0.1]
            vectors.append(vec)
        return vectors


class FakeAgentLLM:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return AIMessage(content="Voici mon conseil : mise sur Python et apprends Docker.")


def _build_app(tmp_path):
    db = AppDatabase(db_path=tmp_path / "test_app.db")
    store = ChromaOfferStore(
        collection_name=f"test_app_{uuid.uuid4().hex}",
        persist_directory=None,
        embedding_model=FakeEmbeddingModel(),
    )
    rag = RAGPipeline(vector_store=store)
    matcher = IntelligentMatcher(embedding_model=FakeEmbeddingModel())
    ctx = AgentContext(vector_store=store, rag_pipeline=rag, matcher=matcher)
    agent = OpportunityAgent(context=ctx, llm=FakeAgentLLM())

    app = create_app(
        db=db,
        vector_store=store,
        rag_pipeline=rag,
        matcher=matcher,
        agent=agent,
        cv_extractor=lambda path: CandidateProfile(
            name="Aicha",
            email="aicha@example.com",
            technical_skills=["Python", "Machine Learning"],
        ),
        offer_extractor=lambda path: JobOffer(
            id="offer-uploaded-1",
            title="Stage Data Science",
            company="DataCorp",
            contract_type="Stage",
            description="Analyse de données et Python.",
            required_skills=["Python", "SQL"],
        ),
        catalog_extractor=lambda path: [
            JobOffer(
                id="cat-1",
                title="PFE Deep Learning",
                company="AI Lab",
                contract_type="PFE",
                description="Machine Learning et Python.",
                required_skills=["Python", "Machine Learning"],
            ),
            JobOffer(
                id="cat-2",
                title="PFE Frontend React",
                company="WebLab",
                contract_type="PFE",
                description="Interface React.",
                required_skills=["React"],
            ),
        ],
    )
    return app, db


def _request(app, method: str, url: str, **kwargs) -> httpx.Response:
    async def _call():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, url, **kwargs)

    return asyncio.run(_call())


def test_health_and_empty_profile(tmp_path):
    app, _ = _build_app(tmp_path)

    resp = _request(app, "GET", "/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

    assert _request(app, "GET", "/profile").status_code == 404
    assert _request(app, "POST", "/match", json={"top_k": 3}).status_code == 404


def test_offers_cv_upload_and_matching_flow(tmp_path):
    app, _ = _build_app(tmp_path)

    offer_ai = {
        "id": "offer-ai",
        "title": "Stage IA",
        "company": "AI Labs",
        "description": "Stage Machine Learning Python et Docker.",
        "required_skills": ["Python", "Machine Learning", "Docker"],
    }
    offer_web = {
        "id": "offer-web",
        "title": "Stage Web",
        "company": "WebCorp",
        "description": "Frontend React.",
        "required_skills": ["React"],
    }

    assert _request(app, "POST", "/offers", json=offer_ai).status_code == 200
    assert _request(app, "POST", "/offers", json=offer_web).status_code == 200
    assert len(_request(app, "GET", "/offers").json()) == 2

    bad_resp = _request(
        app,
        "POST",
        "/cv/upload",
        files={"file": ("cv.exe", b"binary", "application/octet-stream")},
    )
    assert bad_resp.status_code == 400

    ok_resp = _request(
        app,
        "POST",
        "/cv/upload",
        files={"file": ("cv.txt", b"Candidate Aicha Python ML", "text/plain")},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["name"] == "Aicha"

    profile_resp = _request(app, "GET", "/profile")
    assert profile_resp.status_code == 200
    assert profile_resp.json()["email"] == "aicha@example.com"

    match_resp = _request(app, "POST", "/match", json={"top_k": 2, "use_llm": False})
    assert match_resp.status_code == 200
    results = match_resp.json()
    assert len(results) == 2
    assert results[0]["offer_id"] == "offer-ai"
    assert results[0]["missing_skills"] == ["Docker"]


def test_chat_endpoint_persists_history_in_sqlite(tmp_path):
    app, db = _build_app(tmp_path)

    resp = _request(
        app,
        "POST",
        "/chat",
        json={"message": "Que dois-je apprendre ?", "thread_id": "conv-1"},
    )
    assert resp.status_code == 200
    assert "Docker" in resp.json()["reply"]

    history = db.get_messages("conv-1")
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"


def test_database_upsert_offer(tmp_path):
    db = AppDatabase(db_path=tmp_path / "db.sqlite")
    db.upsert_offer(JobOffer(id="o1", title="V1", required_skills=["Python"]))
    db.upsert_offer(JobOffer(id="o1", title="V2", required_skills=["Python", "SQL"]))

    offers = db.list_offers()
    assert len(offers) == 1
    assert offers[0].title == "V2"
    assert offers[0].required_skills == ["Python", "SQL"]


def test_offer_file_upload_and_validation(tmp_path):
    app, _ = _build_app(tmp_path)

    bad_ext = _request(
        app,
        "POST",
        "/offers/upload",
        files={"file": ("offre.exe", b"binary", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    empty_file = _request(
        app,
        "POST",
        "/offers/upload",
        files={"file": ("offre.txt", b"", "text/plain")},
    )
    assert empty_file.status_code == 400

    ok_resp = _request(
        app,
        "POST",
        "/offers/upload",
        files={"file": ("offre.txt", b"Stage Data Science Python SQL", "text/plain")},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["id"] == "offer-uploaded-1"
    assert ok_resp.json()["title"] == "Stage Data Science"

    offers_list = _request(app, "GET", "/offers").json()
    assert len(offers_list) == 1
    assert offers_list[0]["company"] == "DataCorp"


def test_catalog_upload_ranks_best_subjects_for_candidate(tmp_path):
    app, _ = _build_app(tmp_path)

    # 1. Enregistrer un CV candidat (Python & Machine Learning)
    cv_resp = _request(
        app,
        "POST",
        "/cv/upload",
        files={"file": ("cv.txt", b"Aicha Python ML", "text/plain")},
    )
    assert cv_resp.status_code == 200

    # 2. Importer un catalogue de sujets
    cat_resp = _request(
        app,
        "POST",
        "/offers/upload-catalog?top_k=1",
        files={"file": ("catalogue_pfe.txt", b"Catalogue PFE 2026", "text/plain")},
    )
    assert cat_resp.status_code == 200
    data = cat_resp.json()
    assert data["total_extracted"] == 2
    assert len(data["offers"]) == 2
    assert len(data["top_matches"]) == 1
    assert data["top_matches"][0]["offer_id"] == "cat-1"
    assert len(_request(app, "GET", "/offers").json()) == 2
