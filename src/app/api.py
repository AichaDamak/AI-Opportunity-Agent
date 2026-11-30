import tempfile
from pathlib import Path
from typing import Callable, TypeVar

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from src.agent import AgentContext, OpportunityAgent
from src.matching import (
    IntelligentMatcher,
    JobOffer,
    MatchResult,
    extract_job_catalog,
    extract_job_offer,
)
from src.matching.intelligent_matcher import offer_to_text
from src.profile_analysis.candidate_schema import CandidateProfile
from src.rag import RAGPipeline
from src.vectordb import ChromaOfferStore
from .database import AppDatabase

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".png", ".jpg", ".jpeg"}
T = TypeVar("T")


class MatchRequest(BaseModel):
    top_k: int = Field(default=5, gt=0)
    use_llm: bool = False


class ChatRequest(BaseModel):
    message: str
    thread_id: str = "default"


class ChatResponse(BaseModel):
    reply: str
    thread_id: str


class CatalogUploadResponse(BaseModel):
    total_extracted: int
    offers: list[JobOffer] = Field(default_factory=list)
    top_matches: list[MatchResult] = Field(default_factory=list)


def create_app(
    db: AppDatabase | None = None,
    vector_store: ChromaOfferStore | None = None,
    rag_pipeline: RAGPipeline | None = None,
    matcher: IntelligentMatcher | None = None,
    agent: OpportunityAgent | None = None,
    cv_extractor: Callable[[str | Path], CandidateProfile] | None = None,
    offer_extractor: Callable[[str | Path], JobOffer] | None = None,
    catalog_extractor: Callable[[str | Path], list[JobOffer]] | None = None,
) -> FastAPI:
    """Crée l'application FastAPI avec injection de dépendances pour faciliter les tests."""
    app = FastAPI(
        title="AI Opportunity Agent API",
        description="API d'analyse de CV, matching intelligent, RAG et agent IA.",
        version="1.0.0",
    )

    database = db or AppDatabase()
    store = vector_store or ChromaOfferStore(collection_name="app_offers")
    rag = rag_pipeline or RAGPipeline(vector_store=store)
    offer_matcher = matcher or IntelligentMatcher()

    def _get_extractor() -> Callable[[str | Path], CandidateProfile]:
        if cv_extractor is not None:
            return cv_extractor
        from src.profile_analysis.extract_candidate_profile import (
            extract_candidate_profile,
        )
        return extract_candidate_profile

    def _get_offer_extractor() -> Callable[[str | Path], JobOffer]:
        if offer_extractor is not None:
            return offer_extractor
        return extract_job_offer

    def _get_catalog_extractor() -> Callable[[str | Path], list[JobOffer]]:
        if catalog_extractor is not None:
            return catalog_extractor
        return extract_job_catalog

    def _save_and_index_offers(offers: list[JobOffer]) -> list[JobOffer]:
        if not offers:
            return []
        payload = []
        for offer in offers:
            database.upsert_offer(offer)
            payload.append(
                {
                    "id": offer.id,
                    "text": offer_to_text(offer),
                    "metadata": {
                        "company": offer.company,
                        "location": offer.location,
                        "contract_type": offer.contract_type,
                    },
                }
            )
        rag.index_offers(payload)
        return offers

    async def _process_uploaded_file(
        file: UploadFile,
        extractor: Callable[[str], T],
    ) -> T:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Format non supporté ({suffix}). Formats acceptés : {sorted(ALLOWED_EXTENSIONS)}",
            )

        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Le fichier envoyé est vide.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        try:
            return extractor(str(tmp_path))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

    def _get_agent() -> OpportunityAgent:
        if agent is not None:
            return agent
        ctx = AgentContext(
            vector_store=store,
            rag_pipeline=rag,
            matcher=offer_matcher,
            offers=database.list_offers(),
            candidate_profile=database.get_latest_candidate(),
            cv_extractor=_get_extractor(),
        )
        return OpportunityAgent(context=ctx)

    @app.get("/health")
    def health_check() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/offers", response_model=JobOffer)
    def add_offer(offer: JobOffer) -> JobOffer:
        return _save_and_index_offers([offer])[0]

    @app.post("/offers/upload", response_model=JobOffer)
    async def upload_offer(file: UploadFile = File(...)) -> JobOffer:
        offer = await _process_uploaded_file(file, _get_offer_extractor())
        return _save_and_index_offers([offer])[0]

    @app.post("/offers/upload-catalog", response_model=CatalogUploadResponse)
    async def upload_offer_catalog(
        file: UploadFile = File(...),
        top_k: int = Query(default=5, gt=0),
        use_llm: bool = Query(default=False),
    ) -> CatalogUploadResponse:
        offers = await _process_uploaded_file(file, _get_catalog_extractor())
        _save_and_index_offers(offers)

        profile = database.get_latest_candidate()
        top_matches: list[MatchResult] = []
        if profile is not None and offers:
            top_matches = offer_matcher.rank_offers(
                profile=profile,
                offers=offers,
                top_k=min(top_k, len(offers)),
                use_llm=use_llm,
            )

        return CatalogUploadResponse(
            total_extracted=len(offers),
            offers=offers,
            top_matches=top_matches,
        )

    @app.get("/offers", response_model=list[JobOffer])
    def list_offers() -> list[JobOffer]:
        return database.list_offers()

    @app.post("/cv/upload", response_model=CandidateProfile)
    async def upload_cv(file: UploadFile = File(...)) -> CandidateProfile:
        profile = await _process_uploaded_file(file, _get_extractor())
        database.save_candidate(profile)
        return profile

    @app.get("/profile", response_model=CandidateProfile)
    def get_current_profile() -> CandidateProfile:
        profile = database.get_latest_candidate()
        if profile is None:
            raise HTTPException(status_code=404, detail="Aucun profil candidat enregistré.")
        return profile

    @app.post("/match", response_model=list[MatchResult])
    def match_offers(request: MatchRequest) -> list[MatchResult]:
        profile = database.get_latest_candidate()
        if profile is None:
            raise HTTPException(
                status_code=404,
                detail="Aucun profil candidat trouvé. Envoie d'abord un CV sur /cv/upload.",
            )
        offers = database.list_offers()
        if not offers:
            return []
        return offer_matcher.rank_offers(
            profile=profile,
            offers=offers,
            top_k=request.top_k,
            use_llm=request.use_llm,
        )

    @app.post("/chat", response_model=ChatResponse)
    def chat_with_agent(request: ChatRequest) -> ChatResponse:
        if not request.message.strip():
            raise HTTPException(status_code=400, detail="Le message ne peut pas être vide.")

        active_agent = _get_agent()
        # Synchroniser le contexte avec les dernières données en base
        active_agent.context.offers = database.list_offers()
        active_agent.context.candidate_profile = database.get_latest_candidate()

        reply = active_agent.chat(message=request.message, thread_id=request.thread_id)
        database.save_message(request.thread_id, "user", request.message)
        database.save_message(request.thread_id, "assistant", reply)
        return ChatResponse(reply=reply, thread_id=request.thread_id)

    return app

