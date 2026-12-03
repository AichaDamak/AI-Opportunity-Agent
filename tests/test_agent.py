import uuid
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from src.agent import AgentContext, OpportunityAgent, build_agent_tools
from src.matching import IntelligentMatcher, JobOffer
from src.profile_analysis.candidate_schema import CandidateProfile
from src.rag import RAGPipeline
from src.vectordb import ChromaOfferStore


class FakeEmbeddingModel:
    """Modèle d'embeddings déterministe pour tester l'agent en local."""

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


class FakeToolCallingLLM:
    """LLM simulé qui suit une séquence prédéfinie de réponses (avec ou sans tool_calls)."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.recorded_histories: list[list[Any]] = []
        self.bound_tools: list[Any] = []

    def bind_tools(self, tools: list[Any]) -> "FakeToolCallingLLM":
        self.bound_tools = tools
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.recorded_histories.append(list(messages))
        if not self._responses:
            return AIMessage(content="Réponse par défaut.")
        return self._responses.pop(0)


def _sample_context() -> AgentContext:
    store = ChromaOfferStore(
        collection_name=f"test_agent_{uuid.uuid4().hex}",
        persist_directory=None,
        embedding_model=FakeEmbeddingModel(),
    )
    offers_dicts = [
        {
            "id": "offer-ai",
            "text": "Stage IA Python Machine Learning et Docker chez AI Labs.",
            "metadata": {"company": "AI Labs"},
        },
        {
            "id": "offer-web",
            "text": "Stage Web React Frontend chez WebCorp.",
            "metadata": {"company": "WebCorp"},
        },
    ]
    store.add_offers(offers_dicts)

    rag_store = ChromaOfferStore(
        collection_name=f"test_agent_rag_{uuid.uuid4().hex}",
        persist_directory=None,
        embedding_model=FakeEmbeddingModel(),
    )
    fake_rag_llm = type(
        "FakeRagLLM",
        (),
        {
            "models": type(
                "Models",
                (),
                {
                    "generate_content": lambda self, model, contents: type(
                        "Resp", (), {"text": "AI Labs demande Python et Docker."}
                    )()
                },
            )()
        },
    )()
    rag = RAGPipeline(vector_store=rag_store, llm_client=fake_rag_llm)
    rag.index_offers(offers_dicts)

    structured_offers = [
        JobOffer(
            id="offer-ai",
            title="Stage IA",
            company="AI Labs",
            description="Stage IA Python Machine Learning et Docker.",
            required_skills=["Python", "Machine Learning", "Docker"],
        ),
        JobOffer(
            id="offer-web",
            title="Stage Web",
            company="WebCorp",
            description="Stage Web React.",
            required_skills=["React"],
        ),
    ]

    return AgentContext(
        vector_store=store,
        rag_pipeline=rag,
        matcher=IntelligentMatcher(embedding_model=FakeEmbeddingModel()),
        offers=structured_offers,
        cv_extractor=lambda path: CandidateProfile(
            name="Aicha",
            technical_skills=["Python", "Machine Learning"],
        ),
    )


def test_individual_tools_execution():
    ctx = _sample_context()
    tools = {t.name: t for t in build_agent_tools(ctx)}

    # Avant d'analyser le CV, get_candidate_profile et match_candidate_to_offers préviennent proprement
    assert "Aucun profil candidat" in tools["get_candidate_profile"].invoke({})
    assert "Aucun profil candidat" in tools["match_candidate_to_offers"].invoke({})

    # Analyse du CV
    cv_out = tools["analyze_cv"].invoke({"cv_path": "fake_cv.pdf"})
    assert "Aicha" in cv_out
    assert ctx.candidate_profile is not None
    assert "Aicha" in tools["get_candidate_profile"].invoke({})

    # Recherche ChromaDB
    search_out = tools["search_offers"].invoke({"query": "Python IA", "top_k": 1})
    assert "offer-ai" in search_out

    # Matching intelligent
    match_out = tools["match_candidate_to_offers"].invoke({"top_k": 1})
    assert "AI Labs" in match_out
    assert "Docker" in match_out

    # RAG
    rag_out = tools["ask_offers_rag"].invoke({"question": "Que demande AI Labs ?"})
    assert "AI Labs" in rag_out


def test_langgraph_react_loop_multi_step():
    ctx = _sample_context()
    fake_llm = FakeToolCallingLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "analyze_cv",
                        "args": {"cv_path": "cv_aicha.pdf"},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "match_candidate_to_offers",
                        "args": {"top_k": 1},
                        "id": "call_2",
                    }
                ],
            ),
            AIMessage(
                content="Ton profil Aicha correspond à AI Labs (il te manque Docker)."
            ),
        ]
    )

    agent = OpportunityAgent(context=ctx, llm=fake_llm)
    answer = agent.chat("Analyse cv_aicha.pdf et trouve ma meilleure offre.", thread_id="t1")

    assert "AI Labs" in answer
    assert "Docker" in answer
    assert ctx.candidate_profile is not None
    assert ctx.candidate_profile.name == "Aicha"
    # Le LLM a été appelé 3 fois : tool 1 -> tool 2 -> réponse finale
    assert len(fake_llm.recorded_histories) == 3
    # Vérifie que les résultats des outils (ToolMessage) ont bien été réinjectés dans la boucle ReAct
    last_history = fake_llm.recorded_histories[-1]
    assert any(isinstance(m, ToolMessage) for m in last_history)


def test_conversational_memory_across_turns_and_threads():
    ctx = _sample_context()
    fake_llm = FakeToolCallingLLM(
        responses=[
            AIMessage(content="Bonjour Aicha, je retiens ton profil Python."),
            AIMessage(content="Pour ta question suivante, tu maîtrises déjà Python."),
            AIMessage(content="Nouvelle conversation vierge."),
        ]
    )

    agent = OpportunityAgent(context=ctx, llm=fake_llm)

    r1 = agent.chat("Je suis Aicha et je maîtrise Python.", thread_id="session-1")
    r2 = agent.chat("Quelles compétences as-tu retenues ?", thread_id="session-1")
    r3 = agent.chat("Qui suis-je ?", thread_id="session-2")

    assert "Aicha" in r1
    assert "Python" in r2
    assert "vierge" in r3

    # Au tour 2 de session-1, l'historique envoyé au LLM contient déjà le tour 1
    history_turn2 = fake_llm.recorded_histories[1]
    assert any("Je suis Aicha" in str(m.content) for m in history_turn2)

    # Dans session-2 (thread isolé), l'historique ne contient PAS les messages de session-1
    history_session2 = fake_llm.recorded_histories[2]
    assert not any("Je suis Aicha" in str(m.content) for m in history_session2)


def test_chat_empty_message_raises():
    agent = OpportunityAgent(context=_sample_context(), llm=FakeToolCallingLLM([]))
    with pytest.raises(ValueError):
        agent.chat("   ")
