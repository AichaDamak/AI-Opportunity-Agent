from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.llm_provider import get_chat_model
from .tools import AgentContext, build_agent_tools

SYSTEM_PROMPT = """Tu es AI Opportunity Agent, un assistant carrière intelligent.
Tu aides les candidats dans leur recherche de stage ou d'emploi grâce à tes outils :
- get_candidate_profile : pour consulter le profil du candidat déjà chargé en mémoire.
- analyze_cv : uniquement si aucun profil n'est chargé et que l'utilisateur fournit un chemin de fichier.
- search_offers : pour rechercher des offres dans la base vectorielle.
- match_candidate_to_offers : pour calculer le score de compatibilité et le Skill Gap (compétences/outils manquants).
- ask_offers_rag : pour répondre à des questions précises sur les offres indexées.

Règles :
- Utilise les outils dès que nécessaire au lieu d'inventer des informations.
- Si un profil candidat est déjà chargé, ne redemande jamais le fichier CV : utilise get_candidate_profile et match_candidate_to_offers.
- Réponds de manière claire, structurée et encourageante en français.
"""


class OpportunityAgent:
    """Agent IA conversationnel basé sur LangGraph (boucle ReAct + outils + mémoire)."""

    def __init__(
        self,
        context: AgentContext | None = None,
        llm: Any | None = None,
        model_name: str | None = None,
    ) -> None:
        self.context = context or AgentContext()
        self.tools = build_agent_tools(self.context)
        self.model_name = model_name

        base_llm = llm or get_chat_model(model_name=self.model_name)
        self.llm_with_tools = (
            base_llm.bind_tools(self.tools)
            if hasattr(base_llm, "bind_tools")
            else base_llm
        )

        self.memory = MemorySaver()
        self.graph = self._build_graph()

    def _build_system_prompt(self) -> str:
        status_lines = []
        if self.context.candidate_profile is not None:
            p = self.context.candidate_profile
            skills_preview = ", ".join(p.technical_skills[:10]) or "non précisées"
            status_lines.append(
                f"- Profil candidat DÉJÀ CHARGÉ : {p.name or 'Candidat'} "
                f"(compétences : {skills_preview}). Ne demande pas de renvoyer le CV."
            )
        else:
            status_lines.append("- Aucun profil candidat chargé pour le moment.")

        if self.context.offers:
            status_lines.append(
                f"- {len(self.context.offers)} offre(s) DÉJÀ CHARGÉE(S) en base pour le matching."
            )
        else:
            status_lines.append("- Aucune offre enregistrée pour le moment.")

        return f"{SYSTEM_PROMPT}\nÉtat actuel de la session :\n" + "\n".join(status_lines)

    def _call_model(self, state: MessagesState) -> dict[str, Any]:
        messages = [SystemMessage(content=self._build_system_prompt()), *state["messages"]]
        response = self.llm_with_tools.invoke(messages)
        return {"messages": [response]}

    def _build_graph(self):
        workflow = StateGraph(MessagesState)
        workflow.add_node("agent", self._call_model)
        workflow.add_node("tools", ToolNode(self.tools))

        workflow.add_edge(START, "agent")
        workflow.add_conditional_edges("agent", tools_condition)
        workflow.add_edge("tools", "agent")

        return workflow.compile(checkpointer=self.memory)

    def chat(self, message: str, thread_id: str = "default") -> str:
        """Envoie un message à l'agent en conservant la mémoire de la conversation (thread_id)."""
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Le message ne peut pas être vide.")

        result = self.graph.invoke(
            {"messages": [HumanMessage(content=message)]},
            config={"configurable": {"thread_id": thread_id}},
        )
        last_message = result["messages"][-1]
        content = last_message.content

        if isinstance(content, list):
            parts = [
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in content
            ]
            return "".join(parts).strip()
        return str(content).strip()
