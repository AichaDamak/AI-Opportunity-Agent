import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .tools import AgentContext, build_agent_tools

DEFAULT_AGENT_MODEL = "gemini-3.5-flash"

SYSTEM_PROMPT = """Tu es AI Opportunity Agent, un assistant carrière intelligent.
Tu aides les candidats dans leur recherche de stage ou d'emploi grâce à tes outils :
- analyze_cv : pour extraire le profil d'un CV à partir de son chemin.
- search_offers : pour rechercher des offres dans la base vectorielle.
- match_candidate_to_offers : pour calculer le score de compatibilité et le Skill Gap.
- ask_offers_rag : pour répondre à des questions précises sur les offres indexées.

Règles :
- Utilise les outils dès que nécessaire au lieu d'inventer des informations.
- Réponds de manière claire, structurée et encourageante en français.
"""


class OpportunityAgent:
    """Agent IA conversationnel basé sur LangGraph (boucle ReAct + outils + mémoire)."""

    def __init__(
        self,
        context: AgentContext | None = None,
        llm: Any | None = None,
        model_name: str = DEFAULT_AGENT_MODEL,
    ) -> None:
        self.context = context or AgentContext()
        self.tools = build_agent_tools(self.context)
        self.model_name = model_name

        base_llm = llm or self._build_gemini_llm()
        self.llm_with_tools = (
            base_llm.bind_tools(self.tools)
            if hasattr(base_llm, "bind_tools")
            else base_llm
        )

        self.memory = MemorySaver()
        self.graph = self._build_graph()

    def _build_gemini_llm(self) -> ChatGoogleGenerativeAI:
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Clé API Gemini introuvable.")
        return ChatGoogleGenerativeAI(
            model=self.model_name,
            google_api_key=api_key,
        )

    def _call_model(self, state: MessagesState) -> dict[str, Any]:
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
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
