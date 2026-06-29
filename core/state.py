# core/state.py
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    """
    Le 'State' central partagé entre tous les nœuds du graphe LangGraph.
    La fonction 'add_messages' gère automatiquement la mémoire de la conversation.
    """
    messages: Annotated[list, add_messages]  # Historique avec gestion automatique de la mémoire
    retry_count: int                         # Sécurité pour éviter les boucles infinies