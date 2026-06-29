# core/graph.py
from typing import Literal
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import StateGraph, END
from core.state import AgentState
from core.llm import get_llm
from core.tools import retrieve_ai_knowledge, count_document_words

# 1. Initialisation du LLM et liaison avec les outils
llm = get_llm()
tools = [retrieve_ai_knowledge, count_document_words]
llm_with_tools = llm.bind_tools(tools)

# Prompt Système imposant le comportement "Agentic"
SYSTEM_PROMPT = SystemMessage(content="""
Tu es un agent expert en Intelligence Artificielle. 
Ton objectif est de répondre aux questions de l'utilisateur avec précision.
Règle 1 : Tu dois TOUJOURS utiliser l'outil 'retrieve_ai_knowledge' pour chercher des informations avant de répondre à une question technique.
Règle 2 : Si l'outil ne retourne rien de pertinent, modifie tes mots-clés et utilise l'outil à nouveau.
Règle 3 : Ne justifie pas tes recherches, donne directement la réponse finale une fois que tu as l'information.
""")

# ==========================================
# 2. DÉFINITION DES NŒUDS (NODES)
# ==========================================

def agent_reasoning(state: AgentState):
    """Nœud principal : L'agent réfléchit, analyse la mémoire et décide d'une action."""
    print("🧠 [NŒUD] : Agent Reasoning (Réflexion en cours...)")
    
    # On injecte le System Prompt au tout début de la mémoire si ce n'est pas déjà fait
    messages = state.get("messages", [])
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SYSTEM_PROMPT] + messages

    # Le LLM génère une réponse (soit du texte final, soit une demande d'outil)
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def execute_tools(state: AgentState):
    """Nœud d'action : Exécute l'outil demandé par le LLM et renvoie le résultat."""
    print("🛠️ [NŒUD] : Exécution des Outils")
    messages = state.get("messages", [])
    last_message = messages[-1]
    
    tool_messages = []
    # L'agent peut demander d'exécuter plusieurs outils en même temps
    for tool_call in last_message.tool_calls:
        if tool_call["name"] == "retrieve_ai_knowledge":
            result = retrieve_ai_knowledge.invoke(tool_call["args"]["query"])
        elif tool_call["name"] == "count_document_words":
            result = count_document_words.invoke(tool_call["args"]["text"])
        else:
            result = "Erreur : Outil inconnu."
            
        # On formate le résultat pour que l'agent comprenne qu'il vient d'un outil
        tool_messages.append(ToolMessage(
            content=str(result), 
            tool_call_id=tool_call["id"], 
            name=tool_call["name"]
        ))
            
    return {"messages": tool_messages}

# ==========================================
# 3. DÉFINITION DES ARÊTES (EDGES)
# ==========================================

def should_continue(state: AgentState) -> Literal["execute_tools", "__end__"]:
    """Logique de routage : Détermine la prochaine étape de l'agent."""
    messages = state.get("messages", [])
    last_message = messages[-1]
    
    # Si le LLM a généré un "tool_call", on le route vers le nœud d'outils
    if last_message.tool_calls:
        print("🔀 [ROUTAGE] : L'agent a décidé d'utiliser un outil.")
        return "execute_tools"
    
    # Sinon, cela signifie qu'il a généré sa réponse finale en texte
    print("🔀 [ROUTAGE] : L'agent a terminé, fin du cycle.")
    return "__end__"

# ==========================================
# 4. CONSTRUCTION DU GRAPHE (StateGraph)
# ==========================================

workflow = StateGraph(AgentState)

# Ajout des nœuds
workflow.add_node("agent", agent_reasoning)
workflow.add_node("execute_tools", execute_tools)

# Ajout des connexions (edges)
workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", should_continue)
workflow.add_edge("execute_tools", "agent")

# Compilation finale du graphe
agent_app = workflow.compile()