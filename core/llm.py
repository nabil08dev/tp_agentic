# core/llm.py
from langchain_ollama import ChatOllama
from core.config import MODEL_NAME, TEMPERATURE

def get_llm():
    """
    Retourne une instance du modèle de langage local via Ollama.
    La température est fixée à 0.0 pour garantir un raisonnement déterministe.
    """
    return ChatOllama(
        model=MODEL_NAME,
        temperature=TEMPERATURE
    )