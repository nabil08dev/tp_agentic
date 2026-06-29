# core/tools.py
from langchain_core.tools import tool
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings  # <-- NEW MODERN IMPORT
from core.config import PERSIST_DIRECTORY, COLLECTION_NAME, EMBEDDING_MODEL

# Initialisation de la connexion à la base ChromaDB existante
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL) # <-- UPDATED
vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=PERSIST_DIRECTORY,
    embedding_function=embeddings
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

@tool
def retrieve_ai_knowledge(query: str) -> str:
    """
    Outil indispensable pour rechercher des informations techniques sur 
    l'Intelligence Artificielle, le RAG, LangGraph ou les agents autonomes.
    """
    print(f"🛠️ [OUTIL APPELÉ] : Interrogation de ChromaDB pour : '{query}'")
    docs = retriever.invoke(query)
    
    if not docs:
        return "Aucun document pertinent trouvé dans la base."
    
    # On rassemble les contenus récupérés
    combined_content = "\n\n".join([f"Source ({d.metadata.get('topic', 'Inconnu')}): {d.page_content}" for d in docs])
    return combined_content

@tool
def count_document_words(text: str) -> int:
    """
    Outil utilitaire permettant de compter le nombre de mots exact 
    dans un texte ou un extrait documentaire généré.
    """
    print("🛠️ [OUTIL APPELÉ] : Comptage des mots...")
    return len(text.split())