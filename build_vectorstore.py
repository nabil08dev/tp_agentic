# build_vectorstore.py
import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from core.config import PERSIST_DIRECTORY, COLLECTION_NAME, EMBEDDING_MODEL

# 1. Base documentaire (Domaine: Intelligence Artificielle)
SAMPLE_KNOWLEDGE_BASE = [
    Document(
        page_content="""Le Retrieval-Augmented Generation (RAG) est une architecture qui connecte un grand modèle de langage (LLM) à une base de données externe. Au lieu de se fier uniquement à ses poids pré-entraînés, le modèle interroge d'abord un index vectoriel pour récupérer des contextes pertinents avant de générer une réponse exacte.""",
        metadata={"source": "AI_Encyclopedia_Vol1", "topic": "RAG"}
    ),
    Document(
        page_content="""LangGraph est une bibliothèque construite au-dessus de LangChain qui permet de développer des applications avec état (stateful) sous forme de graphes circulaires. Contrairement aux chaînes linéaires classiques, LangGraph autorise les boucles de rétroaction, essentielles pour les agents autonomes qui corrigent leurs propres erreurs.""",
        metadata={"source": "AI_Encyclopedia_Vol1", "topic": "LangGraph"}
    ),
    Document(
        page_content="""Un Agentic RAG dépasse le RAG classique en intégrant un agent capable de raisonnement et de planification. Si un document récupéré n'est pas pertinent, l'agent peut décider de réécrire la requête utilisateur ou d'interroger un autre outil, au lieu de générer une hallucination.""",
        metadata={"source": "AI_Encyclopedia_Vol1", "topic": "Agentic_RAG"}
    )
]

def build_db():
    print("⏳ Démarrage du prétraitement documentaire...")
    
    # 2. Découpage en chunks (Chunking)
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split_documents(SAMPLE_KNOWLEDGE_BASE)
    print(f"✂️  Documents découpés en {len(chunks)} chunks vectorisables.")

    # 3. Vectorisation via HuggingFace (Local & gratuit)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)  
    # 4. Stockage persistant dans ChromaDB
    print("📦 Vectorisation et création de la base ChromaDB...")
    os.makedirs(PERSIST_DIRECTORY, exist_ok=True)
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIRECTORY
    )
    print("✅ Base vectorielle construite avec succès dans './data/chroma_db'!")

if __name__ == "__main__":
    build_db()