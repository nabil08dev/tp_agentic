# core/config.py

# LLM Settings (Ollama)
MODEL_NAME = "llama3.2:3b"  # Or "llama3.2:3b" depending on your local Ollama pull
TEMPERATURE = 0.0        # 0.0 ensures factual, deterministic reasoning

# Vector Database Settings
PERSIST_DIRECTORY = "./data/chroma_db"
COLLECTION_NAME = "knowledge_base"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"