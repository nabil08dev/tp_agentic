# Agentic RAG System - Master IIBDCC

Ce projet implémente un système de **Retrieval-Augmented Generation (RAG) agentique** autonome, développé dans le cadre de l'évaluation finale du module "IA Agentique" du Master IIBDCC.

Le système utilise **LangGraph** pour orchestrer une boucle de raisonnement autonome (ReAct), permettant à l'agent de décider dynamiquement de l'utilisation d'outils pour répondre à des questions complexes.

---

## 🛠️ Prérequis
- Python 3.12+
- [uv](https://github.com/astral-sh/uv) (Gestionnaire de paquets haute performance)
- Ollama (pour l'exécution locale du LLM)

## 🚀 Installation

1. **Cloner le dépôt :**
   ```bash
   git clone <votre-lien-github>
   cd projet_rag_agentique

   Installation des dépendances :
Le projet utilise uv pour garantir une résolution rapide et sécurisée des dépendances.

Bash
uv sync
Configuration du modèle :
Assurez-vous qu'Ollama est en cours d'exécution et que le modèle configuré dans core/config.py est disponible :

Bash
ollama pull llama3.2 # Ou le modèle utilisé dans votre config
📂 Structure du Projet
core/ : Cœur de l'architecture (Graphe, État, LLM, Outils).

benchmarks/ : Suite de tests pour l'évaluation (10 questions simples, 10 complexes).

data/ : Stockage de la base vectorielle (ChromaDB).

build_vectorstore.py : Script d'ingestion et de vectorisation des documents.

main.py : Point d'entrée pour l'interaction utilisateur.

⚙️ Utilisation
Construction de la base documentaire :

Bash
uv run build_vectorstore.py
Lancement de l'agent :

Bash
uv run main.py
Lancement de l'évaluation (Benchmarks) :

Bash
uv run -m benchmarks.test_suite
📊 Évaluation
Conformément au protocole, le système a été évalué sur 20 questions (10 simples / 10 complexes). Les métriques de temps de réponse, de pertinence et de raisonnement sont loggées automatiquement lors de l'exécution du benchmark.

👤 Auteur
Projet individuel réalisé dans le cadre du Master IIBDCC.


***

### Quelques conseils pour finaliser :
* **GitHub :** Si vous n'avez pas encore créé votre dépôt, faites-le, puis initialisez Git avec `git init`, ajoutez vos fichiers, et poussez sur GitHub.
* **Personnalisation :** Si vous avez changé le nom de votre modèle LLM (ex: `llama3.1` ou `llama3.2`), vérifiez que la commande `ollama pull` dans le `README` correspond bien à votre `core/config.py`. 
* **Visualisation :** N'oubliez pas d'inclure votre `graph.png` dans votre dépôt GitHub, les professeurs apprécient de voir le graphe directement dans le repo sans avoir à lancer le code.

Vous êtes prêt pour la soumission ! Avez-vous besoin d'aide pour pousser ce code sur GitHub ?