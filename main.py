# main.py
from langchain_core.messages import HumanMessage
from core.graph import agent_app

def main():
    print("\n" + "="*50)
    print("🤖 Bienvenue dans l'Agentic RAG (Master IIBDCC)")
    print("Tapez 'exit' ou 'quit' pour quitter.")
    print("="*50 + "\n")

    while True:
        user_input = input("Vous : ")
        if user_input.lower() in ["exit", "quit"]:
            break
            
        print("\n" + "-"*30)
        
        # On envoie la question dans le State du graphe
        initial_state = {"messages": [HumanMessage(content=user_input)]}
        
        # Le graphe s'exécute et nous retourne le State final
        final_state = agent_app.invoke(initial_state)
        
        # On récupère le tout dernier message (la réponse finale de l'agent)
        final_answer = final_state["messages"][-1].content
        print("-" * 30)
        print(f"\n🤖 Agent : {final_answer}\n")

if __name__ == "__main__":
    main()