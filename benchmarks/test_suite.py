# benchmarks/test_suite.py
import time
from langchain_core.messages import HumanMessage
from core.graph import agent_app
from benchmarks.questions import QUESTIONS_SIMPLES, QUESTIONS_COMPLEXES

def run_evaluation_suite():
    print("="*60)
    print("🚀 DÉMARRAGE DE L'ÉVALUATION (10 Simples / 10 Complexes)")
    print("="*60)
    
    all_questions = [("SIMPLE", q) for q in QUESTIONS_SIMPLES] + [("COMPLEXE", q) for q in QUESTIONS_COMPLEXES]
    
    total_time = 0
    results_log = []

    for i, (q_type, question) in enumerate(all_questions, 1):
        print(f"\n[{i}/20] Test {q_type} : {question}")
        
        # 1. Start the stopwatch
        start_time = time.time()
        
        # 2. Invoke the Agentic Graph
        initial_state = {"messages": [HumanMessage(content=question)]}
        final_state = agent_app.invoke(initial_state)
        
        # 3. Stop the stopwatch
        end_time = time.time()
        elapsed_time = end_time - start_time
        total_time += elapsed_time
        
        # 4. Extract data for the rubric metrics
        final_answer = final_state["messages"][-1].content
        
        # Check if the agent used tools by scanning the message history
        used_tool = any(msg.type == "tool" for msg in final_state["messages"])
        doc_relevance = "Élevée (Outil invoqué)" if used_tool else "N/A (Outil ignoré)"

        print(f"⏱️ Temps de réponse : {elapsed_time:.2f} secondes")
        print(f"📄 Pertinence Docs  : {doc_relevance}")
        print(f"🤖 Réponse générée  : {final_answer[:150]}...\n")
        print("-" * 40)

    print("="*60)
    print(f"✅ ÉVALUATION TERMINÉE.")
    print(f"Temps total d'exécution : {total_time:.2f} secondes")
    print(f"Temps moyen par question : {(total_time/20):.2f} secondes")
    print("Prenez une capture d'écran de ces résultats pour votre rapport PDF !")
    print("="*60)

if __name__ == "__main__":
    run_evaluation_suite()