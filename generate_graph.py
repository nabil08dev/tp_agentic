# generate_graph.py
from core.graph import agent_app

def save_graph():
    # Génère l'image du graphe
    img = agent_app.get_graph().draw_mermaid_png()
    with open("graph.png", "wb") as f:
        f.write(img)
    print("✅ Le fichier graph.png a été généré avec succès !")

if __name__ == "__main__":
    save_graph()