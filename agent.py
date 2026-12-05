import csv
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from fastembed import TextEmbedding
from groq import Groq
from pypdf import PdfReader

load_dotenv()

DOSSIER_PDF = Path("data")
FICHIER_INDEX = Path("index.pkl")
MODELE_EMBEDDING = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODELE_LLM = "openai/gpt-oss-120b"

CONSIGNE = """Tu es un assistant spécialisé en comptabilité et fiscalité marocaines.
Réponds en français, UNIQUEMENT à partir des extraits fournis.
Cite toujours la source (nom du document et page) après chaque information.
Si l'information n'est pas dans les extraits, réponds exactement :
« Je ne trouve pas cette information dans les documents fournis. »
N'invente jamais d'article, de taux ou de chiffre."""


def decouper(texte, taille=450, chevauchement=100):
    texte = " ".join(texte.split())
    i = 0
    while i < len(texte):
        yield texte[i:i + taille]
        i += taille - chevauchement


def indexer():
    morceaux, sources = [], []
    for pdf in sorted(DOSSIER_PDF.glob("*.pdf")):
        print("Lecture de", pdf.name, "...")
        for num, page in enumerate(PdfReader(pdf).pages, 1):
            for m in decouper(page.extract_text() or ""):
                if len(m) > 40:
                    morceaux.append(m)
                    sources.append(f"{pdf.name}, page {num}")
    if not morceaux:
        print("Aucun texte trouvé. Vérifie que tes PDF sont dans le dossier 'data'.")
        return
    print(len(morceaux), "morceaux trouvés. Calcul de l'index (patience)...")
    vecteurs = np.array(list(TextEmbedding(MODELE_EMBEDDING).embed(morceaux)))
    vecteurs = vecteurs / np.linalg.norm(vecteurs, axis=1, keepdims=True)
    with open(FICHIER_INDEX, "wb") as f:
        pickle.dump((morceaux, sources, vecteurs), f)
    print("Terminé ! Tu peux maintenant lancer : python agent.py")


def repondre(question, donnees, embedder, groq_client, k=10):
    morceaux, sources, vecteurs = donnees
    q = np.array(list(embedder.embed([question])))[0]
    q = q / np.linalg.norm(q)
    meilleurs = np.argsort(vecteurs @ q)[::-1][:k]
    contexte = "\n\n".join(f"[{sources[i]}]\n{morceaux[i]}" for i in meilleurs)
    rep = groq_client.chat.completions.create(
        model=MODELE_LLM,
        temperature=0.1,
        messages=[
            {"role": "system", "content": CONSIGNE},
            {"role": "user", "content": f"Extraits :\n{contexte}\n\nQuestion : {question}"},
        ],
    )
    return rep.choices[0].message.content


def discussion():
    if not FICHIER_INDEX.exists():
        print("Lance d'abord : python agent.py indexer")
        return
    with open(FICHIER_INDEX, "rb") as f:
        donnees = pickle.load(f)
    embedder = TextEmbedding(MODELE_EMBEDDING)
    groq_client = Groq()
    print("Agent prêt. Pose ta question (ou tape 'q' pour quitter).")
    while True:
        question = input("\nQuestion : ").strip()
        if question.lower() == "q":
            break
        if not question:
            continue
        reponse = repondre(question, donnees, embedder, groq_client)
        print("\n" + reponse)
        nouveau = not Path("logs.csv").exists()
        with open("logs.csv", "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if nouveau:
                w.writerow(["date", "question"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), question])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "indexer":
        indexer()
    else:
        discussion()