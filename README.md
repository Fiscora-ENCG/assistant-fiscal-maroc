# Assistant Fiscal Maroc 🇲🇦

### Assistant intelligent dédié à la fiscalité marocaine

**Assistant Fiscal Maroc** est une application web basée sur l'intelligence artificielle et l'approche RAG (*Retrieval-Augmented Generation*). Elle permet aux utilisateurs de poser des questions relatives à la fiscalité marocaine et d'obtenir des réponses générées à partir d'une base documentaire fiscale.

## 1. Application en ligne

🌐 **Accéder à l'application :**  
https://assistant-fiscal-maroc-n7lcz4cbllpnvp4ckhr2zw.streamlit.app/

## 2. Objectifs du projet

- Faciliter l'accès à l'information fiscale marocaine.
- Exploiter des documents fiscaux officiels comme base de connaissances.
- Générer des réponses en langage naturel à partir des documents fournis.
- Afficher les références documentaires associées aux réponses.
- Réduire le risque de réponses non fondées grâce à une approche de génération augmentée par récupération.

## 3. Documents intégrés

La base documentaire comprend notamment :

- Code Général des Impôts (CGI) 2026.
- Note circulaire n° 737 relative à la Loi de Finances 2026.
- Projet de Loi de Finances 2026.

## 4. Technologies utilisées

| Technologie | Rôle |
|---|---|
| Python | Langage de programmation |
| Streamlit | Interface web |
| Groq | Génération des réponses par IA |
| Sentence Transformers | Transformation des textes en vecteurs |
| FAISS | Recherche de passages pertinents |
| PyMuPDF | Extraction du texte des fichiers PDF |
| NumPy | Manipulation des données numériques |

## 5. Fonctionnement de l'application

L'application repose sur une architecture RAG organisée en plusieurs étapes :

1. **Extraction documentaire :** récupération du texte à partir des documents PDF.
2. **Découpage :** segmentation du contenu en passages exploitables.
3. **Vectorisation :** transformation des passages en représentations numériques.
4. **Indexation :** organisation des vecteurs avec FAISS.
5. **Recherche :** identification des passages pertinents par rapport à la question de l'utilisateur.
6. **Génération :** utilisation du modèle d'IA via Groq pour formuler une réponse à partir du contexte récupéré.
7. **Référencement :** présentation des sources documentaires disponibles.

## 6. Structure du projet

```text
assistant-fiscal-maroc/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── DEMARRAGE_WINDOWS.txt
│
└── data/
    └── documents/
        ├── CGI+2026+FR.pdf
        ├── note-circulaire-737-ldf-2026.pdf
        └── 01- Projet loi de Finances 2026_Fr.pdf
```

## 7. Installation et exécution locale

### Prérequis
- Python 3.11
- Git
- Une clé API Groq

### Installation

Cloner le dépôt :

```bash
git clone https://github.com/Fiscora-ENCG/assistant-fiscal-maroc.git
```

Accéder au dossier :

```bash
cd assistant-fiscal-maroc
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

Configurer la clé API Groq dans les secrets Streamlit sous le nom `GROQ_API_KEY`.

Lancer l'application :

```bash
streamlit run app.py
```

## 8. Limites du projet

- La qualité des réponses dépend de la pertinence des passages retrouvés dans la base documentaire.
- Certaines dispositions peuvent ne pas être retrouvées par le mécanisme de recherche.
- Les réponses générées doivent être vérifiées à partir des textes fiscaux officiels.
- L'extraction dépend de la qualité et de la structure des documents PDF.

## 9. Déploiement

L'application est déployée sur **Streamlit Community Cloud** et son code source est hébergé sur GitHub.

**Application :**  
https://assistant-fiscal-maroc-n7lcz4cbllpnvp4ckhr2zw.streamlit.app/

**Dépôt GitHub :**  
https://github.com/Fiscora-ENCG/assistant-fiscal-maroc

---

*Projet académique – Assistant Fiscal Maroc*  
*Fiscalité marocaine | Intelligence artificielle | RAG*
