# Assistant Fiscal Maroc — première version

Cette application est un prototype RAG : elle recherche des passages dans les PDF que vous fournissez, puis utilise un modèle de langage pour rédiger une réponse avec des références documentaires.

## Ce que fait cette version
- accepte plusieurs PDF ;
- extrait le texte avec PyMuPDF ;
- découpe les textes en passages ;
- crée des embeddings multilingues ;
- indexe les passages dans FAISS ;
- retrouve les passages proches d'une question ;
- transmet ces passages à Groq pour générer une réponse ;
- affiche les documents, années et pages des sources retrouvées.

## Ce qu'elle ne fait pas encore
- elle ne télécharge pas automatiquement les textes officiels ;
- elle ne vérifie pas automatiquement qu'une disposition est encore en vigueur ;
- elle ne remplace pas une validation par un fiscaliste ;
- elle ne réalise pas encore de calculs fiscaux validés ;
- les PDF scannés nécessitant un OCR peuvent ne pas être lus correctement.

## Démarrage — le plus simple sur ordinateur
1. Installer Python 3.11 ou 3.12 depuis https://www.python.org/downloads/
2. Décompresser le dossier du projet.
3. Ouvrir un terminal dans le dossier `assistant_fiscal_maroc`.
4. Installer les bibliothèques :

   ```bash
   python -m pip install -r requirements.txt
   ```

5. Lancer l'application :

   ```bash
   python -m streamlit run app.py
   ```

6. Le navigateur ouvrira l'application. Si ce n'est pas le cas, ouvrir l'adresse locale affichée dans le terminal.

## Clé Groq
- Créer un compte développeur sur https://console.groq.com/
- Créer une clé API.
- Coller la clé dans le champ « Clé API Groq » de la barre latérale.
- Ne jamais publier, envoyer ou intégrer cette clé dans un fichier partagé.

Les offres et limites gratuites des fournisseurs peuvent changer. Vérifier les conditions au moment de l'utilisation.

## Documents à importer
Commencer par des PDF officiels et à jour :
- Code Général des Impôts (CGI) ;
- Loi de finances applicable ;
- notes circulaires DGI ;
- guides officiels DGI ;
- textes relatifs aux droits d'enregistrement, droits de timbre, fiscalité locale et procédures fiscales.

Pour chaque PDF, indiquer sa catégorie et son année/version. Cette indication est fournie par l'utilisateur et n'est pas contrôlée automatiquement par l'application.

## Attention à la confidentialité
Ne pas importer de dossiers contenant des données personnelles ou confidentielles de contribuables dans une démonstration publique. Pour un projet académique, utiliser des documents officiels publics et des exemples fictifs/anonymisés.

## Architecture
PDF → extraction de texte → découpage en passages → embeddings → FAISS → recherche → LLM → réponse avec sources.
