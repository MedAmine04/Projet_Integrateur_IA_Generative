# MaintiDoc — assistant documentaire de maintenance (V1 : RAG multimodal agentique)

MaintiDoc répond aux questions des techniciens de maintenance à partir de la documentation technique d'un véhicule ou d'une machine
(texte, **tableaux**, **schémas et photographies**) et indique pour chaque réponse **le document et la page** qui la justifient.
Il ne pilote aucun équipement et ne remplace pas un technicien habilité.

> Cette version (V1) est la première étape du projet intégrateur « IA générative ». Les étapes suivantes (affinage d'un reranker,
> MCP et tickets avec validation humaine, bot de messagerie, sécurité et déploiement) s'ajoutent à ce socle, version par version.

## Ce que fait la V1

| Exigence de l'énoncé | Réalisation |
|---|---|
| Choisir un PDF technique (texte, images, tableaux) | Sélection ou ajout d'un PDF dans l'interface (dossier `data/pdfs/`) |
| Extraire texte, images et tableaux | PyMuPDF : texte découpé par sections, tableaux convertis en Markdown, images intégrées et pages-schémas (`maintidoc/extraction.py`) |
| Embeddings open source, stockage des vecteurs et métadonnées | **BGE-M3** (texte, tableaux, descriptions d'images) et **CLIP multilingue** (images) → **ChromaDB** (`maintidoc/store.py`, `indexing.py`) |
| Traitement des images avec CLIP + descriptions textuelles indexées | Vecteur CLIP de chaque image **et** description générée par Qwen2.5-VL, indexée comme du texte |
| Pipeline RAG avec un LLM open source | Qwen2.5 via Ollama : récupération des passages puis réponse fondée sur eux |
| Interface Streamlit (chargement du PDF, questions, réponses) | `app.py` : chat avec envoi de photos, choix du document, sources en cartes |
| Orchestration agentique avec LangChain | Agent à 4 outils (`search_text`, `search_tables`, `search_figures`, `analyze_photo`), mémoire de conversation, sources numérotées (`maintidoc/agent.py`) |

## Architecture

```mermaid
flowchart LR
  U[Technicien] --> UI[Streamlit<br/>chat + photos + choix du PDF]
  UI --> A[Agent LangChain<br/>choix des outils, contexte]
  A -->|outils de recherche| R[Recherche multimodale]
  R --> DB[(ChromaDB<br/>texte BGE-M3 · images CLIP)]
  A -.->|HTTPS| C[(Serveur de calcul Colab<br/>Qwen · Qwen-VL · BGE-M3 · CLIP)]
  R -.-> C
  PDF[PDF] --> E[Extraction PyMuPDF<br/>texte · tableaux · images] --> I[Indexation] --> DB
  I -.-> C
```
- **Sur votre PC** : le code, l'interface, la base ChromaDB (`artifacts/chroma`), les images extraites, les commits Git.
- **Sur Google Colab** : les modèles lourds (génération, analyse d'images, embeddings). Colab ne conserve aucune donnée du projet.
- **Sur Google Drive** : les poids des modèles, téléchargés **une seule fois** (`Mon Drive/MaintiDoc/models`).

### Ce que contient la base
| | Passage de texte | Tableau | Figure |
|---|---|---|---|
| Collection | `text_bge_m3` | `text_bge_m3` | `text_bge_m3` **et** `images_clip` |
| Texte stocké | le passage (≈ 170 mots) | le tableau en Markdown (en-tête répété si découpé) | la description de l'image + sa légende |
| Vecteur | BGE-M3 (1 024 dim.) | BGE-M3 | BGE-M3 (description) et CLIP (image, 512 dim.) |
| Métadonnées | `doc_id`, `doc`, `kind`, `page`, `chunk`, `section`, `caption` | idem | + `image_path`, `origin` (image du PDF ou page rendue) |

Les fichiers image restent sur le disque ; la base n'en conserve que le chemin. Deux espaces vectoriels différents ne sont jamais mélangés.

### L'agent
L'agent choisit lui-même parmi quatre outils : valeurs et caractéristiques → tableaux ; voyants, symboles, emplacements → figures puis texte ;
procédures → texte ; photo jointe → analyse de la photo (description + figures visuellement proches). Il reformule jusqu'à 3 fois si les résultats
sont insuffisants. La mémoire de conversation est conservée par session ; seuls les derniers échanges sont renvoyés au modèle et les anciens résultats
de recherche sont abrégés. Les sources affichées proviennent **des résultats des outils**, numérotées comme dans la réponse (`[1]`, `[2]`…).

## Installation

### 1. Serveur de calcul (Google Colab, une fois par session)
1. Ouvrez `colab/serveur_de_calcul.ipynb` dans Colab, choisissez un **GPU T4**, puis *Exécution → Tout exécuter* et autorisez l'accès à Google Drive.
2. Au premier lancement, les modèles (≈ 13 Go) sont téléchargés dans `Mon Drive/MaintiDoc/models` ; ensuite ils sont réutilisés (lecture depuis Drive, copie locale rapide pour Ollama).
3. À la fin, le notebook affiche un bloc à copier dans votre fichier `.env`. **Les adresses changent à chaque session.**

### 2. Application (votre PC)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # puis collez le bloc affiché par Colab
streamlit run app.py
```
Dans l'interface : sélectionnez ou ajoutez votre PDF, cliquez sur **Préparer le document** (une fois par document), puis posez vos questions ou joignez une photo.
Les PDF constructeur sont soumis au droit d'auteur : ils sont ignorés par Git (`data/pdfs/*.pdf`).

## Organisation du dépôt
```
app.py                       interface Streamlit
maintidoc/
  config.py                  chemins, paramètres, lecture du .env
  extraction.py              PDF → passages, tableaux, figures
  colab_client.py            clients du serveur de calcul (embeddings, analyse d'images)
  store.py                   ChromaDB + registre des documents
  indexing.py                extraction → descriptions → embeddings → base (reprise sûre)
  retrieval.py               recherche texte / tableaux / figures / photo, fusion RRF
  agent.py                   agent LangChain (outils, contexte, sources)
  services.py  uploads.py  ui.py  imaging.py
colab/                       serveur de calcul (code du serveur + notebook)
```

## Choix techniques et justifications
- **BGE-M3 pour le texte** plutôt que CLIP : CLIP tronque le texte à 77 tokens et comprend mal le français ; BGE-M3 est multilingue et accepte de longs passages.
- **CLIP multilingue** (`xlm-roberta-base-ViT-B-32`) : retrouver une image à partir d'une question en français, ou une figure proche d'une photo.
- **Description + vecteur d'image** : le vecteur CLIP retrouve visuellement ; la description permet de comparer, de citer et de raisonner en texte.
- **Pages-schémas rendues en image** : de nombreux schémas sont des tracés vectoriels, non extractibles comme images ; la page est alors capturée (détection automatique).
- **Indexation idempotente** : le document est identifié par l'empreinte de son contenu ; le réindexer ne duplique rien, les descriptions d'images sont mises en cache, et une erreur ne laisse aucune donnée partielle.
- **Sources issues des outils** : l'interface n'affiche jamais une page « inventée » par le modèle.

## Limites connues de la V1
- Le serveur de calcul, les modèles et l'interface complète n'ont pas pu être exécutés ensemble dans l'environnement de développement : la chaîne extraction → indexation → recherche → agent a été vérifiée avec des modèles simulés, l'interface avec un navigateur réel. **Le comportement réel de Qwen et de CLIP (qualité des réponses, temps) est à observer sur votre installation.**
- Les citations ne sont pas encore **vérifiées par le code** (une réponse peut citer un passage sans le reproduire fidèlement) : c'est l'objet de la V2.
- La détection de tableaux de PyMuPDF manque certains tableaux sans bordures ; les pages concernées restent disponibles comme texte ou comme page-schéma.
- Mise en page à plusieurs colonnes : l'ordre de lecture peut être imparfait sur certaines pages.
- L'analyse des figures d'un manuel de 60 pages peut durer plusieurs minutes (une description par image, une seule fois grâce au cache).
- Pas de reranker ni de seuil d'abstention : la V2 les ajoute (avec la comparaison nDCG@5 / MRR@10).

## Suite du projet
V2 reranking adapté et analyse d'image structurée · V3 MCP, LangGraph et validation humaine des tickets · V4 bot, sécurité, Docker.
