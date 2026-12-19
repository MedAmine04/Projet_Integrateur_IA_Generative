# MaintiDoc — assistant documentaire de maintenance (V1 RAG multimodal · V2 MCP et tickets validés · V3 API, Telegram, web, Docker)

MaintiDoc répond aux questions des techniciens de maintenance à partir de la documentation technique d'un véhicule ou d'une machine
(texte, **tableaux**, **schémas et photographies**) et indique pour chaque réponse **le document et la page** qui la justifient.
Il ne pilote aucun équipement et ne remplace pas un technicien habilité.

> Le projet avance version par version. La **V1** est le RAG multimodal agentique ; la **V2** (Étape 3 de l'énoncé) y ajoute
> l'orchestration agentique avec un serveur **MCP** : consultation de l'historique d'un véhicule et préparation de tickets,
> **toujours validés par un humain**. L'affinage d'un reranker (Étape 2) n'est pas réalisé à ce stade ; le bot de messagerie,
> la sécurité complète et le déploiement relèvent de la version suivante.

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

## V2 — Orchestration agentique, MCP et validation humaine

Le technicien choisit **son profil** et **un véhicule** dans le panneau de gauche. L'agent peut alors, en plus de la documentation,
consulter l'historique du véhicule, vérifier les tickets ouverts et **proposer un brouillon de ticket**. Rien n'est créé sans clic d'approbation.

```mermaid
flowchart LR
    U[Technicien] -->|question| M[mind : LLM + outils]
    M -->|search_text / tables / figures / photo| D[(ChromaDB)]
    M -->|get_equipment_history / get_open_tickets| C[client MCP]
    M -->|propose_ticket| A{{approval : interrupt LangGraph}}
    A -->|brouillon affiché| U
    U -->|Approuver / Refuser + empreinte| A
    A -->|jeton HMAC émis par le backend| C
    C -->|stdio, jeton d'accès de l'utilisateur| S[Serveur MCP]
    S --> DB[(SQLite : équipements, tickets, audit)]
```

| Outil MCP | Rôle | Contrôles côté serveur |
|---|---|---|
| `get_equipment_history(equipment_id)` | 10 dernières interventions | identité (jeton signé) → rôle → périmètre de véhicules → validation de l'identifiant → limite d'appels |
| `get_open_tickets(equipment_id)` | tickets ouverts | idem |
| `create_ticket(equipment_id, title, description, approval_token)` | crée un ticket | idem + jeton d'approbation lié à l'utilisateur et au contenu exact + **idempotence** |

**Garanties de sécurité**
- *Le modèle ne crée jamais de ticket.* Il appelle `propose_ticket`, qui ne fait que préparer un brouillon ; le graphe s'arrête (`interrupt`) jusqu'à la décision humaine.
- *Le jeton d'approbation lie le contenu et l'utilisateur.* Signé en HMAC-SHA256 par le backend (secret inconnu du modèle), il contient l'empreinte du titre et de la description **exacts** affichés et l'identifiant de l'utilisateur ; une modification d'un caractère, un autre utilisateur ou une expiration (10 min) le rendent invalide. Le serveur MCP le revérifie.
- *Le véhicule est fixé par la session*, pas par le modèle : les outils n'ont pas d'argument « équipement » ; l'identité voyage dans un jeton d'accès signé donné au serveur MCP.
- *Idempotence.* Rejouer la même demande (double clic, nouvelle tentative) ne crée qu'un ticket (`duplicate=true`).
- *Données ≠ instructions.* L'historique et les tickets sont nettoyés, tronqués et signalés comme données ; ils ne sont jamais interprétés comme des ordres.
- *Droits.* Rôles `viewer` (lecture seule), `technician`, `admin` et périmètre de véhicules (un technicien peut être limité à certains véhicules) ; refus uniformes pour ne pas révéler l'existence d'un équipement.
- *Journal d'audit* de chaque appel (utilisateur, outil, équipement, résultat) et limite de 30 appels par minute et par utilisateur.
- *Garde-fous de l'agent.* Si le modèle répond sans consulter la documentation, la recherche est lancée automatiquement ; si l'utilisateur demande un ticket et que le modèle n'en propose pas, un brouillon déterministe est préparé (la validation humaine reste obligatoire).

**Données** : `data/maintenance/seed.json` contient 6 véhicules Mercedes-AMG fictifs, leurs interventions et quelques tickets (base SQLite créée au premier lancement dans `artifacts/maintenance.db`). Les 4 profils (`maintidoc/profiles.py`) sont simulés ; un vrai annuaire relève de la version suivante.

**Utilisation** : aucun nouveau service à lancer — l'application démarre elle-même le serveur MCP (processus `python -m maintidoc.maintenance.server`, par appel, avec le jeton de l'utilisateur). Le secret de signature est généré une fois dans `artifacts/secret.key` (ou fourni par `MAINTIDOC_SECRET`, 16 caractères minimum). Dans l'interface : choisir un profil et un véhicule, puis par exemple « *Le voyant de pression des pneus est allumé, est-ce déjà arrivé ? Prépare un ticket* ».

## V3 — API, bot Telegram, client web, Docker (Étape 4)

```
 navigateur ──► web (Streamlit)  ──┐  jeton de session (mot de passe)
 Telegram   ──► bot              ──┼─► API FastAPI ──► agent (V2) ──► serveur MCP (SQLite)
                 clé de service    │        │               └──────► index Chroma + serveur de calcul (Colab)
                 + identité liée   ┘        └─ comptes, sessions, limites, audit
```
L'API est **le seul composant qui détient l'index, la base de maintenance et le secret de signature**. Le client web et le bot sont de
simples clients : ils n'ont ni secret, ni accès aux données, ni logique de création de ticket. `app.py` (V1/V2) reste le poste local
d'indexation et de démonstration.

**Authentification et autorisation**
- Web : identifiant + mot de passe (bcrypt, 10 caractères minimum), verrouillage 5 min après 5 échecs, jeton de session signé (8 h)
  **révoqué** dès que le mot de passe change, que le compte est désactivé ou que l'utilisateur demande « Déconnecter tous mes appareils ».
- Telegram : un compte n'a aucun droit en soi. Il faut le **lier** avec un code à usage unique (15 min) généré depuis le client web
  (« Lier mon Telegram », après connexion par mot de passe) ou par un administrateur (`scripts/admin.py link-code`), puis `/link CODE`.
  Essais limités (5 par 10 min). Bot limité aux conversations privées.
- Rôle et véhicules autorisés sont **relus en base à chaque requête** ; le client ne transmet jamais de droits. Le serveur MCP les
  revérifie avec un jeton signé (V2).
- Approbation d'un ticket : l'utilisateur approuve l'**empreinte du brouillon affiché** (bouton ✅ ou `/approve EMPREINTE`) ; l'API
  refuse si le brouillon a changé, si l'utilisateur est un autre, si le délai de 10 min est dépassé ou si l'approbation est rejouée.
- Limites : 40 requêtes/min et 10 questions/min par utilisateur, 20 connexions/min, corps de requête ≤ 12 Mo, textes ≤ 2000 caractères,
  photos re-encodées en JPEG (EXIF supprimé), format et dimensions contrôlés. Documentation OpenAPI désactivée.
- Journal d'actions (`events` : connexion, liaison, question, approbation) **sans le contenu des messages**.

**Lancement local (sans Docker)**
```bash
pip install -r requirements.txt -r requirements-docker.txt     # (ou uniquement requirements-docker.txt)
cp .env.example .env     # renseigner MAINTIDOC_SECRET, MAINTIDOC_SERVICE_KEY et le bloc Colab
python scripts/admin.py set-password tech.amrani               # idem pour chaque compte à ouvrir
python scripts/index.py data/pdfs/mon_guide.pdf                # ou « Préparer le document » dans app.py
uvicorn maintidoc.api.main:app --port 8000
MAINTIDOC_API_URL=http://localhost:8000 streamlit run web_client.py --server.port 8501
TELEGRAM_BOT_TOKEN=... MAINTIDOC_SERVICE_KEY=... python -m maintidoc.bot.telegram_bot
```
**Bot Telegram** : créez-le avec @BotFather (`/newbot`), copiez le jeton dans `.env`. Commandes : `/link`, `/vehicles`, `/vehicle ID`,
`/history`, `/tickets`, `/new`, `/whoami`, texte libre, photo avec légende ; un brouillon de ticket s'affiche avec ✅ / ❌.

**Docker Compose** : `cp .env.example .env`, puis `docker compose up --build -d` (api + web ; ajoutez `--profile telegram` pour le bot).
Conteneurs sans privilèges, système de fichiers en lecture seule, `cap_drop: ALL`, ports liés à 127.0.0.1, secrets uniquement par `.env`
(le web n'en reçoit aucun, le bot seulement le jeton Telegram et la clé de service). Données dans le volume `maintidoc_data`.
Comptes et indexation : `docker compose run --rm tools scripts/admin.py set-password tech.amrani` et
`docker compose run --rm tools scripts/index.py data/pdfs/mon_guide.pdf` puis `docker compose restart api`.
**Production** : placer l'API et le web derrière un proxy HTTPS (TLS) ; ne jamais publier les ports tels quels.

## Installation

### 1. Serveur de calcul (Google Colab, une fois par session)
1. Ouvrez `colab/serveur_de_calcul.ipynb` dans Colab, choisissez un **GPU T4**, puis *Exécution → Tout exécuter* (aucun accès à Google Drive n'est nécessaire).
2. À chaque session, les modèles (≈ 13 Go) sont téléchargés sur le disque temporaire de Colab (5 à 10 minutes) ; rien n'est stocké sur votre Drive.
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
  agent.py                   agent LangGraph (outils, contexte, sources, pause d'approbation)
  ticketing.py               outils de maintenance de l'agent, brouillon de ticket, validation humaine
  profiles.py                profils utilisateurs simulés (rôle, périmètre)
  maintenance/               serveur MCP, base SQLite, sécurité (jetons), client MCP
  accounts.py                comptes, mots de passe, sessions, liaison Telegram, journal
  api/                       API FastAPI (app, conversations, point d'entrée)
  bot/                       logique du bot et adaptateur Telegram
  services.py  uploads.py  ui.py  imaging.py
web_client.py                client web (Streamlit, via l'API uniquement)
finetune/                    jeu SFT, évaluation, Modelfile (V4)
scripts/                     admin.py (comptes), index.py (indexation), diagnostic.py
Dockerfile  docker-compose.yml  requirements-docker.txt
data/maintenance/seed.json   véhicules, interventions et tickets fictifs
colab/                       serveur de calcul (code du serveur + notebook)
```

## Choix techniques et justifications
- **BGE-M3 pour le texte** plutôt que CLIP : CLIP tronque le texte à 77 tokens et comprend mal le français ; BGE-M3 est multilingue et accepte de longs passages.
- **CLIP multilingue** (`xlm-roberta-base-ViT-B-32`) : retrouver une image à partir d'une question en français, ou une figure proche d'une photo.
- **Description + vecteur d'image** : le vecteur CLIP retrouve visuellement ; la description permet de comparer, de citer et de raisonner en texte.
- **Pages-schémas rendues en image** : de nombreux schémas sont des tracés vectoriels, non extractibles comme images ; la page est alors capturée (détection automatique).
- **Indexation idempotente** : le document est identifié par l'empreinte de son contenu ; le réindexer ne duplique rien, les descriptions d'images sont mises en cache, et une erreur ne laisse aucune donnée partielle.
- **Sources issues des outils** : l'interface n'affiche jamais une page « inventée » par le modèle.
