**Langue :** [English](../en/guide.md) | [Deutsch](../de/guide.md) | **Français** | [Italiano](../it/guide.md) | [Español](../es/guide.md) · **Voir aussi :** [Aide, FAQ et dépannage](help.md)

# Cascade LLM — Guide utilisateur et administrateur

Cascade LLM est une passerelle d'IA écrite en Rust sous forme d'un binaire unique faisant également office de station de travail IA autonome (**Studio**). Elle expose des points de terminaison compatibles OpenAI (`/v1/*`), Anthropic (`/v1/messages`), audio, image, embeddings, reranking et RAG derrière une adresse stable unique, accompagnés d'une console Web intégrée accessible sur `/`, `/web/` ou `/cascade/`.

---

## 1. Aperçu de la console et modes de déploiement

Cascade fonctionne selon deux modes pilotés par `CASCADE_STANDALONE` :

- **Mode autonome (`CASCADE_STANDALONE=true`)** : Tout s'exécute dans le binaire unique avec persistance SQLite (`./cascade.db` ou `/data/cascade.db`), thèmes sombre/clair intégrés, sélecteur de langue (`EN / DE / FR / IT / ES`), lanceur local `llama.cpp` + services en un clic et authentification MD5 / clé API. Les onglets propres au stack (`GPU fleet` et télémétrie moteur hôte) restent masqués sauf configuration explicite de `GPU_PROVISIONER_URL` ou `STACK_HEALTH_URL`.
- **Mode NetAI Stack (`CASCADE_STANDALONE=false`)** : Sert de point d'entrée LLM central dans NetAI Stack SE (derrière Caddy sous `/cascade/*`), relié au provisionneur GPU, à la télémétrie hôte et au portail de facturation par utilisateur (clés `nbk_...`).

La barre latérale gauche organise les fonctionnalités en six groupes :

- **Studio** : `#chat`, `#image`, `#transcribe`, `#speech`
- **Exploitation (Operate)** : `#overview`, `#hud`, `#backends`, `#engine`, `#fleet` *(optionnel)*, `#notebooks`
- **Fourniture (Supply)** : `#providers`, `#models`
- **Connexion (Connect)** : `#access`
- **Configuration (Configure)** : `#routing`, `#diagnostics`
- **Support** : `#help` (documentation multilingue, FAQ et références techniques)

---

## 2. Installation et authentification

### Options d'installation rapide

- **Installateur en une ligne (Linux / macOS / WSL2)** :
  `curl -fsSL https://raw.githubusercontent.com/netai369/cascade-llm/main/install.sh | bash`
  Options (`bash -s --`) : `--dir <chemin>` (défaut `$HOME/.cascade-llm`), `--port <port>` (défaut `3000`), `--version <tag>`, `--from-source`, `--no-start`.
- **Windows (PowerShell)** :
  `irm https://raw.githubusercontent.com/netai369/cascade-llm/main/install.ps1 | iex` (passez `-Wsl` pour installer dans WSL2).
- **Docker Compose** : Copiez `.env.example` vers `.env`, configurez les identifiants admin et lancez `docker compose up -d --build`. Compose active `CASCADE_HOST_GATEWAY=true` afin que `localhost` / `127.0.0.1` pointe vers `host.docker.internal`.
- **Compilation depuis les sources** : `cp .env.example .env`, puis `cargo build --release && ./target/release/cascade-llm`.

### Configuration de l'authentification admin et client

Les routes d'administration en écriture (et de lecture en mode `CASCADE_STANDALONE=true`) refusent les requêtes (`403` / `401`) tant qu'aucune authentification n'est configurée dans `.env` :

1. **Connexion console (`CASCADE_ADMIN_USER` + `CASCADE_ADMIN_PASSWORD_MD5`)** :
   - Linux : `printf '%s' 'votre-mot-de-passe' | md5sum | awk '{print $1}'`
   - macOS : `md5 -q -s 'votre-mot-de-passe'`
   - Émet un cookie `HttpOnly; SameSite=Lax` (`cascade_admin_session`) valable `CASCADE_SESSION_TTL_SECS` secondes (défaut `86400`).
2. **Clé d'administration par en-tête (`CASCADE_ADMIN_KEY`)** : Envoyez `x-cascade-admin-key: <secret>` pour l'automatisation ou `scripts/smoke.sh`.
3. **Clé API client optionnelle (`CASCADE_API_KEY`)** : Lorsqu'elle est définie en mode autonome, `/v1/*`, `/models`, `/model`, `/extraction/v1/*` et `/web/extraction/v1/*` exigent `Authorization: Bearer <clé>`, `x-api-key: <clé>`, `?api_key=<clé>` (uniquement WebSocket `/v1/realtime`) ou une session admin active.

---

## 3. Studio (Chat, Image, Transcription, Synthèse vocale)

Les vues **Studio** exploitent directement les mêmes routes `/v1/*` que vos applications :

- **Chat (`#chat`)** : Sessions enregistrées localement dans le navigateur (`localStorage` — jamais sur le serveur). Gère le streaming SSE, les prompts système, le choix du modèle/routage et le rendu Markdown sécurisé.
- **Image (`#image`)** : Prompt, dimensions, graine (seed) et galerie connectés à `POST /v1/images/generations`.
- **Transcribe (`#transcribe`)** : Envoi de fichiers ou capture micro (`POST /v1/audio/transcriptions`), détection automatique ou sélection parmi **100 langues**, formats `json`, `verbose_json`, `text`, `srt`, `vtt`.
- **Speech (`#speech`)** : Synthèse vocale (`POST /v1/audio/speech`) via Supertonic 3 avec **10 voix Supertonic** (`F1`–`F5`, `M1`–`M5`) plus des alias OpenAI et régionaux dans **31 langues**, sortie WAV/MP3, réglage de vitesse (`0.5`–`2.0`), texte d'exemple et lecture/téléchargement intégrés.

---

## 4. Moteur local et services en un clic (`#engine`)

Ouvrez **Local engine** (`#engine`) pour exécuter des modèles localement sans Docker ni configuration Python manuelle :

### Exécution locale `llama.cpp` et modèles
1. **Détection matérielle** : Analyse CPU, RAM et accélération NVIDIA (`CUDA`), AMD (`ROCm`), Intel (`SYCL`), `Vulkan` ou Apple (`Metal`).
2. **Installation du runtime** : Cliquez sur **Install / update llama.cpp** (ou pointez `CASCADE_LLAMA_SERVER_BIN` vers un `llama-server` existant).
3. **Choix du modèle** :
   - Scanne `CASCADE_MODELS_DIR` (défauts : `./models/gguf`, `../models/gguf`, `./models`, `~/.cache/llama.cpp`) pour trouver les `.gguf` et associer automatiquement les projecteurs vision `mmproj` voisins.
   - Recherchez et lancez des dépôts **Hugging Face GGUF** depuis l'interface (`HF_TOKEN` pour les modèles restreints).
4. **Démarrage** : Choisissez le rôle (`main`, `auxiliary`, `ocr`, `embeddings`, `rerank`, `extraction`, `rag_worker`), la fenêtre de contexte et les couches GPU (`-ngl`), puis lancez.

### Services en un clic
Activez les services audio et image locaux depuis **Endpoint services** :

| Service | Point d'accès | Modèle / Moteur | Empreinte |
|---|---|---|---|
| **Speech-to-text** (`stt`) | `/v1/audio/transcriptions` | Whisper large-v3-turbo (fine-tuning allemand) sur Sherpa-ONNX (CPU int8) | ~1,1 Go |
| **Text-to-speech** (`tts`) | `/v1/audio/speech` | Supertonic 3 sur Sherpa-ONNX (CPU int8, 31 langues) | ~350 Mo |
| **Image generation** (`image`) | `/v1/images/generations` | POCKET Z-Image Turbo (`Q4_0`) via `stable-diffusion.cpp` (CPU uniquement) | ~6,4 Go |

Les services Python tournent dans un environnement isolé Python 3.12 géré par `uv` dans `CASCADE_LOCAL_DATA_DIR`. Pour un démarrage sans interface : `CASCADE_ENABLE_SERVICES=stt,tts,image` (ou `all`).

---

## 5. Providers vs. Backends (différence essentielle)

| Critère | Providers (`#providers`) | Backends (`#backends`) |
|---|---|---|
| **Objectif** | Configuration guidée des API LLM cloud ou locales | Registre bas niveau des nœuds pour les 10 rôles |
| **Rôles** | Rôles conversationnels `main` ou `auxiliary` | `main`, `auxiliary`, `ocr`, `extraction`, `rag_worker`, `embeddings`, `rerank`, `transcription`, `speech`, `image` |
| **Validation** | Exécute un test de chat réel avant sauvegarde ; synchronise via `sync_provider_node` | Insertion directe avec sondes de santé continues |
| **Idéal pour** | NVIDIA NIM, OpenRouter, OpenAI, Anthropic, Gemini, Ollama ou serveur local | Pools multi-nœuds avec poids, URL internes, rôles spécialisés (OCR/image/audio/RAG) |

**Règle simple :** Connecter une API de chat → **Providers**. Gérer des poids de pool ou un rôle non-chat → **Backends**.

---

## 6. Configuration pas à pas d'un fournisseur (`#providers`)

Ouvrez **Providers** (`#providers`), cliquez sur **+ Add Gateway Provider**, renseignez les champs, lancez **Test connection**, puis **Save provider**.

### Règles sur les clés API
- Les clés sont stockées côté serveur uniquement ; l'interface affiche un état masqué (`****abcd`).
- Ne collez jamais un masque (`***...`) dans le champ clé : le serveur le refusera.
- Un préfixe `Bearer ` est accepté et retiré automatiquement.
- Lors de l'édition d'un fournisseur, laisser le champ clé vide conserve la clé existante.

### Exemples de fournisseurs courants

- **NVIDIA NIM** : Type `OpenAI-compatible`, Base URL `https://integrate.api.nvidia.com/v1`, Modèle ex. `meta/llama-3.1-8b-instruct`.
- **OpenRouter** : Base URL `https://openrouter.ai/api/v1`, Modèle ex. `openai/gpt-4o-mini` ou `anthropic/claude-3.5-sonnet`.
- **OpenAI** : Type `OpenAI`, Base URL `https://api.openai.com/v1`, Modèle ex. `gpt-4o-mini`.
- **Anthropic** : Type `Anthropic`, Base URL `https://api.anthropic.com`, Modèle ex. `claude-3-5-sonnet-latest`.
- **Gemini** : Type `Gemini`, conservez l'URL par défaut proposée, Modèle ex. `gemini-2.5-flash`.
- **Ollama / `llama.cpp` local** : Type `Ollama` ou `Local (llama.cpp)`, Base URL `http://127.0.0.1:11434/v1` (ou `:8080/v1`). **Remarque Docker :** dans un conteneur, `127.0.0.1` désigne le conteneur lui-même — utilisez `http://host.docker.internal:PORT/v1` ou `CASCADE_HOST_GATEWAY=true`.
- **Pollinations** : Ajoutez dans **Backends** avec `provider: "pollinations"` pour le texte (`https://text.pollinations.ai/openai`, modèle `openai`) ou la génération d'images gratuite (`https://image.pollinations.ai`, modèle `flux`).

---

## 7. Backends et rôles dynamiques (`#backends`)

Les nœuds actifs et sains du registre **Backends** priment toujours sur les variables de repli dans `.env` :

| Rôle canonique | Alias | Routes servies | Sonde de santé |
|---|---|---|---|
| `main` | `inference` | `/v1/chat/completions`, `/v1/messages` | `/health` |
| `auxiliary` | `aux` | Chat rapide, compression, délestage vision | `/health` |
| `ocr` | `vision` | Documents et pièces jointes | `/health` |
| `extraction` | — | `/extraction/v1/chat/completions` | `/health` |
| `rag_worker` | `rag` | `/v1/rag/extract` (`503` si absent) | `/health` |
| `embeddings` | `embedding` | `/v1/embeddings` | `/v1/models` |
| `rerank` | `reranker` | `/v1/rerank` | `/v1/models` |
| `transcription` | `stt` | `/v1/audio/transcriptions` | `/v1/models` |
| `speech` | `tts` | `/v1/audio/speech` | `/v1/models` |
| `image` | `img` | `/v1/images/generations` | `/v1/models` |

Basculez la stratégie entre **`round_robin`** (pondéré) et **`least_latency`** (EMA avec préchauffage des nouveaux nœuds). Utilisez **Probe all now**, **Refresh model names** et l'activation/désactivation à chaud sans coupure.

---

## 8. Notebooks Cloud — Kaggle et Google Colab MCP (`#notebooks`)

Dans **Cloud notebooks** (`#notebooks`), transformez des GPU gratuits (`T4`, `T4x2`, `P100`, `L4`, `A100`) en nœuds routables via MCP :

1. **Configuration Kaggle** :
   - Créez un jeton commençant par `KGAT_` dans les paramètres de votre compte Kaggle.
   - Renseignez **Username**, **API key** (`KGAT_...`) et l'URL MCP (`https://www.kaggle.com/mcp`) → **Save Kaggle credentials**.
2. **Configuration Google Colab** :
   - URL MCP : `https://colaboratory.googleapis.com/mcp` (portée OAuth : `https://www.googleapis.com/auth/colaboratory`).
   - Indiquez le libellé du compte et le jeton OAuth → **Save Colab credentials**.
3. **Quota et arrêt automatique** :
   - Configurez **Idle timeout** (défaut `900` secondes = 15 min) et **Auto-stop** pour préserver votre quota gratuit (défaut `30` h/semaine pour Kaggle).
4. **Lancement et gestion** :
   - Sélectionnez fournisseur, rôle (`main`, `auxiliary`, `ocr`, `image`, `transcription`, `speech`), GPU et modèle GGUF → **Launch notebook**.
   - Changez de rôle à chaud, téléchargez le `.ipynb`, attachez un point de terminaison manuel si besoin, arrêtez ou supprimez les instances arrêtées (**Delete** / **Clear stopped**).

---

## 9. Modèles (`#models`) et topologie HUD (`#hud`)

- **Models (`#models`)** : Affiche **Active roles** (modèles interrogés en direct sur chaque nœud) et **Advertised models** (liste `/v1/models`). Pour changer le modèle d'un rôle, modifiez-le dans **Providers**, **Backends** ou **Local engine**, puis cliquez sur **Reload** dans **Models**.
- **HUD Topology (`#hud`)** : Carte interactive des routes entrantes, du routeur central et des cibles actives. La barre **Send Ping** teste en réel Chat, Anthropic Messages, TTS (lecture audio), STT/diarization (`test-ping.wav`), embeddings, rerank, extraction et découverte de modèles, y compris les modèles de raisonnement (`reasoning_content`).

---

## 10. Routage (`#routing`), Accès externe (`#access`) et Diagnostics (`#diagnostics`)

- **Routing (`#routing`)** : Réglages persistants en SQLite appliqués immédiatement :
  - **Complexity threshold** (`ROUTER_THRESHOLD`, défaut `0.5`) et **Confidence threshold** (`CONFIDENCE_THRESHOLD`, défaut `0.7`)
  - **Route tools to main** (`ROUTE_TOOLS_TO_LARGE`, défaut `true`)
  - **Default route** (`""` Auto | `inference` | `auxiliary`)
  - **Hybrid routing** (`CASCADE_HYBRID_AUTO`) et **Simple-prompt length budget** (`CASCADE_HYBRID_AUX_MAX_CHARS`, défaut `600`, `0` désactive)
  - **Marker matching** (`substring` | `prefix`)
  - Les en-têtes `x-cascade-route` et `x-cascade-node` indiquent exactement quel nœud a traité chaque requête.
- **External access (`#access`)** : Copiez l'URL OpenAI (`/v1`), l'URL Anthropic (`/`), la matrice des routes, les variables pour **Claude Code** (`claude-netai-hybrid`, `claude-netai-main`, `claude-netai-aux`) et révélez/copiez `CASCADE_API_KEY`.
- **Diagnostics (`#diagnostics`)** : Liaison directe, pool `/extraction/v1`, compteurs Prometheus (`/web/metrics`) et liens bruts (`/health`, `/metrics`).
