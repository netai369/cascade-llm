**Lingua:** [English](../en/guide.md) | [Deutsch](../de/guide.md) | [Français](../fr/guide.md) | **Italiano** | [Español](../es/guide.md) · **Vedi anche:** [Aiuto, FAQ e risoluzione problemi](help.md)

# Cascade LLM — Guida utente e amministratore

Cascade LLM è un gateway AI in Rust compilato in un unico binario che funge anche da workstation AI autonoma (**Studio**). Espone endpoint compatibili con OpenAI (`/v1/*`), Anthropic (`/v1/messages`), audio, immagini, embeddings, rerank e RAG dietro un unico indirizzo stabile, insieme a una console Web integrata su `/`, `/web/` o `/cascade/`.

---

## 1. Panoramica della console e modalità operative

Cascade funziona in due modalità controllate da `CASCADE_STANDALONE`:

- **Modalità standalone (`CASCADE_STANDALONE=true`)**: Tutto gira all'interno del singolo binario con database SQLite (`./cascade.db` o `/data/cascade.db`), temi scuro/chiaro integrati, selettore lingua (`EN / DE / FR / IT / ES`), launcher locale `llama.cpp` + servizi con un clic e autenticazione MD5 / API key. Le schede specifiche dello stack (`GPU fleet` e telemetria host-engine) restano nascoste se `GPU_PROVISIONER_URL` o `STACK_HEALTH_URL` non sono impostati.
- **Modalità NetAI Stack (`CASCADE_STANDALONE=false`)**: Funziona come gateway LLM centrale in NetAI Stack SE (tramite Caddy su `/cascade/*`), collegato a GPU provisioner, telemetria host e portale di fatturazione per utente (chiavi `nbk_...`).

La barra laterale sinistra raggruppa le sezioni in sei aree:

- **Studio**: `#chat`, `#image`, `#transcribe`, `#speech`
- **Gestione (Operate)**: `#overview`, `#hud`, `#backends`, `#engine`, `#fleet` *(opzionale)*, `#notebooks`
- **Fornitura (Supply)**: `#providers`, `#models`
- **Connessione (Connect)**: `#access`
- **Configurazione (Configure)**: `#routing`, `#diagnostics`
- **Supporto**: `#help` (guida multilingue, FAQ e riferimenti tecnici)

---

## 2. Installazione e autenticazione

### Installazione rapida

- **Installer in una riga (Linux / macOS / WSL2)**:
  `curl -fsSL https://raw.githubusercontent.com/netai369/cascade-llm/main/install.sh | bash`
  Opzioni (`bash -s --`): `--dir <percorso>` (predefinito `$HOME/.cascade-llm`), `--port <porta>` (predefinito `3000`), `--version <tag>`, `--from-source`, `--no-start`.
- **Windows (PowerShell)**:
  `irm https://raw.githubusercontent.com/netai369/cascade-llm/main/install.ps1 | iex` (usa `-Wsl` per installare in WSL2).
- **Docker Compose**: Copia `.env.example` in `.env`, imposta le credenziali admin ed esegui `docker compose up -d --build`. Compose imposta `CASCADE_HOST_GATEWAY=true` in modo che `localhost` / `127.0.0.1` puntino a `host.docker.internal`.
- **Da sorgente**: `cp .env.example .env`, poi `cargo build --release && ./target/release/cascade-llm`.

### Configurazione dell'autenticazione admin e client

Le rotte admin di modifica (e le rotte di lettura della console con `CASCADE_STANDALONE=true`) bloccano le richieste (`403` / `401`) finché non viene configurata l'autenticazione in `.env`:

1. **Accesso console (`CASCADE_ADMIN_USER` + `CASCADE_ADMIN_PASSWORD_MD5`)**:
   - Linux: `printf '%s' 'la-tua-password-sicura' | md5sum | awk '{print $1}'`
   - macOS: `md5 -q -s 'la-tua-password-sicura'`
   - Rilascia un cookie `HttpOnly; SameSite=Lax` (`cascade_admin_session`) valido per `CASCADE_SESSION_TTL_SECS` (predefinito `86400`s).
2. **Chiave admin tramite header (`CASCADE_ADMIN_KEY`)**: Invia `x-cascade-admin-key: <segreto>` per script o `scripts/smoke.sh`.
3. **Chiave API client opzionale (`CASCADE_API_KEY`)**: Se impostata in modalità standalone, `/v1/*`, `/models`, `/model`, `/extraction/v1/*` e `/web/extraction/v1/*` richiedono `Authorization: Bearer <chiave>`, `x-api-key: <chiave>`, `?api_key=<chiave>` (solo WebSocket `/v1/realtime`) o una sessione admin attiva.

---

## 3. Studio (Chat, Immagini, Trascrizione, Voce)

Le schermate di **Studio** usano gli stessi identici endpoint `/v1/*` delle tue applicazioni:

- **Chat (`#chat`)**: Sessioni salvate localmente nel browser (`localStorage` — nessun salvataggio lato server). Supporta streaming SSE, prompt di sistema, selezione modello/rotta e rendering Markdown sicuro.
- **Image (`#image`)**: Prompt, dimensioni, seed e galleria collegati a `POST /v1/images/generations`.
- **Transcribe (`#transcribe`)**: Caricamento file o registrazione dal microfono (`POST /v1/audio/transcriptions`) con rilevamento automatico o scelta tra **100 lingue** e formati `json`, `verbose_json`, `text`, `srt`, `vtt`.
- **Speech (`#speech`)**: Sintesi vocale (`POST /v1/audio/speech`) con Supertonic 3 (**10 voci Supertonic** `F1`–`F5`, `M1`–`M5` più alias OpenAI e linguistici) in **31 lingue**, output WAV/MP3, controllo velocità (`0.5`–`2.0`), testo di esempio e riproduzione/download nel browser.

---

## 4. Motore locale e servizi con un clic (`#engine`)

Apri **Local engine** (`#engine`) per eseguire modelli localmente senza Docker né configurazioni Python manuali:

### Runtime locale `llama.cpp` e modelli
1. **Rilevamento hardware**: Rileva CPU, RAM e accelerazione NVIDIA (`CUDA`), AMD (`ROCm`), Intel (`SYCL`), `Vulkan` o Apple (`Metal`).
2. **Installazione runtime**: Fai clic su **Install / update llama.cpp** (oppure imposta `CASCADE_LLAMA_SERVER_BIN` su un eseguibile `llama-server` esistente).
3. **Scelta del modello**:
   - Scansiona `CASCADE_MODELS_DIR` (predefiniti: `./models/gguf`, `../models/gguf`, `./models`, `~/.cache/llama.cpp`) per file `.gguf` e abbina automaticamente eventuali proiettori vision `mmproj`.
   - Cerca e avvia repository **Hugging Face GGUF** direttamente dall'interfaccia (`HF_TOKEN` opzionale per modelli protetti).
4. **Avvio**: Scegli ruolo (`main`, `auxiliary`, `ocr`, `embeddings`, `rerank`, `extraction`, `rag_worker`), contesto e layer GPU (`-ngl`), quindi avvia.

### Servizi endpoint con un clic
Attiva i servizi locali audio e immagine da **Endpoint services**:

| Servizio | Endpoint | Modello / Motore | Impronta |
|---|---|---|---|
| **Speech-to-text** (`stt`) | `/v1/audio/transcriptions` | Whisper large-v3-turbo (fine-tuning tedesco) su Sherpa-ONNX (CPU int8) | ~1,1 GB |
| **Text-to-speech** (`tts`) | `/v1/audio/speech` | Supertonic 3 su Sherpa-ONNX (CPU int8, 31 lingue) | ~350 MB |
| **Image generation** (`image`) | `/v1/images/generations` | POCKET Z-Image Turbo (`Q4_0`) via `stable-diffusion.cpp` (solo CPU) | ~6,4 GB |

I servizi Python usano un ambiente isolato Python 3.12 gestito da `uv` in `CASCADE_LOCAL_DATA_DIR`. Per l'avvio automatico headless: `CASCADE_ENABLE_SERVICES=stt,tts,image` (o `all`).

---

## 5. Providers vs. Backends (differenza chiave)

| Aspetto | Providers (`#providers`) | Backends (`#backends`) |
|---|---|---|
| **Scopo** | Configurazione guidata di provider LLM cloud o locali | Registro nodi di basso livello per tutti i 10 ruoli |
| **Ruoli** | Ruoli chat `main` o `auxiliary` | `main`, `auxiliary`, `ocr`, `extraction`, `rag_worker`, `embeddings`, `rerank`, `transcription`, `speech`, `image` |
| **Verifica** | Esegue un test chat reale prima di salvare; sincronizza tramite `sync_provider_node` | Upsert diretto nel pool con controlli di salute continui |
| **Ideale per** | NVIDIA NIM, OpenRouter, OpenAI, Anthropic, Gemini, Ollama o server locali | Pool multi-nodo con pesi, endpoint interni, ruoli specializzati (OCR/immagini/audio/RAG) |

**Regola pratica:** Collegare un'API chat → **Providers**. Gestire pesi di pool o ruoli non-chat → **Backends**.

---

## 6. Configurazione passo-passo dei provider (`#providers`)

Apri **Providers** (`#providers`), fai clic su **+ Add Gateway Provider**, compila i campi, esegui **Test connection** e poi **Save provider**.

### Regole per le API key
- Le chiavi sono salvate solo lato server; l'interfaccia mostra solo lo stato mascherato (`****abcd`).
- Non incollare **mai** un segnaposto mascherato (`***...`) nel campo chiave: il server lo rifiuterà.
- Un prefisso iniziale `Bearer ` è accettato e rimosso automaticamente.
- Modificando un provider esistente, lasciare il campo chiave vuoto mantiene la chiave salvata.

### Configurazioni tipiche

- **NVIDIA NIM**: Tipo `OpenAI-compatible`, Base URL `https://integrate.api.nvidia.com/v1`, Modello es. `meta/llama-3.1-8b-instruct`.
- **OpenRouter**: Base URL `https://openrouter.ai/api/v1`, Modello es. `openai/gpt-4o-mini` o `anthropic/claude-3.5-sonnet`.
- **OpenAI**: Tipo `OpenAI`, Base URL `https://api.openai.com/v1`, Modello es. `gpt-4o-mini`.
- **Anthropic**: Tipo `Anthropic`, Base URL `https://api.anthropic.com`, Modello es. `claude-3-5-sonnet-latest`.
- **Gemini**: Tipo `Gemini`, usa l'URL predefinito mostrato nel modulo, Modello es. `gemini-2.5-flash`.
- **Ollama / `llama.cpp` locale**: Tipo `Ollama` o `Local (llama.cpp)`, Base URL `http://127.0.0.1:11434/v1` (o `:8080/v1`). **Nota Docker:** nel container `127.0.0.1` è il container stesso — usa `http://host.docker.internal:PORT/v1` o `CASCADE_HOST_GATEWAY=true`.
- **Pollinations**: Registra in **Backends** con `provider: "pollinations"` per testo (`https://text.pollinations.ai/openai`, modello `openai`) o immagini gratuite (`https://image.pollinations.ai`, modello `flux`).

---

## 7. Backends e ruoli dinamici (`#backends`)

I nodi attivi e sani in **Backends** hanno sempre la priorità sugli URL statici di fallback in `.env`:

| Ruolo canonico | Alias | Endpoint serviti | Controllo salute |
|---|---|---|---|
| `main` | `inference` | `/v1/chat/completions`, `/v1/messages` | `/health` |
| `auxiliary` | `aux` | Chat veloce, compressione, offload vision | `/health` |
| `ocr` | `vision` | Documenti e allegati nei messaggi | `/health` |
| `extraction` | — | `/extraction/v1/chat/completions` | `/health` |
| `rag_worker` | `rag` | `/v1/rag/extract` (`503` se assente) | `/health` |
| `embeddings` | `embedding` | `/v1/embeddings` | `/v1/models` |
| `rerank` | `reranker` | `/v1/rerank` | `/v1/models` |
| `transcription` | `stt` | `/v1/audio/transcriptions` | `/v1/models` |
| `speech` | `tts` | `/v1/audio/speech` | `/v1/models` |
| `image` | `img` | `/v1/images/generations` | `/v1/models` |

Alterna tra **`round_robin`** (pesato) e **`least_latency`** (EMA con riscaldamento automatico dei nuovi nodi). Usa **Probe all now**, **Refresh model names** e attiva/disattiva i nodi senza interruzioni.

---

## 8. Cloud Notebooks — Kaggle e Google Colab MCP (`#notebooks`)

In **Cloud notebooks** (`#notebooks`) puoi sfruttare GPU gratuite (`T4`, `T4x2`, `P100`, `L4`, `A100`) come nodi del gateway tramite MCP:

1. **Configurazione Kaggle**:
   - Genera un token `KGAT_...` nelle impostazioni dell'account Kaggle.
   - Inserisci **Username**, **API key** (`KGAT_...`) e l'URL MCP (`https://www.kaggle.com/mcp`) → **Save Kaggle credentials**.
2. **Configurazione Google Colab**:
   - URL MCP: `https://colaboratory.googleapis.com/mcp` (scope OAuth: `https://www.googleapis.com/auth/colaboratory`).
   - Inserisci etichetta account e token OAuth → **Save Colab credentials**.
3. **Quota e spegnimento automatico**:
   - Configura **Idle timeout** (predefinito `900` secondi = 15 minuti) e **Auto-stop** per proteggere le ore gratuite (predefinito `30` ore/settimana su Kaggle).
4. **Avvio e gestione**:
   - Scegli provider, ruolo (`main`, `auxiliary`, `ocr`, `image`, `transcription`, `speech`), acceleratore e modello GGUF → **Launch notebook**.
   - Cambia ruolo dal vivo, scarica il file `.ipynb`, associa un endpoint manualmente se necessario, arresta o elimina le istanze spente (**Delete** / **Clear stopped**).

---

## 9. Modelli (`#models`) e Topologia HUD (`#hud`)

- **Models (`#models`)**: Mostra **Active roles** (modelli verificati dal vivo per ciascun ruolo) e **Advertised models** (catalogo `/v1/models`). Per cambiare modello a un ruolo, aggiorna **Providers**, **Backends** o **Local engine**, poi fai clic su **Reload** in **Models**.
- **HUD Topology (`#hud`)**: Mappa interattiva in tempo reale con ingresso API, nucleo di routing e target attivi. Usa la barra **Send Ping** per verificare Chat, Anthropic Messages, TTS (riproduce WAV), STT/diarization (`test-ping.wav`), embeddings, rerank, estrazione e modelli, inclusi i modelli di ragionamento (`reasoning_content`).

---

## 10. Routing (`#routing`), Accesso esterno (`#access`) e Diagnostica (`#diagnostics`)

- **Routing (`#routing`)**: Impostazioni salvate in SQLite con effetto immediato:
  - **Complexity threshold** (`ROUTER_THRESHOLD`, predefinito `0.5`) e **Confidence threshold** (`CONFIDENCE_THRESHOLD`, predefinito `0.7`)
  - **Route tools to main** (`ROUTE_TOOLS_TO_LARGE`, predefinito `true`)
  - **Default route** (`""` Auto | `inference` | `auxiliary`)
  - **Hybrid routing** (`CASCADE_HYBRID_AUTO`) e **Simple-prompt length budget** (`CASCADE_HYBRID_AUX_MAX_CHARS`, predefinito `600`, `0` disabilita)
  - **Marker matching** (`substring` | `prefix`)
  - Gli header di risposta `x-cascade-route` e `x-cascade-node` mostrano il percorso seguito da ogni chiamata.
- **External access (`#access`)**: Copia gli URL base per OpenAI (`/v1`) e Anthropic/Claude Code (`/`), la matrice endpoint, gli snippet per **Claude Code** (`claude-netai-hybrid`, `claude-netai-main`, `claude-netai-aux`) e gestisci `CASCADE_API_KEY`.
- **Diagnostics (`#diagnostics`)**: Collegamenti diretti, pool `/extraction/v1`, contatori Prometheus (`/web/metrics`) ed endpoint grezzi (`/health`, `/metrics`).
