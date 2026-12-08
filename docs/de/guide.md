**Sprache:** [English](../en/guide.md) | **Deutsch** | [Français](../fr/guide.md) | [Italiano](../it/guide.md) | [Español](../es/guide.md) · **Siehe auch:** [Hilfe, FAQ & Fehlerbehebung](help.md)

# Cascade LLM — Benutzer- & Administrationshandbuch

Cascade LLM ist ein eigenständiges KI-Gateway in Rust (eine einzige ausführbare Datei) inklusive integrierter KI-Arbeitsumgebung (**Studio**). Es stellt OpenAI-kompatible (`/v1/*`), Anthropic-kompatible (`/v1/messages`), Audio-, Bild-, Embedding-, Rerank- und RAG-Endpunkte unter einer stabilen Adresse bereit — zusammen mit der eingebauten Web-Konsole unter `/`, `/web/` oder `/cascade/`.

---

## 1. Konsolenübersicht & Betriebsmodi

Cascade unterstützt zwei Betriebsmodi über `CASCADE_STANDALONE`:

- **Standalone-Modus (`CASCADE_STANDALONE=true`)**: Läuft vollständig aus einer Binärdatei mit SQLite-Datenbank (`./cascade.db` oder `/data/cascade.db`), integriertem Dunkel-/Hell-Design, Sprachumschalter (`EN / DE / FR / IT / ES`), lokalem `llama.cpp`-Starter samt Ein-Klick-Diensten sowie MD5-/API-Key-Authentifizierung. Stack-spezifische Ansichten (`GPU-Flotte` und Host-Engine-Telemetrie) bleiben ausgeblendet, sofern `GPU_PROVISIONER_URL` bzw. `STACK_HEALTH_URL` nicht explizit gesetzt sind.
- **NetAI-Stack-Modus (`CASCADE_STANDALONE=false`)**: Fungiert als zentrales Gateway im NetAI Stack SE (über Caddy unter `/cascade/*`), verbunden mit GPU-Provisioner, Host-Engine und nutzerbezogenem Abrechnungsportal (`nbk_...`-Schlüssel).

Die linke Seitenleiste gliedert alle Bereiche in sechs Gruppen:

- **Studio**: `#chat`, `#image`, `#transcribe`, `#speech`
- **Betrieb (Operate)**: `#overview`, `#hud`, `#backends`, `#engine`, `#fleet` *(optional)*, `#notebooks`
- **Versorgung (Supply)**: `#providers`, `#models`
- **Verbindung (Connect)**: `#access`
- **Konfiguration (Configure)**: `#routing`, `#diagnostics`
- **Support**: `#help` (mehrsprachiges Handbuch, FAQ & technische Referenzen)

---

## 2. Installation & Authentifizierung

### Schnelle Installationswege

- **Einzeilen-Installer (Linux / macOS / WSL2)**:
  `curl -fsSL https://raw.githubusercontent.com/netai369/cascade-llm/main/install.sh | bash`
  Optionen (`bash -s --`): `--dir <Pfad>` (Standard `$HOME/.cascade-llm`), `--port <Port>` (Standard `3000`), `--version <Tag>`, `--from-source`, `--no-start`.
- **Windows (PowerShell)**:
  `irm https://raw.githubusercontent.com/netai369/cascade-llm/main/install.ps1 | iex` (mit `-Wsl` für die Installation in WSL2).
- **Docker Compose**: `.env.example` nach `.env` kopieren, Admin-Zugangsdaten setzen und `docker compose up -d --build` ausführen. Compose setzt automatisch `CASCADE_HOST_GATEWAY=true`, damit `localhost` / `127.0.0.1` auf `host.docker.internal` umgeschrieben werden.
- **Aus dem Quellcode**: `cp .env.example .env`, danach `cargo build --release && ./target/release/cascade-llm`.

### Admin- und Client-Authentifizierung einrichten

Schreibende Admin-Endpunkte (sowie Lese-Endpunkte der Konsole bei `CASCADE_STANDALONE=true`) blockieren standardmäßig (`403` / `401`), bis Zugangsdaten in `.env` hinterlegt sind:

1. **Konsolen-Login (`CASCADE_ADMIN_USER` + `CASCADE_ADMIN_PASSWORD_MD5`)**:
   - Linux: `printf '%s' 'ihr-starkes-passwort' | md5sum | awk '{print $1}'`
   - macOS: `md5 -q -s 'ihr-starkes-passwort'`
   - Erzeugt ein `HttpOnly; SameSite=Lax`-Cookie (`cascade_admin_session`) mit Gültigkeit `CASCADE_SESSION_TTL_SECS` (Standard `86400`s).
2. **Header-Admin-Key (`CASCADE_ADMIN_KEY`)**: Für Skripte oder `scripts/smoke.sh` via Header `x-cascade-admin-key: <Geheimnis>`.
3. **Optionaler Client-API-Key (`CASCADE_API_KEY`)**: Im Standalone-Modus verlangen `/v1/*`, `/models`, `/model`, `/extraction/v1/*` und `/web/extraction/v1/*` dann `Authorization: Bearer <Key>`, `x-api-key: <Key>`, `?api_key=<Key>` (nur WebSocket `/v1/realtime`) oder eine aktive Admin-Sitzung.

---

## 3. Studio (Chat, Bild, Transkription, Sprache)

Die **Studio**-Ansichten nutzen direkt dieselben Gateway-Endpunkte wie externe SDKs:

- **Chat (`#chat`)**: Mehrere Sitzungen lokal im Browser (`localStorage` — keine Speicherung auf dem Server). Unterstützt SSE-Streaming, System-Prompts, Modell-/Routenwahl und sichere Markdown-Darstellung.
- **Bild (`#image`)**: Prompt, Auflösung, Seed und Galerie über `POST /v1/images/generations`.
- **Transkription (`#transcribe`)**: Audio-Upload oder Mikrofonaufnahme (`POST /v1/audio/transcriptions`) mit automatischer Erkennung oder Auswahl aus **100 Sprachen** sowie den Formaten `json`, `verbose_json`, `text`, `srt` und `vtt`.
- **Sprache / TTS (`#speech`)**: Sprachsynthese (`POST /v1/audio/speech`) mit Supertonic 3 (**10 Supertonic-Stimmen** `F1`–`F5`, `M1`–`M5` sowie OpenAI- und Sprach-Aliase) in **31 Sprachen**, WAV/MP3-Ausgabe, Geschwindigkeitsregler (`0.5`–`2.0`), Beispieltext-Button und direkter Wiedergabe/Download.

---

## 4. Lokale Engine & Ein-Klick-Dienste (`#engine`)

Unter **Lokale Engine** (`#engine`) betreiben Sie Modelle lokal ohne Docker oder manuelle Python-Umgebung:

### Lokale `llama.cpp`-Laufzeit & Modelle
1. **Hardware-Erkennung**: Ermittelt CPU, RAM sowie NVIDIA (`CUDA`), AMD (`ROCm`), Intel (`SYCL`), `Vulkan` oder Apple (`Metal`).
2. **Laufzeit installieren**: Klicken Sie auf **Install / update llama.cpp** (oder setzen Sie `CASCADE_LLAMA_SERVER_BIN` auf ein vorhandenes `llama-server`-Binary).
3. **Modellauswahl**:
   - Durchsucht `CASCADE_MODELS_DIR` (Standard: `./models/gguf`, `../models/gguf`, `./models`, `~/.cache/llama.cpp`) nach `.gguf`-Dateien und koppelt benachbarte `mmproj`-Dateien für Vision automatisch.
   - Integrierte **Hugging-Face-GGUF-Suche** direkt in der Oberfläche (für geschützte Modelle `HF_TOKEN` setzen).
4. **Starten**: Zielrolle (`main`, `auxiliary`, `ocr`, `embeddings`, `rerank`, `extraction`, `rag_worker`), Kontextlänge und GPU-Layer (`-ngl`) wählen und starten. Laufende Instanzen werden sofort per Health-Check geprüft und registriert.

### Ein-Klick-Endpunktdienste
Aktivieren Sie lokale Audio- und Bilddienste per Schalter unter **Endpoint services**:

| Dienst | Endpunkt | Modell / Engine | Speicherbedarf |
|---|---|---|---|
| **Speech-to-Text** (`stt`) | `/v1/audio/transcriptions` | Whisper large-v3-turbo (Deutsch-Finetune) mit Sherpa-ONNX (CPU int8) | ca. 1,1 GB |
| **Text-to-Speech** (`tts`) | `/v1/audio/speech` | Supertonic 3 mit Sherpa-ONNX (CPU int8, 31 Sprachen) | ca. 350 MB |
| **Bildgenerierung** (`image`) | `/v1/images/generations` | POCKET Z-Image Turbo (`Q4_0`) über `stable-diffusion.cpp` (nur CPU) | ca. 6,4 GB |

Python-Dienste nutzen eine private `uv`-verwaltete Python-3.12-Umgebung in `CASCADE_LOCAL_DATA_DIR`, ohne das System-Python zu verändern. Für automatischen Start ohne UI: `CASCADE_ENABLE_SERVICES=stt,tts,image` (oder `all`).

---

## 5. Providers vs. Backends (Wichtiger Unterschied)

| Merkmal | Providers (`#providers`) | Backends (`#backends`) |
|---|---|---|
| **Zweck** | Komfortable Einrichtung von Cloud- oder lokalen Chat-LLM-APIs | Direkte Node-Verwaltung für alle 10 Routing-Rollen |
| **Rollen** | Chat-Rollen `main` oder `auxiliary` | `main`, `auxiliary`, `ocr`, `extraction`, `rag_worker`, `embeddings`, `rerank`, `transcription`, `speech`, `image` |
| **Prüfung** | Führt vor dem Speichern einen Live-Chat-Test durch und synchronisiert über `sync_provider_node` | Direkte Registrierung im Pool mit laufenden Hintergrund-Health-Probes |
| **Empfohlen für** | NVIDIA NIM, OpenRouter, OpenAI, Anthropic, Gemini, Ollama oder lokalen Chat-Server | Multi-Node-Pools mit Gewichtung, interne Pfade, Spezialrollen (OCR/Bild/Audio/RAG) |

**Faustregel:** Chat-Anbieter hinzufügen → **Providers**. Spezifischen Pool, Gewicht oder Nicht-Chat-Rolle verwalten → **Backends**.

---

## 6. Schritt-für-Schritt-Einrichtung von Providern (`#providers`)

Öffnen Sie **Providers** (`#providers`), klicken Sie auf **+ Add Gateway Provider**, füllen Sie das Formular aus und wählen Sie **Test connection** → **Save provider**.

### Regeln für API-Schlüssel
- Schlüssel werden ausschließlich serverseitig gespeichert; die UI zeigt nur einen maskierten Status (`****abcd`).
- Geben Sie **niemals** einen maskierten Platzhalter (`***...`) erneut ein — der Server lehnt maskierte Werte ab.
- Ein vorangestelltes `Bearer ` wird akzeptiert und automatisch entfernt.
- Beim Bearbeiten eines bestehenden Providers bleibt der gespeicherte Schlüssel erhalten, wenn das Feld leer bleibt.

### Gängige Konfigurationen

- **NVIDIA NIM**: Typ `OpenAI-compatible`, Base URL `https://integrate.api.nvidia.com/v1`, Modell z. B. `meta/llama-3.1-8b-instruct`.
- **OpenRouter**: Base URL `https://openrouter.ai/api/v1`, Modell z. B. `openai/gpt-4o-mini` oder `anthropic/claude-3.5-sonnet`.
- **OpenAI**: Typ `OpenAI`, Base URL `https://api.openai.com/v1`, Modell z. B. `gpt-4o-mini`.
- **Anthropic**: Typ `Anthropic`, Base URL `https://api.anthropic.com`, Modell z. B. `claude-3-5-sonnet-latest`.
- **Gemini**: Typ `Gemini`, Standard-Gemini-URL verwenden, Modell z. B. `gemini-2.5-flash`.
- **Ollama / Lokales `llama.cpp`**: Typ `Ollama` oder `Local (llama.cpp)`, Base URL `http://127.0.0.1:11434/v1` (bzw. `:8080/v1`). **Docker-Hinweis:** Innerhalb eines Containers zeigt `127.0.0.1` auf den Container selbst — verwenden Sie `http://host.docker.internal:PORT/v1` oder aktivieren Sie `CASCADE_HOST_GATEWAY=true`.
- **Pollinations**: Unter **Backends** mit `provider: "pollinations"` registrieren (Text über `https://text.pollinations.ai/openai`, Modell `openai`; kostenlose Bilder über `https://image.pollinations.ai`, Modell `flux`).

---

## 7. Backends & Dynamische Upstream-Rollen (`#backends`)

Registrierte, gesunde Nodes in **Backends** haben stets Vorrang vor statischen `.env`-Fallback-URLs:

| Kanonische Rolle | Aliase | Bediente Endpunkte | Health-Probe |
|---|---|---|---|
| `main` | `inference` | `/v1/chat/completions`, `/v1/messages` | `/health` |
| `auxiliary` | `aux` | Schneller Chat, Komprimierung, Vision-Offload | `/health` |
| `ocr` | `vision` | Dokument- und Dateianhang-Payloads | `/health` |
| `extraction` | — | `/extraction/v1/chat/completions` | `/health` |
| `rag_worker` | `rag` | `/v1/rag/extract` (`503`, wenn kein Worker aktiv) | `/health` |
| `embeddings` | `embedding` | `/v1/embeddings` | `/v1/models` |
| `rerank` | `reranker` | `/v1/rerank` | `/v1/models` |
| `transcription` | `stt` | `/v1/audio/transcriptions` | `/v1/models` |
| `speech` | `tts` | `/v1/audio/speech` | `/v1/models` |
| `image` | `img` | `/v1/images/generations` | `/v1/models` |

Wählen Sie als Strategie **`round_robin`** (gewichtet) oder **`least_latency`** (EMA, mit automatischem Aufwärmen neu registrierter Nodes). Über **Probe all now**, **Refresh model names** und Aktivieren/Deaktivieren steuern Sie Pools ohne Ausfallzeit.

---

## 8. Cloud-Notebooks — Kaggle & Google Colab MCP (`#notebooks`)

Über **Cloud notebooks** (`#notebooks`) binden Sie kostenlose GPU-Laufzeiten (`T4`, `T4x2`, `P100`, `L4`, `A100`) direkt über MCP als Routing-Nodes ein:

1. **Kaggle einrichten**:
   - In den Kaggle-Kontoeinstellungen einen `KGAT_...`-Token erstellen.
   - **Username**, **API key** (`KGAT_...`) und optional die MCP-URL (`https://www.kaggle.com/mcp`) eintragen → **Save Kaggle credentials**.
2. **Google Colab einrichten**:
   - MCP-URL: `https://colaboratory.googleapis.com/mcp` (OAuth-Scope: `https://www.googleapis.com/auth/colaboratory`).
   - Kontobezeichnung und OAuth-Token eingeben → **Save Colab credentials**.
3. **Kontingent & Leerlauf-Abschaltung**:
   - **Idle timeout** (Standard `900` Sekunden = 15 Minuten) und **Auto-stop** schützen das kostenlose Stundenbudget (Standard `30` Std./Woche bei Kaggle).
4. **Starten & Verwalten**:
   - Provider, Rolle (`main`, `auxiliary`, `ocr`, `image`, `transcription`, `speech`), Beschleuniger und GGUF-Modell wählen → **Launch notebook**.
   - Rollen im laufenden Betrieb wechseln, `.ipynb` herunterladen, Endpunkte bei Bedarf manuell anhängen, Instanzen stoppen oder über **Delete** / **Clear stopped** entfernen.

---

## 9. Models (`#models`) & HUD Topology (`#hud`)

- **Models (`#models`)**: Zeigt unter **Active roles** die tatsächlich live geprobten Modelle pro Rolle sowie unter **Advertised models** den `/v1/models`-Katalog. Ein Modellwechsel erfolgt über **Providers**, **Backends** oder **Local engine** — anschließend unter **Models** mit **Reload** bestätigen.
- **HUD Topology (`#hud`)**: Interaktive Live-Ansicht aller Ingress-Endpunkte, des Routing-Kerns und der aktiven Backends. Mit **Send Ping** (oder Klick auf Knoten) testen Sie Chat, Anthropic Messages, TTS (spielt WAV direkt ab), STT/Diarization (`test-ping.wav`), Embeddings, Rerank, Extraktion und Model-Discovery. Reasoning-Modelle (`reasoning_content`) werden unterstützt.

---

## 10. Routing (`#routing`), Externer Zugriff (`#access`) & Diagnose (`#diagnostics`)

- **Routing (`#routing`)**: Live-Einstellungen (in SQLite gespeichert):
  - **Complexity threshold** (`ROUTER_THRESHOLD`, Standard `0.5`) & **Confidence threshold** (`CONFIDENCE_THRESHOLD`, Standard `0.7`)
  - **Route tools to main** (`ROUTE_TOOLS_TO_LARGE`, Standard `true`)
  - **Default route** (`""` Auto | `inference` | `auxiliary`)
  - **Hybrid routing** (`CASCADE_HYBRID_AUTO`) & **Simple-prompt length budget** (`CASCADE_HYBRID_AUX_MAX_CHARS`, Standard `600`, `0` deaktiviert)
  - **Marker matching** (`substring` | `prefix`)
  - Die Antwort-Header `x-cascade-route` und `x-cascade-node` zeigen die genaue Routing-Entscheidung.
- **External access (`#access`)**: Fertige Basis-URLs für OpenAI (`/v1`) und Anthropic/Claude Code (`/`), Endpunkt-Matrix, Kopier-Snippets (`claude-netai-hybrid`, `claude-netai-main`, `claude-netai-aux`) sowie kontrollierte Anzeige von `CASCADE_API_KEY`.
- **Diagnostics (`#diagnostics`)**: Direkte Bindings, `/extraction/v1`-Backends, geparste Prometheus-Zähler (`/web/metrics`) und Roh-Endpunkte (`/health`, `/metrics`).
