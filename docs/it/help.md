**Lingua:** [English](../en/help.md) | [Deutsch](../de/help.md) | [Français](../fr/help.md) | **Italiano** | [Español](../es/help.md) · **Vedi anche:** [Guida utente e amministratore](guide.md)

# Cascade LLM — Aiuto, FAQ e risoluzione problemi

---

## 1. Lista di verifica rapida

Dopo l'installazione o un aggiornamento, verifica il funzionamento in sei passaggi:

1. **Autenticazione**: Controlla che `CASCADE_ADMIN_PASSWORD_MD5` o `CASCADE_ADMIN_KEY` sia impostato in `.env` e di poter accedere a `/web/`.
2. **Provider / Motore locale**: In **Providers** (`#providers`) esegui **Test connection** oppure verifica in **Local engine** (`#engine`) che `llama-server` e i servizi endpoint risultino `running`.
3. **Ruoli attivi**: Apri **Models** (`#models`), clicca **Reload** e verifica che **Active roles** mostri il modello atteso per `main` (e per eventuali altri ruoli).
4. **Ping dal vivo**: In **HUD Topology** (`#hud`), esegui **Send Ping** su **Main LLM** (e su TTS/STT se attivi) confermando `200 OK` e una risposta valida.
5. **Test Studio**: Invia un messaggio in **Studio → Chat** (`#chat`) e controlla lo streaming della risposta.
6. **Test CLI completo** *(opzionale)*: `scripts/smoke.sh http://127.0.0.1:3000 --key "$CASCADE_ADMIN_KEY" --all`.

---

## 2. Domande frequenti (FAQ)

**Quando usare Providers rispetto a Backends?**
Usa **Providers** (`#providers`) per configurare API chat standard (OpenAI, Anthropic, Gemini, NVIDIA NIM, OpenRouter, Ollama, `llama.cpp` locale) sui ruoli `main` o `auxiliary`. Usa **Backends** (`#backends`) per pool con più nodi e pesi, percorsi personalizzati o ruoli specializzati (`ocr`, `image`, `embeddings`, `rerank`, `transcription`, `speech`, `extraction`, `rag_worker`).

**Come cambio il modello utilizzato da un ruolo?**
La pagina **Models** (`#models`) è di sola lettura. Modifica il modello in **Providers** (modello + ruolo), **Backends** (attiva/disattiva o aggiungi nodi) o **Local engine** (avvia un altro GGUF), poi torna in **Models** e clicca **Reload**.

**Dove vengono salvate le chat dello Studio?**
Solo nel `localStorage` del browser. Cascade non salva la cronologia delle chat Studio sul server (registra solo contatori aggregati di utilizzo se `CASCADE_USAGE_ENABLED=true`).

**Posso usare Cascade senza una GPU dedicata?**
Sì: (a) eseguendo modelli GGUF su CPU in **Local engine** (`#engine`), (b) attivando i servizi CPU con un clic (Whisper int8 STT, Supertonic 3 int8 TTS, POCKET Z-Image Turbo CPU), (c) collegando provider cloud in **Providers** oppure (d) avviando notebook GPU gratuiti su Kaggle o Colab in **Cloud notebooks** (`#notebooks`).

**Come collego Claude Code o gli SDK Anthropic?**
Apri **External access** (`#access`) e copia la configurazione **Anthropic / Claude Code** (`ANTHROPIC_BASE_URL` sull'origine di Cascade senza `/v1`). I nomi modello `claude-netai-hybrid` (auto), `claude-netai-main` (`main`) e `claude-netai-aux` (`auxiliary`) selezionano direttamente il routing.

**Le API key e i token Kaggle/Colab vengono mai inviati al browser?**
No. Chiavi, bearer token e credenziali notebook restano lato server in SQLite e vengono mostrati solo mascherati (`****abcd`) o come stati booleani. Solo `CASCADE_API_KEY` ha un pulsante di visualizzazione riservato agli admin in **External access**.

**Perché `127.0.0.1` non funziona quando Cascade gira in Docker?**
Dentro un container Docker, `127.0.0.1` indica il container stesso e non la macchina host. Docker Compose attiva `CASCADE_HOST_GATEWAY=true`, convertendo automaticamente `localhost` / `127.0.0.1` / `[::1]` in `host.docker.internal`.

**Ho modificato il codice sorgente o aggiornato il repo: perché le nuove rotte danno 404?**
Un binario o container già in esecuzione non ricarica il codice dal disco. Ricompila e riavvia (`cargo build --release` + `./start.sh`, oppure `docker compose up -d --build`).

---

## 3. Risoluzione dei problemi comuni

| Sintomo / Errore | Causa probabile | Soluzione |
|---|---|---|
| `"Please enter the full API key, not the masked placeholder"` | È stato incollato un valore mascherato (`***...` / `****abcd`) | Incolla la chiave completa. Modificando un provider senza cambiare chiave, lascia il campo vuoto. |
| La chiave inizia con `Bearer ` | Copiato l'intero header | Nessun problema — Cascade rimuove automaticamente il prefisso `Bearer `. |
| `401 Unauthorized` su `/v1/*` | `CASCADE_API_KEY` attivo in modalità standalone ma assente o errato | Invia `Authorization: Bearer $CASCADE_API_KEY` o `x-api-key: $CASCADE_API_KEY`. |
| `403 Forbidden` sulle azioni admin | Né `CASCADE_ADMIN_PASSWORD_MD5` né `CASCADE_ADMIN_KEY` configurati, o origine CSRF non valida | Configura le credenziali admin in `.env`, invia `x-cascade-admin-key`, oppure accedi dalla stessa origine. |
| `404 Not Found` su test provider / chat | Base URL errata (`/v1` mancante o extra) o model ID inesistente | Controlla URL e modello (**Load models** in **Providers**). Per nuove rotte del gateway, ricompila e riavvia. |
| `429 Too Many Requests` | Troppi accessi falliti dall'IP o limite tenant raggiunto (`CASCADE_TENANT_MAX_CONCURRENCY`) | Attendi ~60 s dopo login errati oppure rispetta `Retry-After` / aumenta `CASCADE_TENANT_CONCURRENCY_BY_PLAN`. |
| `503 Service Unavailable` / connessione rifiutata | Upstream spento, declassato dal health probe, nessun `rag_worker` attivo o `127.0.0.1` in Docker | Verifica il backend, clicca **Probe all now** in **Backends**, registra un `rag_worker` per `/v1/rag/extract`, o usa `host.docker.internal` in Docker. |
| `llama-server` locale va in OOM o non parte | Contesto o layer GPU (`-ngl`) superiori alla VRAM | Riduci **Context tokens** (es. `4096`), abbassa `-ngl` o usa una quantizzazione minore (`Q4_K_M`); controlla i log in `#engine`. |
| POCKET Z-Image è lento | Diffusione solo su CPU (`stable-diffusion.cpp`) | Normale su CPU datate (~2 min per step a 256 px). Usa un nodo GPU o `provider: "pollinations"` per immagini rapide. |
| Avvio o autenticazione Cloud Notebook fallita | Token Kaggle non inizia con `KGAT_`, URL MCP/scope OAuth Colab errato o quota esaurita | Usa un token `KGAT_` (`https://www.kaggle.com/mcp`), verifica il token Colab (`https://colaboratory.googleapis.com/mcp`) e controlla la quota in `#notebooks`. |
| Ping HUD vuoto su un modello reasoning | Il modello ha consumato `max_tokens` in `reasoning_content` | Usa una build recente (estrae `reasoning_content` e imposta token sufficienti). |

---

## 4. Mappa rapida della console

| Scheda | Hash | Funzione |
|---|---|---|
| **Chat** | `#chat` | Chat interattiva salvata nel `localStorage` del browser |
| **Image** | `#image` | Generazione immagini tramite `/v1/images/generations` |
| **Transcribe** | `#transcribe` | Trascrizione vocale in 100 lingue (microfono o file) |
| **Speech** | `#speech` | Sintesi vocale Supertonic 3 in 31 lingue e più voci |
| **Overview** | `#overview` | Stato generale, contatori per endpoint, fallback e autotest |
| **HUD Topology** | `#hud` | Grafo visuale interattivo e tester Send Ping |
| **Backends** | `#backends` | Registro nodi per tutti i 10 ruoli, probe, pesi e strategia |
| **Local engine** | `#engine` | Scansione hardware, `llama.cpp`, GGUF Hugging Face, servizi STT/TTS/Image |
| **GPU fleet** | `#fleet` | Provisioner GPU NetAI opzionale: istanze, offerte, budget e spesa |
| **Cloud notebooks** | `#notebooks` | Credenziali Kaggle e Colab MCP, avvio notebook, quota e auto-stop |
| **Providers** | `#providers` | Aggiunta, test, modifica, rotazione chiavi e scoperta modelli |
| **Models** | `#models` | Modelli attivi rilevati per ruolo e catalogo `/v1/models` |
| **External access** | `#access` | URL base OpenAI / Anthropic, matrice endpoint e chiavi API |
| **Routing** | `#routing` | Soglie complessità/confidenza, rotta predefinita, modalità ibrida e marker |
| **Diagnostics** | `#diagnostics` | Binding diretti, pool `/extraction/v1`, metriche Prometheus, link grezzi |
| **Help & Docs** | `#help` | Documentazione multilingue integrata, FAQ e riferimenti tecnici |

---

## 5. Riferimenti tecnici

- [Riferimento configurazione (tutte le variabili env e schema YAML)](../configuration.md)
- [Impostazioni di routing e reasoning](../routing-settings.md)
- [Upstream dinamici e gestione nodi](../dynamic-upstreams.md)
- [Compatibilità API Anthropic Messages](../anthropic-api.md)
- [Backend Notebook Kaggle e Colab (MCP)](../notebooks-mcp.md)
- [Configurazione inferenza nativa macOS](../native-macos-gateway.md)
