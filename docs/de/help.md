**Sprache:** [English](../en/help.md) | **Deutsch** | [Français](../fr/help.md) | [Italiano](../it/help.md) | [Español](../es/help.md) · **Siehe auch:** [Benutzer- & Administrationshandbuch](guide.md)

# Cascade LLM — Hilfe, FAQ & Fehlerbehebung

---

## 1. Schnelle Checkliste zur Überprüfung

Nach Installation oder Update prüfen Sie den Betrieb in sechs Schritten:

1. **Authentifizierung**: Sicherstellen, dass `CASCADE_ADMIN_PASSWORD_MD5` oder `CASCADE_ADMIN_KEY` in `.env` gesetzt ist und der Login unter `/web/` funktioniert.
2. **Provider / Lokale Engine**: Unter **Providers** (`#providers`) **Test connection** ausführen oder unter **Local engine** (`#engine`) prüfen, ob `llama-server` bzw. aktive Endpunktdienste als `running` gemeldet werden.
3. **Aktive Rollen**: Unter **Models** (`#models`) auf **Reload** klicken und prüfen, ob **Active roles** das erwartete Modell für `main` (und ggf. `auxiliary` / Audio / Bild) zeigt.
4. **Live-Ping**: In **HUD Topology** (`#hud`) über **Send Ping** einen echten Test gegen **Main LLM** (sowie TTS/STT falls aktiv) ausführen und `200 OK` mit echter Antwort prüfen.
5. **Studio-Test**: In **Studio → Chat** (`#chat`) eine kurze Testfrage senden und Streaming prüfen.
6. **CLI-Smoke-Test** *(optional)*: `scripts/smoke.sh http://127.0.0.1:3000 --key "$CASCADE_ADMIN_KEY" --all`.

---

## 2. Häufig gestellte Fragen (FAQ)

**Wann nutze ich Providers und wann Backends?**
Nutzen Sie **Providers** (`#providers`), um Standard-Chat-APIs (OpenAI, Anthropic, Gemini, NVIDIA NIM, OpenRouter, Ollama, lokales `llama.cpp`) als `main` oder `auxiliary` einzubinden. Nutzen Sie **Backends** (`#backends`), wenn Sie Multi-Node-Pools mit Gewichtung, eigene URLs/Pfade oder Spezialrollen (`ocr`, `image`, `embeddings`, `rerank`, `transcription`, `speech`, `extraction`, `rag_worker`) verwalten möchten.

**Wie wechsle ich das aktive Modell einer Rolle?**
Die Seite **Models** (`#models`) ist eine reine Statusansicht. Ändern Sie das Modell unter **Providers** (Modell + Rolle bearbeiten), **Backends** (Nodes aktivieren/deaktivieren) oder **Local engine** (anderes GGUF starten) und prüfen Sie anschließend unter **Models → Reload**.

**Wo werden Studio-Chats gespeichert?**
Ausschließlich im `localStorage` Ihres Browsers. Cascade speichert keine Chat-Verläufe auf dem Server (lediglich aggregierte Nutzungszähler, solange `CASCADE_USAGE_ENABLED=true` aktiv ist).

**Kann ich Cascade ohne eigene GPU betreiben?**
Ja: (a) mit CPU- oder quantisierten GGUF-Modellen in **Local engine** (`#engine`), (b) mit den CPU-basierten Ein-Klick-Diensten (Whisper int8 STT, Supertonic 3 int8 TTS, POCKET Z-Image Turbo CPU), (c) über Cloud-APIs in **Providers** oder (d) über kostenlose GPU-Notebooks in **Cloud notebooks** (Kaggle / Colab).

**Wie binde ich Claude Code oder Anthropic-SDKs an?**
Kopieren Sie unter **External access** (`#access`) die **Anthropic / Claude Code**-Konfiguration (`ANTHROPIC_BASE_URL` zeigt auf den Gateway-Ursprung ohne `/v1`). Über `claude-netai-hybrid` (Auto-Routing), `claude-netai-main` (`main`) und `claude-netai-aux` (`auxiliary`) steuern Sie die Route direkt.

**Werden API-Schlüssel oder Kaggle/Colab-Tokens jemals im Browser ausgegeben?**
Nein. Provider-Keys, Node-Bearer-Tokens und Notebook-Zugangsdaten bleiben serverseitig in SQLite und werden nur maskiert (`****abcd`) oder als Status-Boolean angezeigt. Einzig `CASCADE_API_KEY` besitzt unter **External access** eine admin-geschützte Enthüllungsfunktion.

**Warum schlägt `127.0.0.1` fehl, wenn Cascade in Docker läuft?**
Im Docker-Container verweist `127.0.0.1` auf den Container selbst. Docker Compose setzt `CASCADE_HOST_GATEWAY=true`, wodurch `localhost` / `127.0.0.1` / `[::1]` automatisch auf `host.docker.internal` umgeleitet werden.

**Warum liefern neue Endpunkte nach Code-Änderungen 404?**
Ein laufendes Binary oder Container lädt keine Änderungen automatisch nach. Bauen Sie neu und starten Sie den Prozess neu (`cargo build --release` + `./start.sh` bzw. `docker compose up -d --build`).

---

## 3. Fehlerbehebung (Troubleshooting)

| Symptom / Meldung | Mögliche Ursache | Lösung |
|---|---|---|
| `"Please enter the full API key, not the masked placeholder"` | Ein maskierter Platzhalter (`***...` / `****abcd`) wurde eingefügt | Vollständigen API-Schlüssel einfügen. Beim Bearbeiten eines Providers das Key-Feld leer lassen, um den alten Key zu behalten. |
| API-Schlüssel beginnt mit `Bearer ` | Header komplett kopiert | Kein Problem — Cascade entfernt ein vorangestelltes `Bearer ` automatisch. |
| `401 Unauthorized` auf `/v1/*` | `CASCADE_API_KEY` im Standalone-Modus gesetzt, aber fehlt/falsch | `Authorization: Bearer $CASCADE_API_KEY` oder `x-api-key: $CASCADE_API_KEY` mitsenden. |
| `403 Forbidden` bei Admin-Aktionen | Weder `CASCADE_ADMIN_PASSWORD_MD5` noch `CASCADE_ADMIN_KEY` gesetzt, oder CSRF-Origin-Fehler | Admin-Zugangsdaten in `.env` setzen, `x-cascade-admin-key` senden oder über die Anmeldemaske derselben Origin einloggen. |
| `404 Not Found` bei Provider-Test / Chat | Falsche Base-URL (z. B. `/v1` fehlt) oder falsche Modell-ID | URL und Modell-ID prüfen (**Load models** nutzen). Bei neuen Gateway-Routen Binary/Container neu bauen. |
| `429 Too Many Requests` | Zu viele fehlgeschlagene Logins pro IP oder Tenant-Limit (`CASCADE_TENANT_MAX_CONCURRENCY`) erreicht | Bei Login ~60 s warten; sonst `Retry-After`-Header beachten bzw. `CASCADE_TENANT_CONCURRENCY_BY_PLAN` anpassen. |
| `503 Service Unavailable` / Verbindungsfehler | Upstream offline, durch Health-Prober herabgestuft, kein `rag_worker` aktiv oder `127.0.0.1` in Docker | Dienststatus prüfen, in **Backends** (`#backends`) **Probe all now** klicken, für `/v1/rag/extract` einen `rag_worker` registrieren oder in Docker `host.docker.internal` nutzen. |
| Lokaler `llama-server` startet nicht / OOM | Kontextlänge (`-c`) oder GPU-Layer (`-ngl`) übersteigen VRAM | **Context tokens** (z. B. `4096`) oder **GPU layers** reduzieren oder kleinere Quantisierung (`Q4_K_M`) wählen; Logs unter `#engine` prüfen. |
| POCKET Z-Image reagiert sehr langsam | Reine CPU-Berechnung (`stable-diffusion.cpp`) | Auf älteren CPUs normal (ca. 2 Minuten pro Schritt bei 256 px). Für schnelle Generierung GPU-Node oder `provider: "pollinations"` nutzen. |
| Cloud-Notebook-Start oder Auth scheitert | Kaggle-Key startet nicht mit `KGAT_`, falsche MCP-URL/OAuth-Scope oder Kontingent erschöpft | `KGAT_`-Token (`https://www.kaggle.com/mcp`) bzw. gültiges Colab-OAuth-Token (`https://colaboratory.googleapis.com/mcp`) prüfen und Quote in `#notebooks` kontrollieren. |
| HUD-Ping zeigt bei Reasoning-Modell leeren Text | Modell verbraucht `max_tokens` in `reasoning_content` oder älteres Build | Aktuelles Build verwenden (wertet `reasoning_content` aus und vergibt ausreichend Token). |

---

## 4. Schnellübersicht der Konsolenbereiche

| Reiter | Anker | Funktion |
|---|---|---|
| **Chat** | `#chat` | Interaktiver Chat im Browser-`localStorage` |
| **Image** | `#image` | Bildgenerierung über `/v1/images/generations` |
| **Transcribe** | `#transcribe` | Spracherkennung in 100 Sprachen (Mikrofon oder Datei-Upload) |
| **Speech** | `#speech` | Supertonic-3-TTS in 31 Sprachen & zahlreichen Stimmen |
| **Overview** | `#overview` | Statusübersicht, Endpunkt-Zähler, Fallbacks, Routing-Selbsttest |
| **HUD Topology** | `#hud` | Interaktiver Routing-Graph mit Send-Ping-Tester |
| **Backends** | `#backends` | Node-Registry für alle 10 Rollen, Probes, Gewichtung & Strategie |
| **Local engine** | `#engine` | Hardware-Scan, `llama.cpp`-Installer, Hugging-Face-GGUF-Start, STT/TTS/Bild-Schalter |
| **GPU fleet** | `#fleet` | Optionaler NetAI-GPU-Provisioner: Instanzen, Angebote, Budget & Kosten |
| **Cloud notebooks** | `#notebooks` | Kaggle & Colab MCP-Zugangsdaten, Notebook-Start, Kontingent & Auto-Stop |
| **Providers** | `#providers` | Chat-Provider anlegen, testen, bearbeiten, Schlüssel rotieren, Modelle laden |
| **Models** | `#models` | Live abgefragte aktive Rollenmodelle und `/v1/models`-Katalog |
| **External access** | `#access` | Basis-URLs für OpenAI / Anthropic, Endpunkt-Matrix & API-Keys |
| **Routing** | `#routing` | Schwellenwerte, Standardroute, Hybrid-Routing & Marker-Modus |
| **Diagnostics** | `#diagnostics` | Direkte Bindings, `/extraction/v1`-Pool, Prometheus-Metriken, Roh-Links |
| **Help & Docs** | `#help` | Integrierte mehrsprachige Dokumentation, FAQ & Referenzen |

---

## 5. Technische Referenzen

- [Konfigurationsreferenz (Alle Env-Vars & YAML-Schema)](../configuration.md)
- [Routing- & Reasoning-Einstellungen](../routing-settings.md)
- [Dynamische Upstreams & Node-Verwaltung](../dynamic-upstreams.md)
- [Anthropic Messages API Kompatibilität](../anthropic-api.md)
- [Kaggle & Colab Notebook-Backends (MCP)](../notebooks-mcp.md)
- [Native macOS-Inferenz](../native-macos-gateway.md)
