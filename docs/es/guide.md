**Idioma:** [English](../en/guide.md) | [Deutsch](../de/guide.md) | [Français](../fr/guide.md) | [Italiano](../it/guide.md) | **Español** · **Ver también:** [Ayuda, FAQ y solución de problemas](help.md)

# Cascade LLM — Guía de usuario y administración

Cascade LLM es una pasarela de IA en Rust en un único binario que también funciona como estación de trabajo de IA autónoma (**Studio**). Expone puntos de acceso compatibles con OpenAI (`/v1/*`), Anthropic (`/v1/messages`), audio, imagen, embeddings, reranking y RAG tras una única dirección estable, junto con una consola web integrada en `/`, `/web/` o `/cascade/`.

---

## 1. Resumen de la consola y modos de despliegue

Cascade funciona en dos modos controlados por `CASCADE_STANDALONE`:

- **Modo autónomo (`CASCADE_STANDALONE=true`)**: Todo se ejecuta en un único binario con persistencia SQLite (`./cascade.db` o `/data/cascade.db`), temas oscuro y claro integrados, selector de idioma (`EN / DE / FR / IT / ES`), lanzador local de `llama.cpp` + servicios en un clic y autenticación MD5 / clave API. Las pestañas exclusivas del stack (`GPU fleet` y telemetría del motor anfitrión) permanecen ocultas salvo que se configuren `GPU_PROVISIONER_URL` o `STACK_HEALTH_URL`.
- **Modo NetAI Stack (`CASCADE_STANDALONE=false`)**: Actúa como puerta de enlace central de NetAI Stack SE (a través de Caddy bajo `/cascade/*`), integrándose con el aprovisionador de GPU, la telemetría del host y el portal de facturación por usuario (claves `nbk_...`).

La barra lateral izquierda agrupa todas las funciones en seis bloques:

- **Studio**: `#chat`, `#image`, `#transcribe`, `#speech`
- **Operación (Operate)**: `#overview`, `#hud`, `#backends`, `#engine`, `#fleet` *(opcional)*, `#notebooks`
- **Suministro (Supply)**: `#providers`, `#models`
- **Conexión (Connect)**: `#access`
- **Configuración (Configure)**: `#routing`, `#diagnostics`
- **Soporte**: `#help` (documentación multilingüe, FAQ y referencias técnicas)

---

## 2. Instalación y autenticación

### Opciones de instalación rápida

- **Instalador en una línea (Linux / macOS / WSL2)**:
  `curl -fsSL https://raw.githubusercontent.com/netai369/cascade-llm/main/install.sh | bash`
  Opciones (`bash -s --`): `--dir <ruta>` (por defecto `$HOME/.cascade-llm`), `--port <puerto>` (por defecto `3000`), `--version <etiqueta>`, `--from-source`, `--no-start`.
- **Windows (PowerShell)**:
  `irm https://raw.githubusercontent.com/netai369/cascade-llm/main/install.ps1 | iex` (usa `-Wsl` para instalar dentro de WSL2).
- **Docker Compose**: Copia `.env.example` a `.env`, define las credenciales de administrador y ejecuta `docker compose up -d --build`. Compose activa `CASCADE_HOST_GATEWAY=true` para redirigir `localhost` / `127.0.0.1` hacia `host.docker.internal`.
- **Desde el código fuente**: `cp .env.example .env`, y luego `cargo build --release && ./target/release/cascade-llm`.

### Configuración de autenticación administrativa y de clientes

Las rutas de escritura administrativa (y de lectura de consola con `CASCADE_STANDALONE=true`) deniegan el acceso (`403` / `401`) hasta configurar credenciales en `.env`:

1. **Inicio de sesión en consola (`CASCADE_ADMIN_USER` + `CASCADE_ADMIN_PASSWORD_MD5`)**:
   - Linux: `printf '%s' 'tu-contraseña-segura' | md5sum | awk '{print $1}'`
   - macOS: `md5 -q -s 'tu-contraseña-segura'`
   - Emite una cookie `HttpOnly; SameSite=Lax` (`cascade_admin_session`) válida durante `CASCADE_SESSION_TTL_SECS` (por defecto `86400`s).
2. **Clave admin por cabecera (`CASCADE_ADMIN_KEY`)**: Envía `x-cascade-admin-key: <secreto>` en scripts o con `scripts/smoke.sh`.
3. **Clave API opcional para clientes (`CASCADE_API_KEY`)**: Al definirla en modo autónomo, `/v1/*`, `/models`, `/model`, `/extraction/v1/*` y `/web/extraction/v1/*` exigen `Authorization: Bearer <clave>`, `x-api-key: <clave>`, `?api_key=<clave>` (solo WebSocket `/v1/realtime`) o una sesión admin activa.

---

## 3. Studio (Chat, Imagen, Transcripción, Voz)

Las vistas de **Studio** son clientes reales que llaman exactamente a los mismos endpoints `/v1/*` que tus aplicaciones:

- **Chat (`#chat`)**: Sesiones guardadas localmente en el navegador (`localStorage` — nunca en el servidor). Soporta streaming SSE, prompts del sistema, selección de modelo/ruta y renderizado Markdown seguro.
- **Image (`#image`)**: Prompt, tamaño, semilla y galería conectados a `POST /v1/images/generations`.
- **Transcribe (`#transcribe`)**: Subida de archivos o grabación con micrófono (`POST /v1/audio/transcriptions`), con autodetección o selección entre **100 idiomas** y formatos `json`, `verbose_json`, `text`, `srt` y `vtt`.
- **Speech (`#speech`)**: Síntesis de voz (`POST /v1/audio/speech`) con Supertonic 3 (**10 voces Supertonic** `F1`–`F5`, `M1`–`M5` más alias OpenAI y por idioma) en **31 idiomas**, salida WAV/MP3, control de velocidad (`0.5`–`2.0`), texto de ejemplo y reproducción/descarga directa.

---

## 4. Motor local y servicios en un clic (`#engine`)

Abre **Local engine** (`#engine`) para ejecutar modelos localmente sin Docker ni configurar Python manualmente:

### Ejecución local `llama.cpp` y modelos
1. **Detección de hardware**: Analiza CPU, RAM y aceleración NVIDIA (`CUDA`), AMD (`ROCm`), Intel (`SYCL`), `Vulkan` o Apple (`Metal`).
2. **Instalar runtime**: Pulsa **Install / update llama.cpp** (o define `CASCADE_LLAMA_SERVER_BIN` apuntando a tu binario `llama-server`).
3. **Selección de modelo**:
   - Escanea `CASCADE_MODELS_DIR` (por defecto: `./models/gguf`, `../models/gguf`, `./models`, `~/.cache/llama.cpp`) en busca de archivos `.gguf` y empareja automáticamente proyectores de visión `mmproj` contiguos.
   - Busca y lanza repositorios **Hugging Face GGUF** desde la interfaz (`HF_TOKEN` opcional para modelos restringidos).
4. **Lanzar**: Elige el rol (`main`, `auxiliary`, `ocr`, `embeddings`, `rerank`, `extraction`, `rag_worker`), contexto y capas GPU (`-ngl`), e inicia la instancia.

### Servicios de endpoint en un clic
Activa los servicios locales de audio e imagen desde **Endpoint services**:

| Servicio | Endpoint | Modelo / Motor | Tamaño aprox. |
|---|---|---|---|
| **Speech-to-text** (`stt`) | `/v1/audio/transcriptions` | Whisper large-v3-turbo (ajuste alemán) sobre Sherpa-ONNX (CPU int8) | ~1,1 GB |
| **Text-to-speech** (`tts`) | `/v1/audio/speech` | Supertonic 3 sobre Sherpa-ONNX (CPU int8, 31 idiomas) | ~350 MB |
| **Image generation** (`image`) | `/v1/images/generations` | POCKET Z-Image Turbo (`Q4_0`) con `stable-diffusion.cpp` (solo CPU) | ~6,4 GB |

Los servicios Python se ejecutan en un entorno aislado Python 3.12 gestionado por `uv` dentro de `CASCADE_LOCAL_DATA_DIR`. Para arranque desatendido: `CASCADE_ENABLE_SERVICES=stt,tts,image` (o `all`).

---

## 5. Providers vs. Backends (diferencia clave)

| Aspecto | Providers (`#providers`) | Backends (`#backends`) |
|---|---|---|
| **Finalidad** | Configuración guiada de proveedores LLM de chat (nube o locales) | Registro de nodos de bajo nivel para los 10 roles |
| **Roles** | Roles de chat `main` o `auxiliary` | `main`, `auxiliary`, `ocr`, `extraction`, `rag_worker`, `embeddings`, `rerank`, `transcription`, `speech`, `image` |
| **Validación** | Realiza una prueba de chat antes de guardar; sincroniza con `sync_provider_node` | Alta directa en el pool con sondas de salud continuas |
| **Recomendado para** | NVIDIA NIM, OpenRouter, OpenAI, Anthropic, Gemini, Ollama o servidores locales | Pools multinodo con pesos, rutas internas y roles no conversacionales (OCR/imagen/audio/RAG) |

**Regla rápida:** ¿Conectar una API de chat? Usa **Providers**. ¿Ajustar pesos de pool o roles especializados? Usa **Backends**.

---

## 6. Configuración paso a paso de proveedores (`#providers`)

Ve a **Providers** (`#providers`), pulsa **+ Add Gateway Provider**, completa el formulario, ejecuta **Test connection** y pulsa **Save provider**.

### Reglas para claves API
- Las claves se guardan solo en el servidor; la interfaz muestra únicamente un estado enmascarado (`****abcd`).
- Nunca pegues un marcador enmascarado (`***...`) en el campo de clave: el servidor lo rechazará.
- Un prefijo inicial `Bearer ` se acepta y se elimina automáticamente.
- Al editar un proveedor existente, dejar el campo de clave vacío conserva la clave ya guardada.

### Proveedores habituales

- **NVIDIA NIM**: Tipo `OpenAI-compatible`, Base URL `https://integrate.api.nvidia.com/v1`, Modelo ej. `meta/llama-3.1-8b-instruct`.
- **OpenRouter**: Base URL `https://openrouter.ai/api/v1`, Modelo ej. `openai/gpt-4o-mini` o `anthropic/claude-3.5-sonnet`.
- **OpenAI**: Tipo `OpenAI`, Base URL `https://api.openai.com/v1`, Modelo ej. `gpt-4o-mini`.
- **Anthropic**: Tipo `Anthropic`, Base URL `https://api.anthropic.com`, Modelo ej. `claude-3-5-sonnet-latest`.
- **Gemini**: Tipo `Gemini`, conserva la URL predeterminada del formulario, Modelo ej. `gemini-2.5-flash`.
- **Ollama / `llama.cpp` local**: Tipo `Ollama` o `Local (llama.cpp)`, Base URL `http://127.0.0.1:11434/v1` (o `:8080/v1`). **Nota Docker:** dentro del contenedor, `127.0.0.1` apunta al propio contenedor — usa `http://host.docker.internal:PORT/v1` o `CASCADE_HOST_GATEWAY=true`.
- **Pollinations**: Registra en **Backends** con `provider: "pollinations"` para texto (`https://text.pollinations.ai/openai`, modelo `openai`) o generación gratuita de imágenes (`https://image.pollinations.ai`, modelo `flux`).

---

## 7. Backends y roles dinámicos (`#backends`)

Los nodos activos y sanos en **Backends** siempre tienen prioridad frente a los URL estáticos definidos en `.env`:

| Rol canónico | Alias | Endpoints atendidos | Sonda de salud |
|---|---|---|---|
| `main` | `inference` | `/v1/chat/completions`, `/v1/messages` | `/health` |
| `auxiliary` | `aux` | Chat rápido, compresión, descarga de visión | `/health` |
| `ocr` | `vision` | Documentos y adjuntos de archivo | `/health` |
| `extraction` | — | `/extraction/v1/chat/completions` | `/health` |
| `rag_worker` | `rag` | `/v1/rag/extract` (`503` si no hay ninguno activo) | `/health` |
| `embeddings` | `embedding` | `/v1/embeddings` | `/v1/models` |
| `rerank` | `reranker` | `/v1/rerank` | `/v1/models` |
| `transcription` | `stt` | `/v1/audio/transcriptions` | `/v1/models` |
| `speech` | `tts` | `/v1/audio/speech` | `/v1/models` |
| `image` | `img` | `/v1/images/generations` | `/v1/models` |

Alterna entre **`round_robin`** (ponderado) y **`least_latency`** (EMA con calentamiento automático de nodos recién añadidos). Usa **Probe all now**, **Refresh model names** y los interruptores de activación sin cortes.

---

## 8. Notebooks en la nube — Kaggle y Google Colab MCP (`#notebooks`)

En **Cloud notebooks** (`#notebooks`) puedes aprovechar GPU gratuitas (`T4`, `T4x2`, `P100`, `L4`, `A100`) y registrarlas automáticamente como nodos mediante MCP:

1. **Configuración de Kaggle**:
   - Genera un token `KGAT_...` en la configuración de tu cuenta de Kaggle.
   - Introduce **Username**, **API key** (`KGAT_...`) y la URL MCP (`https://www.kaggle.com/mcp`) → **Save Kaggle credentials**.
2. **Configuración de Google Colab**:
   - URL MCP: `https://colaboratory.googleapis.com/mcp` (alcance OAuth: `https://www.googleapis.com/auth/colaboratory`).
   - Introduce la etiqueta de cuenta y el token OAuth → **Save Colab credentials**.
3. **Cuota y auto-apagado por inactividad**:
   - Configura **Idle timeout** (por defecto `900` segundos = 15 minutos) y **Auto-stop** para proteger tus horas gratuitas (por defecto `30` h/semana en Kaggle).
4. **Lanzamiento y gestión**:
   - Elige proveedor, rol (`main`, `auxiliary`, `ocr`, `image`, `transcription`, `speech`), GPU y modelo GGUF → **Launch notebook**.
   - Cambia de rol en vivo, descarga el `.ipynb`, asigna manualmente un endpoint si hace falta, detén instancias o limpia las detenidas con **Delete** / **Clear stopped**.

---

## 9. Modelos (`#models`) y Topología HUD (`#hud`)

- **Models (`#models`)**: Muestra **Active roles** (modelos sondeados en vivo para cada rol) y **Advertised models** (catálogo `/v1/models`). Para cambiar el modelo de un rol, edítalo en **Providers**, **Backends** o **Local engine** y pulsa **Reload** en **Models**.
- **HUD Topology (`#hud`)**: Lienzo interactivo en tiempo real con entradas, núcleo de enrutamiento y destinos activos. Usa la barra **Send Ping** para probar Chat, Anthropic Messages, TTS (reproduce WAV), STT/diarización (`test-ping.wav`), embeddings, rerank, extracción y descubrimiento, incluidos modelos de razonamiento (`reasoning_content`).

---

## 10. Enrutamiento (`#routing`), Acceso externo (`#access`) y Diagnóstico (`#diagnostics`)

- **Routing (`#routing`)**: Ajustes en vivo guardados en SQLite:
  - **Complexity threshold** (`ROUTER_THRESHOLD`, por defecto `0.5`) y **Confidence threshold** (`CONFIDENCE_THRESHOLD`, por defecto `0.7`)
  - **Route tools to main** (`ROUTE_TOOLS_TO_LARGE`, por defecto `true`)
  - **Default route** (`""` Auto | `inference` | `auxiliary`)
  - **Hybrid routing** (`CASCADE_HYBRID_AUTO`) y **Simple-prompt length budget** (`CASCADE_HYBRID_AUX_MAX_CHARS`, por defecto `600`, `0` desactiva)
  - **Marker matching** (`substring` | `prefix`)
  - Las cabeceras `x-cascade-route` y `x-cascade-node` muestran la decisión exacta de cada petición.
- **External access (`#access`)**: Copia las URL base de OpenAI (`/v1`) y Anthropic/Claude Code (`/`), la matriz de endpoints, los snippets de **Claude Code** (`claude-netai-hybrid`, `claude-netai-main`, `claude-netai-aux`) y consulta `CASCADE_API_KEY`.
- **Diagnostics (`#diagnostics`)**: Enlaces directos, pool `/extraction/v1`, contadores Prometheus (`/web/metrics`) y endpoints en bruto (`/health`, `/metrics`).
