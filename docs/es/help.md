**Idioma:** [English](../en/help.md) | [Deutsch](../de/help.md) | [Français](../fr/help.md) | [Italiano](../it/help.md) | **Español** · **Ver también:** [Guía de usuario y administración](guide.md)

# Cascade LLM — Ayuda, FAQ y solución de problemas

---

## 1. Lista rápida de verificación

Tras instalar o actualizar Cascade LLM, comprueba que todo funciona en seis pasos:

1. **Autenticación**: Confirma que `CASCADE_ADMIN_PASSWORD_MD5` o `CASCADE_ADMIN_KEY` está configurado en `.env` y puedes iniciar sesión en `/web/`.
2. **Proveedor / Motor local**: En **Providers** (`#providers`) pulsa **Test connection**, o verifica en **Local engine** (`#engine`) que `llama-server` y tus servicios estén en estado `running`.
3. **Roles activos**: Abre **Models** (`#models`), pulsa **Reload** y confirma que **Active roles** muestra el modelo esperado para `main` (y el resto de roles activos).
4. **Ping en vivo**: En **HUD Topology** (`#hud`), lanza un **Send Ping** hacia **Main LLM** (y TTS/STT si están activos) y comprueba `200 OK` con una respuesta válida.
5. **Prueba en Studio**: Envía un mensaje corto en **Studio → Chat** (`#chat`) y verifica la llegada de tokens en streaming.
6. **Prueba CLI completa** *(opcional)*: `scripts/smoke.sh http://127.0.0.1:3000 --key "$CASCADE_ADMIN_KEY" --all`.

---

## 2. Preguntas frecuentes (FAQ)

**¿Cuándo debo usar Providers y cuándo Backends?**
Usa **Providers** (`#providers`) para conectar APIs de chat estándar (OpenAI, Anthropic, Gemini, NVIDIA NIM, OpenRouter, Ollama, `llama.cpp` local) en los roles `main` o `auxiliary`. Usa **Backends** (`#backends`) cuando necesites pools multinodo con pesos, rutas personalizadas o roles especializados (`ocr`, `image`, `embeddings`, `rerank`, `transcription`, `speech`, `extraction`, `rag_worker`).

**¿Cómo cambio el modelo asignado a un rol?**
La vista **Models** (`#models`) es solo de lectura. Cambia el modelo desde **Providers** (modelo + rol), **Backends** (activar/desactivar o añadir nodos) o **Local engine** (lanzar otro GGUF), y luego pulsa **Reload** en **Models**.

**¿Dónde se guardan las conversaciones de Studio Chat?**
Únicamente en el `localStorage` de tu navegador. Cascade no guarda el historial de conversaciones de Studio en el servidor (solo contadores agregados de uso si `CASCADE_USAGE_ENABLED=true`).

**¿Puedo ejecutar Cascade sin una GPU dedicada?**
Sí: (a) ejecutando modelos GGUF en CPU desde **Local engine** (`#engine`), (b) activando los servicios en un clic sobre CPU (Whisper int8 STT, Supertonic 3 int8 TTS, POCKET Z-Image Turbo CPU), (c) conectando proveedores en la nube desde **Providers**, o (d) lanzando notebooks gratuitos con GPU en Kaggle o Colab desde **Cloud notebooks** (`#notebooks`).

**¿Cómo conecto Claude Code o los SDK de Anthropic?**
Abre **External access** (`#access`) y copia la configuración de **Anthropic / Claude Code** (`ANTHROPIC_BASE_URL` apuntando al origen de Cascade sin `/v1`). Los alias `claude-netai-hybrid` (auto), `claude-netai-main` (`main`) y `claude-netai-aux` (`auxiliary`) seleccionan la ruta directamente.

**¿Las claves API y los tokens de Kaggle/Colab se devuelven al navegador?**
No. Las claves, bearer tokens y credenciales de notebooks se almacenan en el servidor dentro de SQLite y se muestran enmascarados (`****abcd`) o como indicadores booleanos. Únicamente `CASCADE_API_KEY` tiene una opción explícita de visualización protegida para administradores en **External access**.

**¿Por qué falla `127.0.0.1` cuando Cascade corre en Docker?**
Dentro de un contenedor Docker, `127.0.0.1` apunta al propio contenedor y no al equipo anfitrión. Docker Compose activa `CASCADE_HOST_GATEWAY=true`, que reescribe automáticamente `localhost` / `127.0.0.1` / `[::1]` hacia `host.docker.internal`.

**He editado el código fuente o actualizado el repositorio: ¿por qué las nuevas rutas devuelven 404?**
Un binario o contenedor en ejecución no recarga cambios del disco por sí solo. Recompila y reinicia (`cargo build --release` + `./start.sh`, o `docker compose up -d --build`).

---

## 3. Solución de errores frecuentes

| Síntoma / Error | Causa probable | Solución |
|---|---|---|
| `"Please enter the full API key, not the masked placeholder"` | Se pegó un marcador enmascarado (`***...` / `****abcd`) en el campo de clave | Pega la clave real completa. Al editar un proveedor sin cambiar su clave, deja el campo vacío. |
| La clave empieza por `Bearer ` | Se copió la cabecera completa | Es seguro — Cascade elimina automáticamente el prefijo `Bearer `. |
| `401 Unauthorized` en `/v1/*` | `CASCADE_API_KEY` está definido en modo autónomo y falta o es incorrecto | Envía `Authorization: Bearer $CASCADE_API_KEY` o `x-api-key: $CASCADE_API_KEY`. |
| `403 Forbidden` en rutas administrativas | Ni `CASCADE_ADMIN_PASSWORD_MD5` ni `CASCADE_ADMIN_KEY` están configurados, o error de origen CSRF | Configura las credenciales admin en `.env`, envía `x-cascade-admin-key`, o inicia sesión desde el mismo origen. |
| `404 Not Found` al probar proveedor / chat | Base URL incorrecta (falta `/v1` o sobra ruta) o ID de modelo erróneo | Revisa URL y modelo (**Load models** en **Providers**). Si falla una ruta nueva de Cascade, recompila y reinicia. |
| `429 Too Many Requests` | Demasiados intentos fallidos de acceso por IP o límite de concurrencia (`CASCADE_TENANT_MAX_CONCURRENCY`) | Espera ~60 s tras fallos de login, o respeta `Retry-After` / ajusta `CASCADE_TENANT_CONCURRENCY_BY_PLAN`. |
| `503 Service Unavailable` / conexión rechazada | Upstream caído, degradado por la sonda de salud, falta `rag_worker` o uso de `127.0.0.1` en Docker | Comprueba el backend, pulsa **Probe all now** en **Backends**, registra un `rag_worker` para `/v1/rag/extract`, o usa `host.docker.internal` en Docker. |
| `llama-server` local falla o se queda sin VRAM | Ventana de contexto o capas GPU (`-ngl`) superan la VRAM | Reduce **Context tokens** (ej. `4096`), baja `-ngl` o elige una cuantización más ligera (`Q4_K_M`); revisa los logs en `#engine`. |
| POCKET Z-Image va lento | Difusión solo en CPU (`stable-diffusion.cpp`) | Esperado en CPU antiguas (~2 min por paso a 256 px). Usa un nodo GPU o `provider: "pollinations"` para generación rápida. |
| Falla al lanzar o autenticar Cloud Notebook | Token Kaggle no empieza por `KGAT_`, URL MCP/alcance OAuth de Colab erróneo o cuota agotada | Usa un token `KGAT_` (`https://www.kaggle.com/mcp`), verifica el token Colab (`https://colaboratory.googleapis.com/mcp`) y la cuota en `#notebooks`. |
| El ping HUD muestra texto vacío con un modelo de razonamiento | El modelo agotó `max_tokens` dentro de `reasoning_content` | Usa una compilación reciente (extrae `reasoning_content` y asigna tokens suficientes). |

---

## 4. Mapa rápido de secciones de la consola

| Pestaña | Ancla | Qué gestiona |
|---|---|---|
| **Chat** | `#chat` | Chat interactivo guardado en `localStorage` del navegador |
| **Image** | `#image` | Generación de imágenes mediante `/v1/images/generations` |
| **Transcribe** | `#transcribe` | Transcripción de voz en 100 idiomas (micrófono o archivo) |
| **Speech** | `#speech` | Síntesis de voz Supertonic 3 en 31 idiomas y múltiples voces |
| **Overview** | `#overview` | Resumen de estado, contadores por endpoint, fallbacks y autoprueba |
| **HUD Topology** | `#hud` | Grafo interactivo en tiempo real y probador Send Ping |
| **Backends** | `#backends` | Registro de nodos para los 10 roles, sondas, pesos y estrategia |
| **Local engine** | `#engine` | Escaneo de hardware, `llama.cpp`, GGUF Hugging Face, servicios STT/TTS/Image |
| **GPU fleet** | `#fleet` | Aprovisionador GPU NetAI opcional: instancias, ofertas, presupuesto y gasto |
| **Cloud notebooks** | `#notebooks` | Credenciales Kaggle y Colab MCP, lanzamiento, cuota y auto-apagado |
| **Providers** | `#providers` | Alta, prueba, edición, rotación de claves y descubrimiento de modelos |
| **Models** | `#models` | Modelos activos por rol en directo y catálogo `/v1/models` |
| **External access** | `#access` | URL base OpenAI / Anthropic, matriz de endpoints y claves API |
| **Routing** | `#routing` | Umbrales de complejidad/confianza, ruta predeterminada, modo híbrido y marcadores |
| **Diagnostics** | `#diagnostics` | Enlaces directos, pool `/extraction/v1`, métricas Prometheus, rutas en bruto |
| **Help & Docs** | `#help` | Documentación multilingüe integrada, FAQ y referencias técnicas |

---

## 5. Referencias técnicas

- [Referencia de configuración (variables env y esquema YAML)](../configuration.md)
- [Ajustes de enrutamiento y razonamiento](../routing-settings.md)
- [Upstreams dinámicos y gestión de nodos](../dynamic-upstreams.md)
- [Compatibilidad con Anthropic Messages API](../anthropic-api.md)
- [Backends de Notebooks Kaggle y Colab (MCP)](../notebooks-mcp.md)
- [Configuración de inferencia nativa en macOS](../native-macos-gateway.md)
