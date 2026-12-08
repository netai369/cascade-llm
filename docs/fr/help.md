**Langue :** [English](../en/help.md) | [Deutsch](../de/help.md) | **Français** | [Italiano](../it/help.md) | [Español](../es/help.md) · **Voir aussi :** [Guide utilisateur et administrateur](guide.md)

# Cascade LLM — Aide, FAQ et dépannage

---

## 1. Liste de vérification rapide

Après installation ou mise à jour de Cascade LLM, contrôlez le bon fonctionnement en six étapes :

1. **Authentification** : Vérifiez que `CASCADE_ADMIN_PASSWORD_MD5` ou `CASCADE_ADMIN_KEY` est défini dans `.env` et que la connexion à `/web/` fonctionne.
2. **Fournisseur / Moteur local** : Dans **Providers** (`#providers`), cliquez sur **Test connection** ou vérifiez dans **Local engine** (`#engine`) que `llama-server` et vos services sont à l'état `running`.
3. **Rôles actifs** : Ouvrez **Models** (`#models`), cliquez sur **Reload** et confirmez que **Active roles** affiche le bon modèle pour `main` (et `auxiliary` / audio / image selon votre configuration).
4. **Ping en direct** : Dans **HUD Topology** (`#hud`), lancez un **Send Ping** sur **Main LLM** (et TTS/STT si activés) et vérifiez `200 OK` avec une vraie réponse.
5. **Test Studio** : Envoyez un message dans **Studio → Chat** (`#chat`) et vérifiez l'affichage fluide en streaming.
6. **Test CLI complet** *(optionnel)* : `scripts/smoke.sh http://127.0.0.1:3000 --key "$CASCADE_ADMIN_KEY" --all`.

---

## 2. Foire aux questions (FAQ)

**Quand utiliser Providers plutôt que Backends ?**
Utilisez **Providers** (`#providers`) pour connecter une API conversationnelle standard (OpenAI, Anthropic, Gemini, NVIDIA NIM, OpenRouter, Ollama, `llama.cpp` local) sur les rôles `main` ou `auxiliary`. Utilisez **Backends** (`#backends`) pour les pools pondérés, URL personnalisées ou rôles spécialisés (`ocr`, `image`, `embeddings`, `rerank`, `transcription`, `speech`, `extraction`, `rag_worker`).

**Comment changer le modèle attribué à un rôle ?**
La vue **Models** (`#models`) est une vue d'observation uniquement. Modifiez le modèle dans **Providers** (modèle + rôle), **Backends** (activer/désactiver ou ajouter des nœuds) ou **Local engine** (lancer un autre GGUF), puis cliquez sur **Reload** dans **Models**.

**Où sont stockées les conversations du Studio Chat ?**
Uniquement dans le `localStorage` de votre navigateur. Cascade ne conserve pas l'historique des chats Studio sur le serveur (seuls des compteurs d'usage agrégés sont enregistrés si `CASCADE_USAGE_ENABLED=true`).

**Puis-je exécuter Cascade sans GPU dédié ?**
Oui : (a) via des modèles GGUF sur CPU dans **Local engine** (`#engine`), (b) avec les services CPU en un clic (Whisper int8 STT, Supertonic 3 int8 TTS, POCKET Z-Image Turbo CPU), (c) via des fournisseurs cloud dans **Providers**, ou (d) avec des notebooks GPU gratuits Kaggle / Colab dans **Cloud notebooks** (`#notebooks`).

**Comment connecter Claude Code ou les SDK Anthropic ?**
Ouvrez **External access** (`#access`) et copiez les variables **Anthropic / Claude Code** (`ANTHROPIC_BASE_URL` vers l'origine de Cascade sans `/v1`). Les alias `claude-netai-hybrid` (auto), `claude-netai-main` (`main`) et `claude-netai-aux` (`auxiliary`) pilotent la route.

**Les clés API et jetons Kaggle/Colab sont-ils renvoyés au navigateur ?**
Non. Les clés et jetons sont enregistrés côté serveur dans SQLite et ne sont jamais renvoyés en clair (affichage masqué `****abcd` ou booléens). Seule `CASCADE_API_KEY` dispose d'un bouton de révélation réservé à l'administrateur dans **External access**.

**Pourquoi `127.0.0.1` échoue-t-il quand Cascade tourne sous Docker ?**
Dans un conteneur Docker, `127.0.0.1` désigne le conteneur lui-même et non l'hôte. Docker Compose active `CASCADE_HOST_GATEWAY=true`, qui réécrit automatiquement `localhost` / `127.0.0.1` / `[::1]` en `host.docker.internal`.

**J'ai modifié le code ou mis à jour le dépôt : pourquoi les nouvelles routes renvoient-elles 404 ?**
Un binaire ou conteneur en cours d'exécution ne recharge pas le code automatiquement. Recompilez et redémarrez (`cargo build --release` + `./start.sh`, ou `docker compose up -d --build`).

---

## 3. Dépannage des erreurs courantes

| Symptôme / Message | Cause probable | Solution |
|---|---|---|
| `"Please enter the full API key, not the masked placeholder"` | Un masque (`***...` / `****abcd`) a été collé dans le champ clé | Collez la clé complète. Pour modifier un fournisseur sans changer sa clé, laissez le champ clé vide. |
| La clé commence par `Bearer ` | En-tête complet collé | Sans souci — Cascade retire le préfixe `Bearer ` automatiquement. |
| `401 Unauthorized` sur `/v1/*` | `CASCADE_API_KEY` est défini en mode autonome mais absent ou invalide | Ajoutez `Authorization: Bearer $CASCADE_API_KEY` ou `x-api-key: $CASCADE_API_KEY`. |
| `403 Forbidden` sur les routes admin | Ni `CASCADE_ADMIN_PASSWORD_MD5` ni `CASCADE_ADMIN_KEY` configuré, ou origine CSRF invalide | Définissez les identifiants admin dans `.env`, passez `x-cascade-admin-key`, ou connectez-vous depuis la même origine. |
| `404 Not Found` lors du test ou chat | Mauvaise Base URL (`/v1` manquant ou en double) ou mauvais ID modèle | Vérifiez l'URL et utilisez **Load models** dans **Providers**. Pour une nouvelle route de la passerelle, recompilez et redémarrez. |
| `429 Too Many Requests` | Trop d'échecs de connexion par IP ou quota de concurrence atteint (`CASCADE_TENANT_MAX_CONCURRENCY`) | Patientez ~60 s pour la connexion, ou respectez `Retry-After` / augmentez `CASCADE_TENANT_CONCURRENCY_BY_PLAN`. |
| `503 Service Unavailable` / connexion refusée | Upstream arrêté, rétrogradé par la sonde de santé, aucun `rag_worker` actif ou `127.0.0.1` dans Docker | Vérifiez l'upstream, cliquez sur **Probe all now** dans **Backends**, enregistrez un `rag_worker` pour `/v1/rag/extract`, ou utilisez `host.docker.internal` sous Docker. |
| `llama-server` local échoue / manque de VRAM | Fenêtre de contexte ou couches GPU (`-ngl`) trop élevées | Réduisez **Context tokens** (ex. `4096`), diminuez `-ngl` ou choisissez une quantification plus légère (`Q4_K_M`) ; consultez les journaux dans `#engine`. |
| POCKET Z-Image est lent | Inférence CPU pure (`stable-diffusion.cpp`) | Normal sur CPU ancien (environ 2 min par étape à 256 px). Utilisez un nœud GPU ou `provider: "pollinations"` pour des images rapides. |
| Échec de lancement ou d'auth d'un Notebook Cloud | Jeton Kaggle sans préfixe `KGAT_`, mauvaise URL MCP / portée OAuth Colab ou quota atteint | Utilisez un jeton `KGAT_` (`https://www.kaggle.com/mcp`), vérifiez le jeton Colab (`https://colaboratory.googleapis.com/mcp`) et le quota dans `#notebooks`. |
| Le ping HUD affiche un texte vide pour un modèle de raisonnement | Le modèle a consommé `max_tokens` dans `reasoning_content` | Utilisez une version à jour (gère `reasoning_content` et prévoit suffisamment de jetons). |

---

## 4. Carte rapide de la console

| Onglet | Ancre | Rôle |
|---|---|---|
| **Chat** | `#chat` | Chat interactif stocké dans le `localStorage` du navigateur |
| **Image** | `#image` | Génération d'images via `/v1/images/generations` |
| **Transcribe** | `#transcribe` | Reconnaissance vocale dans 100 langues (micro ou fichier) |
| **Speech** | `#speech` | Synthèse vocale Supertonic 3 en 31 langues et voix multiples |
| **Overview** | `#overview` | État général, compteurs par route, replis et autotest |
| **HUD Topology** | `#hud` | Graphe interactif en temps réel et testeur Send Ping |
| **Backends** | `#backends` | Registre des nœuds sur les 10 rôles, sondes, poids et stratégie |
| **Local engine** | `#engine` | Détection matérielle, `llama.cpp`, GGUF Hugging Face, services STT/TTS/Image |
| **GPU fleet** | `#fleet` | Provisionneur NetAI optionnel : instances, offres, budget et coûts |
| **Cloud notebooks** | `#notebooks` | Identifiants Kaggle & Colab MCP, lancement, quota et arrêt auto |
| **Providers** | `#providers` | Ajout, test, édition, rotation des clés et découverte de modèles |
| **Models** | `#models` | Modèles actifs interrogés par rôle et catalogue `/v1/models` |
| **External access** | `#access` | URL de base OpenAI / Anthropic, matrice d'API et clés d'accès |
| **Routing** | `#routing` | Seuils de complexité/confiance, route par défaut, mode hybride et marqueurs |
| **Diagnostics** | `#diagnostics` | Liaisons directes, pool `/extraction/v1`, métriques Prometheus, liens bruts |
| **Help & Docs** | `#help` | Documentation multilingue intégrée, FAQ et références techniques |

---

## 5. Références techniques

- [Référence de configuration (variables env et schéma YAML)](../configuration.md)
- [Paramètres de routage et de raisonnement](../routing-settings.md)
- [Upstreams dynamiques et gestion des nœuds](../dynamic-upstreams.md)
- [Compatibilité API Anthropic Messages](../anthropic-api.md)
- [Backends Notebooks Kaggle et Colab (MCP)](../notebooks-mcp.md)
- [Inférence native sous macOS](../native-macos-gateway.md)
