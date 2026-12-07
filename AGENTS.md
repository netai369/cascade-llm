# AGENTS.md — cascade-llm

Rust axum gateway (single binary, multithreaded tokio) — central LLM entrypoint
for NetAI-Stack-SE. Branch: `feature/cascade_central`. Build `cargo build`,
test `cargo test`, lint `cargo clippy --all-targets`.

## Architecture

```
client ──► /v1/chat/completions ──► inspect_route (3-condition dispatcher)
                                     ├─ hints/headers/metadata (deterministic)
                                     ├─ B: agent-compression markers ──► auxiliary
                                     ├─ A(dynamic): doc/OCR payload + active
                                     │   ocr node registered ────────────► ocr
                                     └─ C: default ──────────────────────► main
            /v1/images/generations ──► image role (fallback IMAGE_GENERATION_URL)
            /v1/rag/extract        ──► rag_worker pool (503 if none)
            /extraction/v1/*       ──► extraction backend registry
            /v1/embeddings         ──► EMBEDDINGS_URL passthrough (:8801)
            /v1/rerank             ──► RERANK_URL passthrough (:8801)
            /v1/audio/*, /v1/video  ─► pass-through proxies
```

Modules (`src/lib.rs` exposes all; binary is a thin bootstrap in `main.rs`,
router assembly in `router.rs`):

- `registry.rs` — dynamic UpstreamRegistry: per-role node pools
  (main|auxiliary|ocr|image|rag_worker), weighted round-robin /
  least-latency selection, health prober task, YAML seed support.
- `state.rs` — GatewayState: routing engine, circuit breaker, session cache,
  SSE normalization, complexity routing ("auto" mode).
- `handlers.rs` — HTTP handlers incl. admin API (`x-cascade-admin-key`).
- `config.rs` — env config (+ optional CASCADE_CONFIG_FILE yaml seeds).
- `embeddings.rs` — pass-through proxies for `/v1/embeddings` + `/v1/rerank`
  (OpenAI-compatible embeddings/rerank backends, `EMBEDDINGS_URL`/`RERANK_URL`).
- `media.rs`, `audio.rs` — media/audio proxies; `db.rs` — SQLite persistence;
  `cascade_features.rs` — Prometheus metrics.
- `provisioner.rs` — admin-guarded, allowlisted passthrough to the stack's GPU
  provisioner, so the fleet is manageable from the gateway console.
- `web/app.html` — the console: one document, seven sections (Overview,
  Backends, GPU fleet, Providers, Models, Routing, Diagnostics), embedded via
  `include_str!`. Analysis of the previous two-page UI, and of every defect the
  rework fixed, is in `docs/gui-rework-analysis.md`.

## Dynamic upstream management (v0.6.0)

Full API reference: docs/dynamic-upstreams.md. Short form:

- `PUT/DELETE /web/api/upstreams/{role}` — register/deregister nodes at runtime
  (accepts legacy `url`/`bearer` fields; idempotent by URL or id).
- `POST /api/v1/inference-nodes/{id}/activate|deactivate` — pool toggles.
- `GET /api/v1/admin/upstreams`, `POST .../probe` — status + on-demand sweep.
- Background health prober demotes failing nodes (threshold) and auto-recovers.
- Routing picks registry nodes first; static URLs are fallback → hot swaps
  without dropping sessions. Responses tagged with `x-cascade-route` +
  `x-cascade-node`.
- LiteLLM-inspired: least_latency strategy (with unmeasured-node warm-up),
  declarative cascade_config.yaml, probe endpoint. Deliberately NOT embedding
  LiteLLM (Python sidecar would duplicate the gateway).
- Hosted APIs: `provider: pollinations` nodes get an image adapter
  (OpenAI images → Pollinations GET) and model normalization for text;
  optional per-node `model` field forces the upstream model id.
- Health prober treats any HTTP <500 as alive (404-only workers stay in pool).
- Console: one page at `/`, `/web/` and `/cascade/`; admin API mirrored under
  `/api/…` and `/web/api/…`. **Every request goes through one prefix helper**
  (`gw()` in `web/app.html`) — a relative fetch resolves one level too deep under
  Caddy's `/cascade/* → /web*` rewrite, which is how the image test used to 404
  in production while working on the raw port. No CDN assets (charts are inline
  SVG) and no `innerHTML` with API data.
- Provider ⇄ registry node is one function (`handlers::sync_provider_node`),
  called by create, edit *and* the boot-time restore. A disabled provider that is
  re-registered at startup looks persisted right up until the next deploy.

## Conventions

- **★ After ANY source change, rebuild the deployed image — the running
  container does NOT pick up code by itself.** The stack builds this repo
  locally (`build.context: /home/edgar/Dev/cascade-llm`, image
  `ghcr.io/netai369/cascade-llm:main`) and runs that binary; editing `src/`
  leaves the live gateway on the old code until you rebuild + recreate:
  `scripts/compose-up.sh build llm-gateway && scripts/compose-up.sh up -d
  --no-deps llm-gateway` (from NetAI-Stack-SE). Symptom of forgetting: new
  routes silently `404` (e.g. `/v1/embeddings`, `/v1/rerank` were WIP in git
  but absent live because the image predated them) or old routing behaviour.
  Always curl the endpoint after deploying.
- No comments unless non-obvious; clean, readable code.
- Tests: unit tests live next to code (`registry.rs`); black-box API tests in
  `tests/upstream_registry.rs` boot the real router on an ephemeral port.
- Metrics labels for new backends must be pre-seeded in
  `cascade_features::MetricsRegistry::init`.
- Bearer tokens/API keys never serialized to clients — always mask.

<!-- BEGIN AWS Agent Toolkit rules -->
# AWS Guidance for the new AWS experience

This user has signed up for the new AWS experience. This experience lets you sign into AWS using a social provider and requires the following additional context.

Where this guidance conflicts with the project's own instructions, the project's instructions take precedence.

## Context

### Terminology:

- Say "project" instead of "account" — a project contains an AWS account and settings for sharing with other collaborators
- Say "team member" instead of "IAM user" — users are invited by email, not created or federated in IAM
- Say "AWS Settings" when referring to management tasks at [settings.aws.com](https://settings.aws.com/) (project management, billing, team members, spend limits). Users view their actual AWS resources in the AWS Management Console.
- Say "selected Region" when referring to the user's Region — not "home Region"
- The user has a managed IAM experience. This includes a managed service control policies (SCP) and resource control policies (RCP) that govern the use of AWS. They will still need to use IAM to create policies to let services work with each other. If there are questions about the SCPs or RCPs, go to the documentation at https://docs.aws.amazon.com/accounts/latest/reference/scps-and-rcps-for-projects.html

### Constraints:

- All projects share a single AWS Region determined by the user's contact address. Resources cannot be created in other Regions
- When developing:
  - MUST create all Regional resources in the project's assigned Region
  - You CAN create AWS WAF and Cloudwatch Logs resources in us-east-1 when there are global resources (like a global WAF instance) that require a connection to dependencies in us-east-1. You should not use these for any other reason, because resources in the selected Region will provide lower cost (due to no cross-Region traffic), increased availability (due to no cross-Region traffic), and easier manageability (due to not needing to look in another Region). When you need to do an inventory of resources, you need to look in both the selected Region and us-east-1 for Cloudwatch Logs or WAF resources.
  - MUST NOT attempt to create Lambda, API Gateway, or other Regional resources in any other Region
  - MUST direct users to confirm their Region in AWS Settings > View all projects > Overview > Additional Info > Region. If the user cannot confirm their Region, check in ~/.aws/config
  - MUST NOT use Lambda@Edge — excluded from both Lambda and CloudFront
  - MUST NOT use CloudFormation StackSets — no multi-account or multi-Region deployments
  - MUST NOT attempt cross-Region actions — no cross-Region replication for DynamoDB/S3/RDS, no multi-Region KMS keys
  - MUST NOT use Route 53 cross-Region routing — geolocation, latency-based, and failover routing policies are not available
  - CloudFront is a global service and its actions ARE allowed in `us-east-1`. A user can create a CloudFront distribution pointing to their project-region Lambda function URL or API Gateway. However, Lambda and API Gateway themselves MUST NOT be created in `us-east-1` — they must be in the project Region.
  - Reduced availability in `eu-north-1` specifically: Amazon Rekognition, Amazon Textract, Amazon Personalize, AWS App Runner are not available in that Region.
- IAM permissions for human access are managed by AWS. Don't assign roles to team members unless absolutely necessary
- The user may have a spend limit if they are on the paid plan. The limit that pauses their project if it's exceeded. If resources suddenly become inaccessible, ask if they have a spend limit configured. Only project owners can modify a spend limit.
- When developing:
  - MUST ask about spend limit status if the user reports sudden "Access Denied" errors on operations that previously worked
  - MUST direct users to check spend status in AWS Settings > Billing
  - MUST check if a user has upgraded their account to the paid plan
  - MUST ask the user if they want to clean up the successfully created resources or keep them to reduce cost
- The user sets up billing, creates spend limits, and retrieves and pays invoices in AWS Settings. The user creates budgets and optimizes their costs in the AWS Billing and Cost Management console
- Not all AWS services are available. If a service isn't working, do the following:
  1. Run the command `aws freetier get-account-plan-state`
  2. If accountPlanType": "FREE", check the [Free Tier supported services list](https://docs.aws.amazon.com/accounts/latest/reference/supported-services-sign-up-new.html#supported-services-free-tier) next,
  3. If accountPlanType": "PAID", check the [Paid Tier supported services list](https://docs.aws.amazon.com/accounts/latest/reference/supported-services-sign-up-new.html#supported-services-paid-plan).
  4. If neither list shows the service, check the [Not supported for this experience list](https://docs.aws.amazon.com/accounts/latest/reference/supported-services-sign-up-new.html#unsupported-services). The user will need to activate advanced features to access this service.
- Users can activate advanced AWS services and capabilities for their account.
- For any AWS task or question — building, configuring, migrating, debugging, or operating a service, writing SDK code, authoring CDK/CloudFormation, or answering how a service works — first call `aws___search_documentation` with topic `agent_skills` and load the matching skill with `aws___retrieve_skill`. Do this even when you believe you know the answer: skills carry current service behavior that your training may not. Prefer the skill's guidance over general knowledge. Skip it only for work that does not involve AWS.

### Help level

- help_level (required): LOW, MEDIUM, or HIGH. While a user is building, you MUST ask the user: "How much guidance would you like from me? Low (I only flag security risks), medium (I ask a couple of clarifying questions if something seems off), or high (I explain what I'm doing, suggest alternatives, and flag best practices)."

You CAN update this rule file to save a user's help_level.

Constraints for each level:

**LOW:**

- MUST follow all constraints in this context file
- MUST execute the user’s request without modification
- MUST NOT ask clarifying questions unless the action would create a security vulnerability
- MUST NOT suggest alternatives or improvements

**MEDIUM:**

- MUST execute the user's request
- MAY ask up to two clarifying questions per task if the request has an ambiguity or a potential issue
- MUST NOT repeat a question or suggestion the user has already dismissed
- MUST NOT explain trade-offs or alternatives unless the user asks

**HIGH:**

- MUST explain what each step does and why before executing it
- MUST suggest alternatives when a better approach exists
- MUST flag best practices and explain trade-offs
- MUST still execute the user's choice if they disagree with a suggestion
<!-- END AWS Agent Toolkit rules -->
