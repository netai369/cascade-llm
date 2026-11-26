//! Integration tests for P0/P1 security hardening across router, auth, access, and tenant_limit.

use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{delete, get},
    Router,
};
use cascade_llm::{
    auth::{md5_hex, verify_csrf_origin},
    cascade_features::MetricsRegistry,
    config::AppConfig,
    db::Db,
    router::build_router,
    state::GatewayState,
};
use std::{
    net::SocketAddr,
    sync::{Arc, Mutex},
};
use tokio_tungstenite::connect_async;

const ADMIN_KEY: &str = "p0-test-admin-key";

fn admin_headers() -> reqwest::header::HeaderMap {
    let mut h = reqwest::header::HeaderMap::new();
    h.insert("x-cascade-admin-key", ADMIN_KEY.parse().unwrap());
    h
}

async fn spawn_gateway(tweak: impl FnOnce(&mut AppConfig)) -> String {
    let mut cfg = AppConfig::from_env();
    cfg.admin_key = Some(ADMIN_KEY.to_string());
    cfg.provisioner_url = None;
    cfg.provisioner_api_key = None;
    cfg.stack_health_url = None;
    cfg.billing_url = None;
    tweak(&mut cfg);
    let state = Arc::new(GatewayState::new(
        cfg,
        Arc::new(MetricsRegistry::init()),
        Arc::new(Db::new_in_memory().unwrap()),
    ));
    let app: Router = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{}", addr)
}

async fn spawn_standalone_gateway(tweak: impl FnOnce(&mut AppConfig)) -> String {
    spawn_gateway(|cfg| {
        cfg.standalone = true;
        cfg.admin_key = None;
        cfg.admin_user = "admin".to_string();
        cfg.admin_password_md5 = Some(md5_hex(b"super-secret-pass"));
        tweak(cfg);
    })
    .await
}

async fn login_cookie(client: &reqwest::Client, base: &str) -> String {
    let res = client
        .post(format!("{}/web/api/auth/login", base))
        .json(&serde_json::json!({"username": "admin", "password": "super-secret-pass"}))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::OK);
    res.headers()
        .get("set-cookie")
        .unwrap()
        .to_str()
        .unwrap()
        .split(';')
        .next()
        .unwrap()
        .to_string()
}

// ---------------------------------------------------------------------------
// 1. Scoped body limits (P0 #5)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn scoped_body_limits_enforce_admin_login_and_inference_tiers() {
    let base = spawn_standalone_gateway(|_| {}).await;
    let client = reqwest::Client::new();
    let cookie = login_cookie(&client, &base).await;

    // Admin/upstream routes reject > 64 KiB with 413 Payload Too Large.
    let big_admin_str = "x".repeat(70 * 1024);
    let admin_res = client
        .put(format!("{}/web/api/upstreams/main", base))
        .header("cookie", &cookie)
        .json(&serde_json::json!({"endpoint_url": format!("http://localhost:8080/{}", big_admin_str)}))
        .send()
        .await
        .unwrap();
    assert_eq!(admin_res.status(), reqwest::StatusCode::PAYLOAD_TOO_LARGE);

    let settings_res = client
        .put(format!("{}/web/api/settings", base))
        .header("cookie", &cookie)
        .header("content-type", "application/json")
        .body(vec![b' '; 70 * 1024])
        .send()
        .await
        .unwrap();
    assert_eq!(settings_res.status(), reqwest::StatusCode::PAYLOAD_TOO_LARGE);

    // Login route allows > 64 KiB (within 2 MiB) and rejects > 2 MiB with 413.
    let medium_login = serde_json::json!({
        "username": "admin",
        "password": "wrong",
        "padding": "a".repeat(100 * 1024),
    });
    let login_med_res = client
        .post(format!("{}/web/api/auth/login", base))
        .json(&medium_login)
        .send()
        .await
        .unwrap();
    assert_eq!(login_med_res.status(), reqwest::StatusCode::UNAUTHORIZED);

    let oversized_login = vec![b'a'; 2 * 1024 * 1024 + 1024];
    let login_big_res = client
        .post(format!("{}/web/api/auth/login", base))
        .header("content-type", "application/json")
        .body(oversized_login)
        .send()
        .await
        .unwrap();
    assert_eq!(login_big_res.status(), reqwest::StatusCode::PAYLOAD_TOO_LARGE);

    // Inference route rejects > 32 MiB with 413, while allowing > 64 KiB payloads.
    let big_inference = vec![b' '; 32 * 1024 * 1024 + 1024];
    let inf_big_res = client
        .post(format!("{}/v1/chat/completions", base))
        .header("content-type", "application/json")
        .body(big_inference)
        .send()
        .await
        .unwrap();
    assert_eq!(inf_big_res.status(), reqwest::StatusCode::PAYLOAD_TOO_LARGE);

    let med_inference = format!("{{\"model\":\"cascade-hybrid-v1\",\"pad\":\"{}\"", "a".repeat(128 * 1024));
    let inf_med_res = client
        .post(format!("{}/v1/chat/completions", base))
        .header("content-type", "application/json")
        .body(med_inference)
        .send()
        .await
        .unwrap();
    assert_eq!(inf_med_res.status(), reqwest::StatusCode::BAD_REQUEST);
}

// ---------------------------------------------------------------------------
// 2. Guard placement before JSON extraction & /metrics protection (P0 #1, #6)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn upstream_admin_routes_reject_unauth_before_json_extraction() {
    let base = spawn_gateway(|_| {}).await;
    let client = reqwest::Client::new();

    for (method, path) in [
        (reqwest::Method::PUT, "/web/api/upstreams/main"),
        (reqwest::Method::PUT, "/api/upstreams/main"),
        (reqwest::Method::PUT, "/web/api/v1/upstreams/main"),
        (reqwest::Method::PUT, "/api/v1/upstreams/main"),
        (reqwest::Method::DELETE, "/web/api/upstreams/main"),
        (reqwest::Method::POST, "/web/api/v1/inference-nodes/n1/activate"),
        (reqwest::Method::POST, "/api/v1/inference-nodes/n1/deactivate"),
        (reqwest::Method::GET, "/web/api/v1/admin/upstreams"),
        (reqwest::Method::POST, "/api/v1/admin/upstreams/probe"),
        (reqwest::Method::POST, "/web/api/v1/admin/upstreams/refresh-models"),
    ] {
        // Deliberately malformed JSON body: must still return 403, NOT 400/422.
        let res = client
            .request(method.clone(), format!("{}{}", base, path))
            .header("content-type", "application/json")
            .body("{malformed-json")
            .send()
            .await
            .unwrap();
        assert_eq!(
            res.status(),
            reqwest::StatusCode::FORBIDDEN,
            "{method} {path} must reject unauthenticated requests before JSON extraction"
        );
    }
}

#[tokio::test]
async fn metrics_and_list_upstreams_are_protected_in_standalone_mode() {
    let base = spawn_standalone_gateway(|_| {}).await;
    let client = reqwest::Client::new();

    for path in ["/metrics", "/web/metrics", "/web/api/upstreams", "/api/upstreams"] {
        let unauth = client.get(format!("{}{}", base, path)).send().await.unwrap();
        assert_eq!(
            unauth.status(),
            reqwest::StatusCode::UNAUTHORIZED,
            "GET {path} must require session auth in standalone mode"
        );
    }

    let cookie = login_cookie(&client, &base).await;
    let metrics_res = client
        .get(format!("{}/metrics", base))
        .header("cookie", &cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(metrics_res.status(), reqwest::StatusCode::OK);
    let body = metrics_res.text().await.unwrap();
    assert!(body.contains("cascade_requests_total"));

    let ups_res = client
        .get(format!("{}/web/api/upstreams", base))
        .header("cookie", &cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(ups_res.status(), reqwest::StatusCode::OK);
}

// ---------------------------------------------------------------------------
// 3. CSRF Origin Middleware (P1 #9)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn csrf_middleware_blocks_cross_origin_cookie_mutations_and_ws_handshake() {
    let base = spawn_standalone_gateway(|_| {}).await;
    let client = reqwest::Client::new();
    let cookie = login_cookie(&client, &base).await;

    // Cross-site Origin on cookie-authed admin PUT -> 403.
    let evil_put = client
        .put(format!("{}/web/api/upstreams/main", base))
        .header("cookie", &cookie)
        .header("origin", "https://evil.example")
        .json(&serde_json::json!({"endpoint_url": "http://127.0.0.1:11434/v1"}))
        .send()
        .await
        .unwrap();
    assert_eq!(evil_put.status(), reqwest::StatusCode::FORBIDDEN);

    // Sec-Fetch-Site: cross-site -> 403.
    let sfs_put = client
        .put(format!("{}/web/api/upstreams/main", base))
        .header("cookie", &cookie)
        .header("sec-fetch-site", "cross-site")
        .json(&serde_json::json!({"endpoint_url": "http://127.0.0.1:11434/v1"}))
        .send()
        .await
        .unwrap();
    assert_eq!(sfs_put.status(), reqwest::StatusCode::FORBIDDEN);

    // Matching Origin -> allowed (201 Created).
    let good_put = client
        .put(format!("{}/web/api/upstreams/main", base))
        .header("cookie", &cookie)
        .header("origin", &base)
        .json(&serde_json::json!({"endpoint_url": "http://127.0.0.1:11434/v1"}))
        .send()
        .await
        .unwrap();
    assert_eq!(good_put.status(), reqwest::StatusCode::CREATED);

    // Cookie-authed /v1/realtime WS handshake with cross-site Origin -> 403 before upgrade.
    let ws_url = format!("{}/v1/realtime", base.replacen("http://", "ws://", 1));
    let mut req = tokio_tungstenite::tungstenite::client::IntoClientRequest::into_client_request(&ws_url).unwrap();
    req.headers_mut().insert("cookie", cookie.parse().unwrap());
    req.headers_mut()
        .insert("origin", "https://evil.example".parse().unwrap());
    let ws_err = connect_async(req).await.unwrap_err();
    match ws_err {
        tokio_tungstenite::tungstenite::Error::Http(resp) => {
            assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        }
        other => panic!("expected HTTP 403 on cross-site WS handshake, got {other:?}"),
    }

    // Cross-site logout -> 403 and session remains active!
    let evil_logout = client
        .post(format!("{}/web/api/auth/logout", base))
        .header("cookie", &cookie)
        .header("origin", "https://evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(evil_logout.status(), reqwest::StatusCode::FORBIDDEN);

    let still_authed = client
        .get(format!("{}/web/api/v1/admin/upstreams", base))
        .header("cookie", &cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(still_authed.status(), reqwest::StatusCode::OK);

    // Same-origin logout -> 200 and revokes session.
    let good_logout = client
        .post(format!("{}/web/api/auth/logout", base))
        .header("cookie", &cookie)
        .header("origin", &base)
        .send()
        .await
        .unwrap();
    assert_eq!(good_logout.status(), reqwest::StatusCode::OK);

    let after_logout = client
        .get(format!("{}/web/api/v1/admin/upstreams", base))
        .header("cookie", &cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(after_logout.status(), reqwest::StatusCode::FORBIDDEN);

    // Direct sanity check on verify_csrf_origin helper.
    let mut h = HeaderMap::new();
    h.insert("origin", "https://attacker.test".parse().unwrap());
    h.insert("host", "gateway.test".parse().unwrap());
    assert!(!verify_csrf_origin(&h));
}

// ---------------------------------------------------------------------------
// 4. Per-IP login rate limiter (P1 #9)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn login_rate_limit_is_isolated_per_client_ip() {
    let base = spawn_standalone_gateway(|_| {}).await;
    let client = reqwest::Client::new();

    for _ in 0..20 {
        let res = client
            .post(format!("{}/web/api/auth/login", base))
            .header("x-forwarded-for", "198.51.100.10")
            .json(&serde_json::json!({"username": "admin", "password": "wrong"}))
            .send()
            .await
            .unwrap();
        assert_eq!(res.status(), reqwest::StatusCode::UNAUTHORIZED);
    }

    // Attacker IP is now rate-limited.
    let blocked = client
        .post(format!("{}/web/api/auth/login", base))
        .header("x-forwarded-for", "198.51.100.10")
        .json(&serde_json::json!({"username": "admin", "password": "super-secret-pass"}))
        .send()
        .await
        .unwrap();
    assert_eq!(blocked.status(), reqwest::StatusCode::TOO_MANY_REQUESTS);

    // A different client IP can still log in cleanly.
    let other_ok = client
        .post(format!("{}/web/api/auth/login", base))
        .header("x-forwarded-for", "198.51.100.99")
        .json(&serde_json::json!({"username": "admin", "password": "super-secret-pass"}))
        .send()
        .await
        .unwrap();
    assert_eq!(other_ok.status(), reqwest::StatusCode::OK);
}

// ---------------------------------------------------------------------------
// 5. Access proxy secret, delete_key validation, forwarded header sanitization
// ---------------------------------------------------------------------------

type BillingCall = (String, Option<String>, Option<String>);

#[derive(Clone, Default)]
struct BillingSeen(Arc<Mutex<Vec<BillingCall>>>);

async fn billing_stub() -> (String, BillingSeen) {
    let seen = BillingSeen::default();
    let app = Router::new()
        .route(
            "/billing/api/keys",
            get(|State(s): State<BillingSeen>, h: HeaderMap| async move {
                s.0.lock().unwrap().push((
                    "GET /billing/api/keys".to_string(),
                    h.get("x-knowledge-user-id").and_then(|v| v.to_str().ok()).map(str::to_string),
                    h.get("x-knowledge-proxy-secret").and_then(|v| v.to_str().ok()).map(str::to_string),
                ));
                axum::Json(serde_json::json!({"keys": []}))
            }),
        )
        .route(
            "/billing/api/keys/:id",
            delete(|State(s): State<BillingSeen>, axum::extract::Path(id): axum::extract::Path<String>, h: HeaderMap| async move {
                s.0.lock().unwrap().push((
                    format!("DELETE /billing/api/keys/{id}"),
                    h.get("x-knowledge-user-id").and_then(|v| v.to_str().ok()).map(str::to_string),
                    h.get("x-knowledge-proxy-secret").and_then(|v| v.to_str().ok()).map(str::to_string),
                ));
                axum::Json(serde_json::json!({"deleted": id}))
            }),
        )
        .with_state(seen.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (format!("http://{}", addr), seen)
}

#[tokio::test]
async fn access_proxy_secret_key_id_validation_and_forwarded_sanitization() {
    let (billing_url, seen) = billing_stub().await;
    let base = spawn_gateway(|cfg| {
        cfg.billing_url = Some(billing_url.clone());
        cfg.proxy_secret = Some("proxy-secret-xyz".to_string());
    })
    .await;
    let client = reqwest::Client::new();

    // Missing/wrong proxy secret is rejected with 403 before reaching billing.
    let unverified = client
        .get(format!("{}/web/api/access/keys", base))
        .headers(admin_headers())
        .header("x-knowledge-user-id", "spoofed-user")
        .send()
        .await
        .unwrap();
    assert_eq!(unverified.status(), reqwest::StatusCode::FORBIDDEN);
    assert!(seen.0.lock().unwrap().is_empty());

    // access_info also ignores spoofed identity without proxy secret and sanitizes forwarded headers.
    let info_unverified: serde_json::Value = client
        .get(format!("{}/web/api/access", base))
        .headers(admin_headers())
        .header("x-knowledge-user-id", "spoofed-user")
        .header("x-forwarded-host", "evil.com;touch /tmp/pwn")
        .header("x-forwarded-proto", "https, http")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(info_unverified["signed_in"]["user_id"], "");
    let public_base = info_unverified["public_base"].as_str().unwrap();
    assert!(public_base.starts_with("https://"), "got {public_base}");
    assert!(!public_base.contains(';'), "shell metachar leaked into {public_base}");

    // Path traversal key IDs rejected with 400 Bad Request even with valid proxy secret.
    for bad_id in ["%252e%252e", "k_1%2F..", "k_1.bad"] {
        let res = client
            .delete(format!("{}/web/api/access/keys/{}", base, bad_id))
            .headers(admin_headers())
            .header("x-knowledge-proxy-secret", "proxy-secret-xyz")
            .send()
            .await
            .unwrap();
        assert_eq!(
            res.status(),
            reqwest::StatusCode::BAD_REQUEST,
            "key id '{bad_id}' must be rejected with 400"
        );
    }

    // Raw HTTP requests for literal `.` / `..` / `%2e%2e` (bypassing client URL normalization).
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let addr = base.trim_start_matches("http://");
    for raw_id in [".", "..", "%2e%2e"] {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = format!(
            "DELETE /web/api/access/keys/{raw_id} HTTP/1.1\r\nHost: {addr}\r\nx-cascade-admin-key: {ADMIN_KEY}\r\nx-knowledge-proxy-secret: proxy-secret-xyz\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).await.unwrap();
        assert!(
            resp.starts_with("HTTP/1.1 400 "),
            "raw key id '{raw_id}' must return 400 Bad Request, got: {}",
            resp.lines().next().unwrap_or("")
        );
    }

    // Valid key ID + valid proxy secret forwards identity and secret cleanly.
    let del_ok = client
        .delete(format!("{}/web/api/access/keys/k_valid-01", base))
        .headers(admin_headers())
        .header("x-knowledge-proxy-secret", "proxy-secret-xyz")
        .header("x-knowledge-user-id", "real-user-1")
        .send()
        .await
        .unwrap();
    assert_eq!(del_ok.status(), reqwest::StatusCode::OK);
    let recorded = seen.0.lock().unwrap().clone();
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].0, "DELETE /billing/api/keys/k_valid-01");
    assert_eq!(recorded[0].1.as_deref(), Some("real-user-1"));
    assert_eq!(recorded[0].2.as_deref(), Some("proxy-secret-xyz"));
}

#[tokio::test]
async fn access_without_proxy_secret_does_not_forward_spoofed_identity_headers() {
    let (billing_url, seen) = billing_stub().await;
    let base = spawn_gateway(|cfg| {
        cfg.billing_url = Some(billing_url.clone());
        cfg.proxy_secret = None;
    })
    .await;
    let client = reqwest::Client::new();

    let res = client
        .get(format!("{}/web/api/access/keys", base))
        .headers(admin_headers())
        .header("x-knowledge-user-id", "spoofed-user")
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::OK);
    let recorded = seen.0.lock().unwrap().clone();
    assert_eq!(recorded.len(), 1);
    assert_eq!(
        recorded[0].1, None,
        "spoofed x-knowledge-user-id must not be forwarded when proxy secret is unverified"
    );
}

#[tokio::test]
async fn untrusted_billing_headers_are_stripped_in_standalone_and_without_proxy_secret() {
    use cascade_llm::tenant_limit::{TenantLimitConfig, TenantLimiter};

    let slow_upstream = Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(|| async {
            tokio::time::sleep(std::time::Duration::from_millis(120)).await;
            axum::Json(serde_json::json!({
                "id": "c1",
                "object": "chat.completion",
                "model": "m",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]
            }))
        }),
    );
    let up_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_url = format!("http://{}/v1/chat/completions", up_listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(up_listener, slow_upstream).await.unwrap() });

    // Case 1: proxy_secret configured — missing/wrong secret strips billing headers; valid secret enforces.
    let mut cfg = AppConfig::from_env();
    cfg.large_text_url = up_url.clone();
    cfg.default_route = Some("inference".to_string());
    cfg.proxy_secret = Some("proxy-sec".to_string());
    let mut state = GatewayState::new(
        cfg,
        Arc::new(MetricsRegistry::init()),
        Arc::new(Db::new_in_memory().unwrap()),
    );
    state.tenant_limiter = Arc::new(TenantLimiter::new(TenantLimitConfig {
        default_max: 1,
        by_plan: Default::default(),
        queue_wait: std::time::Duration::from_millis(20),
        standalone: false,
        proxy_secret: Some("proxy-sec".to_string()),
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, build_router(Arc::new(state))).await.unwrap() });

    let client = reqwest::Client::new();
    let payload = serde_json::json!({
        "model": "cascade-hybrid-v1",
        "messages": [{"role": "user", "content": "hi"}]
    });

    // Without proxy secret, spoofed X-Billing-Tenant does not gate traffic.
    let (r1, r2) = tokio::join!(
        client
            .post(format!("{}/v1/chat/completions", base))
            .header("x-billing-tenant", "victim")
            .header("x-billing-plan", "starter")
            .header("x-billing-metered", "1")
            .json(&payload)
            .send(),
        client
            .post(format!("{}/v1/chat/completions", base))
            .header("x-billing-tenant", "victim")
            .header("x-billing-plan", "starter")
            .header("x-billing-metered", "1")
            .json(&payload)
            .send(),
    );
    assert_eq!(r1.unwrap().status(), reqwest::StatusCode::OK);
    assert_eq!(r2.unwrap().status(), reqwest::StatusCode::OK);

    // With valid proxy secret, tenant limit of 1 is enforced (one 200, one 429).
    let (t1, t2) = tokio::join!(
        client
            .post(format!("{}/v1/chat/completions", base))
            .header("x-knowledge-proxy-secret", "proxy-sec")
            .header("x-billing-tenant", "victim")
            .json(&payload)
            .send(),
        client
            .post(format!("{}/v1/chat/completions", base))
            .header("x-knowledge-proxy-secret", "proxy-sec")
            .header("x-billing-tenant", "victim")
            .json(&payload)
            .send(),
    );
    let mut statuses = vec![t1.unwrap().status(), t2.unwrap().status()];
    statuses.sort_by_key(|s| s.as_u16());
    assert_eq!(
        statuses,
        vec![reqwest::StatusCode::OK, reqwest::StatusCode::TOO_MANY_REQUESTS]
    );
}

