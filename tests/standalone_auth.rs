//! Integration tests for standalone mode (`CASCADE_STANDALONE=true`),
//! MD5 password login, HttpOnly cookie sessions, `CASCADE_API_KEY` inference
//! enforcement, and gateway-native provider model discovery.

use axum::routing::get;
use axum::Router;
use cascade_llm::auth::md5_hex;
use cascade_llm::cascade_features::MetricsRegistry;
use cascade_llm::config::{load_dotenv_path, AppConfig};
use cascade_llm::db::Db;
use cascade_llm::router::build_router;
use cascade_llm::state::GatewayState;
use std::net::SocketAddr;
use std::sync::Arc;

async fn spawn_standalone_gateway(tweak: impl FnOnce(&mut AppConfig)) -> String {
    let mut cfg = AppConfig::from_env();
    cfg.standalone = true;
    cfg.provisioner_url = None;
    cfg.provisioner_api_key = None;
    cfg.stack_health_url = None;
    cfg.billing_url = None;
    cfg.admin_key = None;
    cfg.admin_user = "admin".to_string();
    cfg.admin_password_md5 = Some(md5_hex(b"super-secret-pass"));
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

#[tokio::test]
async fn standalone_md5_login_session_lifecycle() {
    let base = spawn_standalone_gateway(|cfg| {
        cfg.service_api_key = Some("standalone-service-secret".to_string());
    })
    .await;
    let client = reqwest::Client::new();

    // Public endpoints stay reachable before login.
    let health = client.get(format!("{}/health", base)).send().await.unwrap();
    assert_eq!(health.status(), reqwest::StatusCode::OK);
    let health_json: serde_json::Value = health.json().await.unwrap();
    assert_eq!(health_json["standalone"], true);

    let ui = client.get(format!("{}/web/", base)).send().await.unwrap();
    assert_eq!(ui.status(), reqwest::StatusCode::OK);
    let html = ui.text().await.unwrap();
    assert!(
        !html.contains("/theme/netai-theme.css"),
        "standalone console must strip NetAI Caddy theme CSS link"
    );
    assert!(
        !html.contains("/theme/NETAI_LOGO_Gold_Black_big.png"),
        "standalone console must strip NetAI logo image"
    );
    assert!(html.contains("auth-gate"));
    assert!(html.contains("cascade-fallback-theme"));

    let status_before: serde_json::Value = client
        .get(format!("{}/web/api/auth/status", base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status_before["standalone"], true);
    assert_eq!(status_before["login_enabled"], true);
    assert_eq!(status_before["authenticated"], false);

    // Unauthenticated reads and admin writes must be rejected.
    for path in ["/web/api/overview", "/web/api/settings", "/web/api/providers"] {
        let res = client.get(format!("{}{}", base, path)).send().await.unwrap();
        assert_eq!(res.status(), reqwest::StatusCode::UNAUTHORIZED, "GET {path}");
    }
    let upstreams_unauth = client
        .get(format!("{}/web/api/v1/admin/upstreams", base))
        .send()
        .await
        .unwrap();
    assert_eq!(upstreams_unauth.status(), reqwest::StatusCode::FORBIDDEN);

    let put_unauth = client
        .put(format!("{}/web/api/upstreams/main", base))
        .json(&serde_json::json!({"endpoint_url": "http://127.0.0.1:11434/v1"}))
        .send()
        .await
        .unwrap();
    assert_eq!(put_unauth.status(), reqwest::StatusCode::FORBIDDEN);

    // Wrong password -> 401 and no cookie.
    let bad_login = client
        .post(format!("{}/web/api/auth/login", base))
        .json(&serde_json::json!({"username": "admin", "password": "wrong"}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_login.status(), reqwest::StatusCode::UNAUTHORIZED);
    assert!(bad_login.headers().get("set-cookie").is_none());

    // Wrong username -> 401.
    let bad_user = client
        .post(format!("{}/web/api/auth/login", base))
        .json(&serde_json::json!({"username": "other", "password": "super-secret-pass"}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_user.status(), reqwest::StatusCode::UNAUTHORIZED);

    // Valid MD5 login -> 200 + HttpOnly cookie.
    let ok_login = client
        .post(format!("{}/web/api/auth/login", base))
        .json(&serde_json::json!({"username": "admin", "password": "super-secret-pass"}))
        .send()
        .await
        .unwrap();
    assert_eq!(ok_login.status(), reqwest::StatusCode::OK);
    let set_cookie = ok_login
        .headers()
        .get("set-cookie")
        .expect("login must set cookie")
        .to_str()
        .unwrap()
        .to_string();
    assert!(set_cookie.contains("cascade_admin_session="));
    assert!(set_cookie.contains("HttpOnly"));
    assert!(set_cookie.contains("SameSite=Lax"));
    let cookie_pair = set_cookie.split(';').next().unwrap().to_string();

    // Session unlocks auth status, overview, upstreams, settings, and access.
    let status_after: serde_json::Value = client
        .get(format!("{}/web/api/auth/status", base))
        .header("cookie", &cookie_pair)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status_after["authenticated"], true);
    assert_eq!(status_after["username"], "admin");
    assert_eq!(status_after["auth_method"], "session");

    let ov: serde_json::Value = client
        .get(format!("{}/web/api/overview", base))
        .header("cookie", &cookie_pair)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ov["standalone"], true);
    assert_eq!(ov["caller_is_admin"], true);
    assert_eq!(ov["provisioner"]["configured"], false);
    assert_eq!(ov["host_engine"]["configured"], false);
    assert_eq!(ov["billing"]["configured"], false);

    let reg = client
        .put(format!("{}/web/api/upstreams/main", base))
        .header("cookie", &cookie_pair)
        .json(&serde_json::json!({
            "endpoint_url": "http://127.0.0.1:11434/v1",
            "label": "Ollama Local",
            "model": "llama3.2"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(reg.status(), reqwest::StatusCode::CREATED);

    let ups: serde_json::Value = client
        .get(format!("{}/web/api/v1/admin/upstreams", base))
        .header("cookie", &cookie_pair)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ups["nodes"].as_array().unwrap().len(), 1);
    assert_eq!(ups["nodes"][0]["label"], "Ollama Local");

    let access: serde_json::Value = client
        .get(format!("{}/web/api/access", base))
        .header("cookie", &cookie_pair)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(access["standalone"], true);
    assert!(access["service"]["base_url"]
        .as_str()
        .unwrap()
        .ends_with("/v1"));
    assert_eq!(access["user_keys"]["billing_available"], false);

    // Logout revokes the session cookie.
    let logout = client
        .post(format!("{}/web/api/auth/logout", base))
        .header("cookie", &cookie_pair)
        .send()
        .await
        .unwrap();
    assert_eq!(logout.status(), reqwest::StatusCode::OK);
    let clear_cookie = logout.headers().get("set-cookie").unwrap().to_str().unwrap();
    assert!(clear_cookie.contains("Max-Age=0"));

    let after_logout = client
        .get(format!("{}/web/api/v1/admin/upstreams", base))
        .header("cookie", &cookie_pair)
        .send()
        .await
        .unwrap();
    assert_eq!(after_logout.status(), reqwest::StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn standalone_api_key_protects_inference_routes() {
    let base = spawn_standalone_gateway(|cfg| {
        cfg.service_api_key = Some("client-secret-token".to_string());
    })
    .await;
    let client = reqwest::Client::new();

    // Without key -> 401 on /v1/models and /v1/chat/completions.
    let no_key = client
        .get(format!("{}/v1/models", base))
        .send()
        .await
        .unwrap();
    assert_eq!(no_key.status(), reqwest::StatusCode::UNAUTHORIZED);

    let wrong_key = client
        .post(format!("{}/v1/chat/completions", base))
        .bearer_auth("wrong-token")
        .json(&serde_json::json!({"model": "cascade-hybrid-v1", "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(wrong_key.status(), reqwest::StatusCode::UNAUTHORIZED);

    // Bearer header works.
    let bearer_ok = client
        .get(format!("{}/v1/models", base))
        .bearer_auth("client-secret-token")
        .send()
        .await
        .unwrap();
    assert_eq!(bearer_ok.status(), reqwest::StatusCode::OK);

    // Anthropic x-api-key header works.
    let x_api_ok = client
        .get(format!("{}/v1/models", base))
        .header("x-api-key", "client-secret-token")
        .header("anthropic-version", "2023-06-01")
        .send()
        .await
        .unwrap();
    assert_eq!(x_api_ok.status(), reqwest::StatusCode::OK);

    // Logged-in admin console session is also authorized (so console self-tests work).
    let login = client
        .post(format!("{}/web/api/auth/login", base))
        .json(&serde_json::json!({"username": "admin", "password": "super-secret-pass"}))
        .send()
        .await
        .unwrap();
    let cookie_pair = login
        .headers()
        .get("set-cookie")
        .unwrap()
        .to_str()
        .unwrap()
        .split(';')
        .next()
        .unwrap()
        .to_string();

    let session_ok = client
        .get(format!("{}/v1/models", base))
        .header("cookie", &cookie_pair)
        .send()
        .await
        .unwrap();
    assert_eq!(session_ok.status(), reqwest::StatusCode::OK);
}

#[tokio::test]
async fn standalone_provider_model_discovery_probes_v1_models() {
    let seen_auth = Arc::new(std::sync::Mutex::new(None::<String>));
    let capture = seen_auth.clone();
    let mock = Router::new().route(
        "/v1/models",
        get(move |headers: axum::http::HeaderMap| {
            let cap = capture.clone();
            async move {
                *cap.lock().unwrap() = headers
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .map(String::from);
                axum::Json(serde_json::json!({
                    "object": "list",
                    "data": [
                        {"id": "llama3.2:latest"},
                        {"id": "qwen2.5:14b"}
                    ]
                }))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_origin = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        axum::serve(listener, mock).await.unwrap();
    });

    let base = spawn_standalone_gateway(|_| {}).await;
    let client = reqwest::Client::new();

    let login = client
        .post(format!("{}/web/api/auth/login", base))
        .json(&serde_json::json!({"username": "admin", "password": "super-secret-pass"}))
        .send()
        .await
        .unwrap();
    let cookie_pair = login
        .headers()
        .get("set-cookie")
        .unwrap()
        .to_str()
        .unwrap()
        .split(';')
        .next()
        .unwrap()
        .to_string();

    let res = client
        .post(format!("{}/web/api/providers/discover", base))
        .header("cookie", &cookie_pair)
        .json(&serde_json::json!({
            "base_url": format!("{}/v1/chat/completions", upstream_origin),
            "api_key": "sk-discover-test"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::OK);
    let body: serde_json::Value = res.json().await.unwrap();
    assert_eq!(body["ok"], true);
    assert_eq!(body["models"][0]["id"], "llama3.2:latest");
    assert_eq!(body["models"][1]["id"], "qwen2.5:14b");
    assert_eq!(
        seen_auth.lock().unwrap().as_deref(),
        Some("Bearer sk-discover-test")
    );
}

#[test]
fn load_dotenv_path_respects_existing_env_vars() {
    let dir = std::env::temp_dir();
    let path = dir.join(format!("cascade-dotenv-test-{}.env", std::process::id()));
    std::env::set_var("CASCADE_TEST_DOTENV_PRESET", "from-process");
    std::env::remove_var("CASCADE_TEST_DOTENV_LOADED");

    std::fs::write(
        &path,
        "# test env\nCASCADE_TEST_DOTENV_PRESET=from-file\nCASCADE_TEST_DOTENV_LOADED=\"hello-dotenv\"\n",
    )
    .unwrap();

    let count = load_dotenv_path(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    assert_eq!(count, 1);
    assert_eq!(
        std::env::var("CASCADE_TEST_DOTENV_PRESET").unwrap(),
        "from-process"
    );
    assert_eq!(
        std::env::var("CASCADE_TEST_DOTENV_LOADED").unwrap(),
        "hello-dotenv"
    );
}
