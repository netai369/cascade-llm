//! Black-box integration tests for the notebook/GPU-notebook backend control plane:
//! credential storage (secrets masked), launch/register, role switch, and stop.

use axum::{routing::get, Router};
use cascade_llm::cascade_features::MetricsRegistry;
use cascade_llm::config::AppConfig;
use cascade_llm::db::Db;
use cascade_llm::router::build_router;
use cascade_llm::state::GatewayState;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

const ADMIN_KEY: &str = "test-admin-key";

fn admin_headers() -> reqwest::header::HeaderMap {
    let mut h = reqwest::header::HeaderMap::new();
    h.insert("x-cascade-admin-key", ADMIN_KEY.parse().unwrap());
    h
}

async fn spawn_gateway() -> String {
    let mut cfg = AppConfig::from_env();
    cfg.standalone = true;
    cfg.provisioner_url = None;
    cfg.stack_health_url = None;
    cfg.billing_url = None;
    cfg.admin_key = Some(ADMIN_KEY.to_string());
    cfg.admin_password_md5 = None;
    cfg.service_api_key = None;
    cfg.local_data_dir = std::env::temp_dir()
        .join(format!(
            "cascade-notebooks-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
        .to_string_lossy()
        .to_string();

    let state = Arc::new(GatewayState::new(
        cfg,
        Arc::new(MetricsRegistry::init()),
        Arc::new(Db::new_in_memory().unwrap()),
    ));
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{}", addr)
}

/// Minimal mock "notebook endpoint" the gateway can register as an upstream.
async fn spawn_mock_endpoint() -> String {
    let app = Router::new()
        .route("/health", get(|| async { axum::Json(serde_json::json!({"status":"ok"})) }))
        .route(
            "/v1/models",
            get(|| async {
                axum::Json(serde_json::json!({
                    "object": "list",
                    "data": [{"id": "Qwen/Qwen2.5-7B-Instruct", "object": "model"}]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            axum::routing::post(|| async {
                axum::Json(serde_json::json!({
                    "id":"chatcmpl-mock","object":"chat.completion",
                    "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]
                }))
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{}", addr)
}

fn find_node<'a>(nodes: &'a [serde_json::Value], id: &str) -> Option<&'a serde_json::Value> {
    nodes.iter().find(|n| n["id"].as_str() == Some(id))
}

#[tokio::test]
async fn notebooks_credentials_launch_role_switch_and_stop() {
    let base = spawn_gateway().await;
    let mock = spawn_mock_endpoint().await;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();

    // (1) Listing is reachable.
    let res = client
        .get(format!("{base}/web/api/notebooks"))
        .headers(admin_headers())
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), reqwest::StatusCode::OK, "GET /web/api/notebooks");
    let _body: serde_json::Value = res.json().await.unwrap();

    // (2) Store Kaggle/Colab credentials; secrets must never be echoed back.
    let kaggle_key = "kaggle-secret-key-12345";
    let colab_token = "colab-secret-token-67890";
    let put = client
        .put(format!("{base}/web/api/notebooks/credentials"))
        .headers(admin_headers())
        .json(&serde_json::json!({
            "kaggle": {"username": "myuser", "key": kaggle_key},
            "colab": {"token": colab_token}
        }))
        .send()
        .await
        .unwrap();
    assert!(
        put.status().is_success(),
        "PUT /web/api/notebooks/credentials status {}",
        put.status()
    );

    let get = client
        .get(format!("{base}/web/api/notebooks"))
        .headers(admin_headers())
        .send()
        .await
        .unwrap();
    assert_eq!(get.status(), reqwest::StatusCode::OK);
    let raw = get.text().await.unwrap();
    assert!(
        !raw.contains(kaggle_key),
        "response must not leak the raw Kaggle key: {raw}"
    );
    assert!(
        !raw.contains(colab_token),
        "response must not leak the raw Colab token: {raw}"
    );
    // Sanity: the listing still reflects that credentials were stored (masked/value present).
    let listing: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let listing_str = listing.to_string().to_lowercase();
    assert!(
        listing_str.contains("kaggle") && listing_str.contains("colab"),
        "credentials entry should be present after store: {listing}"
    );

    // (3) Launch registers the node in /web/api/upstreams under auxiliary.
    let launch = client
        .post(format!("{base}/web/api/notebooks/launch"))
        .headers(admin_headers())
        .json(&serde_json::json!({
            "provider": "kaggle",
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "role": "auxiliary",
            "endpoint_url": format!("{mock}/v1/chat/completions")
        }))
        .send()
        .await
        .unwrap();
    assert!(
        launch.status().is_success(),
        "POST /web/api/notebooks/launch status {}",
        launch.status()
    );
    let launched: serde_json::Value = launch.json().await.unwrap();
    let id = launched["id"]
        .as_str()
        .or_else(|| launched["instance"]["id"].as_str())
        .or_else(|| launched["notebook"]["id"].as_str())
        .unwrap_or_else(|| panic!("launch response must include an id: {launched}"))
        .to_string();

    let upstreams: serde_json::Value = client
        .get(format!("{base}/web/api/upstreams"))
        .headers(admin_headers())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let nodes = upstreams["nodes"].as_array().expect("nodes array");
    let node = find_node(nodes, &id)
        .unwrap_or_else(|| panic!("launched node {id} must be registered in upstreams: {upstreams}"));
    assert_eq!(
        node["role"].as_str(),
        Some("auxiliary"),
        "node should be registered under auxiliary: {node}"
    );

    // (4) Switch role to main.
    let switch = client
        .post(format!("{base}/web/api/notebooks/{id}/role"))
        .headers(admin_headers())
        .json(&serde_json::json!({"role": "main"}))
        .send()
        .await
        .unwrap();
    assert!(
        switch.status().is_success(),
        "POST /web/api/notebooks/:id/role status {}",
        switch.status()
    );

    let upstreams_after: serde_json::Value = client
        .get(format!("{base}/web/api/upstreams"))
        .headers(admin_headers())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let nodes_after = upstreams_after["nodes"].as_array().expect("nodes array");
    let node_after = find_node(nodes_after, &id)
        .unwrap_or_else(|| panic!("node {id} should still exist after role switch: {upstreams_after}"));
    assert_eq!(
        node_after["role"].as_str(),
        Some("main"),
        "node role should be switched to main: {node_after}"
    );

    // (5) Stop removes/stops the instance.
    let stop = client
        .post(format!("{base}/web/api/notebooks/{id}/stop"))
        .headers(admin_headers())
        .send()
        .await
        .unwrap();
    assert!(
        stop.status().is_success(),
        "POST /web/api/notebooks/:id/stop status {}",
        stop.status()
    );

    let upstreams_final: serde_json::Value = client
        .get(format!("{base}/web/api/upstreams"))
        .headers(admin_headers())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let nodes_final = upstreams_final["nodes"].as_array().expect("nodes array");
    let gone_from_upstreams = find_node(nodes_final, &id).is_none();

    // Also accept the instance being marked stopped in the notebooks listing.
    let notebooks_final: serde_json::Value = client
        .get(format!("{base}/web/api/notebooks"))
        .headers(admin_headers())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let marked_stopped = notebooks_final
        .get("instances")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.iter().find(|n| n["id"].as_str() == Some(id.as_str())))
        .map(|n| {
            let status = n["status"].as_str().unwrap_or("");
            matches!(status, "stopped" | "stop" | "removed" | "deleted")
        })
        .unwrap_or(false);

    assert!(
        gone_from_upstreams || marked_stopped,
        "stopped notebook should be removed from upstreams or marked stopped; upstreams={upstreams_final} notebooks={notebooks_final}"
    );
}
