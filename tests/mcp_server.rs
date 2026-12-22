use std::sync::Arc;

use axum::{routing::post, Json, Router};
use cascade_llm::{
    cascade_features::MetricsRegistry, config::AppConfig, db::Db,
    registry::RegisterUpstreamRequest, router, state::GatewayState,
};
use serde_json::{json, Value};

fn extract_json_from_mcp_body(content_type: &str, body: &str) -> Value {
    if content_type.contains("text/event-stream") {
        let data = body
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(str::trim)
            .find(|line| !line.is_empty())
            .unwrap_or_else(|| panic!("no SSE data line in MCP response: {body}"));
        serde_json::from_str(data).unwrap_or_else(|e| panic!("invalid SSE JSON ({e}): {data}"))
    } else {
        serde_json::from_str(body).unwrap_or_else(|e| panic!("invalid JSON ({e}): {body}"))
    }
}

async fn spawn_mock_upstream() -> String {
    let app = Router::new().route(
        "/v1/chat/completions",
        post(|Json(payload): Json<Value>| async move {
            let prompt = payload
                .pointer("/messages/0/content")
                .and_then(Value::as_str)
                .unwrap_or("");
            Json(json!({
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "model": payload["model"],
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": format!("echo:{prompt}")
                    },
                    "finish_reason": "stop"
                }]
            }))
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}")
}

async fn spawn_gateway(standalone_key: Option<&str>, upstream_base: Option<&str>) -> String {
    let mut cfg = AppConfig::from_env();
    if let Some(key) = standalone_key {
        cfg.standalone = true;
        cfg.service_api_key = Some(key.into());
    } else {
        cfg.standalone = false;
        cfg.service_api_key = None;
    }
    let state = Arc::new(GatewayState::new(
        cfg,
        Arc::new(MetricsRegistry::init()),
        Arc::new(Db::new_in_memory().unwrap()),
    ));
    if let Some(base) = upstream_base {
        state.registry.write().await.upsert(
            "main",
            RegisterUpstreamRequest {
                endpoint_url: Some(format!("{base}/v1/chat/completions")),
                engine: Some("mock".into()),
                bearer_token: None,
                weight: Some(100),
                max_context_length: None,
                id: Some("mock-main".into()),
                label: Some("Mock Main".into()),
                provider: Some("mock".into()),
                cost_per_hour: None,
                health_url: None,
                enabled: Some(true),
                model: Some("mock-model".into()),
            },
        );
    }

    let app = router::build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}")
}

#[tokio::test]
async fn mcp_requires_standalone_api_key_when_configured() {
    let base = spawn_gateway(Some("sk-mcp-secret"), None).await;
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{base}/mcp"))
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "test-client", "version": "1.0.0" }
            }
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn mcp_initialize_list_and_call_tools() {
    let upstream = spawn_mock_upstream().await;
    let base = spawn_gateway(Some("sk-mcp-secret"), Some(&upstream)).await;
    let client = reqwest::Client::new();

    let init_resp = client
        .post(format!("{base}/mcp"))
        .bearer_auth("sk-mcp-secret")
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "test-client", "version": "1.0.0" }
            }
        }))
        .send()
        .await
        .unwrap();

    assert!(
        init_resp.status().is_success(),
        "init status: {}",
        init_resp.status()
    );
    let session_id = init_resp
        .headers()
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
        .expect("missing mcp-session-id header")
        .to_string();
    let init_ct = init_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let init_val = extract_json_from_mcp_body(&init_ct, &init_resp.text().await.unwrap());
    assert_eq!(
        init_val
            .pointer("/result/serverInfo/name")
            .and_then(Value::as_str),
        Some("cascade-llm-mcp")
    );

    let notif = client
        .post(format!("{base}/mcp"))
        .bearer_auth("sk-mcp-secret")
        .header("mcp-session-id", &session_id)
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream")
        .json(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .send()
        .await
        .unwrap();
    assert!(
        notif.status().is_success(),
        "notif status: {}",
        notif.status()
    );

    let list_resp = client
        .post(format!("{base}/mcp"))
        .bearer_auth("sk-mcp-secret")
        .header("mcp-session-id", &session_id)
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        }))
        .send()
        .await
        .unwrap();
    assert!(list_resp.status().is_success());
    let list_ct = list_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let list_val = extract_json_from_mcp_body(&list_ct, &list_resp.text().await.unwrap());
    let tool_names: Vec<&str> = list_val
        .pointer("/result/tools")
        .and_then(Value::as_array)
        .unwrap()
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .collect();
    assert!(tool_names.contains(&"route_chat"), "tools: {tool_names:?}");
    assert!(tool_names.contains(&"list_models"), "tools: {tool_names:?}");
    assert!(tool_names.contains(&"health"), "tools: {tool_names:?}");

    let call_resp = client
        .post(format!("{base}/mcp"))
        .bearer_auth("sk-mcp-secret")
        .header("mcp-session-id", &session_id)
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "route_chat",
                "arguments": {
                    "prompt": "hello-mcp"
                }
            }
        }))
        .send()
        .await
        .unwrap();
    assert!(call_resp.status().is_success());
    let call_ct = call_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let call_val = extract_json_from_mcp_body(&call_ct, &call_resp.text().await.unwrap());
    assert_eq!(
        call_val
            .pointer("/result/content/0/text")
            .and_then(Value::as_str),
        Some("echo:hello-mcp")
    );
}
