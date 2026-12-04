//! End-to-end integration tests for the standalone local `llama.cpp` launcher,
//! local GGUF directory discovery, Hugging Face GGUF proxy, and role routing.

use axum::routing::get;
use axum::{Json, Router};
use cascade_llm::cascade_features::MetricsRegistry;
use cascade_llm::config::AppConfig;
use cascade_llm::db::Db;
use cascade_llm::router::build_router;
use cascade_llm::state::GatewayState;
use reqwest::header::{HeaderMap, HeaderValue};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

fn admin_headers() -> HeaderMap {
    let mut h = HeaderMap::new();
    h.insert("x-cascade-admin-key", HeaderValue::from_static("test-admin-key"));
    h
}

fn write_mock_llama_server(dir: &std::path::Path) -> PathBuf {
    let script = r#"#!/usr/bin/env python3
import http.server
import json
import sys

args = sys.argv[1:]
def arg(name, default=None):
    if name in args:
        i = args.index(name)
        if i + 1 < len(args):
            return args[i + 1]
    return default

port = int(arg("--port", "18080"))
api_key = arg("--api-key", "")
alias = arg("--alias", "mock-model")
model_path = arg("-m", "")
mmproj = arg("--mmproj", "")

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *a):
        pass
    def _auth_ok(self):
        if not api_key:
            return True
        return self.headers.get("Authorization") == f"Bearer {api_key}"
    def do_GET(self):
        if not self._auth_ok():
            self.send_response(401)
            self.end_headers()
            return
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
        elif self.path == "/v1/models":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"object": "list", "data": [{"id": alias, "object": "model"}]}).encode())
        else:
            self.send_response(404)
            self.end_headers()
    def do_POST(self):
        if not self._auth_ok():
            self.send_response(401)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        if self.path == "/v1/chat/completions":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            payload = {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "model": alias,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": f"ok:{alias}:mmproj={bool(mmproj)}:m={bool(model_path)}"
                    },
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}
            }
            self.wfile.write(json.dumps(payload).encode())
        else:
            self.send_response(404)
            self.end_headers()

print(f"HTTP server is listening on 127.0.0.1:{port}", flush=True)
http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
"#;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let p = dir.join("mock-llama-server");
        std::fs::write(&p, script).unwrap();
        let mut perms = std::fs::metadata(&p).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&p, perms).unwrap();
        p
    }
    #[cfg(windows)]
    {
        let py = dir.join("mock-llama-server.py");
        std::fs::write(&py, script).unwrap();
        let bat = dir.join("mock-llama-server.bat");
        std::fs::write(&bat, format!("@echo off\r\npython3 \"{}\" %*\r\n", py.display())).unwrap();
        bat
    }
}

async fn spawn_mock_hf() -> String {
    let app = Router::new()
        .route(
            "/api/models",
            get(|| async {
                Json(serde_json::json!([{
                    "id": "Qwen/Qwen3-0.6B-GGUF",
                    "downloads": 50000,
                    "likes": 120,
                    "tags": ["gguf"]
                }]))
            }),
        )
        .route(
            "/api/models/Qwen/Qwen3-0.6B-GGUF",
            get(|| async {
                Json(serde_json::json!({
                    "downloads": 50000,
                    "likes": 120,
                    "siblings": [
                        {"rfilename": "Qwen3-0.6B-Q4_K_M.gguf", "size": 469_000_000u64},
                        {"rfilename": "Qwen3-0.6B-Q8_0.gguf", "size": 690_000_000u64}
                    ]
                }))
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn local_engine_discovers_launches_routes_and_stops_models() {
    let root = std::env::temp_dir().join(format!(
        "cascade_local_e2e_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let models_dir = root.join("models");
    let sub_main = models_dir.join("Noema");
    let sub_aux = models_dir.join("Qwen3");
    let outside_dir = root.join("outside");
    let data_dir = root.join("data");
    std::fs::create_dir_all(&sub_main).unwrap();
    std::fs::create_dir_all(&sub_aux).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();
    std::fs::create_dir_all(&data_dir).unwrap();

    let main_gguf = sub_main.join("Noema-2B-Q4_K_M.gguf");
    let main_mmproj = sub_main.join("mmproj-Qwen_Qwen3.5-2B-Q8_0.gguf");
    let aux_gguf = sub_aux.join("Qwen3-0.6B-128k-Q4_0.gguf");
    let mtp_gguf = sub_aux.join("mtp-qwen3-0.6b.gguf");
    let outside_gguf = outside_dir.join("secret.gguf");
    std::fs::write(&main_gguf, vec![0u8; 2048]).unwrap();
    std::fs::write(&main_mmproj, vec![0u8; 512]).unwrap();
    std::fs::write(&aux_gguf, vec![0u8; 1024]).unwrap();
    std::fs::write(&mtp_gguf, vec![0u8; 256]).unwrap();
    std::fs::write(&outside_gguf, vec![0u8; 1024]).unwrap();

    let mock_bin = write_mock_llama_server(&root);
    let hf_base = spawn_mock_hf().await;

    let mut cfg = AppConfig::from_env();
    cfg.standalone = true;
    cfg.provisioner_url = None;
    cfg.stack_health_url = None;
    cfg.billing_url = None;
    cfg.admin_key = Some("test-admin-key".to_string());
    cfg.admin_password_md5 = None;
    cfg.service_api_key = None;
    cfg.llama_server_bin = Some(mock_bin.to_string_lossy().to_string());
    cfg.models_dirs = vec![models_dir.to_string_lossy().to_string()];
    cfg.local_data_dir = data_dir.to_string_lossy().to_string();
    cfg.hf_api_base = hf_base;

    let state = Arc::new(GatewayState::new(
        cfg,
        Arc::new(MetricsRegistry::init()),
        Arc::new(Db::new_in_memory().unwrap()),
    ));
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let client = reqwest::Client::new();

    // 1. Overview keeps host_engine=false in standalone and advertises local_engine=true.
    let unauth_read = client
        .get(format!("{base}/web/api/local-engine/catalog"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth_read.status(), reqwest::StatusCode::UNAUTHORIZED);

    let ov: serde_json::Value = client
        .get(format!("{base}/web/api/overview"))
        .headers(admin_headers())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ov["host_engine"]["configured"], false);
    assert_eq!(ov["local_engine"]["available"], true);
    assert_eq!(ov["local_engine"]["llama_server_found"], true);

    // 2. Unauthenticated launch mutation fails closed (403).
    let unauth = client
        .post(format!("{base}/web/api/local-engine/launch"))
        .json(&serde_json::json!({"role": "main", "path": main_gguf}))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), reqwest::StatusCode::FORBIDDEN);

    // 3. Catalog finds local GGUFs (pairs mmproj, filters mtp) + curated presets.
    let cat: serde_json::Value = client
        .get(format!("{base}/web/api/local-engine/catalog"))
        .headers(admin_headers())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let locals = cat["local_models"].as_array().unwrap();
    assert!(locals.iter().any(|m| m["name"] == "Noema-2B-Q4_K_M"
        && m["mmproj_path"]
            .as_str()
            .is_some_and(|p| p.contains("mmproj"))));
    assert!(locals.iter().any(|m| m["name"] == "Qwen3-0.6B-128k-Q4_0"
        && m["suggested_role"] == "auxiliary"));
    assert!(!locals.iter().any(|m| m["name"] == "mtp-qwen3-0.6b"));
    assert!(!cat["curated"].as_array().unwrap().is_empty());

    // 4. HF search and detail proxy work end-to-end.
    let hf_hits: serde_json::Value = client
        .get(format!("{base}/web/api/hf/search?q=qwen"))
        .headers(admin_headers())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hf_hits["models"][0]["id"], "Qwen/Qwen3-0.6B-GGUF");

    let hf_det: serde_json::Value = client
        .get(format!("{base}/web/api/hf/model/Qwen/Qwen3-0.6B-GGUF"))
        .headers(admin_headers())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hf_det["model"]["quants"].as_array().unwrap().len(), 2);

    // 5. Path traversal and HF CLI flag injection are rejected cleanly.
    let bad_path = client
        .post(format!("{base}/web/api/local-engine/launch"))
        .headers(admin_headers())
        .json(&serde_json::json!({"role": "main", "path": outside_gguf}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_path.status(), reqwest::StatusCode::BAD_REQUEST);

    let bad_hf = client
        .post(format!("{base}/web/api/local-engine/launch"))
        .headers(admin_headers())
        .json(&serde_json::json!({"role": "main", "hf_repo": "-bad/repo"}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_hf.status(), reqwest::StatusCode::BAD_REQUEST);

    // 6. Launch both `aux` and `main` slots via Cascade.
    let launch_aux = client
        .post(format!("{base}/web/api/local-engine/launch"))
        .headers(admin_headers())
        .json(&serde_json::json!({
            "role": "aux",
            "path": aux_gguf,
            "alias": "qwen-aux-test",
            "ctx_size": 4096
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(launch_aux.status(), reqwest::StatusCode::CREATED);

    let launch_main = client
        .post(format!("{base}/web/api/local-engine/launch"))
        .headers(admin_headers())
        .json(&serde_json::json!({
            "role": "main",
            "path": main_gguf,
            "alias": "noema-main-test",
            "use_mmproj": true,
            "ctx_size": 4096
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(launch_main.status(), reqwest::StatusCode::CREATED);

    // Poll until both instances are ready.
    let mut ready = false;
    for _ in 0..40 {
        let inst: serde_json::Value = client
            .get(format!("{base}/web/api/local-engine/instances"))
            .headers(admin_headers())
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let arr = inst["instances"].as_array().unwrap();
        let ready_count = arr.iter().filter(|s| s["status"] == "ready").count();
        if ready_count == 2 {
            ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
    assert!(ready, "both mock llama-server slots must reach ready state");

    // Logs captured from stdout.
    let logs: serde_json::Value = client
        .get(format!("{base}/web/api/local-engine/instances/local-main/logs"))
        .headers(admin_headers())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(logs["lines"]
        .as_array()
        .unwrap()
        .iter()
        .any(|l| l.as_str().unwrap_or("").contains("listening")));

    // Both nodes appear in UpstreamRegistry with loopback endpoints.
    let upstreams: serde_json::Value = client
        .get(format!("{base}/web/api/v1/admin/upstreams"))
        .headers(admin_headers())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let nodes = upstreams["nodes"].as_array().unwrap();
    assert!(nodes.iter().any(|n| n["id"] == "local-auxiliary"
        && n["role"] == "auxiliary"
        && n["endpoint_url"].as_str().unwrap_or("").starts_with("http://127.0.0.1:")));
    assert!(nodes.iter().any(|n| n["id"] == "local-main"
        && n["role"] == "main"
        && n["endpoint_url"].as_str().unwrap_or("").starts_with("http://127.0.0.1:")));

    // Route real /v1/chat/completions traffic through Cascade to each launched slot!
    let aux_chat: serde_json::Value = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-cascade-route", "aux")
        .json(&serde_json::json!({
            "model": "cascade-hybrid-v1",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(aux_chat["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("ok:qwen-aux-test"));

    let main_chat: serde_json::Value = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-cascade-route", "main")
        .json(&serde_json::json!({
            "model": "cascade-hybrid-v1",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let main_txt = main_chat["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(main_txt.contains("ok:noema-main-test:mmproj=True"), "got {main_txt}");

    // Stop `local-auxiliary` and verify cleanup.
    let stop_resp = client
        .post(format!("{base}/web/api/local-engine/instances/local-auxiliary/stop"))
        .headers(admin_headers())
        .send()
        .await
        .unwrap();
    assert_eq!(stop_resp.status(), reqwest::StatusCode::OK);
    let stopped_json: serde_json::Value = stop_resp.json().await.unwrap();
    assert_eq!(stopped_json["instance"]["status"], "stopped");

    let upstreams_after: serde_json::Value = client
        .get(format!("{base}/web/api/v1/admin/upstreams"))
        .headers(admin_headers())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(!upstreams_after["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .any(|n| n["id"] == "local-auxiliary"));

    state.local_runtime.shutdown_all(&state).await;
    let _ = std::fs::remove_dir_all(&root);
}
