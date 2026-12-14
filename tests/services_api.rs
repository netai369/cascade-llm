//! Lifecycle tests for the optional one-stop endpoint services (STT/TTS/image):
//! catalog shape, admin guard, on/off toggling, persistence and role routing.
//! Network-free: the "installed" service is a mock Python process.

#![cfg(unix)]

use cascade_llm::cascade_features::MetricsRegistry;
use cascade_llm::config::AppConfig;
use cascade_llm::db::Db;
use cascade_llm::router::build_router;
use cascade_llm::state::GatewayState;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

const MOCK_STT: &str = r#"
import http.server, json, os
KEY = os.environ.get("STT_API_KEY", "")
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        self._send(200 if self.path == "/health" else 404, {"status": "healthy"})
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if KEY and self.headers.get("Authorization") != "Bearer " + KEY:
            return self._send(401, {"error": "unauthorized"})
        self._send(200, {"text": "mock-transcript"})
http.server.ThreadingHTTPServer(("127.0.0.1", int(os.environ["PORT"])), H).serve_forever()
"#;

fn install_fake_stt(data_dir: &Path) {
    let root = data_dir.join("services").join("stt");
    let bin = root.join("venv").join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::create_dir_all(root.join("app")).unwrap();
    let mock = root.join("mock_stt.py");
    std::fs::write(&mock, MOCK_STT).unwrap();
    let py = bin.join("python");
    std::fs::write(&py, format!("#!/bin/sh\nexec python3 {}\n", mock.display())).unwrap();
    std::fs::set_permissions(&py, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::write(root.join(".ready"), b"1").unwrap();
}

async fn wait_status(
    client: &reqwest::Client,
    base: &str,
    id: &str,
    want: &str,
) -> serde_json::Value {
    for _ in 0..100 {
        let v: serde_json::Value = client
            .get(format!("{base}/web/api/services"))
            .header("x-cascade-admin-key", "test-admin-key")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let svc = v["services"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["id"] == id)
            .unwrap()
            .clone();
        if svc["status"] == want {
            return svc;
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
    panic!("service {id} never reached status {want}");
}

#[tokio::test]
async fn services_toggle_registers_and_routes_transcription() {
    let root = std::env::temp_dir().join(format!(
        "cascade-svc-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let data_dir = root.join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    install_fake_stt(&data_dir);

    let mut cfg = AppConfig::from_env();
    cfg.standalone = true;
    cfg.provisioner_url = None;
    cfg.stack_health_url = None;
    cfg.billing_url = None;
    cfg.admin_key = Some("test-admin-key".to_string());
    cfg.admin_password_md5 = None;
    cfg.service_api_key = None;
    cfg.local_data_dir = data_dir.to_string_lossy().to_string();

    let state = Arc::new(GatewayState::new(
        cfg,
        Arc::new(MetricsRegistry::init()),
        Arc::new(Db::new_in_memory().unwrap()),
    ));
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = reqwest::Client::new();

    // Read needs a session/admin key in standalone; mutation needs the admin key.
    let unauth = client
        .get(format!("{base}/web/api/services"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);
    let forbidden = client
        .post(format!("{base}/web/api/services/stt/enable"))
        .send()
        .await
        .unwrap();
    assert!(matches!(forbidden.status().as_u16(), 401 | 403));

    let listing: serde_json::Value = client
        .get(format!("{base}/web/api/services"))
        .header("x-cascade-admin-key", "test-admin-key")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ids: Vec<&str> = listing["services"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["stt", "tts", "image", "pii_ner"]);
    let stt = &listing["services"][0];
    assert_eq!(stt["role"], "transcription");
    assert_eq!(stt["installed"], true);
    assert_eq!(stt["enabled"], false);
    assert_eq!(stt["status"], "stopped");
    assert_eq!(listing["services"][1]["installed"], false);
    assert_eq!(listing["services"][1]["status"], "not_installed");

    let unknown = client
        .post(format!("{base}/web/api/services/nope/enable"))
        .header("x-cascade-admin-key", "test-admin-key")
        .send()
        .await
        .unwrap();
    assert_eq!(unknown.status(), reqwest::StatusCode::NOT_FOUND);

    // Switch on: process starts, node lands in the transcription role.
    let on = client
        .post(format!("{base}/web/api/services/stt/enable"))
        .header("x-cascade-admin-key", "test-admin-key")
        .send()
        .await
        .unwrap();
    assert_eq!(on.status(), reqwest::StatusCode::ACCEPTED);
    let running = wait_status(&client, &base, "stt", "running").await;
    assert_eq!(running["enabled"], true);
    assert!(running["pid"].is_u64());
    assert_eq!(
        state
            .db
            .load_config("service_stt_enabled")
            .unwrap()
            .as_deref(),
        Some("1")
    );
    assert!(state
        .registry
        .read()
        .await
        .nodes()
        .iter()
        .any(|n| n.id == "svc-stt" && n.role == "transcription"));

    // The ephemeral bearer is never exposed to clients.
    let raw = client
        .get(format!("{base}/web/api/services"))
        .header("x-cascade-admin-key", "test-admin-key")
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(!raw.contains("api_key") && !raw.contains("bearer"));

    // Real gateway route reaches the service with the injected bearer.
    let boundary = "XBOUNDARYX";
    let body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n--{boundary}--\r\n"
    );
    let resp = client
        .post(format!("{base}/v1/audio/transcriptions"))
        .header("x-cascade-admin-key", "test-admin-key")
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        reqwest::StatusCode::OK,
        "transcription route"
    );
    let json: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(json["text"], "mock-transcript");

    let lines: serde_json::Value = client
        .get(format!("{base}/web/api/services/stt/logs"))
        .header("x-cascade-admin-key", "test-admin-key")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(lines["lines"]
        .as_array()
        .unwrap()
        .iter()
        .any(|l| l == "[cascade] Serving"));

    // Switch off: process gone, node deregistered, state persisted.
    let off = client
        .post(format!("{base}/web/api/services/stt/disable"))
        .header("x-cascade-admin-key", "test-admin-key")
        .send()
        .await
        .unwrap();
    assert_eq!(off.status(), reqwest::StatusCode::ACCEPTED);
    let stopped = wait_status(&client, &base, "stt", "stopped").await;
    assert_eq!(stopped["enabled"], false);
    assert!(!state
        .registry
        .read()
        .await
        .nodes()
        .iter()
        .any(|n| n.id == "svc-stt"));
    assert_eq!(
        state
            .db
            .load_config("service_stt_enabled")
            .unwrap()
            .as_deref(),
        Some("0")
    );

    state.services.shutdown_all(&state).await;
    let _ = std::fs::remove_dir_all(&root);
}
