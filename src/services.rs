//! Optional one-stop endpoint services for standalone installs: speech-to-text
//! (Sherpa-ONNX Whisper v3 turbo German), text-to-speech (Supertonic 3), CPU
//! image generation (POCKET Z-Image Turbo via stable-diffusion.cpp) and PII NER
//! (Presidio + spaCy).
//!
//! Each service is a supervised child process that is installed on first
//! enable (portable `uv` + Python venv, or a stable-diffusion.cpp binary),
//! bound to loopback, and registered into the matching registry role so the
//! normal `/v1/audio/*` and `/v1/images/generations` routes pick it up. On/off
//! state is persisted and restored at boot.

use axum::{
    extract::{Path as AxumPath, State},
    http::{HeaderMap, StatusCode},
    response::Response,
};
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tracing::{info, warn};

use crate::local_runtime::{
    all_model_dirs, allocate_loopback_port, effective_hf_token, extract_archive,
    generate_ephemeral_token,
};
use crate::registry::RegisterUpstreamRequest;
use crate::state::GatewayState;

const MAX_LOG_LINES: usize = 400;
const HEALTH_TIMEOUT_SECS: u64 = 600;
const WHISPER_REPO: &str =
    "https://huggingface.co/pantinor/whisper-large-v3-turbo-german-sherpa/resolve/main";
const SUPERTONIC_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2";
const SUPERTONIC_DIR: &str = "sherpa-onnx-supertonic-3-tts-int8-2026-05-11";
const ZIMAGE_DIFFUSION: (&str, &str) = (
    "z_image_turbo-Q4_0-pocket.gguf",
    "https://huggingface.co/FINAL-Bench/POCKET-Zimage-CPU/resolve/main/z_image_turbo-Q4_0-pocket.gguf",
);
const ZIMAGE_LLM: (&str, &str) = (
    "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    "https://huggingface.co/lmstudio-community/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
);
const ZIMAGE_VAE: (&str, &str) = (
    "ae.safetensors",
    "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors",
);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Stt,
    Tts,
    Image,
    PiiNer,
}

struct ServiceDef {
    id: &'static str,
    kind: Kind,
    title: &'static str,
    role: &'static str,
    gateway_path: &'static str,
    description: &'static str,
    models: &'static str,
    download_mb: u32,
    health_path: &'static str,
    endpoint_path: &'static str,
}

const DEFS: [ServiceDef; 4] = [
    ServiceDef {
        id: "stt",
        kind: Kind::Stt,
        title: "Speech-to-text",
        role: "transcription",
        gateway_path: "/v1/audio/transcriptions",
        description: "Whisper large-v3-turbo (German fine-tune) on Sherpa-ONNX, CPU int8. OpenAI-compatible transcription.",
        models: "pantinor/whisper-large-v3-turbo-german-sherpa",
        download_mb: 1100,
        health_path: "/health",
        endpoint_path: "/v1/audio/transcriptions",
    },
    ServiceDef {
        id: "tts",
        kind: Kind::Tts,
        title: "Text-to-speech",
        role: "speech",
        gateway_path: "/v1/audio/speech",
        description: "Supertonic 3 on Sherpa-ONNX, CPU int8, 4 languages, streaming WebSocket. OpenAI-compatible speech.",
        models: "k2-fsa/sherpa-onnx supertonic-3-tts-int8",
        download_mb: 350,
        health_path: "/health",
        endpoint_path: "/v1/audio/speech",
    },
    ServiceDef {
        id: "image",
        kind: Kind::Image,
        title: "Image generation",
        role: "image",
        gateway_path: "/v1/images/generations",
        description: "POCKET Z-Image Turbo (Q4_0) on stable-diffusion.cpp, CPU only. Slow on older CPUs: roughly 2 min per step at 256 px.",
        models: "FINAL-Bench/POCKET-Zimage-CPU + Qwen3-4B text encoder + Z-Image VAE",
        download_mb: 6400,
        health_path: "/v1/models",
        endpoint_path: "/v1/images/generations",
    },
    ServiceDef {
        id: "pii_ner",
        kind: Kind::PiiNer,
        title: "PII NER (Presidio/spaCy)",
        role: "pii_ner",
        gateway_path: "/v1/guard/pii/detect",
        description: "Presidio + spaCy (de_core_news_md / en_core_web_sm) for German & English context-aware person/org/location NER.",
        models: "Presidio + spaCy de_core_news_md + en_core_web_sm",
        download_mb: 180,
        health_path: "/health",
        endpoint_path: "/detect",
    },
];

fn def_by_id(id: &str) -> Option<&'static ServiceDef> {
    DEFS.iter().find(|d| d.id == id)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    NotInstalled,
    Installing,
    Starting,
    Running,
    Stopped,
    Failed,
}

#[derive(Debug, Clone, Serialize)]
struct Info {
    enabled: bool,
    status: Status,
    step: String,
    done_bytes: u64,
    total_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pid: Option<u32>,
}

#[derive(Debug)]
struct Svc {
    info: Mutex<Info>,
    child: Mutex<Option<Child>>,
    logs: Mutex<VecDeque<String>>,
    op_lock: Mutex<()>,
}

#[derive(Debug)]
pub struct ServicesManager {
    svcs: HashMap<&'static str, Arc<Svc>>,
    uv_lock: Mutex<()>,
}

impl Default for ServicesManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ServicesManager {
    pub fn new() -> Self {
        let svcs = DEFS
            .iter()
            .map(|d| {
                (
                    d.id,
                    Arc::new(Svc {
                        info: Mutex::new(Info {
                            enabled: false,
                            status: Status::NotInstalled,
                            step: String::new(),
                            done_bytes: 0,
                            total_bytes: 0,
                            error: None,
                            pid: None,
                        }),
                        child: Mutex::new(None),
                        logs: Mutex::new(VecDeque::new()),
                        op_lock: Mutex::new(()),
                    }),
                )
            })
            .collect();
        Self {
            svcs,
            uv_lock: Mutex::new(()),
        }
    }

    pub async fn shutdown_all(&self, state: &GatewayState) {
        for def in &DEFS {
            stop_service(state, def, &self.svcs[def.id]).await;
        }
    }
}

fn services_root(state: &GatewayState) -> PathBuf {
    PathBuf::from(&state.config.local_data_dir).join("services")
}

fn svc_dir(state: &GatewayState, def: &ServiceDef) -> PathBuf {
    services_root(state).join(def.id)
}

fn ready_marker(dir: &Path) -> PathBuf {
    dir.join(".ready")
}

fn enabled_key(id: &str) -> String {
    format!("service_{id}_enabled")
}

fn node_id(def: &ServiceDef) -> String {
    format!("svc-{}", def.id)
}

async fn log_line(svc: &Svc, line: impl Into<String>) {
    let mut logs = svc.logs.lock().await;
    if logs.len() >= MAX_LOG_LINES {
        logs.pop_front();
    }
    logs.push_back(line.into());
}

async fn set_step(svc: &Svc, status: Status, step: impl Into<String>) {
    let step = step.into();
    log_line(svc, format!("[cascade] {step}")).await;
    let mut info = svc.info.lock().await;
    info.status = status;
    info.step = step;
    info.done_bytes = 0;
    info.total_bytes = 0;
}

fn venv_python(venv: &Path) -> PathBuf {
    if cfg!(windows) {
        venv.join("Scripts").join("python.exe")
    } else {
        venv.join("bin").join("python")
    }
}

pub(crate) fn uv_triple(os: &str, arch: &str) -> Option<(&'static str, &'static str)> {
    Some(match (os, arch) {
        ("linux", "x86_64") => ("x86_64-unknown-linux-gnu", "tar.gz"),
        ("linux", "aarch64") => ("aarch64-unknown-linux-gnu", "tar.gz"),
        ("macos", "aarch64") => ("aarch64-apple-darwin", "tar.gz"),
        ("macos", "x86_64") => ("x86_64-apple-darwin", "tar.gz"),
        ("windows", "x86_64") => ("x86_64-pc-windows-msvc", "zip"),
        ("windows", "aarch64") => ("aarch64-pc-windows-msvc", "zip"),
        _ => return None,
    })
}

/// Picks the CPU (Metal on macOS) `stable-diffusion.cpp` release asset for this platform.
pub(crate) fn select_sd_asset<'a>(names: &[&'a str], os: &str, arch: &str) -> Option<&'a str> {
    let os_token = match os {
        "linux" => "Linux",
        "macos" => "Darwin",
        "windows" => "win",
        _ => return None,
    };
    let arch_ok = |n: &str| match (os, arch) {
        ("windows", "x86_64") => n.contains("x64"),
        (_, "x86_64") => n.contains("x86_64") || n.contains("x64"),
        (_, "aarch64") => n.contains("arm64") || n.contains("aarch64"),
        _ => false,
    };
    names.iter().copied().find(|n| {
        n.starts_with("sd-")
            && n.ends_with(".zip")
            && n.contains(os_token)
            && arch_ok(n)
            && !["rocm", "vulkan", "cuda", "sycl", "cudart"]
                .iter()
                .any(|b| n.contains(b))
    })
}

fn find_file(dir: &Path, name: &str, depth: usize) -> Option<PathBuf> {
    let direct = dir.join(name);
    if direct.is_file() {
        return Some(direct);
    }
    if depth == 0 {
        return None;
    }
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter(|e| e.path().is_dir())
        .find_map(|e| find_file(&e.path(), name, depth - 1))
}

#[cfg(unix)]
fn make_executable(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    if let Ok(meta) = std::fs::metadata(path) {
        let mut perm = meta.permissions();
        perm.set_mode(perm.mode() | 0o755);
        let _ = std::fs::set_permissions(path, perm);
    }
}

#[cfg(not(unix))]
fn make_executable(_path: &Path) {}

fn exe(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
}

/// Streams a command's output into the service log; returns Ok on exit 0.
async fn run_logged(svc: &Svc, mut cmd: Command, label: &str) -> Result<(), String> {
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null())
        .kill_on_drop(true);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("{label}: cannot start: {e}"))?;
    let out = child.stdout.take();
    let err = child.stderr.take();
    let pump = |reader: Option<tokio::process::ChildStdout>,
                errs: Option<tokio::process::ChildStderr>| async move {
        let mut lines = Vec::new();
        if let Some(r) = reader {
            let mut l = BufReader::new(r).lines();
            while let Ok(Some(line)) = l.next_line().await {
                lines.push(line);
            }
        }
        if let Some(r) = errs {
            let mut l = BufReader::new(r).lines();
            while let Ok(Some(line)) = l.next_line().await {
                lines.push(line);
            }
        }
        lines
    };
    let lines = pump(out, err).await;
    let status = child.wait().await.map_err(|e| format!("{label}: {e}"))?;
    let tail: Vec<String> = lines.iter().rev().take(6).rev().cloned().collect();
    for line in lines {
        log_line(svc, line).await;
    }
    if status.success() {
        Ok(())
    } else {
        Err(format!("{label} failed ({status}): {}", tail.join(" | ")))
    }
}

async fn download_file(
    state: &GatewayState,
    svc: &Svc,
    url: &str,
    dest: &Path,
    label: &str,
    hf_token: Option<&str>,
) -> Result<(), String> {
    use futures_util::StreamExt;
    use tokio::io::AsyncWriteExt;

    if dest.is_file() {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let mut req = state
        .http_client
        .get(url)
        .header("user-agent", "cascade-llm")
        .timeout(Duration::from_secs(6 * 3600));
    if let Some(tok) = hf_token.filter(|_| url.starts_with("https://huggingface.co/")) {
        req = req.bearer_auth(tok);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("download {label}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("download {label}: HTTP {}", resp.status()));
    }
    let total = resp.content_length().unwrap_or(0);
    let part = dest.with_extension("part");
    let mut file = tokio::fs::File::create(&part)
        .await
        .map_err(|e| format!("create {}: {e}", part.display()))?;
    let mut stream = resp.bytes_stream();
    let mut done: u64 = 0;
    let mut last = tokio::time::Instant::now();
    set_step(svc, Status::Installing, format!("Downloading {label}")).await;
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.map_err(|e| format!("download {label}: {e}"))?;
        file.write_all(&bytes)
            .await
            .map_err(|e| format!("disk write: {e}"))?;
        done += bytes.len() as u64;
        if last.elapsed() >= Duration::from_millis(300) {
            last = tokio::time::Instant::now();
            let mut info = svc.info.lock().await;
            info.done_bytes = done;
            info.total_bytes = total;
        }
    }
    file.flush().await.map_err(|e| format!("disk flush: {e}"))?;
    drop(file);
    if total > 0 && done != total {
        let _ = tokio::fs::remove_file(&part).await;
        return Err(format!(
            "download {label}: truncated ({done}/{total} bytes)"
        ));
    }
    tokio::fs::rename(&part, dest)
        .await
        .map_err(|e| format!("rename {}: {e}", dest.display()))
}

async fn ensure_uv(state: &GatewayState, svc: &Svc) -> Result<PathBuf, String> {
    let _guard = state.services.uv_lock.lock().await;
    if let Some(p) = crate::hardware::find_in_path("uv") {
        return Ok(p);
    }
    let bin_dir = PathBuf::from(&state.config.local_data_dir)
        .join("bin")
        .join("uv");
    if let Some(p) = find_file(&bin_dir, &exe("uv"), 2) {
        return Ok(p);
    }
    let (triple, ext) =
        uv_triple(std::env::consts::OS, std::env::consts::ARCH).ok_or_else(|| {
            "no uv build for this platform; install Python 3.12 and uv manually".to_string()
        })?;
    let url = format!("https://github.com/astral-sh/uv/releases/latest/download/uv-{triple}.{ext}");
    let archive = bin_dir.join(format!("uv.{ext}"));
    download_file(state, svc, &url, &archive, "uv (Python manager)", None).await?;
    set_step(svc, Status::Installing, "Extracting uv").await;
    extract_archive(&archive, &bin_dir).await?;
    let _ = tokio::fs::remove_file(&archive).await;
    let found = find_file(&bin_dir, &exe("uv"), 2).ok_or("uv binary missing after extraction")?;
    make_executable(&found);
    Ok(found)
}

async fn ensure_venv(
    state: &GatewayState,
    svc: &Svc,
    dir: &Path,
    packages: &[&str],
    best_effort: &[&str],
) -> Result<PathBuf, String> {
    let venv = dir.join("venv");
    let py = venv_python(&venv);
    if py.is_file() && dir.join(".packages_ok").is_file() {
        return Ok(py);
    }
    let uv = ensure_uv(state, svc).await?;
    let root = PathBuf::from(&state.config.local_data_dir);
    let configure = |cmd: &mut Command| {
        cmd.env("UV_CACHE_DIR", root.join("uv-cache"))
            .env("UV_PYTHON_INSTALL_DIR", root.join("python"))
            .env("UV_NO_PROGRESS", "1");
    };
    set_step(svc, Status::Installing, "Creating Python 3.12 environment").await;
    let mut cmd = Command::new(&uv);
    cmd.args(["venv", "--python", "3.12", "--seed"]).arg(&venv);
    configure(&mut cmd);
    run_logged(svc, cmd, "uv venv").await?;

    set_step(svc, Status::Installing, "Installing Python packages").await;
    let mut cmd = Command::new(&uv);
    cmd.args(["pip", "install", "--python"])
        .arg(&py)
        .args(packages);
    configure(&mut cmd);
    run_logged(svc, cmd, "uv pip install").await?;

    for pkg in best_effort {
        let mut cmd = Command::new(&uv);
        cmd.args(["pip", "install", "--python"]).arg(&py).arg(pkg);
        configure(&mut cmd);
        if let Err(e) = run_logged(svc, cmd, "optional package").await {
            log_line(
                svc,
                format!("[cascade] optional package {pkg} skipped: {e}"),
            )
            .await;
        }
    }
    let _ = tokio::fs::write(dir.join(".packages_ok"), b"1").await;
    Ok(py)
}

async fn write_assets(dir: &Path, files: &[(&str, &str)]) -> Result<(), String> {
    for (rel, content) in files {
        let path = dir.join(rel);
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        tokio::fs::write(&path, content)
            .await
            .map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    Ok(())
}

const STT_PACKAGES: &[&str] = &[
    "sherpa-onnx",
    "numpy",
    "soundfile",
    "fastapi",
    "uvicorn",
    "python-multipart",
];
const TTS_PACKAGES: &[&str] = &[
    "sherpa-onnx",
    "numpy",
    "soundfile",
    "fastapi",
    "uvicorn",
    "soxr",
];
const PII_NER_PACKAGES: &[&str] = &[
    "presidio-analyzer==2.2.360",
    "spacy==3.7.2",
    "fastapi",
    "uvicorn",
    "pyyaml",
    "https://github.com/explosion/spacy-models/releases/download/de_core_news_md-3.7.0/de_core_news_md-3.7.0-py3-none-any.whl",
    "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.0/en_core_web_sm-3.7.0-py3-none-any.whl",
];

async fn install_stt(state: &GatewayState, svc: &Svc, dir: &Path) -> Result<(), String> {
    write_assets(
        dir,
        &[
            (
                "app/stt_server.py",
                include_str!("../assets/services/stt/stt_server.py"),
            ),
            (
                "app/whisper_engine.py",
                include_str!("../assets/services/stt/whisper_engine.py"),
            ),
        ],
    )
    .await?;
    ensure_venv(state, svc, dir, STT_PACKAGES, &["webrtcvad-wheels"]).await?;
    let hf = effective_hf_token(&state.config, &state.db);
    for (remote, local) in [
        ("encoder.int8.onnx", "encoder.int8.onnx"),
        ("decoder.pc-int8.onnx", "decoder.pc-int8.onnx"),
        ("tokens.txt", "tokens.txt"),
    ] {
        let url = format!("{WHISPER_REPO}/{remote}");
        download_file(
            state,
            svc,
            &url,
            &dir.join("models").join(local),
            local,
            hf.as_deref(),
        )
        .await?;
    }
    Ok(())
}

async fn install_tts(state: &GatewayState, svc: &Svc, dir: &Path) -> Result<(), String> {
    write_assets(
        dir,
        &[
            ("app/server/__init__.py", ""),
            (
                "app/server/app.py",
                include_str!("../assets/services/tts/server/app.py"),
            ),
            (
                "app/server/engine.py",
                include_str!("../assets/services/tts/server/engine.py"),
            ),
            (
                "app/server/text_split.py",
                include_str!("../assets/services/tts/server/text_split.py"),
            ),
            (
                "app/voice-map.env",
                include_str!("../assets/services/tts/voice-map.env"),
            ),
        ],
    )
    .await?;
    ensure_venv(state, svc, dir, TTS_PACKAGES, &[]).await?;
    let model_dir = dir.join("models").join(SUPERTONIC_DIR);
    if !model_dir.join("tts.json").is_file() {
        let archive = dir.join("models").join("supertonic.tar.bz2");
        download_file(
            state,
            svc,
            SUPERTONIC_URL,
            &archive,
            "Supertonic 3 model",
            None,
        )
        .await?;
        set_step(svc, Status::Installing, "Extracting Supertonic 3 model").await;
        extract_archive(&archive, &dir.join("models")).await?;
        let _ = tokio::fs::remove_file(&archive).await;
    }
    if !model_dir.join("tts.json").is_file() {
        return Err("Supertonic model incomplete after extraction".into());
    }
    Ok(())
}

fn locate_existing(state: &GatewayState, name: &str) -> Option<PathBuf> {
    all_model_dirs(&state.config, &state.db)
        .into_iter()
        .flat_map(|d| [d.join(name), d.join("zimage").join(name)])
        .find(|p| p.is_file())
}

async fn ensure_zimage_file(
    state: &GatewayState,
    svc: &Svc,
    dir: &Path,
    (name, url): (&str, &str),
) -> Result<PathBuf, String> {
    if let Some(found) = locate_existing(state, name) {
        return Ok(found);
    }
    let dest = dir.join("models").join(name);
    let hf = effective_hf_token(&state.config, &state.db);
    download_file(state, svc, url, &dest, name, hf.as_deref()).await?;
    Ok(dest)
}

async fn sd_server_works(bin: &Path) -> bool {
    let mut cmd = Command::new(bin);
    cmd.arg("--help").stdin(Stdio::null());
    if let Some(parent) = bin.parent() {
        cmd.env("LD_LIBRARY_PATH", parent)
            .env("DYLD_LIBRARY_PATH", parent);
    }
    match tokio::time::timeout(Duration::from_secs(20), cmd.output()).await {
        Ok(Ok(out)) => {
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            text.contains("--diffusion-model") || text.contains("listen")
        }
        _ => false,
    }
}

async fn fetch_sd_release(state: &GatewayState) -> Result<(String, String), String> {
    let release: serde_json::Value = state
        .http_client
        .get("https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest")
        .header("user-agent", "cascade-llm")
        .header("accept", "application/vnd.github+json")
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .map_err(|e| format!("stable-diffusion.cpp release lookup: {e}"))?
        .json()
        .await
        .map_err(|e| format!("stable-diffusion.cpp release parse: {e}"))?;
    let assets: Vec<(String, String)> = release["assets"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|x| {
                    Some((
                        x["name"].as_str()?.to_string(),
                        x["browser_download_url"].as_str()?.to_string(),
                    ))
                })
                .collect()
        })
        .unwrap_or_default();
    let names: Vec<&str> = assets.iter().map(|(n, _)| n.as_str()).collect();
    let name = select_sd_asset(&names, std::env::consts::OS, std::env::consts::ARCH)
        .ok_or("no prebuilt stable-diffusion.cpp for this platform")?;
    let url = assets
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, u)| u.clone())
        .unwrap_or_default();
    Ok((name.to_string(), url))
}

async fn build_sd_from_source(
    state: &GatewayState,
    svc: &Svc,
    dir: &Path,
) -> Result<PathBuf, String> {
    if crate::hardware::find_in_path("git").is_none() {
        return Err("prebuilt stable-diffusion.cpp does not run here and `git` is missing for a source build".into());
    }
    if crate::hardware::find_in_path("g++").is_none()
        && crate::hardware::find_in_path("clang++").is_none()
        && !cfg!(windows)
    {
        return Err("prebuilt stable-diffusion.cpp does not run here and no C++ compiler (g++/clang++) is installed".into());
    }
    let cmake = match crate::hardware::find_in_path("cmake") {
        Some(p) => p,
        None => {
            let tools = dir.join("tools");
            let py = ensure_venv(state, svc, &tools, &["cmake", "ninja"], &[]).await?;
            let bin = py
                .parent()
                .map(|p| p.join(exe("cmake")))
                .unwrap_or_default();
            if !bin.is_file() {
                return Err("cmake unavailable".into());
            }
            bin
        }
    };
    let src = dir.join("sd-src");
    if !src.join("CMakeLists.txt").is_file() {
        let _ = tokio::fs::remove_dir_all(&src).await;
        set_step(svc, Status::Installing, "Cloning stable-diffusion.cpp").await;
        let mut cmd = Command::new("git");
        cmd.args([
            "clone",
            "--depth",
            "1",
            "--recurse-submodules",
            "--shallow-submodules",
        ])
        .arg("https://github.com/leejet/stable-diffusion.cpp.git")
        .arg(&src);
        run_logged(svc, cmd, "git clone").await?;
    }
    let build = dir.join("sd-build");
    set_step(
        svc,
        Status::Installing,
        "Compiling stable-diffusion.cpp (several minutes)",
    )
    .await;
    let mut path_env = std::env::var_os("PATH").unwrap_or_default();
    if let Some(parent) = cmake.parent() {
        let mut paths = vec![parent.to_path_buf()];
        paths.extend(std::env::split_paths(&path_env));
        path_env = std::env::join_paths(paths).unwrap_or(path_env);
    }
    let mut cmd = Command::new(&cmake);
    cmd.arg("-S")
        .arg(&src)
        .arg("-B")
        .arg(&build)
        .args(["-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON"])
        .env("PATH", &path_env);
    run_logged(svc, cmd, "cmake configure").await?;
    let jobs = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .to_string();
    let mut cmd = Command::new(&cmake);
    cmd.arg("--build")
        .arg(&build)
        .args(["--config", "Release", "-j", &jobs, "--target", "sd-server"])
        .env("PATH", &path_env);
    run_logged(svc, cmd, "cmake build").await?;
    find_file(&build, &exe("sd-server"), 4)
        .ok_or_else(|| "sd-server missing after build".to_string())
}

async fn ensure_sd_server(state: &GatewayState, svc: &Svc, dir: &Path) -> Result<PathBuf, String> {
    if let Ok(custom) = std::env::var("CASCADE_SD_SERVER_BIN") {
        let p = PathBuf::from(custom);
        if p.is_file() {
            return Ok(p);
        }
    }
    if let Some(p) = crate::hardware::find_in_path("sd-server") {
        return Ok(p);
    }
    let bin_dir = dir.join("bin");
    if let Some(p) = find_file(&bin_dir, &exe("sd-server"), 3) {
        if sd_server_works(&p).await {
            return Ok(p);
        }
    }
    if let Some(p) = find_file(&dir.join("sd-build"), &exe("sd-server"), 4) {
        if sd_server_works(&p).await {
            return Ok(p);
        }
    }
    match fetch_sd_release(state).await {
        Ok((name, url)) => {
            let archive = bin_dir.join(&name);
            download_file(state, svc, &url, &archive, &name, None).await?;
            set_step(svc, Status::Installing, "Extracting stable-diffusion.cpp").await;
            extract_archive(&archive, &bin_dir).await?;
            let _ = tokio::fs::remove_file(&archive).await;
            if let Some(p) = find_file(&bin_dir, &exe("sd-server"), 3) {
                make_executable(&p);
                if sd_server_works(&p).await {
                    return Ok(p);
                }
                log_line(svc, "[cascade] prebuilt sd-server cannot run on this system (likely older glibc); building from source").await;
                let _ = tokio::fs::remove_dir_all(&bin_dir).await;
            }
        }
        Err(e) => log_line(svc, format!("[cascade] {e}; trying source build")).await,
    }
    let built = build_sd_from_source(state, svc, dir).await?;
    make_executable(&built);
    Ok(built)
}

async fn install_image(state: &GatewayState, svc: &Svc, dir: &Path) -> Result<(), String> {
    ensure_sd_server(state, svc, dir).await?;
    ensure_zimage_file(state, svc, dir, ZIMAGE_DIFFUSION).await?;
    ensure_zimage_file(state, svc, dir, ZIMAGE_LLM).await?;
    ensure_zimage_file(state, svc, dir, ZIMAGE_VAE).await?;
    Ok(())
}

async fn install_pii_ner(state: &GatewayState, svc: &Svc, dir: &Path) -> Result<(), String> {
    write_assets(
        dir,
        &[(
            "app/pii_ner_server.py",
            include_str!("../assets/services/pii_ner/pii_ner_server.py"),
        )],
    )
    .await?;
    ensure_venv(state, svc, dir, PII_NER_PACKAGES, &[]).await?;
    Ok(())
}

fn available_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

async fn spawn_child(
    state: &GatewayState,
    def: &ServiceDef,
    svc: &Svc,
    dir: &Path,
    port: u16,
    api_key: &str,
) -> Result<Child, String> {
    let mut cmd;
    match def.kind {
        Kind::Stt => {
            cmd = Command::new(venv_python(&dir.join("venv")));
            cmd.arg("stt_server.py")
                .current_dir(dir.join("app"))
                .env("PORT", port.to_string())
                .env("STT_API_KEY", api_key)
                .env("WHISPER_MODEL_DIR", dir.join("models"))
                .env("WHISPER_MODEL_ID", "whisper-large-v3-turbo-german")
                .env("WHISPER_DEFAULT_LANGUAGE", "de")
                .env(
                    "WHISPER_NUM_THREADS",
                    available_threads().clamp(1, 6).to_string(),
                );
        }
        Kind::Tts => {
            cmd = Command::new(venv_python(&dir.join("venv")));
            cmd.args([
                "-m",
                "uvicorn",
                "server.app:app",
                "--host",
                "127.0.0.1",
                "--port",
            ])
            .arg(port.to_string())
            .current_dir(dir.join("app"))
            .env("SHERPA_API_KEY", api_key)
            .env("SHERPA_MODEL_DIR", dir.join("models").join(SUPERTONIC_DIR))
            .env(
                "SHERPA_VOICE_MAP_FILE",
                dir.join("app").join("voice-map.env"),
            )
            .env(
                "SHERPA_THREADS",
                available_threads().clamp(1, 6).to_string(),
            )
            .env("SHERPA_DEFAULT_LANG", "de")
            .env("SHERPA_DEFAULT_VOICE", "F2");
        }
        Kind::Image => {
            let bin = ensure_sd_server(state, svc, dir).await?;
            let diffusion = locate_existing(state, ZIMAGE_DIFFUSION.0)
                .unwrap_or_else(|| dir.join("models").join(ZIMAGE_DIFFUSION.0));
            let llm = locate_existing(state, ZIMAGE_LLM.0)
                .unwrap_or_else(|| dir.join("models").join(ZIMAGE_LLM.0));
            let vae = locate_existing(state, ZIMAGE_VAE.0)
                .unwrap_or_else(|| dir.join("models").join(ZIMAGE_VAE.0));
            cmd = Command::new(&bin);
            cmd.arg("--diffusion-model")
                .arg(diffusion)
                .arg("--vae")
                .arg(vae)
                .arg("--llm")
                .arg(llm)
                .args(["--listen-ip", "127.0.0.1", "--listen-port"])
                .arg(port.to_string())
                .args([
                    "--steps",
                    "3",
                    "--cfg-scale",
                    "1.0",
                    "--fa",
                    "--vae-tiling",
                    "-t",
                ])
                .arg(available_threads().min(8).to_string());
            if let Some(parent) = bin.parent() {
                cmd.current_dir(parent)
                    .env("LD_LIBRARY_PATH", parent)
                    .env("DYLD_LIBRARY_PATH", parent);
            }
        }
        Kind::PiiNer => {
            let app_dir = dir.join("app");
            cmd = Command::new(venv_python(&dir.join("venv")));
            cmd.args([
                "-m",
                "uvicorn",
                "pii_ner_server:app",
                "--host",
                "127.0.0.1",
                "--port",
            ])
            .arg(port.to_string())
            .current_dir(&app_dir)
            .env("PYTHONPATH", &app_dir)
            .env("PII_NER_API_KEY", api_key)
            .env("PII_NER_DEFAULT_LANGUAGE", "de");
        }
    }
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null())
        .env("PYTHONUNBUFFERED", "1")
        .kill_on_drop(true);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("cannot start {}: {e}", def.id))?;
    if let Some(out) = child.stdout.take() {
        pump_lines(state_svc(state, def.id), out);
    }
    if let Some(err) = child.stderr.take() {
        pump_lines(state_svc(state, def.id), err);
    }
    Ok(child)
}

fn state_svc(state: &GatewayState, id: &str) -> Arc<Svc> {
    state.services.svcs[id].clone()
}

fn pump_lines<R: tokio::io::AsyncRead + Unpin + Send + 'static>(svc: Arc<Svc>, reader: R) {
    tokio::spawn(async move {
        let mut lines = BufReader::new(reader).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            log_line(&svc, line).await;
        }
    });
}

async fn wait_healthy(state: &GatewayState, svc: &Svc, url: &str) -> Result<(), String> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(HEALTH_TIMEOUT_SECS);
    loop {
        if let Some(child) = svc.child.lock().await.as_mut() {
            if let Ok(Some(status)) = child.try_wait() {
                return Err(format!("process exited during startup ({status})"));
            }
        }
        if let Ok(resp) = state
            .http_client
            .get(url)
            .timeout(Duration::from_secs(3))
            .send()
            .await
        {
            if resp.status().as_u16() < 500 {
                return Ok(());
            }
        }
        if tokio::time::Instant::now() >= deadline {
            return Err("service did not become healthy in time".into());
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

async fn stop_service(state: &GatewayState, def: &ServiceDef, svc: &Svc) {
    state.registry.write().await.remove_id(&node_id(def));
    if let Some(mut child) = svc.child.lock().await.take() {
        let _ = child.kill().await;
        let _ = tokio::time::timeout(Duration::from_secs(3), child.wait()).await;
    }
    let mut info = svc.info.lock().await;
    info.pid = None;
}

async fn bring_up(state: Arc<GatewayState>, def: &'static ServiceDef) {
    let svc = state_svc(&state, def.id);
    let _guard = svc.op_lock.lock().await;
    if !svc.info.lock().await.enabled {
        return;
    }
    svc.info.lock().await.error = None;
    let dir = svc_dir(&state, def);
    let result: Result<(), String> = async {
        if !ready_marker(&dir).is_file() {
            tokio::fs::create_dir_all(&dir)
                .await
                .map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
            match def.kind {
                Kind::Stt => install_stt(&state, &svc, &dir).await?,
                Kind::Tts => install_tts(&state, &svc, &dir).await?,
                Kind::Image => install_image(&state, &svc, &dir).await?,
                Kind::PiiNer => install_pii_ner(&state, &svc, &dir).await?,
            }
            tokio::fs::write(ready_marker(&dir), b"1")
                .await
                .map_err(|e| format!("write marker: {e}"))?;
        } else {
            match def.kind {
                Kind::Stt => {
                    write_assets(
                        &dir,
                        &[
                            (
                                "app/stt_server.py",
                                include_str!("../assets/services/stt/stt_server.py"),
                            ),
                            (
                                "app/whisper_engine.py",
                                include_str!("../assets/services/stt/whisper_engine.py"),
                            ),
                        ],
                    )
                    .await?
                }
                Kind::Tts | Kind::Image | Kind::PiiNer => {}
            }
        }
        if !svc.info.lock().await.enabled {
            return Ok(());
        }
        set_step(&svc, Status::Starting, "Starting").await;
        let port = allocate_loopback_port().await?;
        let api_key = match def.kind {
            Kind::Image => String::new(),
            Kind::PiiNer => std::env::var("PII_NER_API_KEY").unwrap_or_default(),
            _ => generate_ephemeral_token(),
        };
        let child = spawn_child(&state, def, &svc, &dir, port, &api_key).await?;
        {
            let mut info = svc.info.lock().await;
            info.pid = child.id();
        }
        *svc.child.lock().await = Some(child);
        let base = format!("http://127.0.0.1:{port}");
        let health_url = format!("{base}{}", def.health_path);
        wait_healthy(&state, &svc, &health_url).await?;
        if !svc.info.lock().await.enabled {
            return Ok(());
        }
        state.registry.write().await.upsert_local_managed(
            def.role,
            RegisterUpstreamRequest {
                id: Some(node_id(def)),
                endpoint_url: Some(format!("{base}{}", def.endpoint_path)),
                engine: Some(format!("cascade-service-{}", def.id)),
                bearer_token: (!api_key.is_empty()).then_some(api_key),
                weight: Some(1),
                label: Some(def.title.to_string()),
                provider: Some("local".to_string()),
                cost_per_hour: Some(0.0),
                health_url: Some(health_url),
                enabled: Some(true),
                ..Default::default()
            },
        );
        set_step(&svc, Status::Running, "Serving").await;
        info!(
            "SERVICE_READY: id={} role={} port={}",
            def.id, def.role, port
        );
        tokio::spawn(monitor(state.clone(), def));
        Ok(())
    }
    .await;

    if let Err(msg) = result {
        warn!("SERVICE_FAILED: id={} err={}", def.id, msg);
        log_line(&svc, format!("[cascade] ERROR: {msg}")).await;
        stop_service(&state, def, &svc).await;
        let mut info = svc.info.lock().await;
        info.status = Status::Failed;
        info.step = "Failed".into();
        info.error = Some(msg);
    }
}

async fn monitor(state: Arc<GatewayState>, def: &'static ServiceDef) {
    let svc = state_svc(&state, def.id);
    loop {
        tokio::time::sleep(Duration::from_secs(3)).await;
        let mut guard = svc.child.lock().await;
        let Some(child) = guard.as_mut() else { return };
        if let Ok(Some(status)) = child.try_wait() {
            guard.take();
            drop(guard);
            state.registry.write().await.remove_id(&node_id(def));
            let mut info = svc.info.lock().await;
            info.pid = None;
            info.status = Status::Failed;
            info.step = "Crashed".into();
            info.error = Some(format!("process exited unexpectedly ({status})"));
            return;
        }
    }
}

pub async fn restore(state: &Arc<GatewayState>) {
    let seeded: Vec<String> = std::env::var("CASCADE_ENABLE_SERVICES")
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    for def in &DEFS {
        let persisted = state.db.load_config(&enabled_key(def.id)).ok().flatten();
        let enabled = match persisted.as_deref() {
            Some(v) => v == "1",
            None => seeded.iter().any(|s| s == def.id || s == "all"),
        };
        let svc = state_svc(state, def.id);
        {
            let mut info = svc.info.lock().await;
            info.enabled = enabled;
            if !enabled && ready_marker(&svc_dir(state, def)).is_file() {
                info.status = Status::Stopped;
            }
        }
        if enabled {
            let _ = state.db.save_config(&enabled_key(def.id), "1");
            tokio::spawn(bring_up(state.clone(), def));
        }
    }
}

fn json_resp(body: serde_json::Value, status: StatusCode) -> Response {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .unwrap_or_default()
}

async fn describe(state: &GatewayState, def: &ServiceDef) -> serde_json::Value {
    let svc = state_svc(state, def.id);
    let info = svc.info.lock().await.clone();
    let installed = ready_marker(&svc_dir(state, def)).is_file();
    let status = match info.status {
        Status::NotInstalled if installed => Status::Stopped,
        s => s,
    };
    serde_json::json!({
        "id": def.id,
        "title": def.title,
        "role": def.role,
        "gateway_path": def.gateway_path,
        "description": def.description,
        "models": def.models,
        "download_mb": def.download_mb,
        "installed": installed,
        "enabled": info.enabled,
        "status": status,
        "step": info.step,
        "done_bytes": info.done_bytes,
        "total_bytes": info.total_bytes,
        "error": info.error,
        "pid": info.pid,
    })
}

pub async fn list(State(state): State<Arc<GatewayState>>) -> Response {
    let mut out = Vec::new();
    for def in &DEFS {
        out.push(describe(&state, def).await);
    }
    json_resp(
        serde_json::json!({
            "services": out,
            "data_dir": services_root(&state).display().to_string(),
        }),
        StatusCode::OK,
    )
}

async fn set_enabled(
    state: Arc<GatewayState>,
    headers: HeaderMap,
    id: String,
    enable: bool,
) -> Response {
    if crate::handlers::admin_forbidden(&state, &headers) {
        return json_resp(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    let Some(def) = def_by_id(&id) else {
        return json_resp(
            serde_json::json!({"error": format!("unknown service '{id}'")}),
            StatusCode::NOT_FOUND,
        );
    };
    let svc = state_svc(&state, def.id);
    let _ = state
        .db
        .save_config(&enabled_key(def.id), if enable { "1" } else { "0" });
    if enable {
        let busy = {
            let mut info = svc.info.lock().await;
            let busy = matches!(
                info.status,
                Status::Installing | Status::Starting | Status::Running
            ) && info.enabled;
            info.enabled = true;
            busy
        };
        if !busy {
            let st = state.clone();
            tokio::spawn(async move { bring_up(st, def).await });
        }
    } else {
        svc.info.lock().await.enabled = false;
        stop_service(&state, def, &svc).await;
        let installed = ready_marker(&svc_dir(&state, def)).is_file();
        let mut info = svc.info.lock().await;
        if !matches!(info.status, Status::Installing) {
            info.status = if installed {
                Status::Stopped
            } else {
                Status::NotInstalled
            };
            info.step = String::new();
            info.error = None;
        }
    }
    json_resp(
        serde_json::json!({ "service": describe(&state, def).await }),
        StatusCode::ACCEPTED,
    )
}

pub async fn enable(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    set_enabled(state, headers, id, true).await
}

pub async fn disable(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    set_enabled(state, headers, id, false).await
}

pub async fn logs(
    State(state): State<Arc<GatewayState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let Some(def) = def_by_id(&id) else {
        return json_resp(
            serde_json::json!({"error": format!("unknown service '{id}'")}),
            StatusCode::NOT_FOUND,
        );
    };
    let lines: Vec<String> = state_svc(&state, def.id)
        .logs
        .lock()
        .await
        .iter()
        .cloned()
        .collect();
    json_resp(
        serde_json::json!({ "id": def.id, "lines": lines }),
        StatusCode::OK,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sd_asset_prefers_cpu_build_per_platform() {
        let names = [
            "cudart-sd-bin-win-cu12-x64.zip",
            "sd-master-x-bin-Darwin-macOS-26.7.2-arm64.zip",
            "sd-master-x-bin-Linux-Ubuntu-24.04-x86_64-rocm-10.1.0.zip",
            "sd-master-x-bin-Linux-Ubuntu-26.04-x86_64-vulkan.zip",
            "sd-master-x-bin-Linux-Ubuntu-26.04-x86_64.zip",
            "sd-master-x-bin-win-cpu-x64.zip",
            "sd-master-x-bin-win-cuda12-x64.zip",
        ];
        assert_eq!(select_sd_asset(&names, "linux", "x86_64"), Some(names[4]));
        assert_eq!(select_sd_asset(&names, "macos", "aarch64"), Some(names[1]));
        assert_eq!(select_sd_asset(&names, "windows", "x86_64"), Some(names[5]));
        assert_eq!(select_sd_asset(&names, "linux", "aarch64"), None);
    }

    #[test]
    fn uv_triples_cover_supported_platforms() {
        assert_eq!(uv_triple("linux", "x86_64").unwrap().1, "tar.gz");
        assert_eq!(uv_triple("windows", "x86_64").unwrap().1, "zip");
        assert!(uv_triple("freebsd", "x86_64").is_none());
    }

    #[test]
    fn service_ids_and_roles_are_unique_and_canonical() {
        for d in &DEFS {
            assert_eq!(crate::registry::canonical_role(d.role), Some(d.role));
            assert_eq!(DEFS.iter().filter(|x| x.id == d.id).count(), 1);
        }
    }
}
