//! Standalone cross-platform `llama.cpp` runtime manager (`llama-server`).
//!
//! Handles binary discovery, one-click GitHub Release installation with
//! SHA-256 verification, supervised child process lifecycle, live log
//! capture, VRAM auto-eviction, automatic `UpstreamRegistry` registration,
//! and admin/console HTTP handlers.

use axum::{
    extract::{Path as AxumPath, Query, State},
    http::{HeaderMap, StatusCode},
    response::Response,
    Json,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::net::TcpListener;
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, RwLock};
use tracing::{info, warn};

use crate::config::AppConfig;
use crate::db::{Db, StoredLocalLaunch};
use crate::hardware::{detect_hardware, find_in_path, HardwareInventory};
use crate::hf::{
    curated_catalog, default_model_dirs, estimate_vram, fetch_gguf_files, scan_local_gguf_dirs,
    search_hf_models, validate_hf_repo, LocalGgufModel,
};
use crate::registry::{canonical_role, role_catalog, RegisterUpstreamRequest};
use crate::state::GatewayState;

const MAX_LOG_LINES: usize = 400;
const HEALTH_POLL_INTERVAL_MS: u64 = 400;
const HEALTH_POLL_TIMEOUT_SECS: u64 = 900;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedBinary {
    pub path: String,
    pub source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum InstallState {
    #[default]
    Idle,
    FetchingRelease,
    Downloading {
        asset: String,
        downloaded_bytes: u64,
        total_bytes: u64,
    },
    Extracting {
        asset: String,
    },
    Ready {
        path: String,
        tag: String,
    },
    Failed {
        error: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ManagedSlotStatus {
    Starting,
    Downloading,
    Loading,
    Ready,
    Failed,
    Stopped,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManagedSlotInfo {
    pub id: String,
    pub role: String,
    pub display_name: String,
    pub alias: String,
    pub source_kind: String,
    pub source_ref: String,
    pub port: u16,
    pub endpoint_url: String,
    pub status: ManagedSlotStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress_hint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    pub ctx_size: u32,
    pub gpu_layers: i32,
    pub backend: String,
    pub estimated_vram_mb: u64,
    pub mmproj_attached: bool,
    pub started_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ready_at: Option<String>,
}

#[derive(Debug)]
struct SlotRuntime {
    info: Mutex<ManagedSlotInfo>,
    child: Mutex<Option<Child>>,
    logs: Mutex<VecDeque<String>>,
    api_key: String,
    started_epoch_ms: u64,
}

#[derive(Debug)]
pub struct LocalRuntimeManager {
    hardware: RwLock<Option<HardwareInventory>>,
    install_state: RwLock<InstallState>,
    install_lock: Mutex<()>,
    slots: RwLock<HashMap<String, Arc<SlotRuntime>>>,
}

impl Default for LocalRuntimeManager {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalRuntimeManager {
    pub fn new() -> Self {
        Self {
            hardware: RwLock::new(None),
            install_state: RwLock::new(InstallState::Idle),
            install_lock: Mutex::new(()),
            slots: RwLock::new(HashMap::new()),
        }
    }

    pub async fn get_or_detect_hardware(&self) -> HardwareInventory {
        if let Some(hw) = self.hardware.read().await.clone() {
            return hw;
        }
        let hw = detect_hardware().await;
        let mut guard = self.hardware.write().await;
        if let Some(existing) = guard.clone() {
            return existing;
        }
        *guard = Some(hw.clone());
        hw
    }

    pub async fn refresh_hardware(&self) -> HardwareInventory {
        let hw = detect_hardware().await;
        *self.hardware.write().await = Some(hw.clone());
        hw
    }

    pub async fn overview_summary(&self, config: &AppConfig, db: &Db) -> serde_json::Value {
        let bin = resolve_llama_server_bin(config, db);
        let slots = self.list_slots().await;
        let running = slots
            .iter()
            .filter(|s| {
                matches!(
                    s.status,
                    ManagedSlotStatus::Ready
                        | ManagedSlotStatus::Starting
                        | ManagedSlotStatus::Downloading
                        | ManagedSlotStatus::Loading
                )
            })
            .count();
        let hw = self.hardware.read().await.clone();
        serde_json::json!({
            "available": true,
            "llama_server_found": bin.is_some(),
            "running": running,
            "backend": hw.map(|h| h.recommended_backend),
        })
    }

    pub async fn list_slots(&self) -> Vec<ManagedSlotInfo> {
        let handles: Vec<Arc<SlotRuntime>> = self.slots.read().await.values().cloned().collect();
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            out.push(h.info.lock().await.clone());
        }
        out.sort_by(|a, b| b.started_at.cmp(&a.started_at));
        out
    }

    pub async fn slot_logs(&self, id: &str) -> Option<Vec<String>> {
        let handle = self.slots.read().await.get(id).cloned()?;
        let logs = handle.logs.lock().await;
        Some(logs.iter().cloned().collect())
    }

    pub async fn stop_slot(&self, state: &GatewayState, id: &str) -> Result<ManagedSlotInfo, String> {
        let handle = self
            .slots
            .read()
            .await
            .get(id)
            .cloned()
            .ok_or_else(|| format!("Local instance '{id}' not found"))?;
        Self::terminate_slot(state, &handle).await;
        let info = handle.info.lock().await.clone();
        Ok(info)
    }

    pub async fn delete_slot(&self, state: &GatewayState, id: &str) -> Result<(), String> {
        let handle = self
            .slots
            .write()
            .await
            .remove(id)
            .ok_or_else(|| format!("Local instance '{id}' not found"))?;
        Self::terminate_slot(state, &handle).await;
        state.db.delete_local_launch(id);
        Ok(())
    }

    pub async fn shutdown_all(&self, state: &GatewayState) {
        let handles: Vec<Arc<SlotRuntime>> = self.slots.read().await.values().cloned().collect();
        for handle in handles {
            Self::terminate_slot(state, &handle).await;
        }
    }

    async fn terminate_slot(state: &GatewayState, handle: &SlotRuntime) {
        let id = {
            let mut info = handle.info.lock().await;
            if info.status != ManagedSlotStatus::Failed {
                info.status = ManagedSlotStatus::Stopped;
            }
            info.pid = None;
            info.id.clone()
        };
        state.registry.write().await.remove_id(&id);
        let child_opt = handle.child.lock().await.take();
        if let Some(mut child) = child_opt {
            let _ = child.kill().await;
            let _ = tokio::time::timeout(Duration::from_secs(3), child.wait()).await;
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ReleaseAsset {
    pub name: String,
    pub browser_download_url: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub digest: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct GithubRelease {
    tag_name: String,
    #[serde(default)]
    assets: Vec<ReleaseAsset>,
}

pub fn select_release_asset(
    assets: &[ReleaseAsset],
    os: &str,
    arch: &str,
    backend: &str,
) -> Option<(ReleaseAsset, Option<ReleaseAsset>)> {
    let find = |pred: &dyn Fn(&str) -> bool| -> Option<ReleaseAsset> {
        assets.iter().find(|a| pred(&a.name.to_ascii_lowercase())).cloned()
    };
    let is_archive = |n: &str| n.ends_with(".tar.gz") || n.ends_with(".tgz") || n.ends_with(".zip");

    match (os, arch) {
        ("macos", "aarch64") => {
            let main = find(&|n| is_archive(n) && n.contains("bin-macos-arm64"))?;
            Some((main, None))
        }
        ("macos", _) => {
            let main = find(&|n| is_archive(n) && n.contains("bin-macos-x64"))?;
            Some((main, None))
        }
        ("linux", "aarch64") => {
            let main = find(&|n| {
                is_archive(n) && (n.contains("bin-ubuntu-arm64") || n.contains("bin-linux-arm64"))
            })?;
            Some((main, None))
        }
        ("linux", _) => {
            let main = match backend {
                "cuda" => find(&|n| is_archive(n) && n.contains("bin-ubuntu-cuda-") && n.contains("x64"))
                    .or_else(|| find(&|n| is_archive(n) && n.contains("bin-ubuntu-vulkan-x64")))
                    .or_else(|| find(&|n| is_archive(n) && n.contains("bin-ubuntu-x64")))?,
                "vulkan" => find(&|n| is_archive(n) && n.contains("bin-ubuntu-vulkan-x64"))
                    .or_else(|| find(&|n| is_archive(n) && n.contains("bin-ubuntu-x64")))?,
                "rocm" => find(&|n| is_archive(n) && n.contains("bin-ubuntu-rocm-") && n.contains("x64"))
                    .or_else(|| find(&|n| is_archive(n) && n.contains("bin-ubuntu-vulkan-x64")))?,
                "sycl" => find(&|n| is_archive(n) && n.contains("bin-ubuntu-sycl-x64"))
                    .or_else(|| find(&|n| is_archive(n) && n.contains("bin-ubuntu-vulkan-x64")))?,
                _ => find(&|n| {
                    is_archive(n)
                        && n.contains("bin-ubuntu-x64")
                        && !n.contains("vulkan")
                        && !n.contains("cuda")
                        && !n.contains("rocm")
                        && !n.contains("sycl")
                })?,
            };
            Some((main, None))
        }
        ("windows", _) => {
            let main = match backend {
                "cuda" => find(&|n| is_archive(n) && n.contains("bin-win-cuda-") && n.contains("x64"))
                    .or_else(|| find(&|n| is_archive(n) && n.contains("bin-win-vulkan-x64")))?,
                "vulkan" => find(&|n| is_archive(n) && n.contains("bin-win-vulkan-x64"))
                    .or_else(|| find(&|n| is_archive(n) && n.contains("bin-win-cpu-x64")))?,
                "rocm" => find(&|n| is_archive(n) && n.contains("bin-win-rocm-") && n.contains("x64"))
                    .or_else(|| find(&|n| is_archive(n) && n.contains("bin-win-hip-radeon-x64")))
                    .or_else(|| find(&|n| is_archive(n) && n.contains("bin-win-vulkan-x64")))?,
                "sycl" => find(&|n| is_archive(n) && n.contains("bin-win-sycl-x64"))
                    .or_else(|| find(&|n| is_archive(n) && n.contains("bin-win-vulkan-x64")))?,
                _ => find(&|n| is_archive(n) && n.contains("bin-win-cpu-x64"))
                    .or_else(|| find(&|n| is_archive(n) && n.contains("bin-win-avx2-x64")))?,
            };
            let companion = if main.name.to_ascii_lowercase().contains("bin-win-cuda-") {
                let cuda_ver = main
                    .name
                    .split("cuda-")
                    .nth(1)
                    .and_then(|s| s.split('-').next())
                    .unwrap_or("");
                find(&|n| {
                    is_archive(n)
                        && n.contains("cudart-llama-bin-win-cuda-")
                        && (cuda_ver.is_empty() || n.contains(cuda_ver))
                })
            } else {
                None
            };
            Some((main, companion))
        }
        _ => None,
    }
}

pub fn resolve_llama_server_bin(config: &AppConfig, db: &Db) -> Option<ResolvedBinary> {
    if let Some(env_bin) = config.llama_server_bin.as_deref() {
        let p = PathBuf::from(env_bin);
        if p.is_file() {
            return Some(ResolvedBinary {
                path: p.to_string_lossy().to_string(),
                source: "env".to_string(),
                version: None,
            });
        }
    }
    if let Ok(Some(saved)) = db.load_config("local_llama_server_bin") {
        let p = PathBuf::from(&saved);
        if p.is_file() {
            let tag = db.load_config("local_llama_server_tag").ok().flatten();
            return Some(ResolvedBinary {
                path: p.to_string_lossy().to_string(),
                source: "managed".to_string(),
                version: tag,
            });
        }
    }
    let managed_root = PathBuf::from(&config.local_data_dir).join("bin/llama-cpp");
    if let Some(found) = find_llama_server_in_dir(&managed_root, 4) {
        return Some(ResolvedBinary {
            path: found.to_string_lossy().to_string(),
            source: "managed".to_string(),
            version: None,
        });
    }
    find_in_path("llama-server").map(|p| ResolvedBinary {
        path: p.to_string_lossy().to_string(),
        source: "path".to_string(),
        version: None,
    })
}

fn find_llama_server_in_dir(dir: &Path, max_depth: usize) -> Option<PathBuf> {
    if !dir.is_dir() || max_depth == 0 {
        return None;
    }
    let target_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let mut subdirs = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return None;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case(target_name))
        {
            return Some(p);
        }
        if p.is_dir() {
            subdirs.push(p);
        }
    }
    for sub in subdirs {
        if let Some(found) = find_llama_server_in_dir(&sub, max_depth - 1) {
            return Some(found);
        }
    }
    None
}

fn extra_dirs_from_db(db: &Db) -> Vec<String> {
    db.load_config("local_extra_dirs")
        .ok()
        .flatten()
        .and_then(|raw| serde_json::from_str::<Vec<String>>(&raw).ok())
        .unwrap_or_default()
}

pub(crate) fn effective_hf_token(config: &AppConfig, db: &Db) -> Option<String> {
    config.hf_token.clone().or_else(|| {
        db.load_config("local_hf_token")
            .ok()
            .flatten()
            .filter(|s| !s.trim().is_empty())
    })
}

pub(crate) fn all_model_dirs(config: &AppConfig, db: &Db) -> Vec<PathBuf> {
    let mut extra = config.models_dirs.clone();
    extra.extend(extra_dirs_from_db(db));
    default_model_dirs(&extra)
}

pub fn validate_local_model_path(raw: &str, allowed_dirs: &[PathBuf]) -> Result<PathBuf, String> {
    let p = PathBuf::from(raw.trim());
    let canon = std::fs::canonicalize(&p).map_err(|_| "Local model file not found".to_string())?;
    if !canon.is_file() {
        return Err("Model path must point to a file".to_string());
    }
    if !canon
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return Err("Model file must have a .gguf extension".to_string());
    }
    let in_allowed = allowed_dirs.iter().any(|root| {
        let canon_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.clone());
        canon.starts_with(&canon_root)
    });
    if !in_allowed {
        return Err("Model path is outside configured models directories".to_string());
    }
    Ok(canon)
}

pub fn validate_mmproj_path(raw: &str, allowed_dirs: &[PathBuf]) -> Result<PathBuf, String> {
    let canon = validate_local_model_path(raw, allowed_dirs)?;
    let fname = canon
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if !fname.contains("mmproj") {
        return Err("Projector file must be an mmproj GGUF".to_string());
    }
    Ok(canon)
}

fn sanitize_alias(raw: Option<&str>, fallback: &str) -> String {
    let candidate = raw.unwrap_or(fallback).trim();
    let cleaned: String = candidate
        .chars()
        .filter(|c| !c.is_control())
        .take(120)
        .collect();
    if cleaned.is_empty() || cleaned.starts_with('-') {
        fallback.trim_start_matches('-').to_string()
    } else {
        cleaned
    }
}

pub(crate) fn generate_ephemeral_token() -> String {
    #[cfg(unix)]
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        let mut buf = [0u8; 16];
        if f.read_exact(&mut buf).is_ok() {
            return buf.iter().map(|b| format!("{b:02x}")).collect();
        }
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let pid = std::process::id();
    crate::auth::md5_hex(format!("{now}:{pid}:cascade-local").as_bytes())
}

pub(crate) async fn allocate_loopback_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|e| format!("Could not bind ephemeral port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Could not read bound port: {e}"))?
        .port();
    drop(listener);
    Ok(port)
}

fn parse_progress_hint(line: &str) -> Option<(Option<ManagedSlotStatus>, String)> {
    let lower = line.to_ascii_lowercase();
    if lower.contains("http server is listening") || lower.contains("server is listening") {
        return Some((None, "Server listening, finalizing health check".to_string()));
    }
    if lower.contains("downloading") || lower.contains("download") {
        return Some((Some(ManagedSlotStatus::Downloading), line.chars().take(120).collect()));
    }
    if lower.contains("loading model") || lower.contains("llm_load_tensors") || lower.contains("ggml") {
        return Some((Some(ManagedSlotStatus::Loading), line.chars().take(120).collect()));
    }
    None
}

async fn append_slot_log(runtime: &SlotRuntime, stream: &str, line: String) {
    let cleaned: String = line.chars().filter(|c| !c.is_control() || *c == '\t').collect();
    if cleaned.is_empty() {
        return;
    }
    if let Some((new_status, hint)) = parse_progress_hint(&cleaned) {
        let mut info = runtime.info.lock().await;
        info.progress_hint = Some(hint);
        if let Some(st) = new_status {
            if matches!(
                info.status,
                ManagedSlotStatus::Starting | ManagedSlotStatus::Downloading | ManagedSlotStatus::Loading
            ) {
                info.status = st;
            }
        }
    }
    let mut logs = runtime.logs.lock().await;
    if logs.len() >= MAX_LOG_LINES {
        logs.pop_front();
    }
    logs.push_back(format!("[{stream}] {cleaned}"));
}

#[derive(Debug, Deserialize)]
pub struct LaunchRequest {
    pub role: String,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub hf_repo: Option<String>,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub alias: Option<String>,
    #[serde(default)]
    pub ctx_size: Option<u32>,
    #[serde(default)]
    pub gpu_layers: Option<i32>,
    #[serde(default)]
    pub threads: Option<u32>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub use_mmproj: Option<bool>,
    #[serde(default)]
    pub mmproj_path: Option<String>,
    #[serde(default)]
    pub replace_role: Option<bool>,
    #[serde(default)]
    pub auto_evict_vram: Option<bool>,
}

async fn perform_launch(state: Arc<GatewayState>, req: LaunchRequest) -> Result<ManagedSlotInfo, (StatusCode, String)> {
    let role = canonical_role(&req.role)
        .ok_or_else(|| (StatusCode::BAD_REQUEST, format!("Unknown role '{}'", req.role)))?
        .to_string();

    let bin = resolve_llama_server_bin(&state.config, &state.db).ok_or_else(|| {
        (
            StatusCode::PRECONDITION_FAILED,
            "llama-server binary not found — click 'Install llama.cpp' or set CASCADE_LLAMA_SERVER_BIN".to_string(),
        )
    })?;

    let hw = state.local_runtime.get_or_detect_hardware().await;
    let ctx_size = req.ctx_size.unwrap_or(hw.default_ctx_size).clamp(512, 262_144);
    let backend = req
        .backend
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "auto")
        .unwrap_or(&hw.recommended_backend)
        .to_ascii_lowercase();
    let gpu_layers = if backend == "cpu" {
        0
    } else {
        req.gpu_layers.unwrap_or(99).clamp(-1, 999)
    };
    let threads = req.threads.map(|t| t.clamp(1, 256));

    let allowed_dirs = all_model_dirs(&state.config, &state.db);
    let mut model_bytes: u64 = 0;
    let mut mmproj_bytes: u64 = 0;
    let mut resolved_mmproj: Option<PathBuf> = None;

    let (source_kind, source_ref, default_alias, cli_model_args) = if let Some(raw_path) = req
        .path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let canon = validate_local_model_path(raw_path, &allowed_dirs)
            .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        model_bytes = std::fs::metadata(&canon).map(|m| m.len()).unwrap_or(0);

        if req.use_mmproj.unwrap_or(true) {
            if let Some(mm_raw) = req.mmproj_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let mm = validate_mmproj_path(mm_raw, &allowed_dirs)
                    .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
                mmproj_bytes = std::fs::metadata(&mm).map(|m| m.len()).unwrap_or(0);
                resolved_mmproj = Some(mm);
            } else if let Some(parent) = canon.parent() {
                if let Ok(entries) = std::fs::read_dir(parent) {
                    let best = entries
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| {
                            p.is_file()
                                && p.file_name()
                                    .and_then(|s| s.to_str())
                                    .is_some_and(|n| {
                                        let l = n.to_ascii_lowercase();
                                        l.ends_with(".gguf") && l.contains("mmproj")
                                    })
                        })
                        .min_by_key(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(u64::MAX));
                    if let Some(mm) = best {
                        mmproj_bytes = std::fs::metadata(&mm).map(|m| m.len()).unwrap_or(0);
                        resolved_mmproj = Some(mm);
                    }
                }
            }
        }

        let name = canon
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("local-model")
            .to_string();
        let path_str = canon.to_string_lossy().to_string();
        let mut args = vec!["-m".to_string(), path_str.clone()];
        if let Some(ref mm) = resolved_mmproj {
            args.push("--mmproj".to_string());
            args.push(mm.to_string_lossy().to_string());
        }
        ("local".to_string(), path_str, name, args)
    } else if let Some(raw_repo) = req
        .hf_repo
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let mut repo = validate_hf_repo(raw_repo).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        if let Some(q) = req.quant.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if !repo.contains(':') {
                let candidate = format!("{repo}:{q}");
                repo = validate_hf_repo(&candidate).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
            }
        }
        let alias_base = repo.split('/').next_back().unwrap_or(&repo).to_string();
        let args = vec!["-hf".to_string(), repo.clone()];
        ("hf".to_string(), repo, alias_base, args)
    } else {
        return Err((
            StatusCode::BAD_REQUEST,
            "Provide either 'path' (local GGUF) or 'hf_repo' (Hugging Face repo)".to_string(),
        ));
    };

    let alias = sanitize_alias(req.alias.as_deref(), &default_alias);
    let est = estimate_vram(model_bytes, mmproj_bytes, ctx_size, &hw);

    // Replace existing managed slot(s) for this role when requested (default true).
    if req.replace_role.unwrap_or(true) {
        let existing_same_role: Vec<Arc<SlotRuntime>> = {
            let map = state.local_runtime.slots.read().await;
            let mut matched = Vec::new();
            for h in map.values() {
                if h.info.lock().await.role == role {
                    matched.push(h.clone());
                }
            }
            matched
        };
        for h in existing_same_role {
            LocalRuntimeManager::terminate_slot(&state, &h).await;
        }
    }

    // Optional VRAM auto-eviction of oldest running slots on other roles.
    if req.auto_evict_vram.unwrap_or(false) && hw.usable_vram_mb() > 0 && est.total_mb > 0 {
        let running_handles: Vec<Arc<SlotRuntime>> = {
            let map = state.local_runtime.slots.read().await;
            map.values().cloned().collect()
        };
        let mut active: Vec<(u64, u64, Arc<SlotRuntime>)> = Vec::new();
        let mut used_mb: u64 = 0;
        for h in running_handles {
            let info = h.info.lock().await;
            if matches!(
                info.status,
                ManagedSlotStatus::Ready
                    | ManagedSlotStatus::Starting
                    | ManagedSlotStatus::Downloading
                    | ManagedSlotStatus::Loading
            ) {
                used_mb = used_mb.saturating_add(info.estimated_vram_mb);
                active.push((h.started_epoch_ms, info.estimated_vram_mb, h.clone()));
            }
        }
        active.sort_by_key(|(ts, _, _)| *ts);
        let budget = hw.usable_vram_mb();
        for (_, slot_mb, h) in active {
            if used_mb.saturating_add(est.total_mb) <= budget {
                break;
            }
            LocalRuntimeManager::terminate_slot(&state, &h).await;
            used_mb = used_mb.saturating_sub(slot_mb);
        }
    }

    let port = allocate_loopback_port()
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
    let api_key = generate_ephemeral_token();
    let base_id = format!("local-{role}");
    let slot_id = if state.local_runtime.slots.read().await.contains_key(&base_id) {
        format!("{base_id}-{port}")
    } else {
        base_id
    };
    let display_name = alias.clone();
    let endpoint_url = format!("http://127.0.0.1:{port}/v1");

    let mut cmd = Command::new(&bin.path);
    cmd.args(&cli_model_args)
        .args(["--host", "127.0.0.1"])
        .args(["--port", &port.to_string()])
        .args(["-c", &ctx_size.to_string()])
        .args(["-ngl", &gpu_layers.to_string()])
        .args(["--alias", &alias])
        .args(["--api-key", &api_key])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    if let Some(t) = threads {
        cmd.args(["-t", &t.to_string()]);
    }
    if role == "embeddings" {
        cmd.arg("--embeddings");
    } else if role == "rerank" {
        cmd.arg("--reranking");
    }

    // Ensure extracted shared libraries (.so/.dylib) beside llama-server are resolved.
    if let Some(bin_dir) = Path::new(&bin.path).parent() {
        #[cfg(target_os = "linux")]
        {
            let prev = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            let next = if prev.is_empty() {
                bin_dir.to_string_lossy().to_string()
            } else {
                format!("{}:{prev}", bin_dir.to_string_lossy())
            };
            cmd.env("LD_LIBRARY_PATH", next);
        }
        #[cfg(target_os = "macos")]
        {
            let prev = std::env::var("DYLD_LIBRARY_PATH").unwrap_or_default();
            let next = if prev.is_empty() {
                bin_dir.to_string_lossy().to_string()
            } else {
                format!("{}:{prev}", bin_dir.to_string_lossy())
            };
            cmd.env("DYLD_LIBRARY_PATH", next);
        }
    }
    if let Some(tok) = effective_hf_token(&state.config, &state.db) {
        cmd.env("HF_TOKEN", tok);
    }

    let mut child = cmd.spawn().map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to launch '{}': {e}", bin.path),
        )
    })?;
    let pid = child.id();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let now_iso = Utc::now().to_rfc3339();
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;

    let info = ManagedSlotInfo {
        id: slot_id.clone(),
        role: role.clone(),
        display_name: display_name.clone(),
        alias: alias.clone(),
        source_kind: source_kind.clone(),
        source_ref: source_ref.clone(),
        port,
        endpoint_url: endpoint_url.clone(),
        status: ManagedSlotStatus::Starting,
        progress_hint: Some("Process spawned, waiting for health endpoint".to_string()),
        error: None,
        pid,
        ctx_size,
        gpu_layers,
        backend: backend.clone(),
        estimated_vram_mb: est.total_mb,
        mmproj_attached: resolved_mmproj.is_some(),
        started_at: now_iso,
        ready_at: None,
    };

    let runtime = Arc::new(SlotRuntime {
        info: Mutex::new(info.clone()),
        child: Mutex::new(Some(child)),
        logs: Mutex::new(VecDeque::with_capacity(MAX_LOG_LINES)),
        api_key: api_key.clone(),
        started_epoch_ms: now_ms,
    });

    state
        .local_runtime
        .slots
        .write()
        .await
        .insert(slot_id.clone(), runtime.clone());

    if let Some(out) = stdout {
        let rt = runtime.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(out).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                append_slot_log(&rt, "stdout", line).await;
            }
        });
    }
    if let Some(err) = stderr {
        let rt = runtime.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(err).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                append_slot_log(&rt, "stderr", line).await;
            }
        });
    }

    let _ = state.db.save_local_launch(
        &slot_id,
        &role,
        &StoredLocalLaunch {
            role: role.clone(),
            source_kind,
            source_ref,
            alias: Some(alias),
            ctx_size: Some(ctx_size),
            gpu_layers: Some(gpu_layers),
            backend: Some(backend),
            mmproj_path: resolved_mmproj.map(|p| p.to_string_lossy().to_string()),
            auto_start: false,
        },
    );

    // Health watcher registers the node in UpstreamRegistry as soon as `/health` responds 200.
    let watcher_state = state.clone();
    let watcher_rt = runtime.clone();
    tokio::spawn(async move {
        watch_slot_until_ready(watcher_state, watcher_rt).await;
    });

    Ok(info)
}

async fn watch_slot_until_ready(state: Arc<GatewayState>, runtime: Arc<SlotRuntime>) {
    let (id, role, port, endpoint_url, display_name, alias, ctx_size) = {
        let info = runtime.info.lock().await;
        (
            info.id.clone(),
            info.role.clone(),
            info.port,
            info.endpoint_url.clone(),
            info.display_name.clone(),
            info.alias.clone(),
            info.ctx_size,
        )
    };
    let health_url = format!("http://127.0.0.1:{port}/health");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(HEALTH_POLL_TIMEOUT_SECS);

    loop {
        if matches!(
            runtime.info.lock().await.status,
            ManagedSlotStatus::Stopped | ManagedSlotStatus::Failed
        ) {
            return;
        }

        // Detect early process exit immediately.
        let exited_status = {
            let mut child_guard = runtime.child.lock().await;
            if let Some(child) = child_guard.as_mut() {
                match child.try_wait() {
                    Ok(Some(status)) => Some(status),
                    Ok(None) => None,
                    Err(_) => None,
                }
            } else {
                return;
            }
        };
        if let Some(status) = exited_status {
            let tail = {
                let logs = runtime.logs.lock().await;
                logs.iter().rev().take(3).cloned().collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join(" | ")
            };
            let msg = if tail.is_empty() {
                format!("llama-server exited prematurely ({status})")
            } else {
                format!("llama-server exited ({status}): {tail}")
            };
            let mut info = runtime.info.lock().await;
            if info.status != ManagedSlotStatus::Stopped {
                info.status = ManagedSlotStatus::Failed;
                info.error = Some(msg);
                info.pid = None;
            }
            return;
        }

        let probe = state
            .http_client
            .get(&health_url)
            .bearer_auth(&runtime.api_key)
            .timeout(Duration::from_secs(2))
            .send()
            .await;

        if let Ok(resp) = probe {
            if resp.status().is_success() {
                {
                    let mut info = runtime.info.lock().await;
                    info.status = ManagedSlotStatus::Ready;
                    info.progress_hint = Some("Healthy & serving".to_string());
                    info.ready_at = Some(Utc::now().to_rfc3339());
                }
                let reg_req = RegisterUpstreamRequest {
                    id: Some(id.clone()),
                    endpoint_url: Some(endpoint_url),
                    engine: Some("llamacpp-managed".to_string()),
                    bearer_token: Some(runtime.api_key.clone()),
                    weight: Some(1),
                    max_context_length: Some(u64::from(ctx_size)),
                    label: Some(display_name),
                    provider: Some("local".to_string()),
                    cost_per_hour: Some(0.0),
                    health_url: Some(health_url),
                    enabled: Some(true),
                    model: Some(alias),
                };
                state
                    .registry
                    .write()
                    .await
                    .upsert_local_managed(&role, reg_req);
                info!("LOCAL_RUNTIME_READY: id={} role={} port={}", id, role, port);
                return;
            }
        }

        if tokio::time::Instant::now() >= deadline {
            warn!("LOCAL_RUNTIME_TIMEOUT: id={} port={}", id, port);
            {
                let mut info = runtime.info.lock().await;
                info.status = ManagedSlotStatus::Failed;
                info.error = Some("Timed out waiting for llama-server /health".to_string());
            }
            LocalRuntimeManager::terminate_slot(&state, &runtime).await;
            return;
        }

        tokio::time::sleep(Duration::from_millis(HEALTH_POLL_INTERVAL_MS)).await;
    }
}

async fn perform_install(state: Arc<GatewayState>, requested_backend: Option<String>) {
    let _guard = state.local_runtime.install_lock.lock().await;
    *state.local_runtime.install_state.write().await = InstallState::FetchingRelease;

    let hw = state.local_runtime.get_or_detect_hardware().await;
    let backend = requested_backend
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "auto")
        .unwrap_or(&hw.recommended_backend)
        .to_ascii_lowercase();

    let rel_resp = state
        .http_client
        .get(&state.config.llama_releases_url)
        .header("user-agent", "cascade-llm")
        .header("accept", "application/vnd.github+json")
        .timeout(Duration::from_secs(30))
        .send()
        .await;

    let release: GithubRelease = match rel_resp {
        Ok(r) if r.status().is_success() => match r.json().await {
            Ok(rel) => rel,
            Err(e) => {
                *state.local_runtime.install_state.write().await = InstallState::Failed {
                    error: format!("Invalid GitHub release JSON: {e}"),
                };
                return;
            }
        },
        Ok(r) => {
            *state.local_runtime.install_state.write().await = InstallState::Failed {
                error: format!("GitHub release lookup failed: HTTP {}", r.status()),
            };
            return;
        }
        Err(e) => {
            *state.local_runtime.install_state.write().await = InstallState::Failed {
                error: format!("GitHub release lookup failed: {e}"),
            };
            return;
        }
    };

    let mut release = release;
    let mut selected = select_release_asset(&release.assets, &hw.os, &hw.arch, &backend);
    if selected.is_none() {
        // `/releases/latest` can point at a tag without binaries (e.g. a nightly marker); scan recent releases.
        let list_url = state.config.llama_releases_url.replace("/releases/latest", "/releases?per_page=15");
        if let Ok(resp) = state
            .http_client
            .get(&list_url)
            .header("user-agent", "cascade-llm")
            .timeout(Duration::from_secs(30))
            .send()
            .await
        {
            if let Ok(list) = resp.json::<Vec<GithubRelease>>().await {
                for rel in list {
                    if let Some(found) = select_release_asset(&rel.assets, &hw.os, &hw.arch, &backend) {
                        selected = Some(found);
                        release = rel;
                        break;
                    }
                }
            }
        }
    }
    let Some((main_asset, companion)) = selected else {
        *state.local_runtime.install_state.write().await = InstallState::Failed {
            error: format!(
                "No prebuilt llama.cpp release asset matched {}/{}/{}",
                hw.os, hw.arch, backend
            ),
        };
        return;
    };

    let safe_tag: String = release
        .tag_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '_' })
        .collect();
    let dest_dir = PathBuf::from(&state.config.local_data_dir)
        .join("bin/llama-cpp")
        .join(&safe_tag);
    if let Err(e) = tokio::fs::create_dir_all(&dest_dir).await {
        *state.local_runtime.install_state.write().await = InstallState::Failed {
            error: format!("Failed to create install dir: {e}"),
        };
        return;
    }

    let main_archive = dest_dir.join(&main_asset.name);
    if let Err(e) = download_and_verify(&state, &main_asset, &main_archive).await {
        *state.local_runtime.install_state.write().await = InstallState::Failed { error: e };
        return;
    }

    *state.local_runtime.install_state.write().await = InstallState::Extracting {
        asset: main_asset.name.clone(),
    };
    if let Err(e) = extract_archive(&main_archive, &dest_dir).await {
        *state.local_runtime.install_state.write().await = InstallState::Failed { error: e };
        return;
    }
    let _ = tokio::fs::remove_file(&main_archive).await;

    let Some(bin_path) = find_llama_server_in_dir(&dest_dir, 4) else {
        *state.local_runtime.install_state.write().await = InstallState::Failed {
            error: "Extracted archive did not contain llama-server executable".to_string(),
        };
        return;
    };

    if let Some(comp) = companion {
        let comp_archive = dest_dir.join(&comp.name);
        let comp_dest = bin_path.parent().unwrap_or(&dest_dir);
        if let Err(e) = download_and_verify(&state, &comp, &comp_archive).await {
            *state.local_runtime.install_state.write().await = InstallState::Failed { error: e };
            return;
        }
        if let Err(e) = extract_archive(&comp_archive, comp_dest).await {
            *state.local_runtime.install_state.write().await = InstallState::Failed { error: e };
            return;
        }
        let _ = tokio::fs::remove_file(&comp_archive).await;
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(&bin_path) {
            let mut perms = meta.permissions();
            perms.set_mode(0o755);
            let _ = std::fs::set_permissions(&bin_path, perms);
        }
    }

    let bin_str = bin_path.to_string_lossy().to_string();
    let _ = state.db.save_config("local_llama_server_bin", &bin_str);
    let _ = state.db.save_config("local_llama_server_tag", &release.tag_name);
    info!("LLAMA_CPP_INSTALLED: tag={} path={}", release.tag_name, bin_str);

    *state.local_runtime.install_state.write().await = InstallState::Ready {
        path: bin_str,
        tag: release.tag_name,
    };
}

async fn download_and_verify(
    state: &GatewayState,
    asset: &ReleaseAsset,
    dest_file: &Path,
) -> Result<(), String> {
    use futures_util::StreamExt;
    use tokio::io::AsyncWriteExt;

    let resp = state
        .http_client
        .get(&asset.browser_download_url)
        .header("user-agent", "cascade-llm")
        .timeout(Duration::from_secs(600))
        .send()
        .await
        .map_err(|e| format!("Download '{}' failed: {e}", asset.name))?;
    if !resp.status().is_success() {
        return Err(format!("Download '{}' returned HTTP {}", asset.name, resp.status()));
    }

    let total_bytes = resp.content_length().unwrap_or(asset.size);
    let mut downloaded_bytes: u64 = 0;
    let mut hasher = Sha256::new();
    let mut file = tokio::fs::File::create(dest_file)
        .await
        .map_err(|e| format!("Failed creating '{}': {e}", dest_file.display()))?;
    let mut stream = resp.bytes_stream();
    let mut last_ui_update = tokio::time::Instant::now();

    while let Some(chunk) = stream.next().await {
        let bytes = chunk.map_err(|e| format!("Download stream error: {e}"))?;
        hasher.update(&bytes);
        file.write_all(&bytes)
            .await
            .map_err(|e| format!("Disk write error: {e}"))?;
        downloaded_bytes = downloaded_bytes.saturating_add(bytes.len() as u64);
        if last_ui_update.elapsed() >= Duration::from_millis(250) {
            last_ui_update = tokio::time::Instant::now();
            *state.local_runtime.install_state.write().await = InstallState::Downloading {
                asset: asset.name.clone(),
                downloaded_bytes,
                total_bytes,
            };
        }
    }
    file.flush()
        .await
        .map_err(|e| format!("Disk flush error: {e}"))?;

    if let Some(expected) = asset
        .digest
        .as_deref()
        .and_then(|d| d.strip_prefix("sha256:"))
        .map(str::trim)
        .filter(|s| s.len() == 64)
    {
        let actual = hasher.finalize_hex();
        if !actual.eq_ignore_ascii_case(expected) {
            let _ = tokio::fs::remove_file(dest_file).await;
            return Err(format!(
                "SHA-256 mismatch for '{}' (expected {}, got {})",
                asset.name, expected, actual
            ));
        }
    }
    Ok(())
}

pub(crate) async fn extract_archive(archive: &Path, dest_dir: &Path) -> Result<(), String> {
    let lower = archive.to_string_lossy().to_ascii_lowercase();
    let tar_flag = if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        Some("-xzf")
    } else if lower.ends_with(".tar.bz2") {
        Some("-xjf")
    } else if lower.ends_with(".tar.xz") {
        Some("-xJf")
    } else {
        None
    };
    if let Some(flag) = tar_flag {
        let out = Command::new("tar")
            .arg(flag)
            .arg(archive)
            .arg("-C")
            .arg(dest_dir)
            .output()
            .await
            .map_err(|e| format!("Failed to invoke tar: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "tar extraction failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        return Ok(());
    }

    if lower.ends_with(".zip") {
        #[cfg(windows)]
        {
            let arc_s = archive.to_string_lossy().replace('\'', "''");
            let dst_s = dest_dir.to_string_lossy().replace('\'', "''");
            let out = Command::new("powershell")
                .args([
                    "-NoProfile",
                    "-Command",
                    &format!("Expand-Archive -Path '{arc_s}' -DestinationPath '{dst_s}' -Force"),
                ])
                .output()
                .await
                .map_err(|e| format!("Failed to invoke Expand-Archive: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "zip extraction failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            return Ok(());
        }
        #[cfg(not(windows))]
        {
            if find_in_path("unzip").is_some() {
                let out = Command::new("unzip")
                    .arg("-oq")
                    .arg(archive)
                    .arg("-d")
                    .arg(dest_dir)
                    .output()
                    .await
                    .map_err(|e| format!("Failed to invoke unzip: {e}"))?;
                if out.status.success() {
                    return Ok(());
                }
            }
            let out = Command::new("tar")
                .arg("-xf")
                .arg(archive)
                .arg("-C")
                .arg(dest_dir)
                .output()
                .await
                .map_err(|e| format!("Failed to invoke tar for zip: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "zip extraction failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            return Ok(());
        }
    }

    Err(format!("Unsupported archive format '{}'", archive.display()))
}

/* =========================================================================
 * HTTP Handlers
 * ========================================================================= */

fn json_resp(body: serde_json::Value, status: StatusCode) -> Response {
    crate::access::json_response(body, status)
}

pub async fn status(State(state): State<Arc<GatewayState>>) -> Response {
    let hw = state.local_runtime.get_or_detect_hardware().await;
    let bin = resolve_llama_server_bin(&state.config, &state.db);
    let install = state.local_runtime.install_state.read().await.clone();
    let dirs: Vec<String> = all_model_dirs(&state.config, &state.db)
        .into_iter()
        .map(|p| p.to_string_lossy().to_string())
        .collect();
    let extra_dirs = extra_dirs_from_db(&state.db);
    let hf_token_set = effective_hf_token(&state.config, &state.db).is_some();

    json_resp(
        serde_json::json!({
            "hardware": hw,
            "llama_server": bin,
            "install": install,
            "model_dirs": dirs,
            "extra_dirs": extra_dirs,
            "hf_token_set": hf_token_set,
        }),
        StatusCode::OK,
    )
}

pub async fn refresh_hardware(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Response {
    if crate::handlers::admin_forbidden(&state, &headers) {
        return json_resp(serde_json::json!({"error": "forbidden"}), StatusCode::FORBIDDEN);
    }
    let hw = state.local_runtime.refresh_hardware().await;
    json_resp(serde_json::json!({ "hardware": hw }), StatusCode::OK)
}

pub async fn catalog(State(state): State<Arc<GatewayState>>) -> Response {
    let hw = state.local_runtime.get_or_detect_hardware().await;
    let ctx = hw.default_ctx_size;
    let dirs = all_model_dirs(&state.config, &state.db);
    let local_models: Vec<LocalGgufModel> = scan_local_gguf_dirs(&dirs, ctx, &hw);
    let curated = curated_catalog(&hw, ctx);
    json_resp(
        serde_json::json!({
            "hardware": hw,
            "roles": role_catalog(),
            "local_models": local_models,
            "curated": curated,
            "scanned_dirs": dirs.into_iter().map(|d| d.to_string_lossy().to_string()).collect::<Vec<_>>(),
        }),
        StatusCode::OK,
    )
}

pub async fn instances(State(state): State<Arc<GatewayState>>) -> Response {
    let list = state.local_runtime.list_slots().await;
    json_resp(serde_json::json!({ "instances": list }), StatusCode::OK)
}

pub async fn instance_logs(
    State(state): State<Arc<GatewayState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.local_runtime.slot_logs(&id).await {
        Some(lines) => json_resp(
            serde_json::json!({ "id": id, "lines": lines }),
            StatusCode::OK,
        ),
        None => json_resp(
            serde_json::json!({ "error": format!("Local instance '{id}' not found") }),
            StatusCode::NOT_FOUND,
        ),
    }
}

#[derive(Debug, Deserialize)]
pub struct InstallBody {
    #[serde(default)]
    pub backend: Option<String>,
}

pub async fn install_runtime(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Option<Json<InstallBody>>,
) -> Response {
    if crate::handlers::admin_forbidden(&state, &headers) {
        return json_resp(serde_json::json!({"error": "forbidden"}), StatusCode::FORBIDDEN);
    }
    let current = state.local_runtime.install_state.read().await.clone();
    if matches!(
        current,
        InstallState::FetchingRelease
            | InstallState::Downloading { .. }
            | InstallState::Extracting { .. }
    ) {
        return json_resp(
            serde_json::json!({ "status": "already_running", "install": current }),
            StatusCode::ACCEPTED,
        );
    }
    let backend = body.and_then(|b| b.0.backend);
    let bg_state = state.clone();
    tokio::spawn(async move {
        perform_install(bg_state, backend).await;
    });
    json_resp(
        serde_json::json!({ "status": "started" }),
        StatusCode::ACCEPTED,
    )
}

pub async fn launch_model(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    Json(req): Json<LaunchRequest>,
) -> Response {
    if crate::handlers::admin_forbidden(&state, &headers) {
        return json_resp(serde_json::json!({"error": "forbidden"}), StatusCode::FORBIDDEN);
    }
    match perform_launch(state, req).await {
        Ok(info) => json_resp(serde_json::json!({ "instance": info }), StatusCode::CREATED),
        Err((code, msg)) => json_resp(serde_json::json!({ "error": msg }), code),
    }
}

pub async fn stop_instance(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if crate::handlers::admin_forbidden(&state, &headers) {
        return json_resp(serde_json::json!({"error": "forbidden"}), StatusCode::FORBIDDEN);
    }
    match state.local_runtime.stop_slot(&state, &id).await {
        Ok(info) => json_resp(serde_json::json!({ "instance": info }), StatusCode::OK),
        Err(msg) => json_resp(serde_json::json!({ "error": msg }), StatusCode::NOT_FOUND),
    }
}

pub async fn delete_instance(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if crate::handlers::admin_forbidden(&state, &headers) {
        return json_resp(serde_json::json!({"error": "forbidden"}), StatusCode::FORBIDDEN);
    }
    match state.local_runtime.delete_slot(&state, &id).await {
        Ok(()) => json_resp(serde_json::json!({ "deleted": id }), StatusCode::OK),
        Err(msg) => json_resp(serde_json::json!({ "error": msg }), StatusCode::NOT_FOUND),
    }
}

#[derive(Debug, Deserialize)]
pub struct UpdateDirsBody {
    #[serde(default)]
    pub extra_dirs: Option<Vec<String>>,
    #[serde(default)]
    pub hf_token: Option<String>,
}

pub async fn update_dirs(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    Json(body): Json<UpdateDirsBody>,
) -> Response {
    if crate::handlers::admin_forbidden(&state, &headers) {
        return json_resp(serde_json::json!({"error": "forbidden"}), StatusCode::FORBIDDEN);
    }
    if let Some(dirs) = body.extra_dirs {
        let mut seen = HashSet::new();
        let cleaned: Vec<String> = dirs
            .into_iter()
            .map(|d| d.trim().to_string())
            .filter(|d| !d.is_empty() && !d.contains('\0') && seen.insert(d.clone()))
            .collect();
        let json = serde_json::to_string(&cleaned).unwrap_or_else(|_| "[]".to_string());
        if let Err(e) = state.db.save_config("local_extra_dirs", &json) {
            return json_resp(
                serde_json::json!({ "error": format!("Failed to save dirs: {e}") }),
                StatusCode::INTERNAL_SERVER_ERROR,
            );
        }
    }
    if let Some(tok) = body.hf_token {
        let trimmed = tok.trim();
        if let Err(e) = state.db.save_config("local_hf_token", trimmed) {
            return json_resp(
                serde_json::json!({ "error": format!("Failed to save HF token: {e}") }),
                StatusCode::INTERNAL_SERVER_ERROR,
            );
        }
    }
    let dirs: Vec<String> = all_model_dirs(&state.config, &state.db)
        .into_iter()
        .map(|p| p.to_string_lossy().to_string())
        .collect();
    json_resp(
        serde_json::json!({
            "model_dirs": dirs,
            "extra_dirs": extra_dirs_from_db(&state.db),
            "hf_token_set": effective_hf_token(&state.config, &state.db).is_some(),
        }),
        StatusCode::OK,
    )
}

#[derive(Debug, Deserialize)]
pub struct HfSearchQuery {
    #[serde(default)]
    pub q: String,
    #[serde(default = "default_hf_sort")]
    pub sort: String,
    #[serde(default = "default_hf_limit")]
    pub limit: usize,
    #[serde(default)]
    pub filter: Option<String>,
}

fn default_hf_sort() -> String {
    "downloads".to_string()
}
fn default_hf_limit() -> usize {
    16
}

pub async fn hf_search(
    State(state): State<Arc<GatewayState>>,
    Query(params): Query<HfSearchQuery>,
) -> Response {
    let tok = effective_hf_token(&state.config, &state.db);
    let effective_filter = match params.filter.as_deref() {
        Some(f) => Some(f),
        None => Some("gguf"),
    };
    match search_hf_models(
        &state.http_client,
        &state.hf_cache,
        &state.config.hf_api_base,
        tok.as_deref(),
        &params.q,
        &params.sort,
        params.limit,
        effective_filter,
    )
    .await
    {
        Ok(hits) => json_resp(serde_json::json!({ "models": hits }), StatusCode::OK),
        Err(msg) => json_resp(serde_json::json!({ "error": msg }), StatusCode::BAD_GATEWAY),
    }
}

#[derive(Debug, Deserialize)]
pub struct HfDownloadRequest {
    pub repo_id: String,
    #[serde(default)]
    pub dest_dir: Option<String>,
}

fn should_download_repo_file(rfilename: &str) -> bool {
    let lower = rfilename.to_ascii_lowercase();
    if lower.starts_with('.') || lower.contains("/.") {
        return false;
    }
    lower.ends_with(".safetensors")
        || lower.ends_with(".npz")
        || lower.ends_with(".json")
        || lower.ends_with(".model")
        || lower.ends_with(".tiktoken")
        || lower.ends_with(".txt")
        || lower.ends_with(".py")
        || lower.ends_with(".gguf")
}

pub async fn hf_download(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    Json(body): Json<HfDownloadRequest>,
) -> Response {
    if crate::handlers::admin_forbidden(&state, &headers) {
        return json_resp(serde_json::json!({"error": "forbidden"}), StatusCode::FORBIDDEN);
    }
    let clean_repo = match validate_hf_repo(&body.repo_id) {
        Ok(r) => r,
        Err(e) => return json_resp(serde_json::json!({ "error": e }), StatusCode::BAD_REQUEST),
    };
    let bare_repo = clean_repo.split(':').next().unwrap_or(&clean_repo).to_string();
    let repo_name = bare_repo.split('/').nth(1).unwrap_or(&bare_repo);
    let base_dir = match body.dest_dir.as_deref().map(str::trim) {
        Some("models") => PathBuf::from("./models"),
        Some("model") | None | Some("") => PathBuf::from("./model"),
        Some(_) => {
            return json_resp(
                serde_json::json!({ "error": "dest_dir must be 'model' or 'models'" }),
                StatusCode::BAD_REQUEST,
            )
        }
    };
    let target_root = base_dir.join(repo_name);
    if let Err(e) = tokio::fs::create_dir_all(&target_root).await {
        return json_resp(
            serde_json::json!({ "error": format!("Failed to create '{}': {e}", target_root.display()) }),
            StatusCode::INTERNAL_SERVER_ERROR,
        );
    }

    let tok = effective_hf_token(&state.config, &state.db);
    let api_base = state.config.hf_api_base.trim_end_matches('/');
    let meta_url = format!("{api_base}/api/models/{bare_repo}?blobs=true");
    let mut meta_req = state
        .http_client
        .get(&meta_url)
        .timeout(Duration::from_secs(20))
        .header("user-agent", "cascade-llm");
    if let Some(t) = tok.as_deref().filter(|t| !t.trim().is_empty()) {
        meta_req = meta_req.bearer_auth(t.trim());
    }
    let meta_resp = match meta_req.send().await {
        Ok(r) if r.status().is_success() => r,
        Ok(r) => {
            return json_resp(
                serde_json::json!({ "error": format!("Hugging Face API returned HTTP {}", r.status()) }),
                StatusCode::BAD_GATEWAY,
            )
        }
        Err(e) => {
            return json_resp(
                serde_json::json!({ "error": format!("Hugging Face metadata lookup failed: {e}") }),
                StatusCode::BAD_GATEWAY,
            )
        }
    };
    let raw: serde_json::Value = match meta_resp.json().await {
        Ok(v) => v,
        Err(e) => {
            return json_resp(
                serde_json::json!({ "error": format!("Invalid HF metadata JSON: {e}") }),
                StatusCode::BAD_GATEWAY,
            )
        }
    };
    let files: Vec<String> = raw
        .get("siblings")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|s| s.get("rfilename").and_then(|v| v.as_str()).map(str::to_string))
                .filter(|f| should_download_repo_file(f))
                .collect()
        })
        .unwrap_or_default();

    if files.is_empty() {
        return json_resp(
            serde_json::json!({ "error": "No downloadable model files found in repository" }),
            StatusCode::BAD_REQUEST,
        );
    }

    use futures_util::StreamExt;
    use tokio::io::AsyncWriteExt;

    let mut total_bytes: u64 = 0;
    let mut files_downloaded: usize = 0;
    for rel in &files {
        if rel.contains("..") || rel.starts_with('/') || rel.contains('\\') {
            continue;
        }
        let dest_file = target_root.join(rel);
        if let Some(parent) = dest_file.parent() {
            if let Err(e) = tokio::fs::create_dir_all(parent).await {
                return json_resp(
                    serde_json::json!({ "error": format!("Failed creating '{}': {e}", parent.display()) }),
                    StatusCode::INTERNAL_SERVER_ERROR,
                );
            }
        }
        let dl_url = format!("{api_base}/{bare_repo}/resolve/main/{rel}");
        let mut req = state
            .http_client
            .get(&dl_url)
            .timeout(Duration::from_secs(1800))
            .header("user-agent", "cascade-llm");
        if let Some(t) = tok.as_deref().filter(|t| !t.trim().is_empty()) {
            req = req.bearer_auth(t.trim());
        }
        let resp = match req.send().await {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                return json_resp(
                    serde_json::json!({ "error": format!("Download '{}' returned HTTP {}", rel, r.status()) }),
                    StatusCode::BAD_GATEWAY,
                )
            }
            Err(e) => {
                return json_resp(
                    serde_json::json!({ "error": format!("Download '{}' failed: {e}", rel) }),
                    StatusCode::BAD_GATEWAY,
                )
            }
        };
        let part_file = dest_file.with_extension("part");
        let mut f = match tokio::fs::File::create(&part_file).await {
            Ok(f) => f,
            Err(e) => {
                return json_resp(
                    serde_json::json!({ "error": format!("Failed creating '{}': {e}", part_file.display()) }),
                    StatusCode::INTERNAL_SERVER_ERROR,
                )
            }
        };
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let bytes = match chunk {
                Ok(b) => b,
                Err(e) => {
                    let _ = tokio::fs::remove_file(&part_file).await;
                    return json_resp(
                        serde_json::json!({ "error": format!("Stream error on '{}': {e}", rel) }),
                        StatusCode::BAD_GATEWAY,
                    );
                }
            };
            if let Err(e) = f.write_all(&bytes).await {
                let _ = tokio::fs::remove_file(&part_file).await;
                return json_resp(
                    serde_json::json!({ "error": format!("Write error on '{}': {e}", rel) }),
                    StatusCode::INTERNAL_SERVER_ERROR,
                );
            }
            total_bytes = total_bytes.saturating_add(bytes.len() as u64);
        }
        if let Err(e) = f.flush().await {
            let _ = tokio::fs::remove_file(&part_file).await;
            return json_resp(
                serde_json::json!({ "error": format!("Flush error on '{}': {e}", rel) }),
                StatusCode::INTERNAL_SERVER_ERROR,
            );
        }
        if let Err(e) = tokio::fs::rename(&part_file, &dest_file).await {
            return json_resp(
                serde_json::json!({ "error": format!("Rename error on '{}': {e}", rel) }),
                StatusCode::INTERNAL_SERVER_ERROR,
            );
        }
        files_downloaded += 1;
    }

    let abs_path = std::fs::canonicalize(&target_root)
        .unwrap_or(target_root)
        .to_string_lossy()
        .to_string();
    json_resp(
        serde_json::json!({
            "ok": true,
            "repo_id": bare_repo,
            "path": abs_path,
            "files_downloaded": files_downloaded,
            "bytes": total_bytes,
        }),
        StatusCode::OK,
    )
}

pub async fn hf_model_detail(
    State(state): State<Arc<GatewayState>>,
    AxumPath((owner, repo)): AxumPath<(String, String)>,
) -> Response {
    let full = format!("{owner}/{repo}");
    let hw = state.local_runtime.get_or_detect_hardware().await;
    let tok = effective_hf_token(&state.config, &state.db);
    match fetch_gguf_files(
        &state.http_client,
        &state.hf_cache,
        &state.config.hf_api_base,
        tok.as_deref(),
        &full,
        hw.default_ctx_size,
        &hw,
    )
    .await
    {
        Ok(detail) => json_resp(serde_json::json!({ "model": detail }), StatusCode::OK),
        Err(msg) if msg.contains("disallowed") || msg.contains("must match") || msg.contains("empty") => {
            json_resp(serde_json::json!({ "error": msg }), StatusCode::BAD_REQUEST)
        }
        Err(msg) => json_resp(serde_json::json!({ "error": msg }), StatusCode::BAD_GATEWAY),
    }
}

/* =========================================================================
 * Compact pure-Rust SHA-256 (RFC 6234) for release archive verification
 * ========================================================================= */

struct Sha256 {
    state: [u32; 8],
    len_bits: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
                0x1f83d9ab, 0x5be0cd19,
            ],
            len_bits: 0,
            buf: [0; 64],
            buf_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.len_bits = self.len_bits.wrapping_add((data.len() as u64).wrapping_mul(8));
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            Self::compress(&mut self.state, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.len_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);
        self.state.iter().map(|w| format!("{w:08x}")).collect()
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (idx, val) in [a, b, c, d, e, f, g, h].into_iter().enumerate() {
            state[idx] = state[idx].wrapping_add(val);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_assets() -> Vec<ReleaseAsset> {
        [
            "llama-b5000-bin-ubuntu-x64.tar.gz",
            "llama-b5000-bin-ubuntu-vulkan-x64.tar.gz",
            "llama-b5000-bin-ubuntu-cuda-12.4-x64.tar.gz",
            "llama-b5000-bin-ubuntu-rocm-6.2-x64.tar.gz",
            "llama-b5000-bin-ubuntu-sycl-x64.tar.gz",
            "llama-b5000-bin-macos-arm64.zip",
            "llama-b5000-bin-macos-x64.zip",
            "llama-b5000-bin-win-vulkan-x64.zip",
            "llama-b5000-bin-win-cuda-12.4-x64.zip",
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
            "llama-b5000-bin-win-cpu-x64.zip",
        ]
        .into_iter()
        .map(|name| ReleaseAsset {
            name: name.to_string(),
            browser_download_url: format!("https://example.invalid/{name}"),
            size: 100,
            digest: None,
        })
        .collect()
    }

    #[test]
    fn selects_exact_release_assets_across_platforms() {
        let assets = sample_assets();
        let (mac, comp) = select_release_asset(&assets, "macos", "aarch64", "metal").unwrap();
        assert!(mac.name.contains("macos-arm64"));
        assert!(comp.is_none());

        let (lin_vk, _) = select_release_asset(&assets, "linux", "x86_64", "vulkan").unwrap();
        assert!(lin_vk.name.contains("ubuntu-vulkan-x64"));

        let (lin_cpu, _) = select_release_asset(&assets, "linux", "x86_64", "cpu").unwrap();
        assert_eq!(lin_cpu.name, "llama-b5000-bin-ubuntu-x64.tar.gz");

        let (win_cu, comp) = select_release_asset(&assets, "windows", "x86_64", "cuda").unwrap();
        assert!(win_cu.name.contains("win-cuda-12.4"));
        assert!(comp.unwrap().name.contains("cudart-llama-bin-win-cuda-12.4"));
    }

    #[test]
    fn validates_local_model_paths_and_rejects_traversal() {
        let base = std::env::temp_dir().join(format!("cascade_rt_sec_{}", std::process::id()));
        let allowed = base.join("models");
        let outside = base.join("secrets");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&allowed).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        let good = allowed.join("tiny.gguf");
        let bad_ext = allowed.join("notes.txt");
        let outside_gguf = outside.join("hidden.gguf");
        std::fs::write(&good, b"gguf").unwrap();
        std::fs::write(&bad_ext, b"txt").unwrap();
        std::fs::write(&outside_gguf, b"gguf").unwrap();

        let dirs = vec![allowed.clone()];
        assert!(validate_local_model_path(&good.to_string_lossy(), &dirs).is_ok());
        assert!(validate_local_model_path(&bad_ext.to_string_lossy(), &dirs).is_err());
        assert!(validate_local_model_path(&outside_gguf.to_string_lossy(), &dirs).is_err());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn sha256_matches_standard_vector() {
        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            h.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
