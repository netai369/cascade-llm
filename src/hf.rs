//! Local GGUF discovery, curated starter presets, VRAM fit estimation,
//! and Hugging Face Hub GGUF search / quantization inspection.

use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::hardware::HardwareInventory;

static QUANT_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)(?:^|[-_.])((?:UD-)?(?:IQ\d+_[A-Z0-9_]+|Q\d+_[A-Z0-9_]+|BF16|FP16|F16|F32))(?:[-_.]|\.gguf|$)")
        .expect("valid quant regex")
});
static QUANT_SHORT_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)(?:^|[-_.])(Q\d+)(?:[-_.]|\.gguf|$)").expect("valid short quant regex")
});
static SHARD_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$").expect("valid shard regex")
});
static HF_REPO_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*(?::[A-Za-z0-9][A-Za-z0-9._-]*)?$")
        .expect("valid hf repo regex")
});

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VramEstimate {
    pub weights_mb: u64,
    pub mmproj_mb: u64,
    pub kv_cache_mb: u64,
    pub total_mb: u64,
    /// `"fits"` | `"partial"` | `"too_large"`
    pub fit: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalGgufModel {
    pub id: String,
    pub name: String,
    pub path: String,
    pub relative_path: String,
    pub size_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quant: Option<String>,
    pub suggested_role: String,
    pub shard_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<String>,
    pub mmproj_size_bytes: u64,
    pub vram: VramEstimate,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CuratedModel {
    pub id: String,
    pub label: String,
    pub hf_repo: String,
    pub quant: String,
    pub role: String,
    pub approx_size_bytes: u64,
    pub min_vram_gb: f32,
    pub description: String,
    pub vram: VramEstimate,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfSearchHit {
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_modified: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pipeline_tag: Option<String>,
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfQuantOption {
    pub quant: String,
    pub filename: String,
    pub size_bytes: u64,
    pub shard_count: usize,
    pub recommended: bool,
    pub vram: VramEstimate,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfModelDetail {
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
    #[serde(default = "default_detail_format")]
    pub format: String,
    pub has_mmproj: bool,
    pub mmproj_size_bytes: u64,
    pub quants: Vec<HfQuantOption>,
}

fn default_detail_format() -> String {
    "gguf".to_string()
}

pub fn validate_hf_repo(repo: &str) -> Result<String, String> {
    let trimmed = repo.trim();
    if trimmed.is_empty() || trimmed.len() > 200 {
        return Err("hf_repo must not be empty".to_string());
    }
    if trimmed.starts_with('-') || trimmed.contains("..") || trimmed.contains('\\') {
        return Err("hf_repo contains disallowed characters".to_string());
    }
    if !HF_REPO_RE.is_match(trimmed) {
        return Err("hf_repo must match owner/repo[:quant]".to_string());
    }
    Ok(trimmed.to_string())
}

pub fn estimate_vram(
    file_bytes: u64,
    mmproj_bytes: u64,
    ctx_size: u32,
    hw: &HardwareInventory,
) -> VramEstimate {
    let weights_mb = ((file_bytes as f64 / 1_048_576.0) * 1.15).ceil() as u64;
    let mmproj_mb = (mmproj_bytes as f64 / 1_048_576.0).ceil() as u64;
    let kv_per_tok_mb = if weights_mb < 2000 {
        0.055
    } else if weights_mb < 8000 {
        0.13
    } else {
        0.24
    };
    let kv_cache_mb = (f64::from(ctx_size) * kv_per_tok_mb).ceil() as u64;
    let total_mb = weights_mb.saturating_add(mmproj_mb).saturating_add(kv_cache_mb);

    let usable_vram = hw.usable_vram_mb();
    let fit = if usable_vram > 0 {
        if (total_mb as f64) <= (usable_vram as f64) * 0.92 {
            "fits"
        } else if (total_mb as f64) <= (hw.ram_mb as f64) * 0.80 || hw.ram_mb == 0 {
            "partial"
        } else {
            "too_large"
        }
    } else if hw.ram_mb == 0 || (total_mb as f64) <= (hw.ram_mb as f64) * 0.70 {
        "fits"
    } else {
        "too_large"
    };

    VramEstimate {
        weights_mb,
        mmproj_mb,
        kv_cache_mb,
        total_mb,
        fit: fit.to_string(),
    }
}

pub fn extract_quant(filename: &str) -> Option<String> {
    let stem = filename
        .strip_suffix(".gguf")
        .or_else(|| filename.strip_suffix(".GGUF"))
        .unwrap_or(filename);
    let normalized = SHARD_RE
        .captures(filename)
        .and_then(|c| c.name("stem").map(|m| m.as_str()))
        .unwrap_or(stem);
    QUANT_RE
        .captures_iter(normalized)
        .last()
        .and_then(|c| c.get(1))
        .or_else(|| {
            QUANT_SHORT_RE
                .captures_iter(normalized)
                .last()
                .and_then(|c| c.get(1))
        })
        .map(|m| m.as_str().to_ascii_uppercase())
}

pub fn infer_suggested_role(name: &str, size_bytes: u64, has_mmproj: bool) -> String {
    let lower = name.to_ascii_lowercase();
    if lower.contains("z-image") || lower.contains("flux") || lower.starts_with("sd-") {
        return "image".to_string();
    }
    if lower.contains("embed") || lower.contains("bge-") || lower.contains("nomic-embed") {
        return "embeddings".to_string();
    }
    if lower.contains("rerank") {
        return "rerank".to_string();
    }
    if lower.contains("ocr") || lower.contains("paddleocr") {
        return "ocr".to_string();
    }
    if lower.contains("0.5b")
        || lower.contains("0.6b")
        || lower.contains("0.8b")
        || lower.contains("1.2b")
        || lower.contains("1.5b")
        || lower.contains("1.6b")
        || lower.contains("guard")
        || (has_mmproj && size_bytes <= 3_500_000_000)
    {
        return "auxiliary".to_string();
    }
    "main".to_string()
}

fn is_non_standalone_artifact(filename_lower: &str, size_bytes: u64) -> bool {
    let small_mtp = (filename_lower.contains("-mtp.") || filename_lower.contains("-mtp-"))
        && (size_bytes == 0 || size_bytes < 300_000_000);
    filename_lower.contains("mmproj")
        || filename_lower.starts_with("mtp-")
        || small_mtp
        || filename_lower.contains("-projection-")
        || filename_lower.contains("-assistant.")
}

pub fn default_model_dirs(extra_dirs: &[String]) -> Vec<PathBuf> {
    let mut raw: Vec<PathBuf> = extra_dirs.iter().map(PathBuf::from).collect();
    if let Ok(env_dirs) = std::env::var("CASCADE_MODELS_DIR") {
        for p in std::env::split_paths(&env_dirs) {
            if !p.as_os_str().is_empty() {
                raw.push(p);
            }
        }
    }
    raw.push(PathBuf::from("./model"));
    raw.push(PathBuf::from("./models/gguf"));
    raw.push(PathBuf::from("../models/gguf"));
    raw.push(PathBuf::from("./models"));
    raw.push(PathBuf::from("./models/mlx"));
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let mut cache_dir = PathBuf::from(home);
        cache_dir.push(".cache");
        cache_dir.push("llama.cpp");
        raw.push(cache_dir);
    }

    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for dir in raw {
        if !dir.is_dir() {
            continue;
        }
        let canon = std::fs::canonicalize(&dir).unwrap_or(dir);
        if seen.insert(canon.clone()) {
            out.push(canon);
        }
    }
    out
}

pub fn scan_local_gguf_dirs(
    dirs: &[PathBuf],
    ctx_size: u32,
    hw: &HardwareInventory,
) -> Vec<LocalGgufModel> {
    let mut by_dir: BTreeMap<PathBuf, Vec<(PathBuf, PathBuf, u64)>> = BTreeMap::new();
    for root in dirs {
        if !root.is_dir() {
            continue;
        }
        collect_gguf_files(root, root, 0, &mut by_dir);
    }

    let mut seen_paths = HashSet::new();
    let mut models = Vec::new();

    for (dir, files) in by_dir {
        let mmproj_candidate = files
            .iter()
            .filter(|(_, p, _)| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().contains("mmproj"))
            })
            .min_by_key(|(_, _, sz)| *sz)
            .map(|(_, p, sz)| (p.clone(), *sz));

        // Group split shards inside the same directory.
        let mut shard_groups: BTreeMap<String, (PathBuf, PathBuf, u64, usize)> = BTreeMap::new();
        let mut singles: Vec<(PathBuf, PathBuf, u64)> = Vec::new();

        for (root, path, size) in files {
            let fname = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            let lower = fname.to_ascii_lowercase();
            if is_non_standalone_artifact(&lower, size) {
                continue;
            }
            if let Some(caps) = SHARD_RE.captures(fname) {
                let stem = caps.name("stem").map(|m| m.as_str()).unwrap_or(fname);
                let idx = caps.name("idx").map(|m| m.as_str()).unwrap_or("99999");
                let entry = shard_groups
                    .entry(stem.to_string())
                    .or_insert_with(|| (root.clone(), path.clone(), 0, 0));
                if idx == "00001" {
                    entry.1 = path.clone();
                }
                entry.2 = entry.2.saturating_add(size);
                entry.3 += 1;
            } else {
                singles.push((root, path, size));
            }
        }

        let mut push_model = |root: PathBuf, path: PathBuf, total_bytes: u64, shard_count: usize| {
            let canon_str = path.to_string_lossy().to_string();
            if !seen_paths.insert(canon_str.clone()) {
                return;
            }
            let rel = path
                .strip_prefix(&root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            let fname = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.gguf")
                .to_string();
            let display = SHARD_RE
                .captures(&fname)
                .and_then(|c| c.name("stem").map(|m| m.as_str().to_string()))
                .unwrap_or_else(|| fname.trim_end_matches(".gguf").trim_end_matches(".GGUF").to_string());
            let quant = extract_quant(&fname);
            let (mmproj_path, mmproj_size_bytes) = mmproj_candidate
                .as_ref()
                .map(|(p, sz)| (Some(p.to_string_lossy().to_string()), *sz))
                .unwrap_or((None, 0));
            let suggested_role = infer_suggested_role(&rel, total_bytes, mmproj_path.is_some());
            let vram = estimate_vram(total_bytes, mmproj_size_bytes, ctx_size, hw);
            let id = format!("local:{}:{}", dir.file_name().and_then(|s| s.to_str()).unwrap_or("gguf"), display);
            models.push(LocalGgufModel {
                id,
                name: display,
                path: canon_str,
                relative_path: rel,
                size_bytes: total_bytes,
                quant,
                suggested_role,
                shard_count,
                mmproj_path,
                mmproj_size_bytes,
                vram,
            });
        };

        for (root, path, size) in singles {
            push_model(root, path, size, 1);
        }
        for (_, (root, path, total_bytes, shard_count)) in shard_groups {
            push_model(root, path, total_bytes, shard_count);
        }
    }

    models.sort_by(|a, b| a.size_bytes.cmp(&b.size_bytes).then(a.name.cmp(&b.name)));
    models
}

fn collect_gguf_files(
    root: &Path,
    dir: &Path,
    depth: usize,
    out: &mut BTreeMap<PathBuf, Vec<(PathBuf, PathBuf, u64)>>,
) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_gguf_files(root, &path, depth + 1, out);
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            if let Ok(meta) = entry.metadata() {
                if meta.len() > 0 {
                    out.entry(dir.to_path_buf())
                        .or_default()
                        .push((root.to_path_buf(), path, meta.len()));
                }
            }
        }
    }
}

pub fn curated_catalog(hw: &HardwareInventory, ctx_size: u32) -> Vec<CuratedModel> {
    struct Seed {
        id: &'static str,
        label: &'static str,
        hf_repo: &'static str,
        quant: &'static str,
        role: &'static str,
        bytes: u64,
        min_vram_gb: f32,
        desc: &'static str,
    }
    let seeds = [
        Seed {
            id: "qwen3-0.6b",
            label: "Qwen3 0.6B (Ultra-light Aux / 2 GB GPU)",
            hf_repo: "Qwen/Qwen3-0.6B-GGUF",
            quant: "Q4_K_M",
            role: "auxiliary",
            bytes: 480_000_000,
            min_vram_gb: 1.0,
            desc: "Tiny fast model for short prompts, routing, and 2 GB GPUs.",
        },
        Seed {
            id: "lfm2.5-1.2b",
            label: "LFM2.5 1.2B Instruct (Fast Main/Aux)",
            hf_repo: "LiquidAI/LFM2.5-1.2B-Instruct-GGUF",
            quant: "Q4_K_M",
            role: "main",
            bytes: 731_000_000,
            min_vram_gb: 1.5,
            desc: "Compact instruction model that fits easily in 2 GB VRAM.",
        },
        Seed {
            id: "qwen2.5-1.5b",
            label: "Qwen2.5 1.5B Instruct (Compact Main)",
            hf_repo: "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            quant: "Q4_K_M",
            role: "main",
            bytes: 990_000_000,
            min_vram_gb: 2.0,
            desc: "Reliable general chat/tool-ready 1.5B model for 2–4 GB GPUs.",
        },
        Seed {
            id: "qwen2.5-3b",
            label: "Qwen2.5 3B Instruct (4 GB+ GPU)",
            hf_repo: "Qwen/Qwen2.5-3B-Instruct-GGUF",
            quant: "Q4_K_M",
            role: "main",
            bytes: 1_930_000_000,
            min_vram_gb: 4.0,
            desc: "Balanced 3B instruct model for 4 GB laptops and Apple Silicon.",
        },
        Seed {
            id: "qwen2.5-7b",
            label: "Qwen2.5 7B Instruct (8 GB+ GPU)",
            hf_repo: "bartowski/Qwen2.5-7B-Instruct-GGUF",
            quant: "Q4_K_M",
            role: "main",
            bytes: 4_680_000_000,
            min_vram_gb: 6.0,
            desc: "Strong 7B general/coding model for 8 GB+ GPUs & Macs.",
        },
        Seed {
            id: "qwen2.5-coder-14b",
            label: "Qwen2.5 Coder 14B (16 GB+ GPU)",
            hf_repo: "bartowski/Qwen2.5-Coder-14B-Instruct-GGUF",
            quant: "Q4_K_M",
            role: "main",
            bytes: 8_990_000_000,
            min_vram_gb: 12.0,
            desc: "High-accuracy coding model for 16 GB+ GPUs / Apple Silicon.",
        },
        Seed {
            id: "qwen2.5-vl-3b",
            label: "Qwen2.5-VL 3B Instruct (Vision / OCR)",
            hf_repo: "unsloth/Qwen2.5-VL-3B-Instruct-GGUF",
            quant: "Q4_K_M",
            role: "ocr",
            bytes: 2_300_000_000,
            min_vram_gb: 4.0,
            desc: "Compact multimodal vision & OCR model (auto-fetches mmproj).",
        },
        Seed {
            id: "bge-small-embed",
            label: "BGE Small EN v1.5 (Embeddings)",
            hf_repo: "CompendiumLabs/bge-small-en-v1.5-gguf",
            quant: "Q8_0",
            role: "embeddings",
            bytes: 38_000_000,
            min_vram_gb: 0.5,
            desc: "Ultra-fast local embeddings endpoint (/v1/embeddings).",
        },
        Seed {
            id: "bge-reranker-base",
            label: "BGE Reranker v2 M3 (Rerank)",
            hf_repo: "gpustack/bge-reranker-v2-m3-GGUF",
            quant: "Q4_K_M",
            role: "rerank",
            bytes: 440_000_000,
            min_vram_gb: 1.0,
            desc: "Cross-encoder reranking endpoint (/v1/rerank).",
        },
    ];

    seeds
        .into_iter()
        .map(|s| CuratedModel {
            id: s.id.to_string(),
            label: s.label.to_string(),
            hf_repo: s.hf_repo.to_string(),
            quant: s.quant.to_string(),
            role: s.role.to_string(),
            approx_size_bytes: s.bytes,
            min_vram_gb: s.min_vram_gb,
            description: s.desc.to_string(),
            vram: estimate_vram(s.bytes, 0, ctx_size, hw),
        })
        .collect()
}

pub async fn search_gguf_models(
    client: &reqwest::Client,
    cache: &moka::future::Cache<String, serde_json::Value>,
    base_url: &str,
    hf_token: Option<&str>,
    query: &str,
    sort: &str,
    limit: usize,
) -> Result<Vec<HfSearchHit>, String> {
    search_hf_models(
        client,
        cache,
        base_url,
        hf_token,
        query,
        sort,
        limit,
        Some("gguf"),
    )
    .await
}

pub async fn search_hf_models(
    client: &reqwest::Client,
    cache: &moka::future::Cache<String, serde_json::Value>,
    base_url: &str,
    hf_token: Option<&str>,
    query: &str,
    sort: &str,
    limit: usize,
    filter: Option<&str>,
) -> Result<Vec<HfSearchHit>, String> {
    let clean_sort = match sort.trim().to_ascii_lowercase().as_str() {
        "likes" => "likes",
        "lastmodified" | "recent" => "lastModified",
        _ => "downloads",
    };
    let clean_filter = match filter.map(|f| f.trim().to_ascii_lowercase()).as_deref() {
        Some("all") | Some("") | None => "",
        Some("mlx") => "mlx",
        Some("gguf") => "gguf",
        Some(other) => other,
    }
    .to_string();
    let clean_limit = limit.clamp(1, 30);
    let clean_query = query.trim();
    let cache_key = format!("search:{clean_filter}:{clean_sort}:{clean_limit}:{clean_query}");
    if let Some(cached) = cache.get(&cache_key).await {
        if let Ok(hits) = serde_json::from_value::<Vec<HfSearchHit>>(cached) {
            return Ok(hits);
        }
    }

    let mut url = reqwest::Url::parse(&format!("{}/api/models", base_url.trim_end_matches('/')))
        .map_err(|e| format!("Invalid HF base URL: {e}"))?;
    {
        let mut qp = url.query_pairs_mut();
        if !clean_query.is_empty() {
            qp.append_pair("search", clean_query);
        }
        if !clean_filter.is_empty() {
            qp.append_pair("filter", &clean_filter);
        }
        qp.append_pair("sort", clean_sort);
        qp.append_pair("direction", "-1");
        qp.append_pair("limit", &clean_limit.to_string());
    }

    let mut req = client
        .get(url)
        .timeout(Duration::from_secs(12))
        .header("user-agent", "cascade-llm");
    if let Some(tok) = hf_token.filter(|t| !t.trim().is_empty()) {
        req = req.bearer_auth(tok.trim());
    }

    let resp = req
        .send()
        .await
        .map_err(|e| format!("Hugging Face search failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Hugging Face API returned HTTP {}", resp.status()));
    }
    let arr = resp
        .json::<Vec<serde_json::Value>>()
        .await
        .map_err(|e| format!("Invalid Hugging Face search JSON: {e}"))?;

    let hits: Vec<HfSearchHit> = arr
        .into_iter()
        .filter_map(|v| {
            let id = v.get("id").and_then(|x| x.as_str())?.to_string();
            let downloads = v.get("downloads").and_then(|x| x.as_u64()).unwrap_or(0);
            let likes = v.get("likes").and_then(|x| x.as_u64()).unwrap_or(0);
            let last_modified = v
                .get("lastModified")
                .and_then(|x| x.as_str())
                .map(str::to_string);
            let pipeline_tag = v
                .get("pipeline_tag")
                .and_then(|x| x.as_str())
                .map(str::to_string);
            let tags = v
                .get("tags")
                .and_then(|x| x.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|t| t.as_str().map(str::to_string))
                        .take(8)
                        .collect()
                })
                .unwrap_or_default();
            Some(HfSearchHit {
                id,
                downloads,
                likes,
                last_modified,
                pipeline_tag,
                tags,
            })
        })
        .collect();

    if let Ok(val) = serde_json::to_value(&hits) {
        cache.insert(cache_key, val).await;
    }
    Ok(hits)
}

pub async fn fetch_gguf_files(
    client: &reqwest::Client,
    cache: &moka::future::Cache<String, serde_json::Value>,
    base_url: &str,
    hf_token: Option<&str>,
    repo_id: &str,
    ctx_size: u32,
    hw: &HardwareInventory,
) -> Result<HfModelDetail, String> {
    let clean_repo = validate_hf_repo(repo_id)?;
    let bare_repo = clean_repo.split(':').next().unwrap_or(&clean_repo);
    let cache_key = format!("detail:{bare_repo}");

    let raw = if let Some(cached) = cache.get(&cache_key).await {
        cached
    } else {
        let url = format!("{}/api/models/{}?blobs=true", base_url.trim_end_matches('/'), bare_repo);
        let mut req = client
            .get(&url)
            .timeout(Duration::from_secs(12))
            .header("user-agent", "cascade-llm");
        if let Some(tok) = hf_token.filter(|t| !t.trim().is_empty()) {
            req = req.bearer_auth(tok.trim());
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("Hugging Face model lookup failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("Hugging Face API returned HTTP {}", resp.status()));
        }
        let json: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| format!("Invalid Hugging Face model JSON: {e}"))?;
        cache.insert(cache_key, json.clone()).await;
        json
    };

    Ok(parse_hf_model_detail(bare_repo, &raw, ctx_size, hw))
}

pub fn parse_hf_model_detail(
    repo_id: &str,
    raw: &serde_json::Value,
    ctx_size: u32,
    hw: &HardwareInventory,
) -> HfModelDetail {
    let downloads = raw.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0);
    let likes = raw.get("likes").and_then(|v| v.as_u64()).unwrap_or(0);
    let siblings = raw
        .get("siblings")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut mmproj_size_bytes: u64 = 0;
    let mut grouped: BTreeMap<String, (String, u64, usize)> = BTreeMap::new();

    for sib in siblings {
        let Some(rfilename) = sib.get("rfilename").and_then(|v| v.as_str()) else {
            continue;
        };
        let lower = rfilename.to_ascii_lowercase();
        if !lower.ends_with(".gguf") {
            continue;
        }
        let size = sib
            .get("size")
            .and_then(|v| v.as_u64())
            .or_else(|| sib.get("lfs").and_then(|l| l.get("size")).and_then(|v| v.as_u64()))
            .unwrap_or(0);
        if lower.contains("mmproj") {
            if mmproj_size_bytes == 0 || (size > 0 && size < mmproj_size_bytes) {
                mmproj_size_bytes = size;
            }
            continue;
        }
        if is_non_standalone_artifact(&lower, size) {
            continue;
        }

        let base_name = Path::new(rfilename)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(rfilename);
        let key = SHARD_RE
            .captures(base_name)
            .and_then(|c| c.name("stem").map(|m| m.as_str().to_string()))
            .unwrap_or_else(|| base_name.to_string());

        let entry = grouped
            .entry(key.clone())
            .or_insert_with(|| (rfilename.to_string(), 0, 0));
        if base_name.contains("-00001-of-") {
            entry.0 = rfilename.to_string();
        }
        entry.1 = entry.1.saturating_add(size);
        entry.2 += 1;
    }

    let mut quants: Vec<HfQuantOption> = grouped
        .into_iter()
        .map(|(stem, (filename, size_bytes, shard_count))| {
            let quant = extract_quant(&stem).unwrap_or_else(|| stem.clone());
            let vram = estimate_vram(size_bytes, mmproj_size_bytes, ctx_size, hw);
            HfQuantOption {
                quant,
                filename,
                size_bytes,
                shard_count,
                recommended: false,
                vram,
            }
        })
        .collect();

    quants.sort_by(|a, b| a.size_bytes.cmp(&b.size_bytes));

    // Mark recommended quant: prefer Q4_K_M if it fits, else largest that fits, else smallest.
    let rec_idx = quants
        .iter()
        .position(|q| q.vram.fit == "fits" && q.quant.eq_ignore_ascii_case("Q4_K_M"))
        .or_else(|| quants.iter().rposition(|q| q.vram.fit == "fits"))
        .or_else(|| (!quants.is_empty()).then_some(0));
    if let Some(i) = rec_idx {
        quants[i].recommended = true;
    }

    if quants.is_empty() {
        let mut safetensors_count = 0usize;
        let mut total_bytes = 0u64;
        let mut first_weight = String::new();
        for sib in siblings {
            let Some(rfilename) = sib.get("rfilename").and_then(|v| v.as_str()) else {
                continue;
            };
            let lower = rfilename.to_ascii_lowercase();
            let size = sib
                .get("size")
                .and_then(|v| v.as_u64())
                .or_else(|| sib.get("lfs").and_then(|l| l.get("size")).and_then(|v| v.as_u64()))
                .unwrap_or(0);
            if lower.ends_with(".safetensors") || lower.ends_with(".npz") {
                safetensors_count += 1;
                if first_weight.is_empty() {
                    first_weight = rfilename.to_string();
                }
                total_bytes = total_bytes.saturating_add(size);
            } else if lower.ends_with(".json")
                || lower.ends_with(".model")
                || lower.ends_with(".tiktoken")
                || lower.ends_with(".py")
            {
                total_bytes = total_bytes.saturating_add(size);
            }
        }
        if safetensors_count > 0 {
            let is_mlx = raw
                .get("library_name")
                .and_then(|v| v.as_str())
                .is_some_and(|l| l.eq_ignore_ascii_case("mlx"))
                || raw
                    .get("tags")
                    .and_then(|v| v.as_array())
                    .is_some_and(|tags| tags.iter().any(|t| t.as_str() == Some("mlx")))
                || repo_id.to_ascii_lowercase().contains("mlx");
            let format = if is_mlx { "mlx" } else { "safetensors" };
            let quant_label = if is_mlx { "MLX" } else { "safetensors" }.to_string();
            let vram = estimate_vram(total_bytes, 0, ctx_size, hw);
            return HfModelDetail {
                id: repo_id.to_string(),
                downloads,
                likes,
                format: format.to_string(),
                has_mmproj: false,
                mmproj_size_bytes: 0,
                quants: vec![HfQuantOption {
                    quant: quant_label,
                    filename: first_weight,
                    size_bytes: total_bytes,
                    shard_count: safetensors_count,
                    recommended: true,
                    vram,
                }],
            };
        }
    }

    HfModelDetail {
        id: repo_id.to_string(),
        downloads,
        likes,
        format: "gguf".to_string(),
        has_mmproj: mmproj_size_bytes > 0,
        mmproj_size_bytes,
        quants,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{GpuDevice, HardwareInventory};

    fn fake_hw(vram_mb: u64, ram_mb: u64) -> HardwareInventory {
        HardwareInventory {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_brand: None,
            cpu_cores: 8,
            ram_mb,
            gpus: if vram_mb > 0 {
                vec![GpuDevice {
                    vendor: "nvidia".into(),
                    name: "GTX 860M".into(),
                    vram_mb: Some(vram_mb),
                    free_vram_mb: Some(vram_mb),
                    compute_cap: Some(5.0),
                    driver: None,
                    unified_memory: false,
                }]
            } else {
                vec![]
            },
            recommended_backend: "vulkan".into(),
            backend_reason: "test".into(),
            available_backends: vec!["vulkan".into()],
            default_ctx_size: 4096,
            detected_at: "".into(),
        }
    }

    #[test]
    fn validates_hf_repo_and_rejects_flag_injection() {
        assert!(validate_hf_repo("Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M").is_ok());
        assert!(validate_hf_repo("-malicious/repo").is_err());
        assert!(validate_hf_repo("owner/../secret").is_err());
        assert!(validate_hf_repo("singleword").is_err());
    }

    #[test]
    fn scans_local_dirs_pairs_mmproj_filters_mtp_and_groups_shards() {
        let dir = std::env::temp_dir().join(format!("cascade_hf_scan_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sub = dir.join("Ornith");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("Ornith-1.5-9B-Q4_K_M.gguf"), vec![0u8; 4096]).unwrap();
        std::fs::write(sub.join("mmproj-Ornith-1.5-9B-BF16.gguf"), vec![0u8; 512]).unwrap();
        std::fs::write(sub.join("mtp-Ornith-1.5-9B.gguf"), vec![0u8; 256]).unwrap();
        std::fs::write(sub.join("ornith-projection-Q4_K_M.gguf"), vec![0u8; 256]).unwrap();
        std::fs::write(sub.join("BigModel-Q4_K_M-00001-of-00002.gguf"), vec![0u8; 1000]).unwrap();
        std::fs::write(sub.join("BigModel-Q4_K_M-00002-of-00002.gguf"), vec![0u8; 2000]).unwrap();

        let small_dir = dir.join("Qwen3");
        std::fs::create_dir_all(&small_dir).unwrap();
        std::fs::write(small_dir.join("Qwen3-0.6B-128k-Q4_0.gguf"), vec![0u8; 1024]).unwrap();

        let hw = fake_hw(2048, 16384);
        let models = scan_local_gguf_dirs(std::slice::from_ref(&dir), 4096, &hw);
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(models.len(), 3);
        let qwen = models.iter().find(|m| m.name.contains("Qwen3-0.6B")).unwrap();
        assert_eq!(qwen.quant.as_deref(), Some("Q4_0"));
        assert_eq!(qwen.suggested_role, "auxiliary");
        assert_eq!(qwen.vram.fit, "fits");

        let ornith = models.iter().find(|m| m.name.contains("Ornith-1.5-9B")).unwrap();
        assert!(ornith.mmproj_path.as_deref().unwrap().contains("mmproj"));
        assert_eq!(ornith.mmproj_size_bytes, 512);

        let sharded = models.iter().find(|m| m.name.contains("BigModel")).unwrap();
        assert_eq!(sharded.shard_count, 2);
        assert_eq!(sharded.size_bytes, 3000);
        assert!(sharded.path.contains("00001-of-00002"));
    }

    #[tokio::test]
    async fn parses_and_caches_mocked_hf_search_and_detail() {
        use axum::{routing::get, Json, Router};
        let app = Router::new()
            .route(
                "/api/models",
                get(|| async {
                    Json(serde_json::json!([{
                        "id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
                        "downloads": 12345,
                        "likes": 99,
                        "tags": ["gguf", "qwen2"]
                    }]))
                }),
            )
            .route(
                "/api/models/Qwen/Qwen2.5-1.5B-Instruct-GGUF",
                get(|| async {
                    Json(serde_json::json!({
                        "downloads": 12345,
                        "likes": 99,
                        "siblings": [
                            {"rfilename": "qwen2.5-1.5b-instruct-q4_k_m.gguf", "size": 990000000u64},
                            {"rfilename": "qwen2.5-1.5b-instruct-q8_0.gguf", "size": 1900000000u64},
                            {"rfilename": "mmproj-f16.gguf", "size": 200000000u64}
                        ]
                    }))
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = reqwest::Client::new();
        let cache = moka::future::Cache::builder().max_capacity(32).build();
        let base = format!("http://{addr}");
        let hits = search_gguf_models(&client, &cache, &base, None, "qwen", "downloads", 10)
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "Qwen/Qwen2.5-1.5B-Instruct-GGUF");

        let hw = fake_hw(2048, 16384);
        let detail = fetch_gguf_files(
            &client,
            &cache,
            &base,
            None,
            "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            4096,
            &hw,
        )
        .await
        .unwrap();
        assert!(detail.has_mmproj);
        assert_eq!(detail.quants.len(), 2);
        let q4 = detail.quants.iter().find(|q| q.quant == "Q4_K_M").unwrap();
        assert_eq!(q4.vram.fit, "fits");
        assert!(q4.recommended);
        let q8 = detail.quants.iter().find(|q| q.quant == "Q8_0").unwrap();
        assert_eq!(q8.vram.fit, "partial");
    }

    #[tokio::test]
    async fn parses_mlx_hf_search_and_safetensors_detail() {
        use axum::{extract::Query, routing::get, Json, Router};
        use std::collections::HashMap;
        let app = Router::new()
            .route(
                "/api/models",
                get(|Query(q): Query<HashMap<String, String>>| async move {
                    assert_eq!(q.get("filter").map(String::as_str), Some("mlx"));
                    Json(serde_json::json!([{
                        "id": "balllvin/LFM3-VL-2B-NVFP4-MLX",
                        "downloads": 4,
                        "likes": 0,
                        "tags": ["mlx", "safetensors"]
                    }]))
                }),
            )
            .route(
                "/api/models/balllvin/LFM3-VL-2B-NVFP4-MLX",
                get(|| async {
                    Json(serde_json::json!({
                        "downloads": 4,
                        "likes": 0,
                        "library_name": "mlx",
                        "tags": ["mlx", "safetensors"],
                        "siblings": [
                            {"rfilename": "model.safetensors", "size": 1200000000u64},
                            {"rfilename": "config.json", "size": 4096u64}
                        ]
                    }))
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let client = reqwest::Client::new();
        let cache = moka::future::Cache::builder().max_capacity(32).build();
        let base = format!("http://{addr}");
        let hits = search_hf_models(&client, &cache, &base, None, "LFM3", "downloads", 10, Some("mlx"))
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "balllvin/LFM3-VL-2B-NVFP4-MLX");

        let hw = fake_hw(16384, 32768);
        let detail = fetch_gguf_files(
            &client,
            &cache,
            &base,
            None,
            "balllvin/LFM3-VL-2B-NVFP4-MLX",
            4096,
            &hw,
        )
        .await
        .unwrap();
        assert_eq!(detail.format, "mlx");
        assert_eq!(detail.quants.len(), 1);
        assert_eq!(detail.quants[0].quant, "MLX");
        assert_eq!(detail.quants[0].size_bytes, 1200004096);
    }
}
