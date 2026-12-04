//! Host hardware inventory and `llama.cpp` backend recommendation.
//!
//! Probes CPU, RAM, and GPU accelerators (NVIDIA, AMD, Intel, Apple Silicon)
//! using short-timeout OS queries and selects the safest fast backend
//! (`cuda`, `vulkan`, `metal`, `rocm`, `sycl`, or `cpu`).

use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuDevice {
    pub vendor: String,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_mb: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub free_vram_mb: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute_cap: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver: Option<String>,
    pub unified_memory: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HardwareInventory {
    pub os: String,
    pub arch: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_brand: Option<String>,
    pub cpu_cores: usize,
    pub ram_mb: u64,
    pub gpus: Vec<GpuDevice>,
    pub recommended_backend: String,
    pub backend_reason: String,
    pub available_backends: Vec<String>,
    pub default_ctx_size: u32,
    pub detected_at: String,
}

impl HardwareInventory {
    pub fn usable_vram_mb(&self) -> u64 {
        let gpu_max = self
            .gpus
            .iter()
            .filter_map(|g| g.vram_mb.or(g.free_vram_mb))
            .max()
            .unwrap_or(0);
        if gpu_max > 0 {
            return gpu_max;
        }
        if self.os == "macos" && self.arch == "aarch64" {
            return (self.ram_mb * 3) / 4;
        }
        0
    }

    pub fn free_vram_mb(&self) -> u64 {
        let gpu_free = self
            .gpus
            .iter()
            .filter_map(|g| g.free_vram_mb.or(g.vram_mb))
            .max()
            .unwrap_or(0);
        if gpu_free > 0 {
            return gpu_free;
        }
        self.usable_vram_mb()
    }
}

pub fn recommended_default_ctx(usable_vram_mb: u64) -> u32 {
    if usable_vram_mb == 0 || usable_vram_mb <= 4096 {
        4096
    } else if usable_vram_mb <= 12288 {
        8192
    } else {
        16384
    }
}

pub fn find_in_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    #[cfg(windows)]
    let candidates = if !name.to_ascii_lowercase().ends_with(".exe") {
        vec![format!("{name}.exe"), name.to_string()]
    } else {
        vec![name.to_string()]
    };
    #[cfg(not(windows))]
    let candidates = vec![name.to_string()];
    for dir in std::env::split_paths(&path_var) {
        for cand in &candidates {
            let p = dir.join(cand);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Parses `nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,compute_cap --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi_csv(stdout: &str) -> Vec<GpuDevice> {
    let mut gpus = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.is_empty() || cols[0].is_empty() {
            continue;
        }
        let parse_mb = |idx: usize| -> Option<u64> {
            cols.get(idx)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| *v > 0.0)
                .map(|v| v.round() as u64)
        };
        let driver = cols
            .get(3)
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("N/A") && !s.contains("Not Supported"));
        let compute_cap = cols.get(4).and_then(|s| s.parse::<f32>().ok());
        gpus.push(GpuDevice {
            vendor: "nvidia".to_string(),
            name: cols[0].to_string(),
            vram_mb: parse_mb(1),
            free_vram_mb: parse_mb(2),
            compute_cap,
            driver,
            unified_memory: false,
        });
    }
    gpus
}

/// Parses `vulkaninfo --summary` device entries (`vendorID` + `deviceName`).
pub fn parse_vulkaninfo_devices(stdout: &str) -> Vec<GpuDevice> {
    let mut devices = Vec::new();
    let mut cur_vendor: Option<String> = None;
    let mut cur_name: Option<String> = None;
    let mut cur_type: Option<String> = None;

    let flush = |vendor: &mut Option<String>,
                 name: &mut Option<String>,
                 dev_type: &mut Option<String>,
                 out: &mut Vec<GpuDevice>| {
        if let Some(n) = name.take() {
            let v = vendor.take().unwrap_or_else(|| infer_vendor(&n));
            let dt = dev_type.take().unwrap_or_default();
            let is_cpu = dt.contains("CPU") || n.to_ascii_lowercase().contains("llvmpipe");
            if !is_cpu && !out.iter().any(|g| g.name == n) {
                out.push(GpuDevice {
                    vendor: v,
                    name: n,
                    vram_mb: None,
                    free_vram_mb: None,
                    compute_cap: None,
                    driver: None,
                    unified_memory: dt.contains("INTEGRATED"),
                });
            }
        } else {
            *vendor = None;
            *dev_type = None;
        }
    };

    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("GPU") && trimmed.ends_with(':') {
            flush(&mut cur_vendor, &mut cur_name, &mut cur_type, &mut devices);
            continue;
        }
        if let Some((_, val)) = trimmed.split_once('=') {
            let key = trimmed.split('=').next().unwrap_or("").trim();
            let val = val.trim();
            match key {
                "vendorID" => {
                    let lower = val.to_ascii_lowercase();
                    cur_vendor = Some(match lower.as_str() {
                        "0x10de" => "nvidia".to_string(),
                        "0x1002" => "amd".to_string(),
                        "0x8086" => "intel".to_string(),
                        "0x106b" => "apple".to_string(),
                        _ => "other".to_string(),
                    });
                }
                "deviceType" => cur_type = Some(val.to_string()),
                "deviceName" => cur_name = Some(val.to_string()),
                _ => {}
            }
        }
    }
    flush(&mut cur_vendor, &mut cur_name, &mut cur_type, &mut devices);
    devices
}

fn infer_vendor(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    if lower.contains("nvidia") || lower.contains("geforce") || lower.contains("quadro") || lower.contains("rtx") || lower.contains("gtx") {
        "nvidia".to_string()
    } else if lower.contains("amd") || lower.contains("radeon") {
        "amd".to_string()
    } else if lower.contains("intel") || lower.contains("arc") || lower.contains("iris") || lower.contains("uhd") {
        "intel".to_string()
    } else if lower.contains("apple") {
        "apple".to_string()
    } else {
        "other".to_string()
    }
}

/// Parses JSON array/object returned by PowerShell `Get-CimInstance Win32_VideoController`.
pub fn parse_windows_video_controllers_json(stdout: &str) -> Vec<GpuDevice> {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(stdout.trim()) else {
        return Vec::new();
    };
    let items: Vec<&serde_json::Value> = match &val {
        serde_json::Value::Array(arr) => arr.iter().collect(),
        obj @ serde_json::Value::Object(_) => vec![obj],
        _ => Vec::new(),
    };
    let mut out = Vec::new();
    for item in items {
        let Some(name) = item.get("Name").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if lower.contains("microsoft basic display") || lower.contains("remote desktop") {
            continue;
        }
        let vram_mb = item
            .get("AdapterRAM")
            .and_then(|v| v.as_u64())
            .filter(|b| *b > 0)
            .map(|b| b / (1024 * 1024));
        out.push(GpuDevice {
            vendor: infer_vendor(name),
            name: name.to_string(),
            vram_mb,
            free_vram_mb: vram_mb,
            compute_cap: None,
            driver: None,
            unified_memory: false,
        });
    }
    out
}

pub fn choose_backend(
    os: &str,
    arch: &str,
    gpus: &[GpuDevice],
    has_vulkan: bool,
    has_rocm: bool,
    has_sycl: bool,
) -> (String, String, Vec<String>) {
    if os == "macos" && arch == "aarch64" {
        return (
            "metal".to_string(),
            "Apple Silicon unified memory detected (Metal)".to_string(),
            vec!["metal".to_string(), "cpu".to_string()],
        );
    }

    if let Some(nv) = gpus.iter().find(|g| g.vendor == "nvidia") {
        let available = vec!["vulkan".to_string(), "cuda".to_string(), "cpu".to_string()];
        if let Some(cc) = nv.compute_cap {
            if cc < 7.5 {
                let mut avail = available;
                // Keep vulkan first as recommended for legacy cards.
                let reason = format!(
                    "NVIDIA {} (CC {:.1}) is below prebuilt CUDA minimum (7.5); Vulkan selected",
                    nv.name, cc
                );
                if !has_vulkan {
                    return (
                        "vulkan".to_string(),
                        format!("{reason} (install Vulkan ICD drivers if unavailable)"),
                        avail,
                    );
                }
                avail.retain(|b| b != "cuda");
                avail.push("cuda".to_string());
                return ("vulkan".to_string(), reason, avail);
            }
            return (
                "cuda".to_string(),
                format!("NVIDIA {} (CC {:.1}) supports prebuilt CUDA", nv.name, cc),
                vec!["cuda".to_string(), "vulkan".to_string(), "cpu".to_string()],
            );
        }
        return (
            "cuda".to_string(),
            format!("NVIDIA {} detected (CUDA)", nv.name),
            vec!["cuda".to_string(), "vulkan".to_string(), "cpu".to_string()],
        );
    }

    if let Some(amd) = gpus.iter().find(|g| g.vendor == "amd") {
        let reason = if has_rocm {
            format!("AMD {} detected — Vulkan default (ROCm also available)", amd.name)
        } else {
            format!("AMD {} detected — Vulkan selected for cross-GPU compatibility", amd.name)
        };
        return (
            "vulkan".to_string(),
            reason,
            vec!["vulkan".to_string(), "rocm".to_string(), "cpu".to_string()],
        );
    }

    if let Some(intel) = gpus.iter().find(|g| g.vendor == "intel") {
        let reason = if has_sycl {
            format!("Intel {} detected — Vulkan default (SYCL also available)", intel.name)
        } else {
            format!("Intel {} detected — Vulkan selected", intel.name)
        };
        return (
            "vulkan".to_string(),
            reason,
            vec!["vulkan".to_string(), "sycl".to_string(), "cpu".to_string()],
        );
    }

    if !gpus.is_empty() && has_vulkan {
        return (
            "vulkan".to_string(),
            format!("GPU {} detected — Vulkan selected", gpus[0].name),
            vec!["vulkan".to_string(), "cpu".to_string()],
        );
    }

    (
        "cpu".to_string(),
        "No supported discrete/integrated GPU detected — using CPU".to_string(),
        vec!["cpu".to_string(), "vulkan".to_string()],
    )
}

async fn run_probe(program: &str, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    let out = tokio::time::timeout(Duration::from_secs(3), cmd.output())
        .await
        .ok()?
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).to_string())
}

fn read_linux_ram_mb() -> u64 {
    let Ok(raw) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            return kb / 1024;
        }
    }
    0
}

fn read_linux_cpu_brand() -> Option<String> {
    let raw = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    for line in raw.lines() {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim() == "model name" {
                let brand = v.trim();
                if !brand.is_empty() {
                    return Some(brand.to_string());
                }
            }
        }
    }
    None
}

fn read_linux_drm_vendors() -> Vec<String> {
    let mut vendors = Vec::new();
    let Ok(entries) = std::fs::read_dir(Path::new("/sys/class/drm")) else {
        return vendors;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let vendor_path = entry.path().join("device/vendor");
        if let Ok(raw) = std::fs::read_to_string(vendor_path) {
            let v = match raw.trim().to_ascii_lowercase().as_str() {
                "0x10de" => "nvidia",
                "0x1002" => "amd",
                "0x8086" => "intel",
                _ => continue,
            };
            if !vendors.iter().any(|x| x == v) {
                vendors.push(v.to_string());
            }
        }
    }
    vendors
}

fn push_unique_gpu(gpus: &mut Vec<GpuDevice>, dev: GpuDevice) {
    let dup = gpus.iter().any(|g| g.vendor == dev.vendor && g.name == dev.name);
    let redundant_nv = dev.vendor == "nvidia" && gpus.iter().any(|g| g.vendor == "nvidia");
    if !(dup || redundant_nv) {
        gpus.push(dev);
    }
}

pub async fn detect_hardware() -> HardwareInventory {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let mut cpu_brand: Option<String> = None;
    let mut ram_mb: u64 = 0;
    let mut gpus: Vec<GpuDevice> = Vec::new();

    let has_rocm = find_in_path("rocm-smi").is_some() || find_in_path("amd-smi").is_some();
    let has_sycl = find_in_path("sycl-ls").is_some();
    let mut has_vulkan = find_in_path("vulkaninfo").is_some();

    if os == "linux" {
        ram_mb = read_linux_ram_mb();
        cpu_brand = read_linux_cpu_brand();

        if let Some(nv_out) = run_probe(
            "nvidia-smi",
            &[
                "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ],
        )
        .await
        {
            gpus.extend(parse_nvidia_smi_csv(&nv_out));
        }

        if let Some(vk_out) = run_probe("vulkaninfo", &["--summary"]).await {
            has_vulkan = true;
            for dev in parse_vulkaninfo_devices(&vk_out) {
                push_unique_gpu(&mut gpus, dev);
            }
        }

        for vendor in read_linux_drm_vendors() {
            if !gpus.iter().any(|g| g.vendor == vendor) {
                gpus.push(GpuDevice {
                    vendor: vendor.clone(),
                    name: format!("{} GPU (DRM)", vendor.to_uppercase()),
                    vram_mb: None,
                    free_vram_mb: None,
                    compute_cap: None,
                    driver: None,
                    unified_memory: vendor == "intel",
                });
            }
        }
    } else if os == "macos" {
        if let Some(mem_raw) = run_probe("sysctl", &["-n", "hw.memsize"]).await {
            if let Ok(bytes) = mem_raw.trim().parse::<u64>() {
                ram_mb = bytes / (1024 * 1024);
            }
        }
        cpu_brand = run_probe("sysctl", &["-n", "machdep.cpu.brand_string"])
            .await
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        if arch == "aarch64" {
            let unified_mb = (ram_mb * 3) / 4;
            gpus.push(GpuDevice {
                vendor: "apple".to_string(),
                name: cpu_brand
                    .clone()
                    .unwrap_or_else(|| "Apple Silicon GPU".to_string()),
                vram_mb: (unified_mb > 0).then_some(unified_mb),
                free_vram_mb: (unified_mb > 0).then_some(unified_mb),
                compute_cap: None,
                driver: Some("Metal".to_string()),
                unified_memory: true,
            });
        }
    } else if os == "windows" {
        if let Some(ram_raw) = run_probe(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ],
        )
        .await
        {
            if let Ok(bytes) = ram_raw.trim().parse::<u64>() {
                ram_mb = bytes / (1024 * 1024);
            }
        }
        if let Some(nv_out) = run_probe(
            "nvidia-smi",
            &[
                "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ],
        )
        .await
        {
            gpus.extend(parse_nvidia_smi_csv(&nv_out));
        }
        if let Some(ps_gpus) = run_probe(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json",
            ],
        )
        .await
        {
            for dev in parse_windows_video_controllers_json(&ps_gpus) {
                push_unique_gpu(&mut gpus, dev);
            }
        }
        if let Some(vk_out) = run_probe("vulkaninfo", &["--summary"]).await {
            has_vulkan = true;
            for dev in parse_vulkaninfo_devices(&vk_out) {
                if !gpus.iter().any(|g| g.vendor == dev.vendor) {
                    gpus.push(dev);
                }
            }
        }
    }

    let (recommended_backend, backend_reason, available_backends) =
        choose_backend(&os, &arch, &gpus, has_vulkan, has_rocm, has_sycl);

    let mut inv = HardwareInventory {
        os,
        arch,
        cpu_brand,
        cpu_cores,
        ram_mb,
        gpus,
        recommended_backend,
        backend_reason,
        available_backends,
        default_ctx_size: 4096,
        detected_at: Utc::now().to_rfc3339(),
    };
    inv.default_ctx_size = recommended_default_ctx(inv.usable_vram_mb());
    inv
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gtx_860m_maxwell_selects_vulkan_and_4096_ctx() {
        let gpus = parse_nvidia_smi_csv("GeForce GTX 860M, 2048, 1980, 535.183.01, 5.0\n");
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].vram_mb, Some(2048));
        assert_eq!(gpus[0].compute_cap, Some(5.0));

        let (backend, reason, _) = choose_backend("linux", "x86_64", &gpus, true, false, false);
        assert_eq!(backend, "vulkan");
        assert!(reason.contains("5.0") && reason.contains("7.5"));
        assert_eq!(recommended_default_ctx(gpus[0].vram_mb.unwrap()), 4096);
    }

    #[test]
    fn rtx_4090_selects_cuda_and_16384_ctx() {
        let gpus = parse_nvidia_smi_csv("NVIDIA GeForce RTX 4090, 24564, 24000, 560.35, 8.9");
        let (backend, _, _) = choose_backend("linux", "x86_64", &gpus, true, false, false);
        assert_eq!(backend, "cuda");
        assert_eq!(recommended_default_ctx(gpus[0].vram_mb.unwrap()), 16384);
    }

    #[test]
    fn macos_arm64_selects_metal() {
        let inv = HardwareInventory {
            os: "macos".into(),
            arch: "aarch64".into(),
            cpu_brand: Some("Apple M3 Max".into()),
            cpu_cores: 16,
            ram_mb: 65536,
            gpus: vec![],
            recommended_backend: "metal".into(),
            backend_reason: "".into(),
            available_backends: vec![],
            default_ctx_size: 16384,
            detected_at: "".into(),
        };
        assert_eq!(inv.usable_vram_mb(), 49152);
        let (backend, _, _) = choose_backend("macos", "aarch64", &[], false, false, false);
        assert_eq!(backend, "metal");
    }

    #[test]
    fn amd_and_intel_vulkan_detection_and_cpu_fallback() {
        let vk = r#"
GPU0:
        vendorID = 0x1002
        deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
        deviceName = AMD Radeon RX 7900 XTX
GPU1:
        vendorID = 0x10005
        deviceType = PHYSICAL_DEVICE_TYPE_CPU
        deviceName = llvmpipe (LLVM 17.0.6, 256 bits)
"#;
        let devs = parse_vulkaninfo_devices(vk);
        assert_eq!(devs.len(), 1);
        assert_eq!(devs[0].vendor, "amd");
        let (b_amd, _, _) = choose_backend("linux", "x86_64", &devs, true, false, false);
        assert_eq!(b_amd, "vulkan");

        let intel = parse_windows_video_controllers_json(
            r#"{"Name":"Intel(R) Arc(TM) A770 Graphics","AdapterRAM":4293918720}"#,
        );
        assert_eq!(intel.len(), 1);
        assert_eq!(intel[0].vendor, "intel");
        let (b_intel, _, _) = choose_backend("windows", "x86_64", &intel, true, false, true);
        assert_eq!(b_intel, "vulkan");

        let (b_cpu, _, _) = choose_backend("linux", "x86_64", &[], false, false, false);
        assert_eq!(b_cpu, "cpu");
    }
}
