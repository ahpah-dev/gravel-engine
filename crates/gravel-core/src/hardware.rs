use serde::{Deserialize, Serialize};

/// Known NVIDIA Blackwell (and fallback Ada/Hopper) GPU hardware profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuProfile {
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub sm_count: i32,
    pub l2_cache_bytes: u64,
    pub mem_bandwidth_gbps: f64,
    pub pcie_h2d_gbps: f64,
    pub native_nvfp4: bool,
    pub native_fp8: bool,
    pub is_blackwell: bool,
}

impl GpuProfile {
    pub fn sm_arch(&self) -> String {
        format!("sm_{}{}", self.compute_major, self.compute_minor)
    }

    /// Estimate realistic GDDR7 / HBM memory bandwidth for known Blackwell SKUs when driver
    /// attributes are unavailable or conservative.
    pub fn estimate_bandwidth_gbps(name: &str, bus_width_bits: i32, mem_clock_khz: i32) -> f64 {
        let lower = name.to_lowercase();
        if lower.contains("5090") {
            return 1792.0;
        }
        if lower.contains("5080") {
            return 960.0;
        }
        if lower.contains("5070 ti") {
            return 896.0;
        }
        if lower.contains("5070") {
            return 672.0;
        }
        if lower.contains("5060 ti") || lower.contains("5060") {
            return 448.0;
        }
        if lower.contains("pro 6000") || lower.contains("b200") || lower.contains("gb200") {
            return 1800.0;
        }
        if bus_width_bits > 0 && mem_clock_khz > 0 {
            // DDR effective factor = 2
            (bus_width_bits as f64 / 8.0) * (mem_clock_khz as f64 * 2.0) / 1e6
        } else {
            500.0
        }
    }

    /// Synthetic profile for offline planning (`gravel plan --gpu rtx5070`).
    pub fn preset(name: &str) -> Option<Self> {
        let key = name.to_lowercase().replace([' ', '-', '_'], "");
        match key.as_str() {
            "rtx5070" | "5070" => Some(Self {
                name: "NVIDIA GeForce RTX 5070".into(),
                compute_major: 12,
                compute_minor: 0,
                vram_bytes: 12 * 1024 * 1024 * 1024,
                free_vram_bytes: 11 * 1024 * 1024 * 1024,
                sm_count: 48,
                l2_cache_bytes: 48 * 1024 * 1024,
                mem_bandwidth_gbps: 672.0,
                pcie_h2d_gbps: 26.0,
                native_nvfp4: true,
                native_fp8: true,
                is_blackwell: true,
            }),
            "rtx5070ti" | "5070ti" => Some(Self {
                name: "NVIDIA GeForce RTX 5070 Ti".into(),
                compute_major: 12,
                compute_minor: 0,
                vram_bytes: 16 * 1024 * 1024 * 1024,
                free_vram_bytes: 15 * 1024 * 1024 * 1024,
                sm_count: 70,
                l2_cache_bytes: 48 * 1024 * 1024,
                mem_bandwidth_gbps: 896.0,
                pcie_h2d_gbps: 28.0,
                native_nvfp4: true,
                native_fp8: true,
                is_blackwell: true,
            }),
            "rtx5080" | "5080" => Some(Self {
                name: "NVIDIA GeForce RTX 5080".into(),
                compute_major: 12,
                compute_minor: 0,
                vram_bytes: 16 * 1024 * 1024 * 1024,
                free_vram_bytes: 15 * 1024 * 1024 * 1024,
                sm_count: 84,
                l2_cache_bytes: 64 * 1024 * 1024,
                mem_bandwidth_gbps: 960.0,
                pcie_h2d_gbps: 32.0,
                native_nvfp4: true,
                native_fp8: true,
                is_blackwell: true,
            }),
            "rtx5090" | "5090" => Some(Self {
                name: "NVIDIA GeForce RTX 5090".into(),
                compute_major: 12,
                compute_minor: 0,
                vram_bytes: 32 * 1024 * 1024 * 1024,
                free_vram_bytes: 30 * 1024 * 1024 * 1024,
                sm_count: 170,
                l2_cache_bytes: 96 * 1024 * 1024,
                mem_bandwidth_gbps: 1792.0,
                pcie_h2d_gbps: 48.0,
                native_nvfp4: true,
                native_fp8: true,
                is_blackwell: true,
            }),
            "rtx5060ti" | "5060ti" => Some(Self {
                name: "NVIDIA GeForce RTX 5060 Ti 16GB".into(),
                compute_major: 12,
                compute_minor: 0,
                vram_bytes: 16 * 1024 * 1024 * 1024,
                free_vram_bytes: 15 * 1024 * 1024 * 1024,
                sm_count: 36,
                l2_cache_bytes: 32 * 1024 * 1024,
                mem_bandwidth_gbps: 448.0,
                pcie_h2d_gbps: 24.0,
                native_nvfp4: true,
                native_fp8: true,
                is_blackwell: true,
            }),
            _ => None,
        }
    }
}

/// Host hardware snapshot (System RAM, CPU threads, NVMe speed assumption).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostHardware {
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub logical_cpus: usize,
    pub nvme_read_gbps: f64,
}

impl HostHardware {
    pub fn detect() -> Self {
        let (total_ram_bytes, available_ram_bytes) = detect_system_memory();
        let logical_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        Self {
            total_ram_bytes,
            available_ram_bytes,
            logical_cpus,
            nvme_read_gbps: 5.5, // Typical Gen4 NVMe random-block throughput
        }
    }

    /// Gravel's signature **Low-RAM Hard Cap** policy:
    /// Never let model buffers or OS page cache starve a 16 GB desktop machine.
    pub fn recommended_ram_cap_bytes(&self) -> u64 {
        let gib = 1024u64 * 1024 * 1024;
        if self.total_ram_bytes <= 18 * gib {
            // 16 GB system -> cap Gravel's pinned RAM staging + warm buffer to 2.0 GiB
            2 * gib
        } else if self.total_ram_bytes <= 36 * gib {
            // 32 GB system -> cap to 4.0 GiB
            4 * gib
        } else {
            // 64+ GB workstation -> cap to 8.0 GiB (still lean, zero page-cache thrash)
            8 * gib
        }
    }
}

#[cfg(windows)]
fn detect_system_memory() -> (u64, u64) {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok != 0 && status.ull_total_phys > 0 {
        (status.ull_total_phys, status.ull_avail_phys)
    } else {
        (16 * 1024 * 1024 * 1024, 8 * 1024 * 1024 * 1024)
    }
}

#[cfg(not(windows))]
fn detect_system_memory() -> (u64, u64) {
    if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
        let mut total = 0u64;
        let mut avail = 0u64;
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                    total = kb * 1024;
                }
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                    avail = kb * 1024;
                }
            }
        }
        if total > 0 {
            return (total, if avail > 0 { avail } else { total / 2 });
        }
    }
    (16 * 1024 * 1024 * 1024, 8 * 1024 * 1024 * 1024)
}
