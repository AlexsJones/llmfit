use std::collections::BTreeMap;
use sysinfo::System;

/// The acceleration backend for inference speed estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum GpuBackend {
    Cuda,
    Metal,
    Rocm,
    Vulkan, // AMD/other GPUs without ROCm (e.g. Windows AMD, older AMD)
    Sycl,   // Intel oneAPI
    CpuArm,
    CpuX86,
    Ascend,
    Hailo, // Hailo Technologies NPUs (e.g. the Raspberry Pi AI HAT+ / AI HAT+ 2)
}

impl GpuBackend {
    pub fn label(&self) -> &'static str {
        match self {
            GpuBackend::Cuda => "CUDA",
            GpuBackend::Metal => "Metal",
            GpuBackend::Rocm => "ROCm",
            GpuBackend::Vulkan => "Vulkan",
            GpuBackend::Sycl => "SYCL",
            GpuBackend::CpuArm => "CPU (ARM)",
            GpuBackend::CpuX86 => "CPU (x86)",
            GpuBackend::Ascend => "NPU (Ascend)",
            GpuBackend::Hailo => "NPU (Hailo)",
        }
    }
}

/// Information about a single detected GPU.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GpuInfo {
    pub name: String,
    pub vram_gb: Option<f64>,
    pub backend: GpuBackend,
    pub count: u32, // >1 for same-model multi-GPU (e.g. 2x RTX 4090)
    pub unified_memory: bool,
    /// VRAM free right now, summed over the `count` cards of this model.
    /// From `nvidia-smi memory.free` or amdgpu's `mem_info_vram_used`; `None`
    /// when the backend does not report it (Metal, Intel, Windows, name-based
    /// fallbacks) or for unified-memory GPUs, whose pool is system RAM.
    pub free_vram_gb: Option<f64>,
    /// Per-card free VRAM behind `free_vram_gb`, so a per-card cap can still
    /// be applied after grouping. Empty when not every card reported it.
    #[serde(skip)]
    pub free_vram_per_card_gb: Vec<f64>,
    /// PCIe link of each of the `count` cards, from `nvidia-smi` or from sysfs
    /// (AMD, discrete Intel). Empty when it was not detected.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pcie_links: Vec<PcieLink>,
}

/// A GPU's PCIe link: what it negotiated and the most the card supports.
/// Each field is `None` when the driver does not report it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct PcieLink {
    /// The card's `nvidia-smi` index, for `nvidia-smi -i`; absent for sysfs readings.
    pub index: Option<u32>,
    pub generation: Option<u8>,
    pub width: Option<u8>,
    pub max_generation: Option<u8>,
    pub max_width: Option<u8>,
}

impl PcieLink {
    /// Fewer lanes than the card supports. The generation is left out:
    /// GPUs drop it at idle to save power, so it is only a hint.
    pub fn is_narrowed(&self) -> bool {
        matches!((self.width, self.max_width), (Some(w), Some(max)) if w < max)
    }
}

impl std::fmt::Display for PcieLink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let part = |generation: Option<u8>, width: Option<u8>| {
            let generation = generation.map_or("Gen?".to_string(), |g| format!("Gen{g}"));
            let width = width.map_or("x?".to_string(), |w| format!("x{w}"));
            format!("{generation} {width}")
        };
        write!(
            f,
            "{} (max {})",
            part(self.generation, self.width),
            part(self.max_generation, self.max_width)
        )
    }
}

/// One AMD card as read from `/sys/class/drm/cardN/device`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AmdSysfsCard {
    pub name: String,
    /// `mem_info_vram_total`, `None` when unreadable.
    pub vram_gb: Option<f64>,
    /// `mem_info_vram_total - mem_info_vram_used`, `None` when either is
    /// unreadable.
    pub free_vram_gb: Option<f64>,
    /// `mem_info_gtt_total`, the system RAM amdgpu lets the GPU map, `None`
    /// when unreadable.
    pub gtt_gb: Option<f64>,
    /// PCIe lane widths of the card's slot from sysfs (see
    /// `SystemSpecs::sysfs_pcie_link`), `None` when either width is missing,
    /// malformed, zero, or outside the positive `u8` range.
    pub pcie_link: Option<PcieLink>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SystemSpecs {
    pub total_ram_gb: f64,
    pub available_ram_gb: f64,
    pub total_cpu_cores: usize,
    pub cpu_name: String,
    pub has_gpu: bool,
    pub gpu_vram_gb: Option<f64>,
    /// Total VRAM across all same-model GPUs (e.g., 48GB for 2x RTX 3090).
    /// For multi-GPU inference backends (llama.cpp, vLLM), models can be split
    /// across cards, so we use total VRAM for fit scoring.
    pub total_gpu_vram_gb: Option<f64>,
    /// On Apple Silicon (unified memory), how much of the shared pool the GPU
    /// may actually wire — from Metal's `recommendedMaxWorkingSetSize`. macOS
    /// caps this well below total RAM. Distinct from `gpu_vram_gb`, which for
    /// unified memory reports the *total* pool.
    ///
    /// On discrete GPUs, the VRAM free right now pooled across every card
    /// with a capacity reading (`GpuInfo::free_vram_gb`), the counterpart of
    /// `available_ram_gb`. `None` when any such card does not report it, and
    /// after a hardware override, since simulated hardware has nothing
    /// resident on it. Visibility-only devices (Hailo NPUs) are pooled out,
    /// as they are out of the capacity total.
    pub gpu_available_gb: Option<f64>,
    pub gpu_name: Option<String>,
    pub gpu_count: u32,
    pub unified_memory: bool,
    pub backend: GpuBackend,
    /// All detected GPUs (may span different vendors/backends).
    pub gpus: Vec<GpuInfo>,
    /// True when running in multi-node cluster mode (e.g. DGX Spark cluster).
    pub cluster_mode: bool,
    /// Number of nodes in the cluster (0 or 1 = single machine).
    pub cluster_node_count: u32,
    /// Cluster mode: GPUs on each node that has any, in config order.
    /// CPU-only nodes (such as a Ray head) are left out, since they cannot
    /// hold a pipeline stage. Empty outside cluster mode.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cluster_node_gpu_counts: Vec<u32>,
}

impl SystemSpecs {
    /// Cluster mode: the fewest GPUs on any GPU node. A tensor-parallel
    /// group that must stay inside one node can be at most this wide. Nodes
    /// with different GPU counts use the minimum, a safe underestimate.
    /// `None` outside cluster mode or when no node reports GPUs.
    pub fn cluster_min_gpus_per_node(&self) -> Option<u32> {
        self.cluster_node_gpu_counts
            .iter()
            .copied()
            .filter(|&n| n > 0)
            .min()
    }

    /// VRAM a GPU run path should be graded against.
    ///
    /// Discrete GPUs grade against what is free right now when it is known,
    /// matching the CPU paths' use of `available_ram_gb`, and against total
    /// capacity otherwise. Unified memory keeps the total pool: there
    /// `gpu_available_gb` is Metal's wiring cap, not a free-memory reading.
    pub fn gpu_fit_pool_gb(&self) -> f64 {
        let total = self.total_gpu_vram_gb.or(self.gpu_vram_gb).unwrap_or(0.0);
        match self.gpu_available_gb {
            Some(free) if !self.unified_memory => free.min(total),
            _ => total,
        }
    }

    fn detect_cpu_and_memory() -> System {
        let mut sys = System::new();
        sys.refresh_memory();
        sys.refresh_cpu_all();
        sys
    }

    pub fn detect() -> Self {
        let sys = Self::detect_cpu_and_memory();

        let total_ram_bytes = sys.total_memory();
        let available_ram_bytes = sys.available_memory();
        let total_ram_gb = total_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let available_ram_gb = if available_ram_bytes == 0 && total_ram_bytes > 0 {
            // sysinfo may fail to report available memory on some platforms
            // (e.g. macOS Tahoe / newer macOS versions). Try fallbacks.
            Self::available_ram_fallback(&sys, total_ram_bytes, total_ram_gb)
        } else {
            available_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        };

        let total_cpu_cores = sys.cpus().len();
        let cpu_name = Self::detect_cpu_name(&sys);

        // A BIOS GPU UMA carveout hides the carved-out portion from the OS
        // view of RAM: a 32 GB Hawk Point machine with an 8 GB frame buffer
        // reports ~24 GB (issue #810, Windows) and a 128 GB Strix Halo with
        // 96 GB given to the GPU reports ~31 GB (issue #964, Linux). Recover
        // the installed total for AMD APUs so the unified pool is graded
        // against the memory that is actually there.
        let total_ram_gb = Self::apu_total_ram_gb(&cpu_name, total_ram_gb);

        let gpus = Self::detect_all_gpus(total_ram_gb, &cpu_name);

        // Primary GPU = the one with the most VRAM (best for inference).
        // Per-card display values come from the primary; the fit-scoring pool
        // and GPU count are aggregated across every detected GPU so that
        // multi-GPU systems (including mixed models, e.g. RX 7600 + R9700)
        // contribute their full combined VRAM, not just the primary's.
        let primary = gpus.first();
        let has_gpu = !gpus.is_empty();
        let gpu_vram_gb = primary.and_then(|g| g.vram_gb);
        let gpu_name = primary.map(|g| g.name.clone());
        let unified_memory = primary.map(|g| g.unified_memory).unwrap_or(false);
        // Total VRAM = sum of per-card VRAM * count across all GPUs (for
        // multi-GPU tensor splitting). Unified-memory GPUs report the shared
        // system pool as their VRAM; with a single such GPU this is correct.
        let total_gpu_vram_gb = {
            let sum: f64 = gpus
                .iter()
                .filter_map(|g| g.vram_gb.map(|vram| vram * g.count as f64))
                .sum();
            if sum > 0.0 { Some(sum) } else { None }
        };
        let gpu_count: u32 = gpus.iter().map(|g| g.count).sum();

        let cpu_backend =
            if cfg!(target_arch = "aarch64") || cpu_name.to_lowercase().contains("apple") {
                GpuBackend::CpuArm
            } else {
                GpuBackend::CpuX86
            };
        let backend = primary.map(|g| g.backend).unwrap_or(cpu_backend);

        // Only Apple Silicon reports unified memory *and* runs Metal, so the
        // GPU-available query is meaningful only there. Other unified-memory
        // paths (AMD APUs, NVIDIA Grace, Windows integrated GPUs) fall through
        // to `None` because the query is macOS-only.
        let gpu_available_gb = if unified_memory {
            detect_gpu_available_gb()
        } else {
            pooled_free_vram_gb(&gpus)
        };

        SystemSpecs {
            total_ram_gb,
            available_ram_gb,
            total_cpu_cores,
            cpu_name,
            has_gpu,
            gpu_vram_gb,
            total_gpu_vram_gb,
            gpu_available_gb,
            gpu_name,
            gpu_count,
            unified_memory,
            backend,
            gpus,
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        }
    }

    /// Detect all GPUs across all vendors. Returns a Vec sorted by VRAM descending
    /// (best GPU first). Unlike the old cascade, this does NOT short-circuit:
    /// a system with both NVIDIA and AMD GPUs will report both.
    fn detect_all_gpus(total_ram_gb: f64, cpu_name: &str) -> Vec<GpuInfo> {
        let mut gpus = Vec::new();

        // NVIDIA GPUs via nvidia-smi, with sysfs fallback for Linux/toolbox setups
        let nvidia = Self::detect_nvidia_gpus();
        if nvidia.is_empty() {
            if let Some(nvidia_sysfs) = Self::detect_nvidia_gpu_sysfs_info() {
                gpus.push(nvidia_sysfs);
            }
        } else {
            gpus.extend(nvidia);
        }

        // AMD GPUs via rocm-smi or sysfs
        let amd_rocm = Self::detect_amd_gpu_rocm_info();
        if amd_rocm.is_empty() {
            gpus.extend(Self::detect_amd_gpu_sysfs_info());
        } else {
            gpus.extend(amd_rocm);
        }

        // Windows WMI (catches GPUs not found by vendor-specific tools)
        let (wmi_gpus, windows_commit_limit_percent) = Self::detect_gpu_windows_info();
        let windows_adapters: Vec<String> = wmi_gpus.iter().map(|gpu| gpu.name.clone()).collect();
        Self::add_windows_adapters(&mut gpus, wmi_gpus);

        // AMD unified memory APUs (e.g. Ryzen AI MAX series) share the full
        // system RAM between CPU and GPU, like Apple Silicon. Per-card probes
        // only ever see a slice of that pool (WMI AdapterRAM is a 32-bit
        // field capped at ~4 GB; rocm-smi and sysfs report the BIOS UMA
        // carveout), so the whole pool is substituted. `total_ram_gb` already
        // has the carveout folded back in (see `apu_total_ram_gb`), so a
        // 128 GB Strix Halo grades against ~128 GB whether the BIOS gives the
        // GPU 512 MB or 96 GB (issues #810, #964).
        Self::apply_amd_unified_apu_override(&mut gpus, cpu_name, total_ram_gb);

        // NVIDIA Grace / DGX Spark unified memory SoCs (e.g. GB10, GB20).
        // These share the full system RAM between CPU and GPU, like Apple Silicon.
        // nvidia-smi may report 0 VRAM or a small dedicated portion, so we
        // override with total system RAM and flag as unified memory.
        // Inside Docker the friendly name may be missing; we also match by PCI
        // device ID (e.g. "Device [10de:2e12]").
        let is_nvidia_unified = gpus.iter().any(|g| is_nvidia_unified_memory_gpu(&g.name));
        if is_nvidia_unified {
            for gpu in &mut gpus {
                if is_nvidia_unified_memory_gpu(&gpu.name) {
                    gpu.unified_memory = true;
                    gpu.vram_gb = Some(total_ram_gb);
                }
            }
        }

        // Intel GPUs (integrated or discrete Arc) via lspci/sysfs
        let intel_gpus = Self::detect_intel_gpus(total_ram_gb);
        if !intel_gpus.is_empty() {
            let already_found = gpus.iter().any(|g| g.name.to_lowercase().contains("intel"));
            if !already_found {
                gpus.extend(intel_gpus);
            }
        }

        // Read Metal devices, including Apple Silicon's unified memory,
        // directly from the structured system_profiler output.
        for mac_gpu in Self::detect_macos_metal_gpus(total_ram_gb) {
            let dominated = gpus
                .iter()
                .any(|existing| Self::is_same_gpu_name(&existing.name, &mac_gpu.name));
            if !dominated {
                gpus.push(mac_gpu);
            }
        }

        // Keep the text probe as a fallback when JSON did not identify an
        // Apple GPU. A successful JSON result must not depend on a second
        // invocation, and must not be counted twice when both probes work.
        if !gpus
            .iter()
            .any(|gpu| gpu.backend == GpuBackend::Metal && gpu.unified_memory)
            && let Some(vram) = Self::detect_apple_gpu(total_ram_gb)
        {
            let name = if cpu_name.to_lowercase().contains("apple") {
                cpu_name.to_string()
            } else {
                "Apple Silicon".to_string()
            };
            gpus.push(GpuInfo {
                name,
                vram_gb: Some(vram),
                backend: GpuBackend::Metal,
                count: 1,
                unified_memory: true,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            });
        }

        // Ascend NPUs via npu-smi
        let ascend = Self::detect_ascend_npus();
        if !ascend.is_empty() {
            gpus.extend(ascend);
        }

        // Hailo NPUs (RPi AI HAT+ and similar) via sysfs PCI enumeration
        gpus.extend(Self::detect_hailo_npus());

        // Vulkan fallback (e.g. Android/Termux with Turnip). Earlier sources
        // keep priority because they provide better names and VRAM values.
        gpus = Self::merge_gpu_sources(gpus, Self::detect_vulkan_gpu_info());

        // Apple Silicon under Asahi Linux (issue #1267). The GPU is not on PCI
        // and has no vendor tool, so it is found by its DRM driver.
        if cfg!(target_os = "linux") && Self::has_asahi_gpu(std::path::Path::new("/sys/class/drm"))
        {
            Self::apply_asahi_unified_gpu(&mut gpus, total_ram_gb);
        }

        // When both discrete and integrated GPUs are present, drop the
        // integrated GPUs so the discrete GPU becomes primary. This applies
        // globally, not just to the Windows WMI path, to handle cases where
        // an iGPU is detected via Vulkan or APU detection alongside a dGPU.
        // Keep macOS Metal iGPUs visible because Activity Monitor and
        // llama.cpp's Metal device list can expose both built-in GPUs.
        // A Windows integrated GPU left on its own is then given its shared
        // pool (issue #1304).
        if !cfg!(target_os = "macos") {
            gpus = Self::finish_detected_gpus(
                gpus,
                &windows_adapters,
                total_ram_gb,
                windows_commit_limit_percent,
            );
        }

        // An AMD integrated GPU on Linux maps system RAM through the GTT, so
        // the carveout amdgpu reports as VRAM is not its limit (issue #1471).
        if cfg!(target_os = "linux") && Self::lone_amd_igpu_index(&gpus).is_some() {
            let cards =
                Self::scan_amd_sysfs_cards(std::path::Path::new("/sys/class/drm"), |_, hints| {
                    Self::get_amd_gpu_name_lspci(hints)
                });
            Self::apply_amd_gtt_pool(&mut gpus, &cards, total_ram_gb);
        }

        // Sort by VRAM descending so the best GPU is primary
        gpus.sort_by(|a, b| {
            let va = a.vram_gb.unwrap_or(0.0);
            let vb = b.vram_gb.unwrap_or(0.0);
            vb.partial_cmp(&va).unwrap_or(std::cmp::Ordering::Equal)
        });

        gpus
    }

    /// Add the adapters of the Windows probe to what the vendor tools found.
    ///
    /// An adapter is skipped when a vendor tool already reported its name. The
    /// adapters are not compared with each other that way: Windows lists one
    /// row per card, so rows with the same name are identical cards and are
    /// grouped with a `count`, like the NVIDIA and AMD paths do. A repeated
    /// integrated GPU is not counted, since each would be given the one pool.
    fn add_windows_adapters(gpus: &mut Vec<GpuInfo>, wmi_gpus: Vec<GpuInfo>) {
        let vendor_count = gpus.len();
        for wmi_gpu in wmi_gpus {
            let (vendor_gpus, adapters) = gpus.split_at_mut(vendor_count);
            let wmi_lower = wmi_gpu.name.to_lowercase();
            let dominated = vendor_gpus.iter().any(|existing| {
                let existing_lower = existing.name.to_lowercase();
                existing_lower.contains(&wmi_lower) || wmi_lower.contains(&existing_lower)
            });
            if dominated {
                continue;
            }
            match adapters.iter_mut().find(|gpu| gpu.name == wmi_gpu.name) {
                Some(_) if Self::is_integrated_gpu_name(&wmi_gpu.name) => {}
                Some(same_model) => same_model.count += 1,
                None => gpus.push(wmi_gpu),
            }
        }
    }

    /// Pure half of the Ryzen AI MAX unified-memory override: mark the APU's
    /// Radeon as a unified-memory device whose pool is `apu_pool_gb`, or
    /// synthesize one when no probe found it. Split from `detect_all_gpus`
    /// so the issue-#964 fixture (rocm-smi reporting a 96 GB carveout that
    /// this override used to replace with the ~31 GB leftover RAM) can be
    /// regression-tested without shelling out.
    fn apply_amd_unified_apu_override(gpus: &mut Vec<GpuInfo>, cpu_name: &str, apu_pool_gb: f64) {
        if !is_amd_unified_memory_apu(cpu_name) {
            return;
        }
        let amd_idx = gpus.iter().position(|g| {
            let lower = g.name.to_lowercase();
            lower.contains("amd") || lower.contains("radeon")
        });
        if let Some(idx) = amd_idx {
            gpus[idx].unified_memory = true;
            gpus[idx].vram_gb = Some(apu_pool_gb);
            // When detection could only produce a generic name (e.g. rocm-smi
            // reported "N/A"), use the APU model instead — it names the iGPU
            // (e.g. "AMD Ryzen AI MAX+ 395 w/ Radeon 8060S"), giving a stable
            // hardware identity for the leaderboard.
            if is_generic_amd_gpu_name(&gpus[idx].name) {
                gpus[idx].name = format!("{cpu_name} (integrated)");
            }
        } else {
            // No AMD GPU found via other methods; create one.
            gpus.push(GpuInfo {
                name: format!("{cpu_name} (integrated)"),
                vram_gb: Some(apu_pool_gb),
                backend: GpuBackend::Vulkan,
                count: 1,
                unified_memory: true,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            });
        }
    }

    /// Index of the AMD integrated GPU that still carries its carveout as
    /// dedicated VRAM. `None` beside a discrete GPU, when two entries qualify,
    /// or when an earlier step already gave the GPU a unified pool. An entry
    /// without a memory size is the Vulkan name of the same device.
    fn lone_amd_igpu_index(gpus: &[GpuInfo]) -> Option<usize> {
        if !gpus.iter().all(|g| Self::is_integrated_gpu_name(&g.name)) {
            return None;
        }
        let mut sized = gpus.iter().enumerate().filter(|(_, g)| g.vram_gb.is_some());
        let (idx, gpu) = sized.next()?;
        let is_amd = gpu.name.to_lowercase().contains("radeon");
        (sized.next().is_none() && is_amd && gpu.count == 1 && !gpu.unified_memory).then_some(idx)
    }

    /// Report an AMD integrated GPU on Linux as unified memory, sized as its
    /// carveout plus the GTT. RADV splits the same sum over its two heaps. The
    /// GTT defaults to half of RAM and can be raised with `ttm.pages_limit`,
    /// so the pool is capped at `total_ram_gb`, not set to it. The free figure
    /// describes only the carveout and is dropped.
    fn apply_amd_gtt_pool(gpus: &mut [GpuInfo], cards: &[AmdSysfsCard], total_ram_gb: f64) {
        let Some(idx) = Self::lone_amd_igpu_index(gpus) else {
            return;
        };
        let [card] = cards else {
            return;
        };
        let (true, Some(carveout), Some(gtt)) = (
            Self::is_integrated_gpu_name(&card.name),
            card.vram_gb,
            card.gtt_gb,
        ) else {
            return;
        };
        let pool_gb = (carveout + gtt).min(total_ram_gb);
        let gpu = &mut gpus[idx];
        if pool_gb <= gpu.vram_gb.unwrap_or(0.0) {
            return;
        }
        gpu.unified_memory = true;
        gpu.vram_gb = Some(pool_gb);
        gpu.free_vram_gb = None;
        gpu.free_vram_per_card_gb = Vec::new();
    }

    /// Detect NVIDIA GPUs via nvidia-smi. Returns one GpuInfo per unique model,
    /// with count and per-card VRAM for same-model multi-GPU setups.
    ///
    /// First tries querying `addressing_mode` to detect unified memory (Tegra/Grace
    /// Blackwell platforms). Falls back to the standard 2-column query if the field
    /// is unavailable on older nvidia-smi versions.
    fn detect_nvidia_gpus() -> Vec<GpuInfo> {
        let mut gpus = Self::detect_nvidia_gpus_by_memory();
        if !gpus.is_empty() {
            Self::attach_nvidia_pcie_links(&mut gpus);
        }
        gpus
    }

    fn detect_nvidia_gpus_by_memory() -> Vec<GpuInfo> {
        // Try the extended query first (addressing_mode,memory.total,name).
        // On NVIDIA Tegra / Grace Blackwell, addressing_mode returns "ATS"
        // (Address Translation Services) which signals unified CPU+GPU memory.
        if let Some(gpus) = Self::try_nvidia_smi_with_addressing_mode() {
            return gpus;
        }

        // Fallback: standard 2-column query for older nvidia-smi versions
        let output = match std::process::Command::new("nvidia-smi")
            .arg("--query-gpu=memory.total,name")
            .arg("--format=csv,noheader,nounits")
            .output()
        {
            Ok(o) if o.status.success() => o,
            _ => return Vec::new(),
        };

        let text = match String::from_utf8(output.stdout) {
            Ok(t) => t,
            Err(_) => return Vec::new(),
        };

        Self::parse_nvidia_smi_list(&text)
    }

    /// Query the PCIe link of each NVIDIA card in its own `nvidia-smi` call,
    /// so a driver that does not know these fields leaves the rest of the
    /// detection alone.
    fn attach_nvidia_pcie_links(gpus: &mut [GpuInfo]) {
        let Ok(output) = std::process::Command::new("nvidia-smi")
            .arg(NVIDIA_SMI_PCIE_QUERY)
            .arg("--format=csv,noheader,nounits")
            .output()
        else {
            return;
        };
        if !output.status.success() {
            return;
        }
        let Ok(text) = String::from_utf8(output.stdout) else {
            return;
        };
        Self::apply_nvidia_pcie_links(gpus, &text);
    }

    /// Give each GPU group the links of its cards, matched by name like the
    /// memory query groups them. A group whose card count does not match is
    /// left without links rather than given another model's.
    fn apply_nvidia_pcie_links(gpus: &mut [GpuInfo], text: &str) {
        let mut links = Self::parse_nvidia_smi_pcie(text);
        for gpu in gpus.iter_mut().filter(|g| g.backend == GpuBackend::Cuda) {
            if let Some(cards) = links.remove(&gpu.name)
                && cards.len() == gpu.count as usize
            {
                gpu.pcie_links = cards;
            }
        }
    }

    /// Parse `nvidia-smi --query-gpu=` [`NVIDIA_SMI_PCIE_QUERY`] output into
    /// links per GPU name, in card order. Fields the driver cannot report
    /// (`[N/A]`) are `None`; a card that reports no width at all (Jetson,
    /// Grace C2C, some VMs) gets no link.
    fn parse_nvidia_smi_pcie(text: &str) -> BTreeMap<String, Vec<PcieLink>> {
        let mut links: BTreeMap<String, Vec<PcieLink>> = BTreeMap::new();
        for line in text.lines() {
            let parts: Vec<&str> = line.trim().splitn(6, ',').collect();
            if parts.len() < 6 {
                continue;
            }
            let field = |i: usize| parts[i].trim().parse::<u8>().ok().filter(|v| *v > 0);
            let link = PcieLink {
                index: parts[0].trim().parse().ok(),
                generation: field(1),
                width: field(2),
                max_generation: field(3),
                max_width: field(4),
            };
            if link.width.is_none() && link.max_width.is_none() {
                continue;
            }
            let name = parts[5].trim();
            let name = if name.is_empty() { "NVIDIA GPU" } else { name };
            links.entry(name.to_string()).or_default().push(link);
        }
        links
    }

    /// Try nvidia-smi with `addressing_mode` column. Returns `None` if the
    /// query fails (e.g. older driver that doesn't support the field), so the
    /// caller can fall back to the standard query.
    fn try_nvidia_smi_with_addressing_mode() -> Option<Vec<GpuInfo>> {
        let output = std::process::Command::new("nvidia-smi")
            .arg("--query-gpu=addressing_mode,memory.total,memory.free,name")
            .arg("--format=csv,noheader,nounits")
            .output()
            .ok()?;

        if !output.status.success() {
            return None;
        }

        let text = String::from_utf8(output.stdout).ok()?;
        Some(Self::parse_nvidia_smi_extended(&text))
    }

    /// Parse `nvidia-smi --query-gpu=addressing_mode,memory.total,memory.free,name`.
    /// Detects unified memory when addressing_mode is "ATS" and VRAM is
    /// unavailable — common on NVIDIA Tegra / Grace Blackwell (DGX Spark).
    /// Falls back to system RAM via /proc/meminfo as the unified memory pool.
    ///
    /// The `memory.free` column is optional so output captured before it was
    /// queried (`addressing_mode,memory.total,name`) still parses.
    fn parse_nvidia_smi_extended(text: &str) -> Vec<GpuInfo> {
        // Track per-model: (count, per_card_vram_mb, is_unified, free_mb,
        // free_each). free_mb is the sum over the model's cards, and
        // drops to None as soon as one card does not report it: a partial sum
        // would understate what is free.
        type Group = (u32, f64, bool, Option<f64>, Vec<f64>);
        let mut grouped: BTreeMap<String, Group> = BTreeMap::new();
        let total_ram_gb = read_proc_meminfo_total_gb();

        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.splitn(4, ',').collect();
            if parts.len() < 3 {
                continue;
            }

            let addr_mode = parts[0].trim();
            let is_unified = addr_mode.eq_ignore_ascii_case("ATS");

            // A fourth field means the third is memory.free: a number, or a
            // bracketed placeholder such as "[N/A]" on unified-memory parts.
            let third = parts[2].trim();
            let has_free_column =
                parts.len() == 4 && (third.parse::<f64>().is_ok() || third.starts_with('['));
            let (free_mb, name) = if has_free_column {
                (
                    third.parse::<f64>().ok().filter(|mb| *mb >= 0.0),
                    parts[3].trim().to_string(),
                )
            } else {
                (None, parts[2..].join(",").trim().to_string())
            };
            let name = if name.is_empty() {
                "NVIDIA GPU".to_string()
            } else {
                name
            };

            let parsed_vram_mb = parts[1].trim().parse::<f64>().unwrap_or(0.0);

            let vram_mb = if parsed_vram_mb > 0.0 {
                parsed_vram_mb
            } else if is_unified {
                // Unified memory: use total system RAM as the shared pool
                total_ram_gb.unwrap_or(0.0) * 1024.0
            } else {
                estimate_vram_from_name(&name) * 1024.0
            };

            let first_card = !grouped.contains_key(&name);
            let entry = grouped
                .entry(name)
                .or_insert((0, 0.0, false, None, Vec::new()));
            entry.0 += 1;
            if vram_mb > entry.1 {
                entry.1 = vram_mb;
            }
            if is_unified {
                entry.2 = true;
            }
            entry.3 = match (first_card, entry.3, free_mb) {
                (true, _, free) => free,
                (false, Some(sum), Some(free)) => Some(sum + free),
                _ => None,
            };
            entry.4.extend(free_mb.map(|mb| mb / 1024.0));
        }

        if grouped.is_empty() {
            return Vec::new();
        }

        grouped
            .into_iter()
            .map(
                |(name, (count, per_card_vram_mb, is_unified, free_mb, free_each))| GpuInfo {
                    name,
                    vram_gb: if per_card_vram_mb > 0.0 {
                        Some(per_card_vram_mb / 1024.0)
                    } else {
                        None
                    },
                    backend: GpuBackend::Cuda,
                    count,
                    unified_memory: is_unified,
                    // A unified part's pool is system RAM, already tracked
                    // by available_ram_gb.
                    free_vram_gb: if is_unified {
                        None
                    } else {
                        free_mb.map(|mb| mb / 1024.0)
                    },
                    free_vram_per_card_gb: if is_unified || free_mb.is_none() {
                        Vec::new()
                    } else {
                        free_each
                    },
                    pcie_links: Vec::new(),
                },
            )
            .collect()
    }

    /// Parse `nvidia-smi --query-gpu=memory.total,name --format=csv,noheader,nounits`.
    /// Groups same-model cards and keeps per-card VRAM (never sums across cards).
    fn parse_nvidia_smi_list(text: &str) -> Vec<GpuInfo> {
        let mut grouped: BTreeMap<String, (u32, f64)> = BTreeMap::new();

        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.splitn(2, ',').collect();

            let name = parts
                .get(1)
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .unwrap_or("NVIDIA GPU")
                .to_string();

            let parsed_vram_mb = parts
                .first()
                .and_then(|s| s.trim().parse::<f64>().ok())
                .unwrap_or(0.0);
            let vram_mb = if parsed_vram_mb > 0.0 {
                parsed_vram_mb
            } else {
                estimate_vram_from_name(&name) * 1024.0
            };

            let entry = grouped.entry(name).or_insert((0, 0.0));
            entry.0 += 1;
            if vram_mb > entry.1 {
                entry.1 = vram_mb;
            }
        }

        if grouped.is_empty() {
            return Vec::new();
        }

        grouped
            .into_iter()
            .map(|(name, (count, per_card_vram_mb))| GpuInfo {
                name,
                vram_gb: if per_card_vram_mb > 0.0 {
                    Some(per_card_vram_mb / 1024.0)
                } else {
                    None
                },
                backend: GpuBackend::Cuda,
                count,
                unified_memory: false,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            })
            .collect()
    }

    /// Detect NVIDIA GPUs via Linux sysfs when nvidia-smi is unavailable.
    /// This is common in containerized environments (e.g. Toolbx) and
    /// Nouveau-based systems.
    fn detect_nvidia_gpu_sysfs_info() -> Option<GpuInfo> {
        if !cfg!(target_os = "linux") {
            return None;
        }

        let entries = std::fs::read_dir("/sys/class/drm").ok()?;
        let mut gpu_count: u32 = 0;
        let mut total_vram_bytes: u64 = 0;
        let mut slot_hints: Vec<String> = Vec::new();
        let mut backend = GpuBackend::Vulkan;

        for entry in entries.flatten() {
            let card_path = entry.path();
            let fname = card_path.file_name()?.to_str()?.to_string();
            // Only look at cardN entries, not connectors (cardN-DP-1, etc.)
            if !fname.starts_with("card") || fname.contains('-') {
                continue;
            }

            let device_path = card_path.join("device");
            let vendor_path = device_path.join("vendor");
            let Ok(vendor) = std::fs::read_to_string(&vendor_path) else {
                continue;
            };
            if vendor.trim() != "0x10de" {
                continue;
            }

            gpu_count += 1;

            if let Ok(vram_str) = std::fs::read_to_string(device_path.join("mem_info_vram_total"))
                && let Ok(vram_bytes) = vram_str.trim().parse::<u64>()
                && vram_bytes > 0
            {
                // Track the maximum per-card VRAM instead of summing across all cards.
                total_vram_bytes = total_vram_bytes.max(vram_bytes);
            }

            if let Ok(uevent) = std::fs::read_to_string(device_path.join("uevent")) {
                for line in uevent.lines() {
                    if let Some(slot) = line.strip_prefix("PCI_SLOT_NAME=") {
                        slot_hints.push(slot.to_string());
                    } else if let Some(driver) = line.strip_prefix("DRIVER=")
                        && driver.eq_ignore_ascii_case("nvidia")
                    {
                        backend = GpuBackend::Cuda;
                    }
                }
            }
        }

        if gpu_count == 0 {
            return None;
        }

        let name = Self::get_nvidia_gpu_name_lspci(&slot_hints)
            .unwrap_or_else(|| "NVIDIA GPU".to_string());

        let mut vram_gb = if total_vram_bytes > 0 {
            Some(total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
        } else {
            None
        };

        if vram_gb.is_none() {
            let est = estimate_vram_from_name(&name);
            if est > 0.0 {
                vram_gb = Some(est);
            }
        }

        let unified_memory = is_nvidia_unified_memory_gpu(&name);

        Some(GpuInfo {
            name,
            vram_gb,
            backend,
            count: gpu_count,
            unified_memory,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        })
    }

    /// Detect AMD GPUs via rocm-smi (available on Linux with ROCm installed).
    /// Parses per-card VRAM and GPU name from rocm-smi output, returning one
    /// `GpuInfo` per distinct GPU model (like `detect_nvidia_gpus`).
    fn detect_amd_gpu_rocm_info() -> Vec<GpuInfo> {
        let vram_output = match std::process::Command::new("rocm-smi")
            .arg("--showmeminfo")
            .arg("vram")
            .output()
        {
            Ok(o) if o.status.success() => o,
            _ => return Vec::new(),
        };
        let vram_text = match String::from_utf8(vram_output.stdout) {
            Ok(t) => t,
            Err(_) => return Vec::new(),
        };

        let product_text = std::process::Command::new("rocm-smi")
            .arg("--showproductname")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok());

        Self::parse_rocm_smi_output(&vram_text, product_text.as_deref())
    }

    /// Parse per-GPU VRAM totals (bytes) from `rocm-smi --showmeminfo vram`.
    ///
    /// Handles both output formats:
    /// * Block (ROCm 5.x / 6.x default): one line per field, e.g.
    ///   `GPU[0] : VRAM Total Memory (B): 8589934592`. The total line is
    ///   matched by containing "total" and not "used".
    /// * Tabular (newer rocm-smi): a header row followed by one row per
    ///   device, e.g.
    ///   `Device  Node  VRAM Total Memory (B)   VRAM Total Used Memory (B)`
    ///   `0       2     34342961152             16893`.
    ///   Device rows begin with the integer device index; the Total column
    ///   precedes the Used column, so the first VRAM-sized number on the row
    ///   is the total.
    fn parse_rocm_vram_bytes(vram_text: &str) -> Vec<u64> {
        let mut out: Vec<u64> = Vec::new();

        // Block format.
        for line in vram_text.lines() {
            let lower = line.to_lowercase();
            if lower.contains("total")
                && !lower.contains("used")
                && let Some(val) = line
                    .split_whitespace()
                    .filter_map(|w| w.parse::<u64>().ok())
                    .next_back()
                && val > 0
            {
                out.push(val);
            }
        }
        if !out.is_empty() {
            return out;
        }

        // Tabular format fallback. A device row starts with the integer device
        // index; pick the first number large enough to be a VRAM total (>= 64
        // MB), which skips the device/node index columns and lands on the
        // Total column before the Used column.
        const MIN_VRAM_BYTES: u64 = 64 * 1024 * 1024; // 64 MB
        for line in vram_text.lines() {
            let mut tokens = line.split_whitespace();
            match tokens.next() {
                Some(first) if first.parse::<u32>().is_ok() => {}
                _ => continue, // not a device data row
            }
            if let Some(total) = line
                .split_whitespace()
                .filter_map(|w| w.parse::<u64>().ok())
                .find(|&v| v >= MIN_VRAM_BYTES)
            {
                out.push(total);
            }
        }
        out
    }

    /// Parse per-GPU product names from `rocm-smi --showproductname`.
    ///
    /// Handles both the block format (`GPU[0] : Card Series: AMD Radeon RX
    /// 7600`) and the tabular format where `Card Series` is a column header
    /// and each device row carries its model in that column. Returns one
    /// name per device, in device order.
    fn parse_rocm_product_names(text: &str) -> Vec<String> {
        // Block format: name is after the last colon on a "Card Series" line,
        // e.g. "GPU[0] : Card Series: AMD Radeon RX 7600". The colon guard
        // avoids matching a tabular "Card Series" column header (no colon).
        let mut block: Vec<String> = Vec::new();
        let mut gfx_versions: Vec<String> = Vec::new();
        for line in text.lines() {
            let lower = line.to_lowercase();
            if lower.contains("card series")
                && line.contains(':')
                && let Some(raw) = line.rsplit(':').next().map(|n| n.trim().to_string())
                && !raw.is_empty()
            {
                // rocm-smi reports "N/A" when it cannot read the marketing name
                // (e.g. libdrm_amdgpu.so missing on Strix Halo APUs). Keep the
                // slot aligned but record it as a generic AMD GPU so callers can
                // fall back to a real name (lspci / the APU model) downstream.
                block.push(if is_placeholder_gpu_name(&raw) {
                    "AMD GPU".to_string()
                } else {
                    raw
                });
            } else if lower.contains("gfx version")
                && line.contains(':')
                && let Some(gfx) = line.rsplit(':').next().map(|g| g.trim().to_string())
                && !gfx.is_empty()
            {
                gfx_versions.push(gfx);
            }
        }
        if !block.is_empty() {
            // Disambiguate generic series names with the GFX version when
            // available: some accelerators (e.g. Instinct MI50/MI60) report
            // `Card Series: AMD Radeon Graphics`, which would otherwise be
            // indistinguishable from — and grouped with — an APU iGPU that
            // reports the same generic name (issue #638).
            if gfx_versions.len() == block.len() {
                for (name, gfx) in block.iter_mut().zip(&gfx_versions) {
                    if Self::is_integrated_gpu_name(name) {
                        *name = format!("{name} ({gfx})");
                    }
                }
            }
            return block;
        }

        // Tabular format: slice the "Card Series" column out of each device
        // row using the header column offsets. The column runs from the start
        // of "Card Series" to the start of the next known column header.
        let mut out: Vec<String> = Vec::new();
        let Some(header) = text
            .lines()
            .find(|l| l.to_lowercase().contains("card series"))
        else {
            return out;
        };
        let header_lower = header.to_lowercase();
        let Some(start) = header_lower.find("card series") else {
            return out;
        };
        let end = ["card model", "card vendor", "card sku", "card partition"]
            .iter()
            .filter_map(|h| header_lower.find(h))
            .filter(|&i| i > start)
            .min()
            .unwrap_or(header.len());

        for line in text.lines() {
            // Device rows start with the integer device index.
            match line.split_whitespace().next() {
                Some(first) if first.parse::<u32>().is_ok() => {}
                _ => continue,
            }
            if line.len() <= start {
                out.push("AMD GPU".to_string());
                continue;
            }
            let slice_end = end.min(line.len());
            let name = line[start..slice_end].trim().to_string();
            out.push(if name.is_empty() || is_placeholder_gpu_name(&name) {
                "AMD GPU".to_string()
            } else {
                name
            });
        }
        out
    }

    /// Parse rocm-smi `--showmeminfo vram` and `--showproductname` output
    /// into one `GpuInfo` per distinct GPU model. Identical models are
    /// grouped with a `count` field, like `parse_nvidia_smi_list`.
    fn parse_rocm_smi_output(vram_text: &str, product_text: Option<&str>) -> Vec<GpuInfo> {
        let per_gpu_vram_bytes = Self::parse_rocm_vram_bytes(vram_text);
        let per_gpu_names = product_text
            .map(Self::parse_rocm_product_names)
            .unwrap_or_default();

        // Filter out integrated GPUs (iGPUs) that have very little VRAM.
        // rocm-smi reports all GPU agents including iGPUs on APUs like
        // Ryzen 9800X3D, which would otherwise inflate the GPU count.
        // Discrete GPUs have > 2 GB VRAM; iGPUs typically show <= 2 GB.
        const IGPU_VRAM_THRESHOLD: u64 = 2 * 1024 * 1024 * 1024; // 2 GB
        let has_discrete = per_gpu_vram_bytes.iter().any(|&v| v > IGPU_VRAM_THRESHOLD);

        // Pair each GPU index with its name and VRAM, filtering iGPUs when
        // discrete GPUs are present.
        let gpu_count = per_gpu_vram_bytes.len().max(per_gpu_names.len());
        let mut grouped: std::collections::BTreeMap<String, (u32, u64)> =
            std::collections::BTreeMap::new();

        for i in 0..gpu_count {
            let vram = per_gpu_vram_bytes.get(i).copied().unwrap_or(0);
            if has_discrete && vram <= IGPU_VRAM_THRESHOLD {
                continue; // skip iGPU
            }
            let name = per_gpu_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| "AMD GPU".to_string());
            let entry = grouped.entry(name).or_insert((0, 0));
            entry.0 += 1;
            if vram > entry.1 {
                entry.1 = vram;
            }
        }

        if grouped.is_empty() {
            return Vec::new();
        }

        grouped
            .into_iter()
            .map(|(name, (count, vram_bytes))| {
                let vram_gb = if vram_bytes > 0 {
                    Some(vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
                } else {
                    let est = estimate_vram_from_name(&name);
                    if est > 0.0 { Some(est) } else { None }
                };
                GpuInfo {
                    name,
                    vram_gb,
                    backend: GpuBackend::Rocm,
                    count,
                    unified_memory: false,
                    free_vram_gb: None,
                    free_vram_per_card_gb: Vec::new(),
                    pcie_links: Vec::new(),
                }
            })
            .collect()
    }

    /// Detect AMD GPUs via sysfs on Linux (works without ROCm installed).
    /// AMD vendor ID is 0x1002. Enumerates every `cardN` entry in
    /// `/sys/class/drm`, groups identical models with a `count` (like the
    /// ROCm and NVIDIA paths), and returns one `GpuInfo` per distinct model
    /// so multi-GPU setups are reported in full.
    fn detect_amd_gpu_sysfs_info() -> Vec<GpuInfo> {
        if !cfg!(target_os = "linux") {
            return Vec::new();
        }

        Self::detect_amd_gpu_sysfs_info_from_root(
            std::path::Path::new("/sys/class/drm"),
            |_, slot_hints| Self::get_amd_gpu_name_lspci(slot_hints),
        )
    }

    /// Scan a sysfs-like DRM root for AMD GPUs. Extracted from
    /// `detect_amd_gpu_sysfs_info` so tests can supply a fixture directory
    /// and a stub name resolver without touching the host `/sys` tree or
    /// `lspci`. No `cfg!(target_os = "linux")` guard here — the caller
    /// (production wrapper) owns the platform check so that cross-platform
    /// CI can exercise the fixture tests.
    fn detect_amd_gpu_sysfs_info_from_root(
        drm_root: &std::path::Path,
        resolve_name: impl FnMut(&str, &[String]) -> Option<String>,
    ) -> Vec<GpuInfo> {
        let cards = Self::scan_amd_sysfs_cards(drm_root, resolve_name)
            .into_iter()
            .map(|card| {
                // If sysfs gave no VRAM, try to estimate from the name.
                let vram_gb = card.vram_gb.or_else(|| {
                    let estimated = estimate_vram_from_name(&card.name);
                    (estimated > 0.0).then_some(estimated)
                });
                AmdSysfsCard { vram_gb, ..card }
            })
            .collect();
        Self::group_and_filter_amd_sysfs_cards(cards)
    }

    /// Enumerate the AMD (vendor 0x1002) `cardN` entries under a DRM root. VRAM comes only from
    /// `mem_info_vram_total`, never from a name-based estimate, so a `Some`
    /// here is a hardware reading; the carveout arithmetic in
    /// [`Self::apu_total_ram_gb`] relies on that.
    fn scan_amd_sysfs_cards(
        drm_root: &std::path::Path,
        mut resolve_name: impl FnMut(&str, &[String]) -> Option<String>,
    ) -> Vec<AmdSysfsCard> {
        let entries = match std::fs::read_dir(drm_root) {
            Ok(e) => e,
            Err(_) => return Vec::new(),
        };

        let mut cards: Vec<AmdSysfsCard> = Vec::new();

        for entry in entries.flatten() {
            let card_path = entry.path();
            let fname = match card_path.file_name().and_then(|f| f.to_str()) {
                Some(f) => f.to_string(),
                None => continue,
            };
            // Only look at cardN entries, not cardN-DP-1 etc.
            if !fname.starts_with("card") || fname.contains('-') {
                continue;
            }

            let device_path = card_path.join("device");
            let vendor_path = device_path.join("vendor");
            match std::fs::read_to_string(&vendor_path) {
                Ok(vendor) if vendor.trim() == "0x1002" => {}
                _ => continue,
            }

            // Found an AMD GPU. Try to read VRAM.
            let mut vram_gb: Option<f64> = None;
            let mut free_vram_gb: Option<f64> = None;
            let vram_path = device_path.join("mem_info_vram_total");
            if let Ok(vram_str) = std::fs::read_to_string(&vram_path)
                && let Ok(vram_bytes) = vram_str.trim().parse::<u64>()
                && vram_bytes > 0
            {
                vram_gb = Some(vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
                // amdgpu exposes usage next to the total; no ROCm needed.
                if let Ok(used_str) =
                    std::fs::read_to_string(device_path.join("mem_info_vram_used"))
                    && let Ok(used_bytes) = used_str.trim().parse::<u64>()
                {
                    free_vram_gb = Some(
                        vram_bytes.saturating_sub(used_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
                    );
                }
            }

            let gtt_gb = std::fs::read_to_string(device_path.join("mem_info_gtt_total"))
                .ok()
                .and_then(|text| text.trim().parse::<u64>().ok())
                .filter(|bytes| *bytes > 0)
                .map(|bytes| bytes as f64 / (1024.0 * 1024.0 * 1024.0));

            let pcie_link = Self::sysfs_pcie_link(&device_path);

            // Resolve this card's PCI slot so lspci yields a per-card name.
            let mut slot_hints: Vec<String> = Vec::new();
            if let Ok(uevent) = std::fs::read_to_string(device_path.join("uevent")) {
                for line in uevent.lines() {
                    if let Some(slot) = line.strip_prefix("PCI_SLOT_NAME=") {
                        slot_hints.push(slot.to_string());
                    }
                }
            }

            // Resolve GPU name via the injected resolver.
            let name = resolve_name(&fname, &slot_hints).unwrap_or_else(|| "AMD GPU".to_string());

            cards.push(AmdSysfsCard {
                name,
                vram_gb,
                free_vram_gb,
                gtt_gb,
                pcie_link,
            });
        }

        cards
    }

    /// The PCIe lane widths of a GPU's slot, from sysfs. Cards that carry their
    /// own PCIe switch (Navi 31 behind AMD's "Navi 10 XL" ports, Intel Arc)
    /// report the switch's internal link in the GPU's own `current_link_width`
    /// and `max_link_width`, so the link is read from the device right below
    /// the root port on the GPU's path: the card's upstream switch port when it
    /// has one, the GPU itself when it doesn't. A switch between the root port
    /// and the card, such as a board-level one, is read instead of the card.
    /// `None` when that device can't be resolved or its widths can't be read.
    fn sysfs_slot_pcie_link(gpu_dir: &std::path::Path) -> Option<PcieLink> {
        Self::sysfs_device_below_root_port(gpu_dir)
            .and_then(|dir| Self::read_sysfs_pcie_widths(&dir))
    }

    /// [`Self::sysfs_slot_pcie_link`], falling back to the GPU's own files when
    /// it has nothing, which is what the AMD scanner read before.
    fn sysfs_pcie_link(gpu_dir: &std::path::Path) -> Option<PcieLink> {
        Self::sysfs_slot_pcie_link(gpu_dir).or_else(|| Self::read_sysfs_pcie_widths(gpu_dir))
    }

    /// The device right below the root port on the canonical sysfs path of
    /// `gpu_dir` (`/sys/devices/pci<domain>:<bus>/<root port>/<device>/...`).
    /// `None` when the path doesn't resolve to a chain of PCI devices under a
    /// root bus, or when the GPU sits on the root bus with no root port above.
    fn sysfs_device_below_root_port(gpu_dir: &std::path::Path) -> Option<std::path::PathBuf> {
        let gpu = std::fs::canonicalize(gpu_dir).ok()?;
        let chain: Vec<&std::path::Path> = gpu.ancestors().collect();
        let name = |dir: &std::path::Path| {
            dir.file_name()
                .and_then(|name| name.to_str())
                .map(str::to_string)
        };
        let root_bus = chain
            .iter()
            .position(|dir| name(dir).is_some_and(|name| is_sysfs_pci_root_bus(&name)))?;
        // chain[root_bus - 1] is the root port, chain[root_bus - 2] the device below it.
        let below_root_port = root_bus.checked_sub(2)?;
        chain[..root_bus]
            .iter()
            .all(|dir| name(dir).is_some_and(|name| is_sysfs_pci_address(&name)))
            .then(|| chain[below_root_port].to_path_buf())
    }

    /// `current_link_width` and `max_link_width` of a sysfs PCI device, `None`
    /// when either is missing, malformed, zero, or outside the positive `u8`
    /// range.
    fn read_sysfs_pcie_widths(dir: &std::path::Path) -> Option<PcieLink> {
        let read_width = |name: &str| {
            std::fs::read_to_string(dir.join(name))
                .ok()?
                .trim()
                .parse::<u8>()
                .ok()
                .filter(|width| *width > 0)
        };
        Some(PcieLink {
            index: None,
            generation: None,
            width: Some(read_width("current_link_width")?),
            max_generation: None,
            max_width: Some(read_width("max_link_width")?),
        })
    }

    /// Group sysfs AMD cards by model name and drop integrated GPUs when a
    /// discrete card is present. Pure so the #303/#638 multi-GPU
    /// configurations can be regression-tested without a live sysfs.
    fn group_and_filter_amd_sysfs_cards(cards: Vec<AmdSysfsCard>) -> Vec<GpuInfo> {
        // Group identical models, tracking count, max per-card VRAM, and free
        // VRAM summed over the model's cards (None once any card lacks it).
        type Group = (
            u32,
            Option<f64>,
            Option<f64>,
            Vec<f64>,
            Vec<Option<PcieLink>>,
        );
        let mut grouped: BTreeMap<String, Group> = BTreeMap::new();
        for card in cards {
            let first_card = !grouped.contains_key(&card.name);
            let entry = grouped
                .entry(card.name)
                .or_insert((0, None, None, Vec::new(), Vec::new()));
            entry.0 += 1;
            match (entry.1, card.vram_gb) {
                (Some(existing), Some(new)) if new > existing => entry.1 = Some(new),
                (None, Some(_)) => entry.1 = card.vram_gb,
                _ => {}
            }
            entry.2 = match (first_card, entry.2, card.free_vram_gb) {
                (true, _, free) => free,
                (false, Some(sum), Some(free)) => Some(sum + free),
                _ => None,
            };
            entry.3.extend(card.free_vram_gb);
            entry.4.push(card.pcie_link);
        }

        // Filter out integrated GPUs when discrete GPUs are present. A card
        // whose VRAM could not be read (None) gets the benefit of the doubt:
        // only a *known* small VRAM (<= 2 GB) marks a card as
        // integrated-class. Requiring Some(vram) here silently dropped
        // discrete cards with an unreadable mem_info_vram_total and a name
        // missing from the VRAM estimate table.
        let has_discrete = grouped.iter().any(|(name, (_, vram, _, _, _))| {
            !Self::is_integrated_gpu_name(name) && vram.unwrap_or(0.0) > 2.0
        });
        if has_discrete {
            grouped.retain(|name, (_, vram, _, _, _)| {
                !Self::is_integrated_gpu_name(name) && vram.is_none_or(|v| v > 2.0)
            });
        }

        grouped
            .into_iter()
            .map(
                |(name, (count, vram_gb, free_vram_gb, free_each, pcie_each))| GpuInfo {
                    name,
                    // AMD GPU without ROCm — Vulkan is the most likely backend
                    vram_gb,
                    backend: GpuBackend::Vulkan,
                    count,
                    unified_memory: false,
                    free_vram_gb,
                    free_vram_per_card_gb: if free_vram_gb.is_some() {
                        free_each
                    } else {
                        Vec::new()
                    },
                    pcie_links: if pcie_each.len() == count as usize
                        && pcie_each.iter().all(Option::is_some)
                    {
                        pcie_each.into_iter().flatten().collect()
                    } else {
                        Vec::new()
                    },
                },
            )
            .collect()
    }

    /// Extract AMD GPU name from lspci output.
    fn get_amd_gpu_name_lspci(slot_hints: &[String]) -> Option<String> {
        let text = Self::lspci_output()?;

        // First pass: match exact slot (e.g. "0000:01:00.0"), if available.
        for slot in slot_hints {
            for line in text.lines() {
                let lower = line.to_lowercase();
                if line.starts_with(slot)
                    && (lower.contains("vga") || lower.contains("3d") || lower.contains("display"))
                    && (lower.contains("amd") || lower.contains("ati"))
                    && let Some(model) = Self::extract_model_from_lspci_line(line)
                {
                    return Some(model);
                }
            }
        }

        // Fallback: any AMD/ATI display controller line. Headless/secondary
        // cards (e.g. Instinct MI50s, #638) enumerate as "Display controller",
        // not "VGA compatible controller", so match all three classes just
        // like the slot-hint pass above.
        for line in text.lines() {
            let lower = line.to_lowercase();
            if (lower.contains("vga") || lower.contains("3d") || lower.contains("display"))
                && (lower.contains("amd") || lower.contains("ati"))
                && let Some(model) = Self::extract_model_from_lspci_line(line)
            {
                return Some(model);
            }
        }
        None
    }

    /// Resolve NVIDIA GPU name from lspci, optionally prioritizing specific
    /// PCI slots discovered from sysfs.
    fn get_nvidia_gpu_name_lspci(slot_hints: &[String]) -> Option<String> {
        let text = Self::lspci_output()?;

        // First pass: match exact slot (e.g. "0000:01:00.0"), if available.
        for slot in slot_hints {
            for line in text.lines() {
                let lower = line.to_lowercase();
                if line.starts_with(slot)
                    && (lower.contains("vga") || lower.contains("3d") || lower.contains("display"))
                    && lower.contains("nvidia")
                    && let Some(model) = Self::extract_model_from_lspci_line(line)
                {
                    return Some(model);
                }
            }
        }

        // Fallback: any NVIDIA display controller line.
        for line in text.lines() {
            let lower = line.to_lowercase();
            if (lower.contains("vga") || lower.contains("3d") || lower.contains("display"))
                && lower.contains("nvidia")
                && let Some(model) = Self::extract_model_from_lspci_line(line)
            {
                return Some(model);
            }
        }

        None
    }

    /// Read lspci output, with host fallback for containerized environments.
    ///
    /// Memoized for the life of the process. The PCI topology does not change
    /// under us, and `lspci -nnD` is slow enough to matter (~340 ms on a
    /// Ryzen AI Max+ 395): it is consulted once per AMD card for naming, by
    /// the NVIDIA and Intel fallbacks, and again by the APU carveout scan
    /// added in 1.1.13, which together cost `llmfit system` 300 ms and
    /// `llmfit fit` 600 ms over 1.1.12.
    fn lspci_output() -> Option<String> {
        static LSPCI: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        LSPCI.get_or_init(Self::run_lspci).clone()
    }

    fn run_lspci() -> Option<String> {
        let local = std::process::Command::new("lspci")
            .arg("-nnD")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok());

        if local.is_some() {
            return local;
        }

        std::process::Command::new("flatpak-spawn")
            .args(["--host", "lspci", "-nnD"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
    }

    /// Extract a likely model name from an lspci line.
    /// Prefers human-readable bracketed tokens (e.g. "[GeForce RTX 2060]").
    fn extract_model_from_lspci_line(line: &str) -> Option<String> {
        let mut best: Option<String> = None;
        let mut rest = line;

        while let Some(start) = rest.find('[') {
            let after = &rest[start + 1..];
            let Some(end) = after.find(']') else { break };
            let token = after[..end].trim();
            let usable = !token.is_empty()
                && !token.contains(':')
                && !token.chars().all(|c| c.is_ascii_digit());

            if usable
                && best
                    .as_ref()
                    .map(|current| token.len() > current.len())
                    .unwrap_or(true)
            {
                best = Some(token.to_string());
            }

            rest = &after[end + 1..];
        }

        if best.is_some() {
            return best;
        }

        // Fallback: text after the first ": " separator.
        line.split_once(": ")
            .map(|(_, right)| right.trim().to_string())
            .filter(|s| !s.is_empty())
    }

    /// Detect GPUs on Windows via WMI (Win32_VideoController).
    /// Returns all discrete GPUs found (AMD, NVIDIA, Intel, etc.).
    /// When both discrete and integrated GPUs are present, the integrated
    /// GPUs are filtered out so the discrete GPU is selected as primary.
    /// Also returns `SystemPartitionCommitLimitPercentage` from the registry
    /// probe, which sizes an integrated GPU's shared pool (see
    /// `apply_windows_shared_gpu_pool`).
    fn detect_gpu_windows_info() -> (Vec<GpuInfo>, Option<u32>) {
        if !cfg!(target_os = "windows") {
            return (Vec::new(), None);
        }

        // Use PowerShell to query WMI — more reliable than wmic (deprecated)
        if let Ok(output) = std::process::Command::new("powershell")
            .arg("-NoProfile")
            .arg("-Command")
            .arg("Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ForEach-Object { $_.Name + '|' + $_.AdapterRAM }")
            .output()
            && output.status.success()
        {
            // Lossy decode: PowerShell 5.1 emits the console OEM codepage, and
            // a strict decode would throw away every adapter over one ® in a
            // single name.
            let text = String::from_utf8_lossy(&output.stdout);
            let gpus = Self::parse_windows_gpu_list(&text);
            if !gpus.is_empty() {
                let registry = detect_windows_registry_probe();
                return (
                    Self::finish_windows_gpus(gpus, &registry.vram),
                    registry.commit_limit_percent,
                );
            }
        }

        // Fallback to wmic for older Windows
        let gpus = Self::detect_gpu_windows_wmic_list();
        let registry = detect_windows_registry_probe();
        (
            Self::finish_windows_gpus(gpus, &registry.vram),
            registry.commit_limit_percent,
        )
    }

    /// Pure second half of the Windows adapter probe, shared by the
    /// PowerShell and wmic paths: correct each adapter's VRAM from the
    /// registry, then drop integrated GPUs that sit beside a discrete card.
    /// It leaves an integrated GPU's memory as reported; the shared pool is
    /// sized later, in `finish_detected_gpus`.
    fn finish_windows_gpus(gpus: Vec<GpuInfo>, registry_vram: &[(String, u64)]) -> Vec<GpuInfo> {
        let gpus = Self::apply_registry_vram(gpus, registry_vram);
        Self::prefer_discrete_gpus(gpus)
    }

    /// Pure last filter of `detect_all_gpus`: drop integrated GPUs that sit
    /// beside a discrete card, then size the shared pool of a Windows
    /// integrated GPU left on its own (issue #1304).
    ///
    /// Both run once every probe has reported. `prefer_discrete_gpus` reads
    /// a generic "Radeon Graphics" adapter with 8 GB or more as a discrete
    /// card (issue #638). Pooled before the last probe, such an adapter
    /// would be kept, and ranked first, beside a discrete card that only a
    /// later probe found.
    fn finish_detected_gpus(
        gpus: Vec<GpuInfo>,
        windows_adapters: &[String],
        total_ram_gb: f64,
        commit_limit_percent: Option<u32>,
    ) -> Vec<GpuInfo> {
        let gpus = Self::prefer_discrete_gpus(gpus);
        Self::apply_windows_shared_gpu_pool(
            gpus,
            windows_adapters,
            total_ram_gb,
            commit_limit_percent,
        )
    }

    /// Report a Windows integrated GPU as unified memory (issue #1304).
    ///
    /// An integrated GPU maps system RAM, up to a cap Windows enforces.
    /// `Win32_VideoController.AdapterRAM` and the registry `MemorySize` behind
    /// it do not describe that pool: an Arc 140V on a 32 GB Core Ultra 7 258V
    /// reports 2 GiB there while DXGI reports 17.98 GiB of shared memory.
    /// Read as dedicated VRAM, the 2 GiB sent every larger model to
    /// `CpuOffload` at half the estimated speed.
    ///
    /// The pool is `total_ram_gb` x `SystemPartitionCommitLimitPercentage`
    /// (see `windows_shared_gpu_pool_gb`), not the whole of RAM the Linux
    /// Intel path uses. A size already reported above the pool is kept: an
    /// AMD APU's BIOS carveout can exceed the shared cap, and the machine
    /// must not report less GPU memory than it did before.
    ///
    /// This applies only when the integrated GPU is the one GPU found: the
    /// single entry left after every probe, integrated by name, and one of
    /// `windows_adapters`, the adapters the Windows probe listed. Beside a
    /// discrete card nothing changes, so that card keeps its own VRAM, stays
    /// primary, and gets no shared pool added to it (issue #1096). Two
    /// integrated adapters are also left alone, because each would be given
    /// the one pool. Off Windows `windows_adapters` is empty.
    ///
    /// On Ryzen AI MAX the override in `detect_all_gpus` has already set the
    /// full RAM figure. That is never below the pool, so it is kept.
    fn apply_windows_shared_gpu_pool(
        mut gpus: Vec<GpuInfo>,
        windows_adapters: &[String],
        total_ram_gb: f64,
        commit_limit_percent: Option<u32>,
    ) -> Vec<GpuInfo> {
        if total_ram_gb <= 0.0 {
            return gpus;
        }
        if let [gpu] = gpus.as_mut_slice()
            && Self::is_integrated_gpu_name(&gpu.name)
            && windows_adapters.contains(&gpu.name)
        {
            let pool_gb = windows_shared_gpu_pool_gb(total_ram_gb, commit_limit_percent);
            gpu.unified_memory = true;
            gpu.vram_gb = Some(
                gpu.vram_gb
                    .map_or(pool_gb, |reported| reported.max(pool_gb)),
            );
        }
        gpus
    }

    /// Override WMI-derived VRAM with the 64-bit value the display driver
    /// publishes in the registry (issue #830).
    ///
    /// `Win32_VideoController.AdapterRAM` is a `uint32`, so any card with 4 GB
    /// or more reports ~4293918720 bytes. `resolve_wmi_vram` then falls back to
    /// guessing from the product name, and cards missing from that table land
    /// on a generic vendor default — an AMD Radeon AI PRO R9700 (32 GB) was
    /// reported as 8 GB. `HardwareInformation.qwMemorySize` is a REG_QWORD
    /// written by the driver itself, so it is exact for any adapter size.
    ///
    /// Entries are matched to adapters by driver description, which mirrors
    /// `Win32_VideoController.Name` on every mainstream WDDM driver. Adapters
    /// with no registry match keep whatever VRAM detection already produced.
    fn apply_registry_vram(gpus: Vec<GpuInfo>, registry: &[(String, u64)]) -> Vec<GpuInfo> {
        if registry.is_empty() {
            return gpus;
        }
        gpus.into_iter()
            .map(|mut gpu| {
                if let Some(bytes) = Self::match_registry_vram(&gpu.name, registry) {
                    gpu.vram_gb = Some(bytes as f64 / (1024.0 * 1024.0 * 1024.0));
                }
                gpu
            })
            .collect()
    }

    /// Find the registry VRAM entry belonging to `name`.
    ///
    /// An exact driver-description match is preferred; `DriverDesc` is what
    /// populates `Win32_VideoController.Name`, so it normally hits. Failing
    /// that, a containment match is accepted only when exactly one entry
    /// matches — an ambiguous partial (a "RTX 4090" adapter against both
    /// "RTX 4090" and "RTX 4090 Ti" entries) must not silently bind to the
    /// wrong card's VRAM.
    fn match_registry_vram(name: &str, registry: &[(String, u64)]) -> Option<u64> {
        let target = normalize_gpu_name_for_match(name);
        if target.is_empty() {
            return None;
        }
        if let Some((_, bytes)) = registry
            .iter()
            .find(|(desc, _)| normalize_gpu_name_for_match(desc) == target)
        {
            return Some(*bytes);
        }
        let mut partial = registry.iter().filter(|(desc, _)| {
            let desc = normalize_gpu_name_for_match(desc);
            !desc.is_empty() && (desc.contains(&target) || target.contains(&desc))
        });
        match (partial.next(), partial.next()) {
            (Some((_, bytes)), None) => Some(*bytes),
            _ => None,
        }
    }

    /// Parse `DriverDesc|bytes` lines from the display-class registry dump.
    ///
    /// Implausibly small values are dropped rather than trusted. The WDK
    /// documents `HardwareInformation.MemorySize` as megabytes while WMI maps
    /// the same value to a bytes-typed field, and real drivers write bytes; a
    /// driver that followed the WDK to the letter would report "8192" for an
    /// 8 GB card. Anything under 64 MiB is therefore treated as unusable, so a
    /// mis-typed value falls back to the existing estimate instead of
    /// overwriting a good one with a few kilobytes.
    fn parse_windows_registry_vram(text: &str) -> Vec<(String, u64)> {
        // Smallest value that can plausibly be a byte count for a real
        // adapter. Below this the units are wrong, not the card.
        const MIN_PLAUSIBLE_VRAM_BYTES: u64 = 64 * 1024 * 1024;

        let mut entries = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some((desc, bytes)) = line.split_once('|') else {
                continue;
            };
            let desc = desc.trim();
            let Ok(bytes) = bytes.trim().parse::<u64>() else {
                continue;
            };
            if desc.is_empty() || bytes < MIN_PLAUSIBLE_VRAM_BYTES {
                continue;
            }
            entries.push((desc.to_string(), bytes));
        }
        entries
    }

    /// RAM figure for AMD APUs with a BIOS UMA carveout (issues #810, #964).
    ///
    /// The OS view of RAM excludes the carveout, so a 32 GB machine with an
    /// 8 GB frame buffer reports ~24 GB, and a 128 GB Strix Halo with 96 GB
    /// given to the GPU reports ~31 GB. For AMD APUs, recover the installed
    /// total:
    ///
    /// * Windows: installed DIMM capacity (`Win32_PhysicalMemory`, read from
    ///   SMBIOS and unaffected by the carveout), preferred when the gap is
    ///   carveout-sized.
    /// * Linux: the carveout itself, added back. amdgpu exposes it verbatim
    ///   as the integrated GPU's `mem_info_vram_total`; nothing in sysfs
    ///   reports the installed total directly.
    ///
    /// Everything else keeps the sysinfo figure, as does any failure of the
    /// platform query. `available_ram_gb` is untouched either way, so fit
    /// grading against currently-free RAM is unaffected.
    fn apu_total_ram_gb(cpu_name: &str, sysinfo_total_gb: f64) -> f64 {
        if !is_amd_apu(cpu_name) {
            return sysinfo_total_gb;
        }
        if cfg!(target_os = "windows") {
            return match detect_windows_physical_total_ram_gb() {
                Some(physical) => apply_ram_carveout_override(sysinfo_total_gb, physical),
                None => sysinfo_total_gb,
            };
        }
        match Self::linux_apu_uma_carveout_gb() {
            Some(carveout) => sysinfo_total_gb + carveout,
            None => sysinfo_total_gb,
        }
    }

    /// The BIOS UMA carveout of the APU's integrated GPU on Linux, read from
    /// amdgpu's `mem_info_vram_total`. `None` off Linux, without sysfs, or
    /// when the integrated card cannot be singled out (see
    /// [`Self::apu_uma_carveout_from_cards`]).
    fn linux_apu_uma_carveout_gb() -> Option<f64> {
        if !cfg!(target_os = "linux") {
            return None;
        }
        let cards =
            Self::scan_amd_sysfs_cards(std::path::Path::new("/sys/class/drm"), |_, hints| {
                Self::get_amd_gpu_name_lspci(hints)
            });
        Self::apu_uma_carveout_from_cards(&cards)
    }

    /// Pick the integrated GPU's measured VRAM out of the AMD cards sysfs
    /// exposes; on an APU that is the firmware carveout. Exactly one
    /// integrated-class card with a readable `mem_info_vram_total` is
    /// required: a lone discrete card (iGPU disabled in BIOS) or two
    /// integrated-looking cards yield nothing rather than a guess, since the
    /// figure is added straight onto the RAM total.
    fn apu_uma_carveout_from_cards(cards: &[AmdSysfsCard]) -> Option<f64> {
        let mut igpu_vram = cards
            .iter()
            .filter(|card| Self::is_integrated_gpu_name(&card.name))
            .filter_map(|card| card.vram_gb);
        let carveout = igpu_vram.next()?;
        if igpu_vram.next().is_some() {
            return None;
        }
        Some(carveout)
    }

    /// Fallback Windows GPU detection via wmic (works on older systems).
    fn detect_gpu_windows_wmic_list() -> Vec<GpuInfo> {
        let output = match std::process::Command::new("wmic")
            .arg("path")
            .arg("win32_VideoController")
            .arg("get")
            .arg("Name,AdapterRAM")
            .arg("/format:csv")
            .output()
        {
            Ok(o) if o.status.success() => o,
            _ => return Vec::new(),
        };

        let text = match String::from_utf8(output.stdout) {
            Ok(t) => t,
            Err(_) => return Vec::new(),
        };

        let mut gpus = Vec::new();
        // CSV format: Node,AdapterRAM,Name
        for line in text.lines().skip(1) {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split(',').collect();
            if parts.len() >= 3 {
                let raw_vram: u64 = parts[1].trim().parse().unwrap_or(0);
                let name = parts[2..].join(",").trim().to_string();
                if let Some(gpu) = Self::windows_gpu_from_wmi(name, raw_vram) {
                    gpus.push(gpu);
                }
            }
        }
        gpus
    }

    /// Parse all GPU entries from PowerShell output (Name|AdapterRAM per line).
    fn parse_windows_gpu_list(text: &str) -> Vec<GpuInfo> {
        let mut gpus = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some((name, raw_vram)) = line.split_once('|') else {
                continue;
            };
            let Ok(raw_vram) = raw_vram.trim().parse::<u64>() else {
                continue;
            };
            let name = name.trim().to_string();

            if let Some(gpu) = Self::windows_gpu_from_wmi(name, raw_vram) {
                gpus.push(gpu);
            }
        }
        gpus
    }

    /// Convert one Win32_VideoController row into an inference-capable GPU.
    fn windows_gpu_from_wmi(name: String, raw_vram: u64) -> Option<GpuInfo> {
        let lower = name.to_lowercase();
        if lower.is_empty()
            || lower.contains("microsoft")
            || lower.contains("basic")
            || lower.contains("virtual")
            || Self::is_legacy_intel_igpu_name(&name)
        {
            return None;
        }

        Some(GpuInfo {
            backend: Self::infer_gpu_backend(&name),
            vram_gb: Self::resolve_wmi_vram(raw_vram, &name),
            name,
            count: 1,
            unified_memory: false,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        })
    }

    /// Intel HD / UHD Graphics has no useful LLM compute: it predates the
    /// integrated generations current oneAPI runtimes target, and even with
    /// SYCL configured it runs slower than the CPU beside it (a UHD 630 box
    /// in issue #964 ran every Ollama load at 100% CPU). Its "VRAM" is a
    /// shared-memory aperture (WMI AdapterRAM) or the whole RAM pool echoed
    /// back (lspci / Vulkan), so exposing it as a GPU double-counts system
    /// RAM and routes fits through GPU mode (issues #840, #964). Iris Xe and
    /// Arc integrated GPUs are kept: they are real SYCL / Vulkan targets with
    /// a unified pool (issue #609).
    fn is_legacy_intel_igpu_name(name: &str) -> bool {
        let lower = name.to_lowercase();
        let legacy_codename = lower.contains("integrated graphics controller")
            && [
                "sandybridge",
                "sandy bridge",
                "ivybridge",
                "ivy bridge",
                "haswell",
                "broadwell",
            ]
            .iter()
            .any(|generation| lower.contains(generation));
        let legacy_generation = lower.contains("graphics controller")
            && [
                "2nd generation core processor",
                "2nd gen core processor",
                "3rd gen core processor",
                "4th gen core processor",
            ]
            .iter()
            .any(|generation| lower.contains(generation));
        lower.contains("intel")
            && (lower.contains("hd graphics") || legacy_codename || legacy_generation)
    }

    /// When both discrete and integrated GPUs are detected on Windows,
    /// drop the integrated GPUs so the discrete GPU becomes primary.
    /// If only integrated GPUs are present, keep them all (iGPU-only systems).
    ///
    /// Hailo NPUs are exempt from that decision: their names match none of
    /// the integrated patterns, so counting a Hailo entry as the discrete
    /// card would drop a lone iGPU (an Intel mini PC with a Hailo-8 M.2
    /// card) or split off a Ryzen AI MAX's unified pool. Hailo entries
    /// stay in the list either way; only their influence on the decision
    /// is removed (review on PR #1420).
    fn prefer_discrete_gpus(gpus: Vec<GpuInfo>) -> Vec<GpuInfo> {
        let is_hailo_npu = |g: &GpuInfo| g.backend == GpuBackend::Hailo;
        let is_integrated_display_gpu =
            |g: &GpuInfo| !is_hailo_npu(g) && Self::is_integrated_gpu(&g.name, g.vram_gb);
        let has_discrete_display_gpu = gpus
            .iter()
            .any(|g| !is_hailo_npu(g) && !Self::is_integrated_gpu(&g.name, g.vram_gb));

        if has_discrete_display_gpu {
            gpus.into_iter()
                .filter(|g| !is_integrated_display_gpu(g))
                .collect()
        } else {
            // No discrete GPUs found; keep everything (iGPU-only system).
            gpus
        }
    }

    /// VRAM-aware integrated-GPU check.
    ///
    /// Intel iGPU product names (UHD/HD/Iris) are conclusive, but the AMD
    /// "Radeon Graphics" pattern is ambiguous: datacenter accelerators like
    /// the Instinct MI50/MI60 report the generic `Card Series: AMD Radeon
    /// Graphics` through rocm-smi on some firmware. No true iGPU has this
    /// much *dedicated* VRAM, so a large-VRAM AMD-generic device is treated
    /// as discrete rather than dropped (issue #638).
    fn is_integrated_gpu(name: &str, vram_gb: Option<f64>) -> bool {
        const AMD_GENERIC_DISCRETE_VRAM_GB: f64 = 8.0;
        if !Self::is_integrated_gpu_name(name) {
            return false;
        }
        // A named AMD mobile iGPU (Radeon 610M…890M) is conclusively
        // integrated. With BIOS UMA carveouts of 8 GB+ now reported correctly
        // (issue #810), these would otherwise trip the large-VRAM "generic
        // name is really an Instinct" escape hatch below (issue #638) and be
        // promoted to discrete.
        if Self::is_amd_mobile_igpu_name(name) {
            return true;
        }
        let lower = name.to_lowercase();
        let amd_generic = lower.contains("radeon") && !lower.contains("(integrated)");
        !(amd_generic && vram_gb.unwrap_or(0.0) >= AMD_GENERIC_DISCRETE_VRAM_GB)
    }

    /// Heuristic: returns true when the GPU name matches known integrated GPU
    /// patterns on Windows (Intel UHD/HD/Iris, AMD Radeon Graphics without a
    /// discrete model number like RX).
    fn is_integrated_gpu_name(name: &str) -> bool {
        let lower = name.to_lowercase();

        // Explicitly tagged as integrated (e.g. from APU detection path)
        if lower.contains("(integrated)") {
            return true;
        }

        // Named AMD mobile iGPUs (Radeon 610M…890M) are conclusive even
        // without the "Graphics" suffix some drivers omit.
        if Self::is_amd_mobile_igpu_name(name) {
            return true;
        }

        // Intel: integrated unless the name carries a discrete Arc product
        // code. A Core Ultra iGPU names no series at all — "Intel(R) Graphics"
        // on Windows, "Intel Arc Graphics 130V/140V" from lspci — so matching
        // on UHD/HD/Iris alone let it through as if it were a second dGPU and
        // its shared-memory aperture inflated the pool (issue #1096).
        if lower.contains("intel") {
            return !Self::has_intel_arc_product_code(&lower);
        }

        // AMD integrated: "Radeon Graphics" or "Radeon(TM) Graphics" without
        // a discrete series identifier (RX, PRO, Vega 56/64, VII, W-series).
        if lower.contains("radeon") && lower.contains("graphics") {
            let has_discrete_tag = lower.contains("rx ")
                || lower.contains("pro ")
                || lower.contains("vega")
                || lower.contains(" vii")
                || lower.contains(" w");
            return !has_discrete_tag;
        }

        false
    }

    /// True for a discrete Intel Arc product code: the A/B series token of
    /// "Arc A770", "Arc B580" or "Arc Pro B60". Windows inserts "(TM)" between
    /// the family and the code, so the code is matched on its own shape rather
    /// than its position. The only iGPU names with this shape are Panther
    /// Lake's (see `is_xe3_igpu_code`), so those are left out, and for every
    /// other Intel name the absence of a code is conclusive rather than merely
    /// suggestive.
    ///
    /// Mobile discrete parts append an `m` to the same shape — "Arc A370M",
    /// "Arc Pro A60M" — so an optional trailing `m` is stripped before the
    /// digits are checked, widening the token to 3-5 characters.
    fn has_intel_arc_product_code(lower: &str) -> bool {
        lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|tok| (3..=5).contains(&tok.len()))
            .any(|tok| {
                let code = tok.strip_suffix('m').unwrap_or(tok);
                matches!(code.as_bytes()[0], b'a' | b'b')
                    && code.as_bytes()[1].is_ascii_digit()
                    && code.as_bytes()[1..].iter().all(u8::is_ascii_digit)
                    && !Self::is_xe3_igpu_code(tok)
            })
    }

    /// True for the Xe3 iGPU code of Panther Lake: `b3` and two more digits,
    /// as in "Intel(R) Arc(TM) B390 GPU", "Arc B370" and their "Arc Pro"
    /// forms. No discrete Battlemage card uses a 3xx number (B570, B580,
    /// Pro B50 to B70). Only the bare token counts, not one with an `m`.
    fn is_xe3_igpu_code(tok: &str) -> bool {
        tok.len() == 4 && tok.starts_with("b3") && tok[2..].bytes().all(|b| b.is_ascii_digit())
    }

    /// True for AMD's mobile-iGPU naming: "Radeon" plus a bare three-digit
    /// model number suffixed with M ("Radeon 780M Graphics", "Radeon 890M").
    /// No discrete card uses that shape — discrete mobile parts carry an RX
    /// prefix ("Radeon RX 7900M") — so the pattern is conclusive regardless
    /// of reported VRAM.
    fn is_amd_mobile_igpu_name(name: &str) -> bool {
        let lower = name.to_lowercase();
        if !lower.contains("radeon") || lower.contains("rx") {
            return false;
        }
        lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| {
                tok.len() == 4 && tok.ends_with('m') && tok[..3].chars().all(|c| c.is_ascii_digit())
            })
    }

    /// WMI AdapterRAM is a 32-bit field, capped at ~4 GB.
    /// If reported value is suspiciously low, estimate from GPU name.
    fn resolve_wmi_vram(raw_bytes: u64, name: &str) -> Option<f64> {
        let mut vram_gb = raw_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        if vram_gb < 0.1 || (vram_gb <= 4.1 && estimate_vram_from_name(name) > 4.1) {
            let estimated = estimate_vram_from_name(name);
            if estimated > 0.0 {
                vram_gb = estimated;
            }
        }
        if vram_gb > 0.0 { Some(vram_gb) } else { None }
    }

    /// Infer the most likely inference backend from a GPU name string.
    fn infer_gpu_backend(name: &str) -> GpuBackend {
        let lower = name.to_lowercase();
        if lower.contains("nvidia")
            || lower.contains("geforce")
            || lower.contains("quadro")
            || lower.contains("tesla")
            || lower.contains("rtx")
        {
            GpuBackend::Cuda
        } else if lower.contains("amd") || lower.contains("radeon") || lower.contains("ati") {
            // On Windows, Vulkan is the primary inference path for AMD GPUs
            // (ROCm support on Windows is limited)
            GpuBackend::Vulkan
        } else if lower.contains("intel") || lower.contains("arc") {
            GpuBackend::Sycl
        } else {
            GpuBackend::Vulkan
        }
    }

    /// Detect Intel GPUs (integrated or discrete Arc) via lspci, with a sysfs
    /// vendor-ID fallback when lspci is unavailable.
    ///
    /// Dedicated VRAM for discrete Arc cards is read from sysfs per PCI
    /// address (issue #609): the `xe` driver exposes per-tile
    /// `tileN/physical_vram_size_bytes` and i915 exposes
    /// `drm/cardN/lmem_total_bytes` (`mem_info_vram_total` is amdgpu-only).
    /// Integrated GPUs (always at PCI address 00:02.0 on Intel platforms)
    /// share system RAM and are reported as unified-memory devices with the
    /// full RAM pool, matching the AMD APU and Apple Silicon conventions.
    /// Legacy HD / UHD iGPUs are skipped entirely (see
    /// [`Self::is_legacy_intel_igpu_name`]).
    fn detect_intel_gpus(total_ram_gb: f64) -> Vec<GpuInfo> {
        let lspci = Self::lspci_output();
        Self::detect_intel_gpus_with_sources(
            total_ram_gb,
            lspci.as_deref(),
            std::path::Path::new("/sys/class/drm"),
        )
    }

    fn detect_intel_gpus_with_sources(
        total_ram_gb: f64,
        lspci: Option<&str>,
        drm_root: &std::path::Path,
    ) -> Vec<GpuInfo> {
        if let Some(text) = lspci {
            return Self::parse_intel_gpus_from_lspci(
                text,
                total_ram_gb,
                Self::intel_dgpu_vram_gb_from_sysfs,
                Self::intel_dgpu_pcie_link_from_sysfs,
            );
        }

        // Fallback: lspci unavailable — sysfs vendor ID at least tells us an
        // Intel GPU exists, but not whether it's integrated or discrete.
        if let Ok(entries) = std::fs::read_dir(drm_root) {
            for entry in entries.flatten() {
                let card_path = entry.path();
                let fname = match card_path.file_name().and_then(|f| f.to_str()) {
                    Some(f) => f,
                    None => continue,
                };
                if !fname.starts_with("card") || fname.contains('-') {
                    continue;
                }
                if let Ok(vendor) = std::fs::read_to_string(card_path.join("device/vendor"))
                    && vendor.trim() == "0x8086"
                {
                    // Dedicated VRAM (if any) identifies the card as discrete.
                    let vram_gb = Self::intel_dgpu_vram_gb_from_pci_dir(&card_path.join("device"));
                    return vec![GpuInfo {
                        name: "Intel Graphics".to_string(),
                        vram_gb,
                        backend: GpuBackend::Sycl,
                        count: 1,
                        unified_memory: false,
                        free_vram_gb: None,
                        free_vram_per_card_gb: Vec::new(),
                        pcie_links: Vec::new(),
                    }];
                }
            }
        }

        Vec::new()
    }

    /// Classify Intel display controllers from `lspci -nnD` output.
    /// Separated from [`Self::detect_intel_gpus`] so real lspci captures can
    /// be used as regression fixtures; `dgpu_vram_gb` and `dgpu_pcie_link` map
    /// a discrete card's PCI address to its dedicated VRAM and its PCIe link
    /// (sysfs in production, a fixture in tests). Integrated GPUs get no link:
    /// they sit on the CPU die.
    fn parse_intel_gpus_from_lspci(
        text: &str,
        total_ram_gb: f64,
        dgpu_vram_gb: impl Fn(&str) -> Option<f64>,
        dgpu_pcie_link: impl Fn(&str) -> Option<PcieLink>,
    ) -> Vec<GpuInfo> {
        let mut gpus = Vec::new();
        for line in text.lines() {
            let lower = line.to_lowercase();
            let is_display = lower.contains("vga compatible")
                || lower.contains("3d controller")
                || lower.contains("display controller");
            if !is_display || !line.contains("[8086:") {
                continue;
            }
            let name = Self::intel_name_from_lspci_line(line);
            if Self::is_legacy_intel_igpu_name(&name) {
                continue;
            }
            // Intel iGPUs live at PCI 00:02.0 on the root complex; discrete
            // cards enumerate behind a bridge on a nonzero bus.
            let addr = line.split_whitespace().next().unwrap_or("");
            let integrated = addr.ends_with(":00:02.0") || addr == "00:02.0";
            if integrated {
                gpus.push(GpuInfo {
                    name: format!("{name} (integrated)"),
                    vram_gb: Some(total_ram_gb),
                    backend: GpuBackend::Sycl,
                    count: 1,
                    unified_memory: true,
                    free_vram_gb: None,
                    free_vram_per_card_gb: Vec::new(),
                    pcie_links: Vec::new(),
                });
            } else {
                gpus.push(GpuInfo {
                    name,
                    vram_gb: dgpu_vram_gb(addr),
                    backend: GpuBackend::Sycl,
                    count: 1,
                    unified_memory: false,
                    free_vram_gb: None,
                    free_vram_per_card_gb: Vec::new(),
                    pcie_links: dgpu_pcie_link(addr).into_iter().collect(),
                });
            }
        }
        gpus
    }

    /// Dedicated VRAM of a discrete Intel GPU, from sysfs by PCI address
    /// (domain-qualified, as printed by `lspci -nnD`, e.g. "0000:03:00.0").
    fn intel_dgpu_vram_gb_from_sysfs(pci_addr: &str) -> Option<f64> {
        Self::intel_dgpu_vram_gb_from_pci_dir(
            &std::path::Path::new("/sys/bus/pci/devices").join(pci_addr),
        )
    }

    /// PCIe link of a discrete Intel GPU, from sysfs by PCI address (as printed
    /// by `lspci -nnD`), through [`Self::sysfs_slot_pcie_link`]: on Arc that is
    /// the card's upstream port. There is no fallback to the GPU's own files:
    /// an Arc GPU reports Gen1 x1 there, so a path that can't be resolved gives
    /// no link rather than a wrong one.
    fn intel_dgpu_pcie_link_from_sysfs(pci_addr: &str) -> Option<PcieLink> {
        Self::sysfs_slot_pcie_link(&std::path::Path::new("/sys/bus/pci/devices").join(pci_addr))
    }

    /// Read a discrete Intel GPU's dedicated VRAM from its sysfs PCI device
    /// directory. The `xe` driver exposes one `tileN/physical_vram_size_bytes`
    /// per tile (summed here for multi-tile cards); i915 exposes a single
    /// `drm/cardN/lmem_total_bytes`. Returns `None` for iGPUs (neither file
    /// exists) or when the values are unreadable.
    fn intel_dgpu_vram_gb_from_pci_dir(dev_dir: &std::path::Path) -> Option<f64> {
        let mut total_bytes: u64 = 0;

        if let Ok(entries) = std::fs::read_dir(dev_dir) {
            for entry in entries.flatten() {
                let fname = entry.file_name();
                let fname = fname.to_string_lossy();
                if fname.starts_with("tile")
                    && let Ok(text) =
                        std::fs::read_to_string(entry.path().join("physical_vram_size_bytes"))
                    && let Ok(bytes) = text.trim().parse::<u64>()
                {
                    total_bytes += bytes;
                }
            }
        }

        if total_bytes == 0
            && let Ok(entries) = std::fs::read_dir(dev_dir.join("drm"))
        {
            for entry in entries.flatten() {
                let fname = entry.file_name();
                let fname = fname.to_string_lossy();
                if fname.starts_with("card")
                    && !fname.contains('-')
                    && let Ok(text) = std::fs::read_to_string(entry.path().join("lmem_total_bytes"))
                    && let Ok(bytes) = text.trim().parse::<u64>()
                {
                    total_bytes = bytes;
                    break;
                }
            }
        }

        (total_bytes > 0).then(|| total_bytes as f64 / 1_073_741_824.0)
    }

    /// Extract a readable GPU name from an Intel lspci line, e.g.
    /// `"... Intel Corporation Core Ultra 200V Series Processors Arc Graphics
    /// 130V/140V GPU [8086:64a0] (rev 04)"` → `"Intel Arc Graphics 130V/140V"`.
    fn intel_name_from_lspci_line(line: &str) -> String {
        let after = line
            .split_once("Intel Corporation")
            .map(|(_, r)| r)
            .unwrap_or(line);
        let cleaned = after.split(" [8086:").next().unwrap_or(after).trim();
        let mut name = if let Some(idx) = cleaned.find("Arc") {
            // Codename lines bracket the marketing name: "DG2 [Arc A770]".
            format!("Intel {}", cleaned[idx..].trim_end_matches(']'))
        } else if cleaned.is_empty() {
            "Intel Graphics".to_string()
        } else {
            format!("Intel {cleaned}")
        };
        if let Some(stripped) = name.strip_suffix(" GPU") {
            name = stripped.to_string();
        }
        name
    }

    /// Detect Apple Silicon GPU via system_profiler.
    /// Returns total system RAM as VRAM since memory is unified.
    /// The unified memory pool capacity is the total RAM -- it doesn't
    /// fluctuate with current usage the way available RAM does.
    fn detect_apple_gpu(total_ram_gb: f64) -> Option<f64> {
        // system_profiler only exists on macOS
        let output = std::process::Command::new("system_profiler")
            .arg("SPDisplaysDataType")
            .output()
            .ok()?;

        if !output.status.success() {
            return None;
        }

        let text = String::from_utf8(output.stdout).ok()?;
        Self::parse_apple_gpu_from_system_profiler(&text, total_ram_gb)
    }

    /// Whether the primary GPU is an Apple Silicon GPU, named after its
    /// chip, that runs through Vulkan: Mesa's driver on Asahi Linux (#1267).
    /// llmfit's Apple bandwidth figures and measured presets come from macOS,
    /// where llama.cpp and MLX run on Metal, so they don't describe it.
    pub(crate) fn is_apple_gpu_on_vulkan(&self) -> bool {
        self.backend == GpuBackend::Vulkan
            && self
                .gpu_name
                .as_deref()
                .is_some_and(Self::is_apple_silicon_gpu_name)
    }

    fn is_apple_silicon_gpu_name(name: &str) -> bool {
        let lower = name.trim().trim_end_matches(':').to_ascii_lowercase();
        lower == "apple gpu"
            || ["apple m", "apple a"].iter().any(|prefix| {
                lower
                    .strip_prefix(prefix)
                    .and_then(|suffix| suffix.chars().next())
                    .is_some_and(|c| c.is_ascii_digit())
            })
    }

    fn parse_apple_gpu_from_system_profiler(text: &str, total_ram_gb: f64) -> Option<f64> {
        // Both M-series and A-series Macs have Apple Silicon GPUs. Match
        // the device heading or chipset field, not arbitrary Apple branding.
        let is_apple_gpu = text.lines().any(|line| {
            let line = line.trim();
            Self::is_apple_silicon_gpu_name(line.strip_prefix("Chipset Model:").unwrap_or(line))
        });

        if is_apple_gpu {
            // Unified memory: GPU and CPU share the same RAM pool.
            // Report total RAM as the VRAM capacity.
            Some(total_ram_gb)
        } else {
            None
        }
    }

    /// Detect macOS Metal GPUs from system_profiler.
    ///
    /// Apple Silicon uses the shared system RAM pool; Intel/AMD GPUs retain
    /// the VRAM value reported by the profiler.
    fn detect_macos_metal_gpus(total_ram_gb: f64) -> Vec<GpuInfo> {
        if !cfg!(target_os = "macos") {
            return Vec::new();
        }

        let output = std::process::Command::new("system_profiler")
            .args(["SPDisplaysDataType", "-json"])
            .output();
        let Ok(output) = output else {
            return Vec::new();
        };
        if !output.status.success() {
            return Vec::new();
        }

        Self::parse_macos_metal_gpus_from_system_profiler_json(&output.stdout, total_ram_gb)
    }

    fn parse_macos_metal_gpus_from_system_profiler_json(
        data: &[u8],
        total_ram_gb: f64,
    ) -> Vec<GpuInfo> {
        let Ok(json) = serde_json::from_slice::<serde_json::Value>(data) else {
            return Vec::new();
        };
        let Some(displays) = json.get("SPDisplaysDataType").and_then(|v| v.as_array()) else {
            return Vec::new();
        };
        displays
            .iter()
            .filter_map(|entry| {
                let name = entry
                    .get("sppci_model")
                    .or_else(|| entry.get("_name"))
                    .and_then(|v| v.as_str())?
                    .trim()
                    .to_string();
                let unified_memory = Self::is_apple_silicon_gpu_name(&name);

                let metal = entry
                    .get("spdisplays_mtlgpufamilysupport")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.trim().is_empty())
                    || entry.get("spdisplays_metal").and_then(|v| v.as_str())
                        == Some("spdisplays_supported");
                if !metal && !unified_memory {
                    return None;
                }

                let vram_gb = if unified_memory {
                    Some(total_ram_gb)
                } else {
                    entry
                        .get("spdisplays_vram")
                        .or_else(|| entry.get("_spdisplays_vram"))
                        .or_else(|| entry.get("spdisplays_vram_shared"))
                        .and_then(|v| v.as_str())
                        .and_then(parse_memory_size)
                };

                Some(GpuInfo {
                    name,
                    vram_gb,
                    backend: GpuBackend::Metal,
                    count: 1,
                    unified_memory,
                    free_vram_gb: None,
                    free_vram_per_card_gb: Vec::new(),
                    pcie_links: Vec::new(),
                })
            })
            .collect()
    }

    /// Whether a sysfs-like DRM root has a `cardN` bound to `asahi`, the
    /// Apple Silicon GPU driver on Asahi Linux. `apple-drm`, the display
    /// controller's driver, is not a GPU and is not matched. The caller owns
    /// the Linux check so the fixture tests run on every platform.
    fn has_asahi_gpu(drm_root: &std::path::Path) -> bool {
        let Ok(entries) = std::fs::read_dir(drm_root) else {
            return false;
        };
        entries.flatten().any(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            // Only look at cardN entries, not cardN-DP-1 etc.
            if !name.starts_with("card") || name.contains('-') {
                return false;
            }
            std::fs::read_to_string(entry.path().join("device").join("uevent"))
                .is_ok_and(|uevent| uevent.lines().any(|line| line.trim() == "DRIVER=asahi"))
        })
    }

    /// Mark the Asahi GPU as a unified-memory Vulkan device whose pool is
    /// `pool_gb`, the whole of system RAM as on macOS. Metal does not exist
    /// on Linux; Mesa's Vulkan driver is the GPU route there. When
    /// `vulkaninfo` already listed the GPU (Mesa names it after the chip,
    /// e.g. "Apple M1 Max (G13C C0)"), that entry is updated; otherwise one
    /// is added.
    fn apply_asahi_unified_gpu(gpus: &mut Vec<GpuInfo>, pool_gb: f64) {
        let listed = gpus
            .iter_mut()
            .find(|g| g.backend == GpuBackend::Vulkan && Self::is_apple_silicon_gpu_name(&g.name));
        match listed {
            Some(gpu) => {
                gpu.unified_memory = true;
                gpu.vram_gb = Some(pool_gb);
            }
            None => gpus.push(GpuInfo {
                name: "Apple Silicon GPU (Asahi)".to_string(),
                vram_gb: Some(pool_gb),
                backend: GpuBackend::Vulkan,
                count: 1,
                unified_memory: true,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            }),
        }
    }

    fn has_command(command: &str) -> bool {
        let Some(path_var) = std::env::var_os("PATH") else {
            return false;
        };

        for path in std::env::split_paths(&path_var) {
            let candidate = path.join(command);
            if candidate.is_file() {
                return true;
            }

            #[cfg(target_os = "windows")]
            for ext in [".exe", ".cmd", ".bat", ".com"] {
                let candidate = path.join(format!("{command}{ext}"));
                if candidate.is_file() {
                    return true;
                }
            }
        }

        false
    }

    /// Detect GPUs via Vulkan. This is especially useful on Android/Termux,
    /// where vendor-specific Linux utilities may be unavailable.
    fn detect_vulkan_gpu_info() -> Vec<GpuInfo> {
        if !Self::has_command("vulkaninfo") {
            return Vec::new();
        }

        let output = match std::process::Command::new("vulkaninfo")
            .arg("--summary")
            .output()
        {
            Ok(o) if o.status.success() => o,
            _ => match std::process::Command::new("vulkaninfo").output() {
                Ok(o) if o.status.success() => o,
                _ => return Vec::new(),
            },
        };

        let text = String::from_utf8_lossy(&output.stdout);
        Self::parse_vulkan_gpus(&text)
    }

    fn parse_vulkan_gpus(text: &str) -> Vec<GpuInfo> {
        let mut grouped: BTreeMap<String, u32> = BTreeMap::new();

        for name in Self::parse_vulkan_device_names(text) {
            if Self::is_software_vulkan_device(&name) || Self::is_legacy_intel_igpu_name(&name) {
                continue;
            }
            *grouped.entry(name).or_insert(0) += 1;
        }

        // Mesa's Dozen driver wraps D3D12 adapters as "Microsoft Direct3D12 (<name>)".
        // When the native driver also lists <name>, the wrapper is the same GPU twice.
        let dozen_duplicates: Vec<String> = grouped
            .keys()
            .filter(|name| {
                name.strip_prefix("Microsoft Direct3D12 (")
                    .and_then(|inner| inner.strip_suffix(')'))
                    .is_some_and(|inner| grouped.contains_key(inner))
            })
            .cloned()
            .collect();
        for name in dozen_duplicates {
            grouped.remove(&name);
        }

        grouped
            .into_iter()
            .map(|(name, count)| GpuInfo {
                backend: GpuBackend::Vulkan,
                count,
                name,
                unified_memory: false,
                vram_gb: None,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            })
            .collect()
    }

    fn merge_gpu_sources(mut primary: Vec<GpuInfo>, fallback: Vec<GpuInfo>) -> Vec<GpuInfo> {
        for candidate in fallback {
            let duplicate = primary
                .iter_mut()
                .find(|gpu| Self::is_same_gpu_name(&gpu.name, &candidate.name));
            match duplicate {
                Some(existing) => {
                    if !existing.unified_memory
                        && existing.vram_gb.unwrap_or(0.0) == 0.0
                        && candidate.vram_gb.unwrap_or(0.0) > 0.0
                    {
                        existing.vram_gb = candidate.vram_gb;
                    }
                }
                None => primary.push(candidate),
            }
        }

        primary.sort_by(|a, b| {
            let a_vram = a.vram_gb.unwrap_or(0.0);
            let b_vram = b.vram_gb.unwrap_or(0.0);
            b_vram
                .partial_cmp(&a_vram)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        primary
    }

    fn is_same_gpu_name(existing_name: &str, candidate_name: &str) -> bool {
        if Self::normalize_gpu_name_for_dedupe(existing_name)
            == Self::normalize_gpu_name_for_dedupe(candidate_name)
        {
            return true;
        }

        // ROCm reports AMD GPUs using a generic family name that lists multiple
        // model variants separated by "/" (e.g. "Radeon RX 7700S/7600/7600S/7600M
        // XT/PRO W7600"), while Vulkan/RADV reports the specific model with a
        // driver codename suffix (e.g. "AMD Radeon RX 7600 XT (RADV NAVI33)").
        // These refer to the same physical GPU but never match via exact
        // normalization, so we do a secondary check: if both names contain "amd"
        // or "radeon" and share at least one 3-5 digit model number, treat them
        // as the same device.
        let e_lower = existing_name.to_lowercase();
        let c_lower = candidate_name.to_lowercase();
        let is_amd = |s: &str| s.contains("radeon") || s.starts_with("amd ") || s.contains(" amd ");
        if is_amd(&e_lower) && is_amd(&c_lower) {
            let e_nums = Self::extract_gpu_model_numbers(&e_lower);
            let c_nums = Self::extract_gpu_model_numbers(&c_lower);
            if !e_nums.is_empty() && e_nums.iter().any(|n| c_nums.contains(n)) {
                return true;
            }
            // An APU has one integrated GPU, so an integrated entry is the
            // same device as a RADV one that names only an APU chip.
            if (Self::is_integrated_gpu_name(existing_name) && Self::is_unnamed_radv_igpu(&c_lower))
                || (Self::is_integrated_gpu_name(candidate_name)
                    && Self::is_unnamed_radv_igpu(&e_lower))
            {
                return true;
            }
        }

        // Intel: lspci reports platform names ("Intel Arc Graphics 130V/140V
        // (integrated)") while Mesa/Vulkan reports codenames ("Intel(R)
        // Arc(tm) Graphics (LNL)"). Same-model-number matches (A770 vs
        // "Arc A770") are the same device; an integrated entry also matches
        // a Vulkan Intel device with no model number of its own, since a
        // platform has at most one Intel iGPU.
        let is_intel = |s: &str| s.contains("intel");
        if is_intel(&e_lower) && is_intel(&c_lower) {
            let e_nums = Self::extract_gpu_model_numbers(&e_lower);
            let c_nums = Self::extract_gpu_model_numbers(&c_lower);
            if !e_nums.is_empty() && e_nums.iter().any(|n| c_nums.contains(n)) {
                return true;
            }
            // Arc Pro cards use 2-digit model numbers ("Pro B70") that the
            // 3-5 digit extractor drops; compare full letter-prefixed model
            // tokens (a770, b580, b70) as well.
            let e_toks = Self::extract_arc_model_tokens(&e_lower);
            let c_toks = Self::extract_arc_model_tokens(&c_lower);
            if !e_toks.is_empty() && e_toks.iter().any(|t| c_toks.contains(t)) {
                return true;
            }
            // An integrated entry matches a Vulkan Intel device only when the
            // latter has no model identifier at all — a two-digit Arc Pro
            // model ("B70") is a dGPU, not the platform iGPU. Panther Lake's
            // "Arc B390 (PTL)" names the iGPU itself, so its Xe3 code counts
            // as no identifier when lspci only says "Device".
            let no_model = |nums: &[String], toks: &[String]| {
                (nums.is_empty() && toks.is_empty())
                    || (!toks.is_empty() && toks.iter().all(|t| Self::is_xe3_igpu_code(t)))
            };
            if (e_lower.contains("(integrated)") && no_model(&c_nums, &c_toks))
                || (c_lower.contains("(integrated)") && no_model(&e_nums, &e_toks))
            {
                return true;
            }
        }

        false
    }

    /// True for the RADV name of an AMD integrated GPU that libdrm has no
    /// marketing name for: "AMD Radeon Graphics (RADV GFX1150)", lowercased.
    /// A discrete card too new for libdrm reads the same up to its chip name
    /// ("RADV NAVI48", or "RADV GFX1201" for RDNA4 on some Mesa versions), so
    /// those chips are left out.
    fn is_unnamed_radv_igpu(lower: &str) -> bool {
        lower
            .strip_prefix("amd radeon graphics (radv ")
            .is_some_and(|chip| {
                !["navi", "vega", "polaris", "gfx12"]
                    .iter()
                    .any(|discrete| chip.starts_with(discrete))
            })
    }

    /// Extract Intel Arc model tokens — a series letter (A/B/C/D) followed by
    /// 2-4 digits, e.g. "a770", "b580", "b70" — from a lowercased GPU name.
    fn extract_arc_model_tokens(name: &str) -> Vec<String> {
        name.split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|tok| {
                (3..=5).contains(&tok.len())
                    && matches!(tok.as_bytes()[0], b'a' | b'b' | b'c' | b'd')
                    && tok.as_bytes()[1..].iter().all(u8::is_ascii_digit)
            })
            .map(str::to_string)
            .collect()
    }

    /// Extract 3-5 digit numeric tokens from a GPU name (e.g. "7600", "6800").
    /// Used to compare AMD family names from ROCm against specific model names
    /// from Vulkan/RADV for deduplication.
    fn extract_gpu_model_numbers(name: &str) -> Vec<String> {
        let mut numbers = Vec::new();
        let mut current = String::new();
        for c in name.chars() {
            if c.is_ascii_digit() {
                current.push(c);
            } else {
                if current.len() >= 3 && current.len() <= 5 {
                    numbers.push(current.clone());
                }
                current.clear();
            }
        }
        if current.len() >= 3 && current.len() <= 5 {
            numbers.push(current);
        }
        numbers
    }

    fn normalize_gpu_name_for_dedupe(name: &str) -> String {
        let mut normalized = String::with_capacity(name.len());
        let mut last_was_separator = true;

        for ch in name.chars().flat_map(char::to_lowercase) {
            if ch.is_alphanumeric() {
                normalized.push(ch);
                last_was_separator = false;
            } else if !last_was_separator {
                normalized.push(' ');
                last_was_separator = true;
            }
        }

        normalized.trim().to_string()
    }

    fn parse_vulkan_device_names(text: &str) -> Vec<String> {
        let mut names = Vec::new();

        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            if let Some((key, value)) = trimmed.split_once('=')
                && key.trim().eq_ignore_ascii_case("deviceName")
            {
                let name = value.trim();
                if !name.is_empty() {
                    names.push(name.to_string());
                }
                continue;
            }

            if let Some(rest) = trimmed.strip_prefix("GPU id")
                && let Some(start) = rest.find('(')
                && let Some(end) = rest.rfind(')')
                && end > start + 1
            {
                let name = rest[start + 1..end].trim();
                if !name.is_empty() {
                    names.push(name.to_string());
                }
            }
        }

        names
    }

    fn is_software_vulkan_device(name: &str) -> bool {
        let lower = name.to_lowercase();
        // Software rasterizers / CPU emulation
        if lower.contains("llvmpipe")
            || lower.contains("lavapipe")
            || lower.contains("swiftshader")
            || lower.contains("software rasterizer")
            || lower.contains("microsoft basic render driver")
        {
            return true;
        }
        // CPU compute devices exposed as Vulkan by Mesa/RADV.
        // These appear when ROCm or Mesa exposes the CPU's compute
        // engine as a Vulkan device (e.g. "AMD Ryzen 7 9800X3D
        // 8-Core Processor (RADV RAPHAEL_MENDOCINO)").  CPUs are
        // not inference GPUs and should never be scored as one.
        if lower.contains("core processor") {
            return true;
        }
        false
    }

    /// Detect Ascend NPUs via npu-smi. Returns a vector of NPU info.
    fn detect_ascend_npus() -> Vec<GpuInfo> {
        // 1. Get the list of IDs
        let list_output = match std::process::Command::new("npu-smi")
            .args(["info", "-l"])
            .output()
        {
            Ok(o) if o.status.success() => o,
            _ => return Vec::new(),
        };

        let list_stdout = String::from_utf8_lossy(&list_output.stdout);

        // Extracting IDs: ["0", "1", "2"...]
        let ids: Vec<String> = list_stdout
            .lines()
            .filter(|line| line.contains("NPU ID"))
            .filter_map(|line| line.split(':').next_back())
            .map(|s| s.trim().to_string())
            .collect();

        if ids.is_empty() {
            return Vec::new();
        }

        let mut npu_infos: Vec<GpuInfo> = Vec::new();
        let npu_name = "Ascend NPU";

        // 2. Loop through NPUs
        for id in &ids {
            let mem_output = std::process::Command::new("npu-smi")
                .args(["info", "-t", "memory", "-i", id])
                .output();

            if let Ok(o) = mem_output {
                let s = String::from_utf8_lossy(&o.stdout);

                // Parse HBM Capacity (e.g., from "HBM Capacity(MB) : 65536")
                let mem = s
                    .lines()
                    .find(|l| l.contains("HBM Capacity"))
                    .and_then(|l| l.split(':').next_back())
                    .and_then(|v| v.split_whitespace().next())
                    .and_then(|num| num.parse::<u64>().ok())
                    .unwrap_or(0);

                let npu_info = GpuInfo {
                    name: npu_name.to_string(),
                    vram_gb: Some((mem as f64) / 1024.0),
                    backend: GpuBackend::Ascend,
                    count: 1,
                    unified_memory: false,
                    free_vram_gb: None,
                    free_vram_per_card_gb: Vec::new(),
                    pcie_links: Vec::new(),
                };
                npu_infos.push(npu_info);
            }
        }

        npu_infos
    }

    /// Hailo's PCI vendor ID (`PCI_VENDOR_ID_HAILO` in hailort-drivers).
    const HAILO_PCI_VENDOR_ID: &str = "0x1e60";

    /// Detect Hailo NPUs — the accelerators in the Raspberry Pi AI HAT+ /
    /// AI HAT+ 2 and Hailo M.2 modules (issue #154).
    ///
    /// A Hailo device is a PCI co-processor, not a DRM render node, so none
    /// of the GPU probes find it, and — unlike Ascend — there is no vendor
    /// CLI that is guaranteed to be installed. The kernel lists every PCI
    /// device under `/sys/bus/pci/devices`, so a sysfs scan works wherever
    /// the card is visible at all.
    ///
    /// Detection is visibility only: sysfs exposes no memory size for these
    /// devices and no runtime in llmfit serves Hailo yet, so `vram_gb` stays
    /// `None` and fit scoring keeps grading the models against the CPU path
    /// that actually runs them.
    fn detect_hailo_npus() -> Vec<GpuInfo> {
        Self::hailo_npus_from_sysfs(std::path::Path::new("/sys/bus/pci/devices"))
    }

    /// The pure half of [`Self::detect_hailo_npus`]: read `vendor`/`device`
    /// from each entry of `pci_dir`, so the matching and naming stay
    /// unit-testable without Hailo hardware.
    fn hailo_npus_from_sysfs(pci_dir: &std::path::Path) -> Vec<GpuInfo> {
        let Ok(entries) = std::fs::read_dir(pci_dir) else {
            return Vec::new();
        };

        let mut npus = Vec::new();
        for entry in entries.flatten() {
            let dev_dir = entry.path();
            let is_hailo = std::fs::read_to_string(dev_dir.join("vendor"))
                .ok()
                .is_some_and(|v| v.trim().eq_ignore_ascii_case(Self::HAILO_PCI_VENDOR_ID));
            if !is_hailo {
                continue;
            }
            let device = std::fs::read_to_string(dev_dir.join("device"))
                .ok()
                .map(|d| d.trim().to_ascii_lowercase())
                .unwrap_or_default();
            npus.push(GpuInfo {
                name: Self::hailo_device_name(&device),
                vram_gb: None,
                backend: GpuBackend::Hailo,
                count: 1,
                unified_memory: false,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            });
        }
        npus
    }

    /// Name a Hailo PCI device from the `device` ID it reports. The IDs the
    /// Hailo driver stack names get their product name; anything else keeps
    /// a generic name with the ID attached, so an unrecognised or future
    /// part still reports as Hailo hardware without a wrong guess.
    fn hailo_device_name(device_id: &str) -> String {
        match device_id {
            // `PCI_DEVICE_ID_HAILO_HAILO10H` in hailort-drivers; the AI
            // HAT+ 2 chip, which `lspci` also names "Hailo-10H AI Processor".
            "0x45c4" => "Hailo-10H AI Processor".to_string(),
            // The legacy Hailo-8 part; the original AI HAT+ ships a
            // Hailo-8L variant of it.
            "0x2864" => "Hailo-8 AI Processor".to_string(),
            // `PCI_DEVICE_ID_HAILO_HAILO15L` in hailort-drivers
            // (`common/pcie_common.h`); the Hailo-15 camera-SoC family.
            "0x43a2" => "Hailo-15L AI Processor".to_string(),
            other if !other.is_empty() => format!("Hailo AI Processor ({other})"),
            _ => "Hailo AI Processor".to_string(),
        }
    }

    /// Fallback for available RAM when sysinfo returns 0.
    /// Tries total - used first, then macOS vm_stat parsing.
    fn available_ram_fallback(sys: &System, total_bytes: u64, total_gb: f64) -> f64 {
        // Try total - used from sysinfo (may also use vm_statistics64 internally)
        let used = sys.used_memory();
        if used > 0 && used < total_bytes {
            return (total_bytes - used) as f64 / (1024.0 * 1024.0 * 1024.0);
        }

        // macOS fallback: parse vm_stat output
        if let Some(avail) = Self::available_ram_from_vm_stat() {
            return avail;
        }

        // Last resort: assume 80% of total is available (conservative)
        total_gb * 0.8
    }

    /// Parse macOS `vm_stat` to compute available memory.
    /// Available ≈ (free + inactive + purgeable) * page_size
    fn available_ram_from_vm_stat() -> Option<f64> {
        let output = std::process::Command::new("vm_stat").output().ok()?;
        if !output.status.success() {
            return None;
        }
        let text = String::from_utf8(output.stdout).ok()?;

        // First line: "Mach Virtual Memory Statistics: (page size of NNNNN bytes)"
        let page_size: u64 = text
            .lines()
            .next()
            .and_then(|line| {
                line.split("page size of ")
                    .nth(1)?
                    .split(' ')
                    .next()?
                    .parse()
                    .ok()
            })
            .unwrap_or(16384); // Apple Silicon default is 16 KB pages

        let mut free: u64 = 0;
        let mut inactive: u64 = 0;
        let mut purgeable: u64 = 0;

        for line in text.lines() {
            if let Some(val) = Self::parse_vm_stat_line(line, "Pages free") {
                free = val;
            } else if let Some(val) = Self::parse_vm_stat_line(line, "Pages inactive") {
                inactive = val;
            } else if let Some(val) = Self::parse_vm_stat_line(line, "Pages purgeable") {
                purgeable = val;
            }
        }

        let available_bytes = (free + inactive + purgeable) * page_size;
        if available_bytes > 0 {
            Some(available_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
        } else {
            None
        }
    }

    /// Parse a single vm_stat line like "Pages free:    123456."
    fn parse_vm_stat_line(line: &str, key: &str) -> Option<u64> {
        if !line.starts_with(key) {
            return None;
        }
        line.split(':')
            .nth(1)?
            .trim()
            .trim_end_matches('.')
            .parse()
            .ok()
    }

    fn detect_cpu_name(sys: &System) -> String {
        if let Some(cpu_name) = sys
            .cpus()
            .iter()
            .map(|cpu| cpu.brand().trim())
            .find(|brand| !brand.is_empty() && !brand.eq_ignore_ascii_case("unknown"))
        {
            return cpu_name.to_string();
        }

        if let Some(cpu_name) = Self::read_cpu_name_from_proc_cpuinfo() {
            return cpu_name;
        }

        if let Some(cpu_name) = Self::read_android_soc_name() {
            return cpu_name;
        }

        "Unknown CPU".to_string()
    }

    fn read_cpu_name_from_proc_cpuinfo() -> Option<String> {
        #[cfg(target_os = "linux")]
        {
            let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
            Self::parse_cpu_name_from_cpuinfo(&text)
        }

        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    fn parse_cpu_name_from_cpuinfo(text: &str) -> Option<String> {
        for key in ["model name", "hardware", "processor", "cpu model", "model"] {
            for line in text.lines() {
                let Some((lhs, rhs)) = line.split_once(':') else {
                    continue;
                };
                if lhs.trim().eq_ignore_ascii_case(key) {
                    let candidate = rhs.trim();
                    // A bare number is the core index ("processor : 0") or
                    // the x86 model ID, not a name.
                    let is_number = candidate.bytes().all(|b| b.is_ascii_digit());
                    if !is_number && !candidate.eq_ignore_ascii_case("unknown") {
                        return Some(candidate.to_string());
                    }
                }
            }
        }

        None
    }

    fn read_android_soc_name() -> Option<String> {
        #[cfg(target_os = "linux")]
        {
            let output = std::process::Command::new("getprop")
                .arg("ro.soc.model")
                .output()
                .ok()?;
            if !output.status.success() {
                return None;
            }

            let model = String::from_utf8(output.stdout).ok()?;
            let model = model.trim();
            if model.is_empty() {
                return None;
            }

            Some(model.to_string())
        }

        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    /// Override the primary GPU's VRAM with a user-specified value (in GB).
    /// This is used by the `--memory` CLI flag when GPU autodetection fails.
    /// If no GPU was detected, this creates a synthetic GPU entry.
    pub fn with_gpu_memory_override(mut self, vram_gb: f64) -> Self {
        if self.gpus.is_empty() {
            // No GPU was detected; create a synthetic one. Metal exists only
            // on macOS: an ARM Linux box such as Asahi gets Vulkan instead.
            let apple_silicon =
                cfg!(target_arch = "aarch64") || self.cpu_name.to_lowercase().contains("apple");
            let backend = if apple_silicon && cfg!(target_os = "macos") {
                GpuBackend::Metal
            } else if cfg!(target_arch = "aarch64") {
                GpuBackend::Vulkan
            } else {
                GpuBackend::Cuda
            };
            self.gpus.push(GpuInfo {
                name: "User-specified GPU".to_string(),
                vram_gb: Some(vram_gb),
                backend,
                count: 1,
                unified_memory: false,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            });
            self.has_gpu = true;
            self.gpu_vram_gb = Some(vram_gb);
            self.total_gpu_vram_gb = Some(vram_gb);
            self.gpu_name = Some("User-specified GPU".to_string());
            self.gpu_count = 1;
            self.backend = backend;
        } else {
            // Override the primary (first) GPU's VRAM. Its free-VRAM reading
            // belongs to the real card, so it goes with the detected capacity.
            self.gpus[0].vram_gb = Some(vram_gb);
            self.gpus[0].free_vram_gb = None;
            self.gpus[0].free_vram_per_card_gb.clear();
            self.gpu_vram_gb = Some(vram_gb);
            // Only the primary group changed. Other discrete cards still
            // contribute capacity, while a unified host has one shared pool.
            self.total_gpu_vram_gb = Some(if self.unified_memory {
                vram_gb * self.unified_pool_gpus()
            } else {
                self.gpus
                    .iter()
                    .filter(|gpu| !gpu.unified_memory)
                    .filter_map(|gpu| gpu.vram_gb.map(|gb| gb * gpu.count as f64))
                    .sum()
            });
            self.has_gpu = true;
        }
        // The detected GPU-available cap describes the real host, not the
        // simulated one; clear it rather than report a stale figure.
        self.gpu_available_gb = None;
        self
    }

    /// How many GPUs split a unified-memory pool. On a unified-memory cluster
    /// the RAM figures are cluster-wide totals, so each GPU owns its share.
    /// On a single machine the one pool backs the GPU in full, including when
    /// a unified `--profile` is applied to a host with several discrete GPUs.
    fn unified_pool_gpus(&self) -> f64 {
        if self.cluster_mode {
            self.gpu_count.max(1) as f64
        } else {
            1.0
        }
    }

    /// Override total and available system RAM with a user-specified value (in GB).
    /// Sets available RAM to 90% of the override to model typical system usage.
    /// On unified-memory systems (Apple Silicon), this also updates GPU VRAM
    /// to stay consistent — use `--memory` after `--ram` to override VRAM separately.
    pub fn with_ram_override(mut self, ram_gb: f64) -> Self {
        self.total_ram_gb = ram_gb;
        self.available_ram_gb = ram_gb * 0.9;
        // The detected GPU-available cap describes the real host, not the
        // simulated one; clear it rather than report a stale figure.
        self.gpu_available_gb = None;
        if self.unified_memory {
            let per_gpu = ram_gb / self.unified_pool_gpus();
            self.gpu_vram_gb = Some(per_gpu);
            self.total_gpu_vram_gb = Some(ram_gb);
            for gpu in &mut self.gpus {
                if gpu.unified_memory {
                    gpu.vram_gb = Some(per_gpu);
                }
            }
        }
        self
    }

    /// Override the detected CPU core count with a user-specified value.
    pub fn with_cpu_core_override(mut self, cores: usize) -> Self {
        self.total_cpu_cores = cores;
        self
    }

    /// Limit every detected GPU to `percent` of its detected VRAM.
    /// This is used by the `--memory-percent` CLI flag. One factor applied to
    /// every card scales the pooled total by the same amount. Unlike
    /// [`Self::with_gpu_memory_override`] this still describes the real host,
    /// so free-VRAM readings are kept, capped at the reduced capacity.
    pub fn with_gpu_memory_percent(mut self, percent: f64) -> Self {
        let factor = percent / 100.0;
        for gpu in &mut self.gpus {
            gpu.vram_gb = gpu.vram_gb.map(|vram| vram * factor);
            if let (Some(free), Some(vram)) = (gpu.free_vram_gb.as_mut(), gpu.vram_gb) {
                for card in &mut gpu.free_vram_per_card_gb {
                    *card = card.min(vram);
                }
                *free = if gpu.free_vram_per_card_gb.is_empty() {
                    free.min(vram * gpu.count.max(1) as f64)
                } else {
                    gpu.free_vram_per_card_gb.iter().sum()
                };
            }
        }
        self.gpu_vram_gb = self.gpu_vram_gb.map(|vram| vram * factor);
        self.total_gpu_vram_gb = self.total_gpu_vram_gb.map(|vram| vram * factor);
        if !self.unified_memory {
            self.gpu_available_gb = pooled_free_vram_gb(&self.gpus);
        } else if let (Some(available), Some(total)) =
            (self.gpu_available_gb.as_mut(), self.total_gpu_vram_gb)
        {
            *available = available.min(total);
        }
        self
    }

    /// Limit system RAM to `percent` of the detected total.
    /// This is used by the `--ram-percent` CLI flag. Available RAM is kept as
    /// detected, capped at the reduced total. On unified-memory systems the
    /// GPU shares that pool, so its VRAM is capped the same way.
    pub fn with_ram_percent(mut self, percent: f64) -> Self {
        self.total_ram_gb *= percent / 100.0;
        self.available_ram_gb = self.available_ram_gb.min(self.total_ram_gb);
        if self.unified_memory {
            let pool = self.total_ram_gb;
            let share = pool / self.unified_pool_gpus();
            let cap = |value: Option<f64>, limit: f64| value.map(|gb| gb.min(limit));
            self.gpu_vram_gb = cap(self.gpu_vram_gb, share);
            self.total_gpu_vram_gb = cap(self.total_gpu_vram_gb, pool);
            self.gpu_available_gb = cap(self.gpu_available_gb, pool);
            for gpu in &mut self.gpus {
                if gpu.unified_memory {
                    gpu.vram_gb = cap(gpu.vram_gb, share);
                }
            }
        }
        self
    }

    /// Apply a hardware profile's memory capacity (see [`crate::hwprofile`]).
    ///
    /// `unified_memory` is set before the RAM override so that a unified
    /// profile makes VRAM track `total_ram_gb` — the two describe one pool, and
    /// a profile that disagreed with itself would score models against a
    /// machine that cannot exist.
    ///
    /// A unified profile applied to a host with no detected GPU synthesizes
    /// one, exactly as `--memory` does: without it every model would fall to
    /// the CPU-only path and the profile could never reproduce the machine it
    /// names. Discrete VRAM is applied separately by
    /// [`Self::with_profile_discrete_gpus`]; a non-unified profile that sets
    /// none leaves the detected VRAM alone.
    pub fn with_profile_capacity(mut self, total_ram_gb: f64, unified_memory: bool) -> Self {
        if unified_memory && self.gpus.is_empty() {
            self = self.with_gpu_memory_override(total_ram_gb);
        }
        self.unified_memory = unified_memory;
        for gpu in &mut self.gpus {
            gpu.unified_memory = unified_memory;
        }
        self.with_ram_override(total_ram_gb)
    }

    /// Replace the detected GPUs with a profile's discrete cards: `count`
    /// identical cards of `vram_per_card_gb` each. Nothing is resident on
    /// simulated hardware, so free-VRAM and PCIe readings are dropped.
    ///
    /// The backend follows the profile's GPU name when it names a vendor,
    /// then the detected GPU, then CUDA.
    pub fn with_profile_discrete_gpus(
        mut self,
        vram_per_card_gb: f64,
        count: u32,
        gpu_name: Option<&str>,
    ) -> Self {
        let count = count.max(1);
        let backend = gpu_name
            .map(Self::infer_gpu_backend)
            .or_else(|| self.gpus.first().map(|gpu| gpu.backend))
            .unwrap_or(GpuBackend::Cuda);
        self.gpus = vec![GpuInfo {
            name: gpu_name.unwrap_or("Profile GPU").to_string(),
            vram_gb: Some(vram_per_card_gb),
            backend,
            count,
            unified_memory: false,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        }];
        self.has_gpu = true;
        self.unified_memory = false;
        self.gpu_vram_gb = Some(vram_per_card_gb);
        self.total_gpu_vram_gb = Some(vram_per_card_gb * count as f64);
        self.gpu_available_gb = None;
        self.gpu_name = Some(self.gpus[0].name.clone());
        self.gpu_count = count;
        self.backend = backend;
        self
    }

    /// Name the machine after a profile. Measured throughput is matched by
    /// CPU and GPU name, so this is what keeps benchmarks taken on the host
    /// from being applied to a machine it is only simulating, and what lets
    /// runs from the profiled machine apply when the names are exact.
    pub fn with_profile_identity(mut self, cpu_name: &str, gpu_name: &str) -> Self {
        self.cpu_name = cpu_name.to_string();
        if self.has_gpu {
            self.gpu_name = Some(gpu_name.to_string());
            for gpu in &mut self.gpus {
                gpu.name = gpu_name.to_string();
                gpu.pcie_links.clear();
            }
        }
        self
    }

    pub fn display(&self) {
        println!("\n=== System Specifications ===");
        println!("CPU: {} ({} cores)", self.cpu_name, self.total_cpu_cores);
        println!("Total RAM: {:.2} GB", self.total_ram_gb);
        println!("Available RAM: {:.2} GB", self.available_ram_gb);
        // The measurement is of this machine, which is not a cluster node.
        if !self.cluster_mode
            && let Some(bw) = measured_ram_bandwidth_gbps()
        {
            println!("RAM Bandwidth: ~{bw:.0} GB/s (measured)");
        }
        println!("Backend: {}", self.backend.label());

        if self.gpus.is_empty() {
            println!("GPU: Not detected");
        } else {
            for (i, gpu) in self.gpus.iter().enumerate() {
                let prefix = if self.gpus.len() > 1 {
                    format!("GPU {}: ", i + 1)
                } else {
                    "GPU: ".to_string()
                };
                if gpu.unified_memory {
                    println!(
                        "{}{}",
                        prefix,
                        format_unified_memory_line(
                            &gpu.name,
                            gpu.vram_gb.unwrap_or(0.0),
                            self.gpu_available_gb,
                            gpu.backend.label(),
                        )
                    );
                } else {
                    let free = gpu
                        .free_vram_gb
                        .map(|free| format!(", {free:.2} GB free"))
                        .unwrap_or_default();
                    match gpu.vram_gb {
                        Some(vram) if vram > 0.0 => {
                            if gpu.count > 1 {
                                let total_vram = vram * gpu.count as f64;
                                println!(
                                    "{}{} x{} ({:.2} GB VRAM each = {:.0} GB total{}, {})",
                                    prefix,
                                    gpu.name,
                                    gpu.count,
                                    vram,
                                    total_vram,
                                    free,
                                    gpu.backend.label()
                                );
                            } else {
                                println!(
                                    "{}{} ({:.2} GB VRAM{}, {})",
                                    prefix,
                                    gpu.name,
                                    vram,
                                    free,
                                    gpu.backend.label()
                                );
                            }
                        }
                        Some(_) => println!(
                            "{}{} (shared system memory, {})",
                            prefix,
                            gpu.name,
                            gpu.backend.label()
                        ),
                        None => println!(
                            "{}{} (VRAM unknown, {})",
                            prefix,
                            gpu.name,
                            gpu.backend.label()
                        ),
                    }
                }
                for link in &gpu.pcie_links {
                    let which = match (gpu.pcie_links.len() > 1, link.index) {
                        (true, Some(index)) => format!(" (GPU {index})"),
                        _ => String::new(),
                    };
                    let idle = match (link.generation, link.max_generation) {
                        (Some(g), Some(max)) if g < max => ", the generation rises under load",
                        _ => "",
                    };
                    println!("  PCIe{which}: {link}{idle}");
                }
            }
        }
        println!();
    }

    /// One line per card whose PCIe link has fewer lanes than the card
    /// supports, for `llmfit doctor`.
    pub fn narrowed_pcie_warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        for gpu in &self.gpus {
            for link in &gpu.pcie_links {
                if let (true, Some(width), Some(max)) =
                    (link.is_narrowed(), link.width, link.max_width)
                {
                    let which = match (gpu.pcie_links.len() > 1, link.index) {
                        (true, Some(index)) => format!("{} (GPU {index})", gpu.name),
                        _ => gpu.name.clone(),
                    };
                    let gpu_name = gpu.name.to_ascii_lowercase();
                    if gpu_name.contains("amd") || gpu_name.contains("radeon") {
                        warnings.push(format!(
                            "{which} reports PCIe x{width}; the card supports x{max}. \
                             AMD links can drop at idle; re-check under load before drawing conclusions about slot wiring."
                        ));
                    } else {
                        warnings.push(format!(
                            "{which} runs at PCIe x{width}; the card supports x{max}. \
                             Expected in laptops, eGPU enclosures and slots wired for fewer lanes."
                        ));
                    }
                }
            }
        }
        warnings
    }
}

/// A sysfs PCI root bus directory name, `pci<domain>:<bus>` (`pci0000:00`;
/// VMD domains have five hex digits).
fn is_sysfs_pci_root_bus(name: &str) -> bool {
    name.strip_prefix("pci")
        .and_then(|rest| rest.split_once(':'))
        .is_some_and(|(domain, bus)| is_pci_domain(domain) && is_hex_of_len(bus, 2))
}

/// A sysfs PCI device directory name, `<domain>:<bus>:<device>.<function>`
/// (`0000:03:00.0`).
fn is_sysfs_pci_address(name: &str) -> bool {
    let Some((address, function)) = name.rsplit_once('.') else {
        return false;
    };
    let parts: Vec<&str> = address.split(':').collect();
    matches!(parts.as_slice(), [domain, bus, device]
        if is_pci_domain(domain) && is_hex_of_len(bus, 2) && is_hex_of_len(device, 2))
        && is_hex_of_len(function, 1)
}

fn is_pci_domain(part: &str) -> bool {
    part.len() >= 4 && part.chars().all(|c| c.is_ascii_hexdigit())
}

fn is_hex_of_len(part: &str, len: usize) -> bool {
    part.len() == len && part.chars().all(|c| c.is_ascii_hexdigit())
}

/// `nvidia-smi --query-gpu` fields for [`PcieLink`]. The name goes last
/// because it can contain commas.
pub const NVIDIA_SMI_PCIE_QUERY: &str = "--query-gpu=index,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,name";

/// Free VRAM pooled across discrete GPUs, mirroring how `total_gpu_vram_gb`
/// pools capacity. All-or-nothing: if one card does not report a figure the
/// sum would understate what is free, so callers get `None` and fall back to
/// total capacity.
///
/// Devices with no capacity reading at all — visibility-only accelerators
/// such as Hailo NPUs — take no part in the pool, exactly as
/// `total_gpu_vram_gb` leaves them out of the capacity sum: a card that
/// cannot hold a model must not discard the free-memory figure of the cards
/// that can (review on PR #1420).
pub(crate) fn pooled_free_vram_gb(gpus: &[GpuInfo]) -> Option<f64> {
    let pooled: Vec<Option<f64>> = gpus
        .iter()
        .filter(|g| g.vram_gb.is_some())
        .map(|g| g.free_vram_gb)
        .collect();
    if pooled.is_empty() {
        return None;
    }
    pooled.into_iter().sum()
}

/// Format the unified-memory GPU line. When the GPU-available figure is known
/// (Apple Silicon), it is shown alongside the total shared pool; otherwise the
/// line falls back to reporting the shared pool alone. The GPU-available
/// figure is clamped to the shared pool: Metal passes `iogpu.wired_limit_mb`
/// through verbatim, so a sysctl set above physical RAM would otherwise be
/// reported as-is.
pub(crate) fn format_unified_memory_line(
    name: &str,
    shared_gb: f64,
    gpu_available_gb: Option<f64>,
    backend_label: &str,
) -> String {
    match gpu_available_gb {
        Some(available) => {
            let available = available.min(shared_gb);
            format!(
                "{name} (unified memory, {available:.2} GB GPU-available of {shared_gb:.2} GB shared, {backend_label})"
            )
        }
        None => format!("{name} (unified memory, {shared_gb:.2} GB shared, {backend_label})"),
    }
}

/// Query how much unified memory the GPU may wire on Apple Silicon.
///
/// Metal's `recommendedMaxWorkingSetSize` reflects the kernel's wired limit,
/// including a manual `sysctl iogpu.wired_limit_mb` override — verified on an
/// M3 (16 GB): raising the sysctl to 14000 MiB made Metal report exactly
/// 14000 MiB — so no separate sysctl read is needed. Returns `None` when no
/// default Metal device is available. Reported in base-2 GB to match the rest
/// of the display.
#[cfg(target_os = "macos")]
pub(crate) fn detect_gpu_available_gb() -> Option<f64> {
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
    let device = MTLCreateSystemDefaultDevice()?;
    Some(device.recommendedMaxWorkingSetSize() as f64 / (1024.0 * 1024.0 * 1024.0))
}

/// Non-macOS platforms have no Metal working-set concept.
#[cfg(not(target_os = "macos"))]
pub(crate) fn detect_gpu_available_gb() -> Option<f64> {
    None
}

/// Parse a human-readable memory size string into gigabytes.
/// Accepts formats: "32G", "32g", "32GB", "32gb", "32000M", "32000m", "32000MB", etc.
/// Returns `None` if the input is malformed.
pub fn parse_memory_size(s: &str) -> Option<f64> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }

    // Split into numeric part and suffix
    let num_end = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let (num_str, suffix) = s.split_at(num_end);
    let value: f64 = num_str.parse().ok()?;
    if value < 0.0 {
        return None;
    }

    let suffix = suffix.trim().to_lowercase();
    match suffix.as_str() {
        "g" | "gb" | "gib" | "" => Some(value),     // already in GB
        "m" | "mb" | "mib" => Some(value / 1024.0), // MB → GB
        "t" | "tb" | "tib" => Some(value * 1024.0), // TB → GB
        _ => None,
    }
}

pub fn is_running_in_wsl() -> bool {
    static IS_WSL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *IS_WSL.get_or_init(detect_running_in_wsl)
}

fn detect_running_in_wsl() -> bool {
    if !cfg!(target_os = "linux") {
        return false;
    }

    if std::env::var_os("WSL_INTEROP").is_some() || std::env::var_os("WSL_DISTRO_NAME").is_some() {
        return true;
    }

    ["/proc/sys/kernel/osrelease", "/proc/version"]
        .iter()
        .any(|path| {
            std::fs::read_to_string(path)
                .map(|text| text.to_ascii_lowercase().contains("microsoft"))
                .unwrap_or(false)
        })
}

/// Check if the CPU name indicates an AMD APU with unified memory architecture.
/// These APUs share the full system RAM between CPU and GPU (like Apple Silicon).
/// Currently covers:
///  - Ryzen AI MAX / MAX+ (Strix Halo): up to 128 GB unified.
///  - Ryzen AI 9 / 7 / 5 (Strix Point, Krackan Point): configurable shared
///    memory, users can allocate most of system RAM to GPU via BIOS.
/// All Ryzen AI APUs have integrated Radeon GPUs that share system memory.
/// Placeholder GPU-name tokens that mean detection failed to read a real
/// marketing name (rocm-smi prints "N/A" when it can't load libdrm). These
/// must never be used as an actual GPU identity.
fn is_placeholder_gpu_name(name: &str) -> bool {
    let lower = name.trim().to_lowercase();
    matches!(
        lower.as_str(),
        "" | "n/a" | "na" | "n-a" | "n\\a" | "unknown" | "none" | "null" | "-"
    )
}

/// Whether a GPU name is too generic to identify the specific model, so a more
/// descriptive fallback (e.g. the APU model string) should be preferred.
fn is_generic_amd_gpu_name(name: &str) -> bool {
    let lower = name.trim().to_lowercase();
    matches!(
        lower.as_str(),
        "amd gpu" | "amd/ati" | "radeon graphics" | "amd radeon graphics"
    )
}

fn is_amd_unified_memory_apu(cpu_name: &str) -> bool {
    let lower = cpu_name.to_lowercase();
    // Only "Ryzen AI MAX" / "Ryzen AI MAX+" APUs have a large unified memory
    // pool shared between CPU and GPU (similar to Apple Silicon).
    // Regular Ryzen AI chips (e.g. HX 370, HX 365) have a standard small iGPU
    // and must NOT be given the whole of RAM. On Windows their iGPU gets the
    // capped shared pool instead (see `apply_windows_shared_gpu_pool`).
    // Examples that match:
    //   "AMD Ryzen AI MAX+ 395 w/ Radeon 8060S"
    //   "AMD Ryzen AI MAX 390"
    if lower.contains("ryzen ai max") {
        return true;
    }
    false
}

/// True for any AMD APU whose iGPU shares system RAM — the population that can
/// carry a BIOS UMA carveout. Windows bakes the iGPU into the CPU brand string
/// ("AMD Ryzen 7 8845HS w/ Radeon 780M Graphics"), so Ryzen + Radeon in the
/// CPU name is the reliable signal; desktop CPUs without an iGPU carveout
/// ("AMD Ryzen 9 7950X") don't carry it.
fn is_amd_apu(cpu_name: &str) -> bool {
    let lower = cpu_name.to_lowercase();
    lower.contains("ryzen") && lower.contains("radeon")
}

/// Minimum gap between installed DIMM capacity and the OS view of RAM before
/// the physical figure is preferred. Ordinary firmware/reserved overhead is
/// well under 1 GB; BIOS UMA carveout options start at 1 GB.
const UMA_CARVEOUT_MIN_GAP_GB: f64 = 1.0;

/// Pure decision half of the issue-#810 RAM fix: prefer the physical DIMM
/// total only when it exceeds the sysinfo figure by a clear carveout-sized
/// margin, so machines without a carveout keep the OS view (which already
/// nets out normal reserved memory).
fn apply_ram_carveout_override(sysinfo_total_gb: f64, physical_total_gb: f64) -> f64 {
    if physical_total_gb - sysinfo_total_gb >= UMA_CARVEOUT_MIN_GAP_GB {
        physical_total_gb
    } else {
        sysinfo_total_gb
    }
}

/// Query total installed physical RAM on Windows by summing DIMM capacities
/// from WMI `Win32_PhysicalMemory`. Unlike `sysinfo::System::total_memory()`
/// or `Win32_ComputerSystem.TotalPhysicalMemory`, this reads directly from
/// SMBIOS and is unaffected by BIOS-level GPU UMA carveouts.
///
/// On AMD Ryzen AI MAX / MAX+ systems where users configure e.g. 96 GB as GPU
/// UMA in BIOS, the OS only sees the remaining ~32 GB as system RAM, causing
/// `sysinfo` to report 32 GB. `Win32_PhysicalMemory.Capacity` correctly sums
/// all installed DIMMs (e.g. 128 GB) regardless of that carveout.
///
/// Returns `None` when not on Windows, PowerShell is unavailable, or the
/// query fails; callers fall back to the sysinfo value.
fn detect_windows_physical_total_ram_gb() -> Option<f64> {
    if !cfg!(target_os = "windows") {
        return None;
    }
    let output = std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_PhysicalMemory | Measure-Object -Property Capacity -Sum).Sum",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let bytes: u64 = text.trim().parse().ok()?;
    if bytes == 0 {
        return None;
    }
    Some(bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

/// PowerShell one-liner that dumps `DriverDesc|<bytes>` for every display
/// adapter, reading the driver-published 64-bit VRAM size from the registry.
///
/// Modern WDDM drivers (Windows 10 and later, all three vendors) write
/// `HardwareInformation.qwMemorySize` — a REG_QWORD in bytes. Microsoft never
/// documented it, so its absence on older Windows or an exotic driver is
/// expected rather than a fault; the query then falls back to the documented
/// `HardwareInformation.MemorySize`, which may be a REG_BINARY blob or a
/// REG_DWORD. Both widths are decoded here because PowerShell is the only
/// layer that still knows the registry type. REG_DWORD values above 2 GiB
/// arrive as a negative `Int32` and are folded back into range — without that,
/// the fallback would be dead over exactly the 2-4 GB span it exists to cover.
///
/// The last line is `SystemPartitionCommitLimitPercentage=<n>`, the share of
/// RAM Windows lets a GPU map as shared memory (issue #1304). It prints
/// `(absent)` in place of the number when the value is not set, so a report
/// shows that it was looked for. The line carries no `|`, so the adapter
/// parsers skip it.
///
/// Shared with `llmfit doctor` so diagnostic reports carry the same evidence
/// detection uses.
pub const WINDOWS_REGISTRY_VRAM_PS_COMMAND: &str = r"Get-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\*' -ErrorAction SilentlyContinue | ForEach-Object { $d = $_.DriverDesc; $m = $_.'HardwareInformation.qwMemorySize'; if ($null -eq $m) { $m = $_.'HardwareInformation.MemorySize' }; if ($m -is [byte[]]) { if ($m.Length -ge 8) { $m = [System.BitConverter]::ToUInt64($m, 0) } elseif ($m.Length -ge 4) { $m = [System.BitConverter]::ToUInt32($m, 0) } else { $m = $null } } elseif ($m -is [int] -and $m -lt 0) { $m = [long]$m + 4294967296 }; if ($d -and $m) { $d + '|' + $m } }; $p = (Get-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager' -ErrorAction SilentlyContinue).SystemPartitionCommitLimitPercentage; if ($null -eq $p) { $p = '(absent)' }; 'SystemPartitionCommitLimitPercentage=' + $p";

/// Prefix of the line `WINDOWS_REGISTRY_VRAM_PS_COMMAND` prints for the
/// shared GPU memory limit.
const WINDOWS_COMMIT_LIMIT_LINE_PREFIX: &str = "SystemPartitionCommitLimitPercentage=";

/// Share of RAM Windows lets a GPU map as shared memory when
/// `SystemPartitionCommitLimitPercentage` is not set.
const WINDOWS_DEFAULT_COMMIT_LIMIT_PERCENT: u32 = 50;

/// What the Windows display registry probe reported.
#[derive(Debug, Default, PartialEq)]
struct WindowsRegistryProbe {
    /// `(DriverDesc, bytes)` for each adapter whose driver publishes a size.
    vram: Vec<(String, u64)>,
    /// `SystemPartitionCommitLimitPercentage`, when set to a usable value.
    commit_limit_percent: Option<u32>,
}

/// Read `SystemPartitionCommitLimitPercentage` from the registry probe's
/// output. `None` when the line is missing, says `(absent)`, is not a whole
/// number, or is outside 1-100; the caller then falls back to the Windows
/// default.
fn parse_windows_commit_limit_percent(text: &str) -> Option<u32> {
    text.lines()
        .find_map(|line| line.trim().strip_prefix(WINDOWS_COMMIT_LIMIT_LINE_PREFIX))
        .and_then(|value| value.trim().parse::<u32>().ok())
        .filter(|percent| (1..=100).contains(percent))
}

/// Size of the memory pool a Windows integrated GPU shares with the CPU.
///
/// Windows caps the system memory a GPU may map at a percentage of RAM:
/// `SystemPartitionCommitLimitPercentage` under
/// `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager`, and
/// 50 when it is not set. On a 32 GB Core Ultra 7 258V the value is 57, and
/// RAM x 0.57 equals the DXGI `SharedSystemMemory` figure to the byte
/// (issue #1304).
fn windows_shared_gpu_pool_gb(total_ram_gb: f64, commit_limit_percent: Option<u32>) -> f64 {
    let percent = commit_limit_percent.unwrap_or(WINDOWS_DEFAULT_COMMIT_LIMIT_PERCENT);
    total_ram_gb * f64::from(percent) / 100.0
}

/// Normalize a GPU product name for cross-source comparison: lowercase, with
/// trademark decoration and punctuation reduced to whitespace, then whitespace
/// collapsed. WMI and the registry disagree on these decorations for the same
/// adapter ("AMD Radeon(TM) Graphics" vs "AMD Radeon Graphics"), and neither
/// string contains the other, so matching has to see through them.
///
/// The textual markers are expanded first, because stripping punctuation alone
/// would turn "(TM)" into a literal "tm" glued to the preceding word. Every
/// remaining non-alphanumeric character is then dropped, which also covers the
/// symbol forms: a ™ or ® arrives from PowerShell 5.1 in the console OEM
/// codepage, so a lossy decode leaves U+FFFD rather than the character itself,
/// and no amount of marker matching would remove it.
fn normalize_gpu_name_for_match(name: &str) -> String {
    let expanded = name
        .to_lowercase()
        .replace("(tm)", " ")
        .replace("(r)", " ")
        .replace("(c)", " ");
    expanded
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Read each display adapter's true VRAM size, and the shared GPU memory
/// limit, from the Windows registry.
///
/// Returns an empty probe when not on Windows or when PowerShell is
/// unavailable. The VRAM list is also empty when no driver publishes a
/// memory size; callers then keep their existing estimate.
fn detect_windows_registry_probe() -> WindowsRegistryProbe {
    if !cfg!(target_os = "windows") {
        return WindowsRegistryProbe::default();
    }
    let Ok(output) = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Command", WINDOWS_REGISTRY_VRAM_PS_COMMAND])
        .output()
    else {
        return WindowsRegistryProbe::default();
    };
    parse_windows_registry_probe_output(&output)
}

/// Decode everything the registry probe printed. The exit status is ignored,
/// for the reason given on `parse_windows_registry_vram_output`.
fn parse_windows_registry_probe_output(output: &std::process::Output) -> WindowsRegistryProbe {
    WindowsRegistryProbe {
        vram: parse_windows_registry_vram_output(output),
        commit_limit_percent: parse_windows_commit_limit_percent(&String::from_utf8_lossy(
            &output.stdout,
        )),
    }
}

/// Decode the registry VRAM probe's output into `(DriverDesc, bytes)` pairs.
///
/// The exit status is deliberately ignored (issue #1180). One access-denied
/// subkey under the display class records a non-terminating error that
/// `-ErrorAction SilentlyContinue` hides but `-Command` still turns into exit
/// code 1, while stdout already holds every readable adapter's size. Empty or
/// unparseable stdout still yields an empty vector, so a probe that really
/// failed keeps the existing estimate.
fn parse_windows_registry_vram_output(output: &std::process::Output) -> Vec<(String, u64)> {
    // Windows PowerShell 5.1 writes stdout in the console OEM codepage, so a
    // single non-ASCII byte in any adapter name (® and ™ do appear in INFs)
    // would make a strict decode discard every entry, not just that line.
    let text = String::from_utf8_lossy(&output.stdout);
    SystemSpecs::parse_windows_registry_vram(&text)
}

/// Read total system RAM from /proc/meminfo (Linux only).
/// Used as the unified memory pool on NVIDIA Tegra / Grace Blackwell platforms
/// where nvidia-smi cannot report dedicated VRAM.
fn read_proc_meminfo_total_gb() -> Option<f64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb as f64 / (1024.0 * 1024.0));
        }
    }
    None
}

/// Effective system RAM bandwidth in GB/s, measured once per process with a
/// short multithreaded memcpy sweep (~100 ms total) and cached.
///
/// This is *achievable* streaming bandwidth (STREAM-copy convention: bytes
/// read + bytes written per pass), which is what MoE-offload expert streaming
/// actually sees — typically 60–80% of the spec-sheet peak. Returns `None`
/// if the measurement fails or produces an implausible value; callers should
/// fall back to a conservative constant.
pub fn measured_ram_bandwidth_gbps() -> Option<f64> {
    static MEASURED: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *MEASURED.get_or_init(measure_ram_bandwidth_gbps)
}

fn measure_ram_bandwidth_gbps() -> Option<f64> {
    use std::time::{Duration, Instant};

    // Per-thread working set (2 × 32 MiB) must comfortably exceed L3 so we
    // measure DRAM, not cache. A single thread rarely saturates multi-channel
    // memory controllers, so spread the sweep across up to 8 cores.
    const BUF_BYTES: usize = 32 * 1024 * 1024;
    const MEASURE_WINDOW: Duration = Duration::from_millis(80);

    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);

    let barrier = std::sync::Barrier::new(threads);
    let per_thread_gbps: Vec<f64> = std::thread::scope(|scope| {
        let barrier = &barrier;
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(move || {
                    // Hide the source contents from the compiler: with a known
                    // fill byte it replaces the copy with a memset, so nothing
                    // is read and the result counts bytes never moved (#1521).
                    let src = std::hint::black_box(vec![1u8; BUF_BYTES]);
                    let mut dst = vec![0u8; BUF_BYTES];
                    // Warmup pass faults pages in before the timed window.
                    dst.copy_from_slice(&src);
                    std::hint::black_box(&mut dst);
                    barrier.wait();
                    let start = Instant::now();
                    let mut passes = 0u64;
                    while start.elapsed() < MEASURE_WINDOW {
                        dst.copy_from_slice(&src);
                        std::hint::black_box(&mut dst);
                        passes += 1;
                    }
                    let secs = start.elapsed().as_secs_f64();
                    (passes as f64) * (2 * BUF_BYTES) as f64 / secs / 1e9
                })
            })
            .collect();
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });

    if per_thread_gbps.len() != threads {
        return None;
    }
    let total: f64 = per_thread_gbps.iter().sum();
    // Sanity band: below 2 GB/s means the measurement was starved (heavy
    // contention, throttled VM); above 4000 GB/s means we measured cache.
    (2.0..=4000.0).contains(&total).then_some(total)
}

/// True for a mobile (laptop) SKU.
///
/// NVIDIA suffixes these adapters with "Laptop GPU"; earlier generations use
/// "Max-Q" or "Mobile". The model-number tables in this module describe
/// desktop cards, and the mobile part that shares a number is a different
/// piece of silicon: an RTX 5070 Laptop GPU carries a 128-bit bus and 8 GB
/// against the desktop card's 192-bit and 12 GB. Matching on the number
/// alone is therefore wrong for every one of them (#919).
fn is_mobile_gpu_name(lower: &str) -> bool {
    lower.contains("laptop") || lower.contains("mobile") || lower.contains("max-q")
}

/// Whether `lower` names the chip as a word of its own. Names this short are
/// also the start of longer ones: a Quadro M4000 is not an Apple M4, and a T400
/// is not a T4.
fn names_chip(lower: &str, chip: &str) -> bool {
    lower.match_indices(chip).any(|(start, _)| {
        let before = lower[..start].chars().next_back();
        let after = lower[start + chip.len()..].chars().next();
        ![before, after]
            .into_iter()
            .flatten()
            .any(char::is_alphanumeric)
    })
}

/// Estimate GPU memory bandwidth in GB/s from the GPU model name.
///
/// Token generation in LLM inference is memory-bandwidth-bound (each token
/// requires reading the full model weights once). Using per-GPU bandwidth
/// produces significantly more accurate tok/s estimates than a single
/// constant for all CUDA/ROCm/Metal devices.
///
/// References:
///  - kipply, "Transformer Inference Arithmetic" (2022)
///  - ggerganov, llama.cpp Apple Silicon benchmarks (Discussion #4167)
///  - Google, "Efficiently Scaling Transformer Inference" (arXiv:2211.05102)
///  - ggerganov, llama.cpp NVIDIA T4 benchmarks (Discussion #4225)
///
/// Returns `None` when the GPU is not recognized, and for mobile SKUs, whose
/// model number does not identify their memory subsystem; callers should fall
/// back to the existing fixed-constant approach.
pub fn gpu_memory_bandwidth_gbps(name: &str) -> Option<f64> {
    let lower = name.to_lowercase();

    // A mobile part shares its model number with a desktop card but not the
    // memory bus behind it: an RTX 5070 Laptop GPU is 128-bit where the
    // desktop 5070 is 192-bit, so the chain below would hand back 672 GB/s
    // for a card that cannot physically exceed ~512. The overestimate runs
    // to 1.8x on the 30/40/50 mobile lines and propagates into every tok/s
    // figure. Fall back to the fixed constant instead of guessing (#919).
    if is_mobile_gpu_name(&lower) {
        return None;
    }

    // ── NVIDIA Consumer (GeForce) ──────────────────────────────────
    // RTX 50 series (Blackwell)
    if lower.contains("5090") {
        return Some(1792.0);
    }
    if lower.contains("5080") {
        return Some(960.0);
    }
    if lower.contains("5070 ti") {
        return Some(896.0);
    }
    if lower.contains("5070") {
        return Some(672.0);
    }
    if lower.contains("5060 ti") {
        return Some(448.0);
    }
    if lower.contains("5060") {
        return Some(448.0);
    }

    // RTX 40 series (Ada Lovelace)
    if lower.contains("4090") {
        return Some(1008.0);
    }
    if lower.contains("4080 super") {
        return Some(736.0);
    }
    if lower.contains("4080") {
        return Some(717.0);
    }
    if lower.contains("4070 ti super") {
        return Some(672.0);
    }
    if lower.contains("4070 ti") {
        return Some(504.0);
    }
    if lower.contains("4070 super") {
        return Some(504.0);
    }
    if lower.contains("4070") {
        return Some(504.0);
    }
    if lower.contains("4060 ti") {
        return Some(288.0);
    }
    if lower.contains("4060") {
        return Some(272.0);
    }

    // RTX 30 series (Ampere)
    if lower.contains("3090 ti") {
        return Some(1008.0);
    }
    if lower.contains("3090") {
        return Some(936.0);
    }
    if lower.contains("3080 ti") {
        return Some(912.0);
    }
    if lower.contains("3080") {
        return Some(760.0);
    }
    if lower.contains("3070 ti") {
        return Some(608.0);
    }
    if lower.contains("3070") {
        return Some(448.0);
    }
    if lower.contains("3060 ti") {
        return Some(448.0);
    }
    if lower.contains("3060") {
        return Some(360.0);
    }

    // RTX 20 series (Turing)
    if lower.contains("2080 ti") {
        return Some(616.0);
    }
    if lower.contains("2080 super") {
        return Some(496.0);
    }
    if lower.contains("2080") {
        return Some(448.0);
    }
    if lower.contains("2070 super") {
        return Some(448.0);
    }
    if lower.contains("2070") {
        return Some(448.0);
    }
    if lower.contains("2060 super") {
        return Some(448.0);
    }
    if lower.contains("2060") {
        return Some(336.0);
    }

    // GTX 16 series (Turing, no RT cores)
    if lower.contains("1660 ti") {
        return Some(288.0);
    }
    if lower.contains("1660 super") {
        return Some(336.0);
    }
    if lower.contains("1660") {
        return Some(192.0);
    }
    if lower.contains("1650 super") {
        return Some(192.0);
    }
    if lower.contains("1650") {
        return Some(128.0);
    }

    // ── NVIDIA Data Center / Professional ──────────────────────────
    // Blackwell. GB200/GB300 are the Grace superchips, which report the
    // B200/B300 GPU on them; matching the shorter name covers both.
    // B300 (Blackwell Ultra): 288 GB HBM3e, ~9.6 TB/s.
    if lower.contains("b300") {
        return Some(9600.0);
    }
    // B200 and B100: 192 GB HBM3e, 8 TB/s.
    if lower.contains("b200") || lower.contains("b100") {
        return Some(8000.0);
    }
    // GB10 (DGX Spark): 128 GB unified LPDDR5X, 273 GB/s. After B100, so
    // "GB100" is not read as a GB10.
    if lower.contains("gb10") {
        return Some(273.0);
    }
    if lower.contains("h100 sxm") {
        return Some(3350.0);
    }
    if lower.contains("h100") {
        return Some(2039.0);
    } // PCIe
    if lower.contains("h200") {
        return Some(4800.0);
    }
    // The RTX A1000 is a small workstation card, not the A100 or A10 its name
    // contains.
    if lower.contains("a1000") {
        return None;
    }
    if lower.contains("a100 sxm") {
        return Some(2039.0);
    }
    if lower.contains("a100") {
        return Some(1555.0);
    } // PCIe 40GB
    if lower.contains("l40s") {
        return Some(864.0);
    }
    if lower.contains("l40") {
        return Some(864.0);
    }
    if names_chip(&lower, "l4") {
        return Some(300.0);
    }
    if lower.contains("a10g") {
        return Some(600.0);
    }
    if lower.contains("a10") {
        return Some(600.0);
    }
    if names_chip(&lower, "t4") || names_chip(&lower, "t4g") {
        return Some(320.0);
    }
    if lower.contains("v100 sxm") {
        return Some(900.0);
    }
    if lower.contains("v100") {
        return Some(897.0);
    }
    if lower.contains("a6000") {
        return Some(768.0);
    }
    if lower.contains("a5000") {
        return Some(768.0);
    }
    if lower.contains("a4000") {
        return Some(448.0);
    }

    // ── AMD unified-memory APUs (Strix Halo) ───────────────────────
    // Ryzen AI MAX / MAX+ (Radeon 8050S/8060S): 256-bit LPDDR5X-8000.
    // Names vary by detection path: lspci ("Strix Halo [Radeon ...]"),
    // marketing ("Radeon 8060S"), or the cpu-derived fallback
    // ("AMD Ryzen AI MAX+ 395 w/ Radeon 8060S (integrated)").
    if lower.contains("8060s")
        || lower.contains("8050s")
        || lower.contains("strix halo")
        || lower.contains("ryzen ai max")
    {
        return Some(256.0);
    }

    // ── AMD Discrete (RDNA) ────────────────────────────────────────
    // RX 9000 series (RDNA 4)
    if lower.contains("9070 xt") {
        return Some(640.0);
    }
    if lower.contains("9070") {
        return Some(640.0);
    }

    // RX 7000 series (RDNA 3)
    if lower.contains("7900 xtx") {
        return Some(960.0);
    }
    if lower.contains("7900 xt") {
        return Some(800.0);
    }
    if lower.contains("7900 gre") {
        return Some(576.0);
    }
    if lower.contains("7800 xt") {
        return Some(624.0);
    }
    if lower.contains("7700 xt") {
        return Some(432.0);
    }
    if lower.contains("7600") {
        return Some(288.0);
    }

    // RX 6000 series (RDNA 2)
    if lower.contains("6950 xt") {
        return Some(576.0);
    }
    if lower.contains("6900 xt") {
        return Some(512.0);
    }
    if lower.contains("6800 xt") {
        return Some(512.0);
    }
    if lower.contains("6800") {
        return Some(512.0);
    }
    if lower.contains("6700 xt") {
        return Some(384.0);
    }
    if lower.contains("6600 xt") {
        return Some(256.0);
    }
    if lower.contains("6600") {
        return Some(224.0);
    }

    // AMD data center (CDNA)
    if lower.contains("mi300x") {
        return Some(5300.0);
    }
    if lower.contains("mi300") {
        return Some(5300.0);
    }
    if lower.contains("mi250x") {
        return Some(3277.0);
    }
    if lower.contains("mi250") {
        return Some(3277.0);
    }
    if lower.contains("mi210") {
        return Some(1638.0);
    }
    if lower.contains("mi100") {
        return Some(1229.0);
    }

    // ── Apple Silicon (unified memory bandwidth) ───────────────────
    if names_chip(&lower, "m5 max") {
        return Some(614.0);
    }
    if names_chip(&lower, "m5 pro") {
        return Some(307.0);
    }
    if names_chip(&lower, "m5") {
        return Some(153.6);
    }
    if names_chip(&lower, "m4 ultra") {
        return Some(819.0);
    }
    if names_chip(&lower, "m4 max") {
        return Some(546.0);
    }
    if names_chip(&lower, "m4 pro") {
        return Some(273.0);
    }
    if names_chip(&lower, "m4") {
        return Some(120.0);
    }
    if names_chip(&lower, "m3 ultra") {
        return Some(800.0);
    }
    if names_chip(&lower, "m3 max") {
        return Some(400.0);
    }
    if names_chip(&lower, "m3 pro") {
        return Some(150.0);
    }
    if names_chip(&lower, "m3") {
        return Some(100.0);
    }
    if names_chip(&lower, "m2 ultra") {
        return Some(800.0);
    }
    if names_chip(&lower, "m2 max") {
        return Some(400.0);
    }
    if names_chip(&lower, "m2 pro") {
        return Some(200.0);
    }
    if names_chip(&lower, "m2") {
        return Some(100.0);
    }
    if names_chip(&lower, "m1 ultra") {
        return Some(800.0);
    }
    if names_chip(&lower, "m1 max") {
        return Some(400.0);
    }
    if names_chip(&lower, "m1 pro") {
        return Some(200.0);
    }
    if names_chip(&lower, "m1") {
        return Some(68.0);
    }

    None
}

/// Returns the NVIDIA compute capability (major, minor) for a known GPU name.
/// Used to determine compatibility with quantization formats that require
/// specific hardware features (e.g. AWQ requires Turing+ / cc >= 7.5).
///
/// Returns `None` for non-NVIDIA GPUs or unrecognized models.
pub fn gpu_compute_capability(name: &str) -> Option<(u8, u8)> {
    let lower = name.to_lowercase();

    // ── Blackwell (RTX 50xx, B100/B200) ──────────────────────────
    if lower.contains("5090")
        || lower.contains("5080")
        || lower.contains("5070")
        || lower.contains("5060")
        || lower.contains("b200")
        || lower.contains("b100")
        || lower.contains("gb200")
        || lower.contains("gb100")
    {
        return Some((10, 0));
    }

    // ── Hopper (H100, H200) ─────────────────────────────────────
    if lower.contains("h100") || lower.contains("h200") {
        return Some((9, 0));
    }

    // ── Ada Lovelace (RTX 40xx, L4, L40/L40S) ──────────────────
    if lower.contains("4090")
        || lower.contains("4080")
        || lower.contains("4070")
        || lower.contains("4060")
        || lower.contains("l40")
        || lower.contains("l4")
    {
        return Some((8, 9));
    }

    // ── Ampere (RTX 30xx consumer = 8.6, A100/A10/A6000 = 8.0) ─
    if lower.contains("a100") {
        return Some((8, 0));
    }
    if lower.contains("3090")
        || lower.contains("3080")
        || lower.contains("3070")
        || lower.contains("3060")
        || lower.contains("a10")
        || lower.contains("a6000")
        || lower.contains("a5000")
        || lower.contains("a4000")
        || lower.contains("a2000")
        || lower.contains("a16")
    {
        return Some((8, 6));
    }

    // ── Turing (RTX 20xx, GTX 16xx, T4) ─────────────────────────
    if lower.contains("2080")
        || lower.contains("2070")
        || lower.contains("2060")
        || lower.contains("1660")
        || lower.contains("1650")
        || lower.contains("t4")
    {
        return Some((7, 5));
    }

    // ── Volta (V100, Titan V) ───────────────────────────────────
    if lower.contains("v100") || lower.contains("titan v") {
        return Some((7, 0));
    }

    // ── Pascal (P100, GTX 10xx, Titan X Pascal) ─────────────────
    if lower.contains("p100")
        || lower.contains("1080")
        || lower.contains("1070")
        || lower.contains("1060")
        || lower.contains("1050")
        || lower.contains("p40")
        || lower.contains("p4")
    {
        return Some((6, 1));
    }

    None
}

/// Minimum NVIDIA compute capability supported by vLLM's CUDA backend.
/// vLLM's GPU installation guide lists compute capability 7.5 or higher:
/// <https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html>.
pub(crate) const VLLM_MIN_COMPUTE_CAPABILITY: (u8, u8) = (7, 5);

/// Minimum NVIDIA compute capability required by a quantization format
/// when running under vLLM. Based on vLLM's documented hardware support:
/// <https://docs.vllm.ai/en/latest/features/quantization/#supported-hardware>
///
/// Returns `None` for quantization formats that have no known CC restriction
/// (e.g. GGUF quants which run through llama.cpp, not vLLM).
pub fn quant_min_compute_capability(quantization: &str) -> Option<(u8, u8)> {
    match quantization {
        // AWQ requires Turing+ (int4 tensor-core kernels)
        "AWQ-4bit" | "AWQ-8bit" => Some(VLLM_MIN_COMPUTE_CAPABILITY),
        // GPTQ Marlin kernels require Turing+
        "GPTQ-Int4" | "GPTQ-Int8" => Some(VLLM_MIN_COMPUTE_CAPABILITY),
        // NVFP4 weights load on any part the Marlin FP4 kernel supports
        // (Turing+). Native FP4 tensor cores need Blackwell; see
        // `quant_native_min_compute_capability`.
        "NVFP4" => Some(VLLM_MIN_COMPUTE_CAPABILITY),
        // Marlin MXFP4 excludes Turing ("Turing does not support Marlin
        // MXFP4" in the vLLM table), so Ampere is the floor.
        "MXFP4" => Some((8, 0)),
        _ => None,
    }
}

/// Minimum NVIDIA compute capability for a quantization format to run on its
/// *native* kernels under vLLM. Formats listed here are still loadable on
/// older parts down to [`quant_min_compute_capability`], but only through a
/// slower weight-only fallback (Marlin dequantizes FP4 weights into BF16
/// tensor-core math; FP4 tensor cores arrived with Blackwell, SM 10.0).
///
/// Returns `None` for formats whose only kernel is their native one, so
/// "meets the minimum" already means "runs natively".
pub fn quant_native_min_compute_capability(quantization: &str) -> Option<(u8, u8)> {
    match quantization {
        "NVFP4" | "MXFP4" => Some((10, 0)),
        _ => None,
    }
}

/// How well a GPU can execute a quantization format's kernels under vLLM.
///
/// Fitting in memory is necessary but not sufficient: a repo can fit a 3080 Ti
/// and still need Blackwell FP4 tensor cores to run the way its author
/// intended (issue #1084).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantKernelSupport {
    /// The format's own kernels run on this GPU.
    Native,
    /// The weights load, but through a slower dequantizing fallback kernel.
    Fallback,
    /// No kernel on this GPU can execute the format.
    Unsupported,
    /// The GPU or format has no known restriction in this backend.
    Unknown,
}

impl QuantKernelSupport {
    pub fn code(self) -> &'static str {
        match self {
            QuantKernelSupport::Native => "native",
            QuantKernelSupport::Fallback => "fallback",
            QuantKernelSupport::Unsupported => "unsupported",
            QuantKernelSupport::Unknown => "unknown",
        }
    }
}

/// Classify how `quantization` runs on the GPU named `gpu_name`.
///
/// `quantization` should be the format that actually governs the kernels,
/// not necessarily the catalog field: a repo named `...-NVFP4-AWQ-...` is
/// NVFP4 whatever its `quantization_config` says. Callers resolve that with
/// [`effective_kernel_format`].
pub fn quant_kernel_support(quantization: &str, gpu_name: &str) -> QuantKernelSupport {
    let Some(min_cc) = quant_min_compute_capability(quantization) else {
        return QuantKernelSupport::Unknown;
    };
    let Some(gpu_cc) = gpu_compute_capability(gpu_name) else {
        return QuantKernelSupport::Unknown;
    };
    if gpu_cc < min_cc {
        return QuantKernelSupport::Unsupported;
    }
    match quant_native_min_compute_capability(quantization) {
        Some(native_cc) if gpu_cc < native_cc => QuantKernelSupport::Fallback,
        _ => QuantKernelSupport::Native,
    }
}

/// The quantization format whose kernels a pre-quantized repo needs, given
/// its catalog quantization string and repo name. A name that declares
/// NVFP4/MXFP4 wins over a catalog label such as `AWQ-4bit`: the AWQ tag
/// describes how the calibration was done, the FP4 tag describes the tensor
/// format the GPU has to execute (issue #1084).
pub fn effective_kernel_format<'a>(quantization: &'a str, model_name: &str) -> &'a str {
    let lower = model_name.to_lowercase();
    if lower.contains("nvfp4") {
        "NVFP4"
    } else if lower.contains("mxfp4") {
        "MXFP4"
    } else {
        quantization
    }
}

/// Human-readable architecture name for a compute capability, for notes.
pub fn compute_capability_label(cc: (u8, u8)) -> &'static str {
    match cc {
        (10, _) | (12, _) => "Blackwell",
        (9, _) => "Hopper",
        (8, 9) => "Ada Lovelace",
        (8, _) => "Ampere",
        (7, 5) => "Turing",
        (7, _) => "Volta",
        (6, _) => "Pascal",
        _ => "an older generation",
    }
}

/// Check if a GPU name (including PCI device IDs from lspci) indicates an
/// NVIDIA unified memory SoC (Grace Blackwell / DGX Spark / GB-series).
/// Inside Docker, nvidia-smi may report the raw PCI device ID instead of the
/// friendly model name, e.g. "NVIDIA Corporation Device [10de:2e12] (rev a1)"
/// instead of "NVIDIA GB10".
fn is_nvidia_unified_memory_gpu(name: &str) -> bool {
    let lower = name.to_lowercase();
    // Friendly model names
    if lower.contains("gb10") || lower.contains("gb20") {
        return true;
    }
    // PCI device IDs (hex) — these are the known GB-series SoCs.
    // 10de:2e12 = GB10 (DGX Spark / Project DIGITS)
    if lower.contains("2e12") {
        return true;
    }
    // Jetson / older Tegra SoCs (Orin, Xavier, Nano, ...) run the legacy
    // nvgpu/gk20a driver stack, which reports `addressing_mode` as "N/A"
    // rather than "ATS" (that field is only populated on newer Grace/Thor
    // chips). nvidia-smi always suffixes these iGPUs' name with "(nvgpu)",
    // so use that as a reliable unified-memory signal independent of
    // addressing_mode.
    if lower.contains("nvgpu") {
        return true;
    }
    false
}

/// Fallback VRAM estimation from GPU model name.
/// Used when nvidia-smi or other tools report 0 VRAM.
fn estimate_vram_from_name(name: &str) -> f64 {
    let lower = name.to_lowercase();
    if is_mobile_gpu_name(&lower) {
        return estimate_vram_generic(&lower);
    }
    known_vram_from_name(name)
        .or_else(|| estimate_vram_amd_apu(&lower))
        .unwrap_or_else(|| estimate_vram_generic(&lower))
}

/// VRAM of a card the name table recognizes, per card. `None` for mobile
/// parts, integrated GPUs and names the table does not know, where
/// [`estimate_vram_from_name`] falls back to a guess.
pub(crate) fn known_vram_from_name(name: &str) -> Option<f64> {
    let lower = name.to_lowercase();
    // Same trap as in `gpu_memory_bandwidth_gbps`: the table below is keyed
    // on the model number, which a mobile part shares with a desktop card
    // that has a different memory configuration (RTX 5070: 12 GB desktop,
    // 8 GB laptop). Skip it and take the generic per-family estimate (#919).
    if is_mobile_gpu_name(&lower) {
        return None;
    }
    // NVIDIA RTX 50 series
    if lower.contains("5090") {
        return Some(32.0);
    }
    if lower.contains("5080") {
        return Some(16.0);
    }
    if lower.contains("5070 ti") {
        return Some(16.0);
    }
    if lower.contains("5070") {
        return Some(12.0);
    }
    if lower.contains("5060 ti") {
        return Some(16.0);
    }
    if lower.contains("5060") {
        return Some(8.0);
    }
    // NVIDIA RTX 40 series
    if lower.contains("4090") {
        return Some(24.0);
    }
    if lower.contains("4080") {
        return Some(16.0);
    }
    if lower.contains("4070 ti super") {
        return Some(16.0);
    }
    if lower.contains("4070 ti") {
        return Some(12.0);
    }
    if lower.contains("4070") {
        return Some(12.0);
    }
    if lower.contains("4060 ti") {
        return Some(16.0);
    }
    if lower.contains("4060") {
        return Some(8.0);
    }
    // NVIDIA RTX 30 series
    if lower.contains("3090") {
        return Some(24.0);
    }
    if lower.contains("3080 ti") {
        return Some(12.0);
    }
    if lower.contains("3080") {
        return Some(10.0);
    }
    if lower.contains("3070") {
        return Some(8.0);
    }
    if lower.contains("3060 ti") {
        return Some(8.0);
    }
    if lower.contains("3060") {
        return Some(12.0);
    }
    // The RTX A1000 is a small workstation card, not the A100 or A10 its name
    // contains.
    if lower.contains("a1000") {
        return None;
    }
    // Data center / professional
    if lower.contains("h100") {
        return Some(80.0);
    }
    if lower.contains("a100") {
        return Some(80.0);
    }
    if lower.contains("l40") {
        return Some(48.0);
    }
    // NVIDIA RTX professional (Ampere) — must be checked before the broad "a10" match
    if lower.contains("a6000") {
        return Some(48.0);
    }
    if lower.contains("a5500") {
        return Some(24.0);
    }
    if lower.contains("a5000") {
        return Some(24.0);
    }
    if lower.contains("a4500") {
        return Some(20.0);
    }
    if lower.contains("a4000") {
        return Some(16.0);
    }
    if lower.contains("a2000") {
        return Some(12.0);
    }
    if lower.contains("a10") {
        return Some(24.0);
    }
    if lower.contains("t4") {
        return Some(16.0);
    }
    // NVIDIA Grace / DGX Spark unified memory SoCs.
    // Also match PCI device ID 2e12 (GB10) for Docker/container environments
    // where lspci shows "Device [10de:2e12]" instead of the friendly name.
    if lower.contains("gb10") || lower.contains("2e12") {
        return Some(128.0);
    }
    if lower.contains("gb20") {
        return Some(128.0);
    }
    // AMD Radeon AI PRO (RDNA 4 workstation). Checked before the RX 9000
    // series: without an entry here "R9700" misses every model check and
    // lands on the generic 8 GB Radeon fallback (issue #830).
    if lower.contains("r9700") {
        return Some(32.0);
    }
    // AMD RX 9000 series (RDNA 4)
    if lower.contains("9070 xt") {
        return Some(16.0);
    }
    if lower.contains("9070") {
        return Some(16.0);
    }
    if lower.contains("9060 xt") {
        return Some(16.0);
    }
    if lower.contains("9060") {
        return Some(8.0);
    }
    // AMD Radeon PRO W series. Before the RX cards, whose numbers they share.
    if lower.contains("w7900") {
        return Some(48.0);
    }
    if lower.contains("w7800") || lower.contains("w6800") {
        return Some(32.0);
    }
    // AMD RX 7000 series
    if lower.contains("7900 xtx") {
        return Some(24.0);
    }
    if lower.contains("7900") {
        return Some(20.0);
    }
    if lower.contains("7800") {
        return Some(16.0);
    }
    if lower.contains("7700") {
        return Some(12.0);
    }
    if lower.contains("7600") {
        return Some(8.0);
    }
    // AMD RX 6000 series
    if lower.contains("6950") {
        return Some(16.0);
    }
    if lower.contains("6900") {
        return Some(16.0);
    }
    if lower.contains("6800") {
        return Some(16.0);
    }
    if lower.contains("6750") {
        return Some(12.0);
    }
    if lower.contains("6700") {
        return Some(12.0);
    }
    if lower.contains("6650") {
        return Some(8.0);
    }
    if lower.contains("6600") {
        return Some(8.0);
    }
    if lower.contains("6500") {
        return Some(4.0);
    }
    // AMD RX 5000 series
    if lower.contains("5700 xt") {
        return Some(8.0);
    }
    if lower.contains("5700") {
        return Some(8.0);
    }
    if lower.contains("5600") {
        return Some(6.0);
    }
    if lower.contains("5500") {
        return Some(4.0);
    }

    None
}

/// VRAM guess for an integrated AMD GPU. Its real carve-out is a firmware
/// setting, so unlike [`known_vram_from_name`] this is no fact about the part.
fn estimate_vram_amd_apu(lower: &str) -> Option<f64> {
    // AMD Radeon 8000 series (Ryzen AI MAX / Strix Halo integrated)
    // These are unified memory APUs; VRAM = system RAM in practice,
    // but this fallback gives a reasonable discrete estimate for name-only detection.
    if lower.contains("8060s") {
        return Some(32.0);
    }
    if lower.contains("8050s") {
        return Some(24.0);
    }
    if lower.contains("8060") && !lower.contains("8060s") {
        return Some(16.0);
    }
    if lower.contains("8050") && !lower.contains("8050s") {
        return Some(12.0);
    }
    // AMD Radeon 800M series (Ryzen AI 9 / Strix Point integrated)
    if lower.contains("890m") {
        return Some(16.0);
    }
    if lower.contains("880m") {
        return Some(12.0);
    }
    if lower.contains("870m") {
        return Some(8.0);
    }
    if lower.contains("860m") {
        return Some(8.0);
    }

    None
}

/// VRAM estimate that does not depend on the model number: the integrated-GPU
/// carve-out and the per-family defaults. Used for GPUs missing from the table
/// above, and for mobile SKUs, where a model-number match would describe the
/// desktop card instead.
fn estimate_vram_generic(lower: &str) -> f64 {
    // Integrated GPUs (APU iGPUs) — must check before generic fallbacks
    // APU names like "AMD Radeon(TM) Graphics" or "Radeon Graphics" without
    // a discrete model number (RX/HD/R5/R7/R9) have very limited dedicated VRAM.
    if (lower.contains("radeon") || lower.contains("amd"))
        && !lower.contains("rx ")
        && !lower.contains("hd ")
        && !lower.contains(" r5 ")
        && !lower.contains(" r7 ")
        && !lower.contains(" r9 ")
        && !lower.contains("8060")
        && !lower.contains("8050")
        && (lower.contains("graphics") || lower.contains("igpu"))
    {
        return 0.5;
    }

    // Generic fallbacks
    if lower.contains("rtx") {
        return 8.0;
    }
    if lower.contains("gtx") {
        return 4.0;
    }
    if lower.contains("rx ") || lower.contains("radeon") {
        return 8.0;
    }
    0.0
}

#[cfg(test)]
mod tests {
    use super::{AmdSysfsCard, GpuBackend, GpuInfo, PcieLink, SystemSpecs, pooled_free_vram_gb};

    #[test]
    fn cpu_and_memory_detection_does_not_collect_processes() {
        let sys = SystemSpecs::detect_cpu_and_memory();

        assert!(sys.processes().is_empty());
        if sysinfo::IS_SUPPORTED_SYSTEM {
            assert!(!sys.cpus().is_empty());
            assert!(sys.total_memory() > 0);
            assert!(sys.available_memory() <= sys.total_memory());
        }
    }

    fn amd_card(name: &str, vram_gb: Option<f64>) -> AmdSysfsCard {
        AmdSysfsCard {
            name: name.to_string(),
            vram_gb,
            free_vram_gb: None,
            gtt_gb: None,
            pcie_link: None,
        }
    }

    // #835: the 3090 from the report, 23010 MiB held by a vLLM engine.
    #[test]
    fn nvidia_smi_extended_reads_memory_free() {
        let gpus =
            SystemSpecs::parse_nvidia_smi_extended("None, 24576, 1112, NVIDIA GeForce RTX 3090\n");
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].vram_gb, Some(24.0));
        let free = gpus[0].free_vram_gb.expect("memory.free");
        assert!((free - 1112.0 / 1024.0).abs() < 1e-9, "{free}");
    }

    // Captured from an RTX 3070 Laptop GPU, idle: Gen1 of Gen4, x4 of x16.
    #[test]
    fn nvidia_smi_pcie_links_are_parsed_per_card() {
        let links = SystemSpecs::parse_nvidia_smi_pcie(
            "0, 1, 4, 4, 16, NVIDIA GeForce RTX 3070 Laptop GPU\n\
             1, 4, 16, 4, 16, NVIDIA GeForce RTX 4090\n\
             2, [N/A], 8, [N/A], 16, NVIDIA GeForce RTX 4090\n\
             3, 3, 16, 3, 16, Tesla V100-PCIE-32GB, rev 2\n\
             4, [N/A], [N/A], [N/A], [N/A], NVIDIA GB10\n\
             5, [Not Supported], [Not Supported], [Not Supported], [Not Supported], NVIDIA GB10\n",
        );
        assert_eq!(
            links["NVIDIA GeForce RTX 3070 Laptop GPU"],
            vec![PcieLink {
                index: Some(0),
                generation: Some(1),
                width: Some(4),
                max_generation: Some(4),
                max_width: Some(16),
            }]
        );
        let rtx4090 = &links["NVIDIA GeForce RTX 4090"];
        assert_eq!(rtx4090.len(), 2);
        assert_eq!(rtx4090[1].index, Some(2));
        assert_eq!(rtx4090[1].generation, None);
        assert_eq!(rtx4090[1].width, Some(8));
        assert!(links.contains_key("Tesla V100-PCIE-32GB, rev 2"));
        // No width at all (Jetson, Grace C2C, some VMs): no link.
        assert!(!links.contains_key("NVIDIA GB10"));
    }

    #[test]
    fn nvidia_pcie_links_attach_only_when_every_card_reported() {
        let mut gpus = SystemSpecs::parse_nvidia_smi_extended(
            "None, 24576, 20480, NVIDIA GeForce RTX 4090\n\
             None, 24576, 4096, NVIDIA GeForce RTX 4090\n\
             None, 8192, 8000, NVIDIA GeForce RTX 3070 Laptop GPU\n\
             None, 32768, 30000, Tesla V100-PCIE-32GB, rev 2\n\
             None, 16384, 16000, NVIDIA RTX A4000\n",
        );
        SystemSpecs::apply_nvidia_pcie_links(
            &mut gpus,
            "0, 4, 16, 4, 16, NVIDIA GeForce RTX 4090\n\
             2, 1, 4, 4, 16, NVIDIA GeForce RTX 3070 Laptop GPU\n\
             3, 3, 16, 3, 16, Tesla V100-PCIE-32GB, rev 2\n\
             4, 4, 16, 4, 16, NVIDIA RTX A4000\n\
             5, 4, 16, 4, 16, NVIDIA RTX A4000\n",
        );
        let by_name = |name: &str| gpus.iter().find(|g| g.name == name).unwrap();
        // One line for two 4090s: which card it belongs to is unknown.
        assert!(by_name("NVIDIA GeForce RTX 4090").pcie_links.is_empty());
        // Two lines for one A4000: same.
        assert!(by_name("NVIDIA RTX A4000").pcie_links.is_empty());
        assert_eq!(
            by_name("NVIDIA GeForce RTX 3070 Laptop GPU")
                .pcie_links
                .len(),
            1
        );
        assert_eq!(by_name("Tesla V100-PCIE-32GB, rev 2").pcie_links.len(), 1);
    }

    #[test]
    fn pcie_link_narrowed_by_width_only() {
        let link = |generation, width| PcieLink {
            index: Some(0),
            generation: Some(generation),
            width: Some(width),
            max_generation: Some(4),
            max_width: Some(16),
        };
        assert!(link(4, 4).is_narrowed());
        // Gen1 at idle is power saving, not a narrow link.
        assert!(!link(1, 16).is_narrowed());
        assert!(
            !PcieLink {
                width: None,
                ..link(4, 4)
            }
            .is_narrowed()
        );
        assert_eq!(link(1, 4).to_string(), "Gen1 x4 (max Gen4 x16)");
        assert_eq!(
            PcieLink {
                generation: None,
                ..link(1, 4)
            }
            .to_string(),
            "Gen? x4 (max Gen4 x16)"
        );
    }

    #[test]
    fn doctor_warns_about_each_narrowed_card() {
        let mut gpus = SystemSpecs::parse_nvidia_smi_extended(
            "None, 24576, 20480, NVIDIA GeForce RTX 4090\n\
             None, 24576, 4096, NVIDIA GeForce RTX 4090\n",
        );
        SystemSpecs::apply_nvidia_pcie_links(
            &mut gpus,
            "0, 1, 16, 4, 16, NVIDIA GeForce RTX 4090\n2, 4, 4, 4, 16, NVIDIA GeForce RTX 4090\n",
        );
        let specs = SystemSpecs {
            gpus,
            ..make_specs_no_gpu()
        };
        assert_eq!(
            specs.narrowed_pcie_warnings(),
            vec![
                "NVIDIA GeForce RTX 4090 (GPU 2) runs at PCIe x4; the card supports x16. \
                 Expected in laptops, eGPU enclosures and slots wired for fewer lanes."
            ]
        );
    }

    // Same-model cards are grouped, so free VRAM is summed across them.
    #[test]
    fn nvidia_smi_extended_sums_free_across_grouped_cards() {
        let gpus = SystemSpecs::parse_nvidia_smi_extended(
            "None, 24576, 20480, NVIDIA GeForce RTX 4090\nNone, 24576, 4096, NVIDIA GeForce RTX 4090\n",
        );
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].count, 2);
        assert_eq!(gpus[0].free_vram_gb, Some(24.0));
        assert_eq!(gpus[0].free_vram_per_card_gb, vec![20.0, 4.0]);
    }

    // One card without a reading makes the group's sum meaningless.
    #[test]
    fn nvidia_smi_extended_partial_free_is_unknown() {
        let gpus = SystemSpecs::parse_nvidia_smi_extended(
            "None, 24576, 20480, NVIDIA GeForce RTX 4090\nNone, 24576, [N/A], NVIDIA GeForce RTX 4090\n",
        );
        assert_eq!(gpus[0].count, 2);
        assert_eq!(gpus[0].free_vram_gb, None);
        assert!(gpus[0].free_vram_per_card_gb.is_empty());
    }

    // Output captured before memory.free was queried still parses, and a
    // unified-memory part never reports free VRAM (its pool is system RAM).
    #[test]
    fn nvidia_smi_extended_accepts_legacy_columns_and_unified_parts() {
        let legacy =
            SystemSpecs::parse_nvidia_smi_extended("None, 24576, NVIDIA GeForce RTX 3090\n");
        assert_eq!(legacy[0].name, "NVIDIA GeForce RTX 3090");
        assert_eq!(legacy[0].vram_gb, Some(24.0));
        assert_eq!(legacy[0].free_vram_gb, None);

        let unified = SystemSpecs::parse_nvidia_smi_extended("ATS, [N/A], [N/A], NVIDIA GB10\n");
        assert_eq!(unified[0].name, "NVIDIA GB10");
        assert!(unified[0].unified_memory);
        assert_eq!(unified[0].free_vram_gb, None);
    }

    #[test]
    fn amd_sysfs_groups_sum_free_vram() {
        let card = |free| AmdSysfsCard {
            name: "AMD Radeon AI PRO R9700".to_string(),
            vram_gb: Some(32.0),
            free_vram_gb: free,
            gtt_gb: None,
            pcie_link: None,
        };
        let both =
            SystemSpecs::group_and_filter_amd_sysfs_cards(vec![card(Some(30.0)), card(Some(4.0))]);
        assert_eq!(both[0].count, 2);
        assert_eq!(both[0].free_vram_gb, Some(34.0));
        assert_eq!(both[0].free_vram_per_card_gb, vec![30.0, 4.0]);
        let partial =
            SystemSpecs::group_and_filter_amd_sysfs_cards(vec![card(Some(30.0)), card(None)]);
        assert_eq!(partial[0].free_vram_gb, None);
        assert!(partial[0].free_vram_per_card_gb.is_empty());
    }

    // Mixed vendors pool like totals do; one silent card means no figure.
    #[test]
    fn pooled_free_vram_is_all_or_nothing() {
        let gpu = |name: &str, free| GpuInfo {
            name: name.to_string(),
            vram_gb: Some(16.0),
            backend: GpuBackend::Vulkan,
            count: 1,
            unified_memory: false,
            free_vram_gb: free,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        };
        assert_eq!(pooled_free_vram_gb(&[]), None);
        assert_eq!(
            pooled_free_vram_gb(&[gpu("RX 7900 XT", Some(3.9)), gpu("RTX 2080", Some(7.8))]),
            Some(3.9 + 7.8)
        );
        assert_eq!(
            pooled_free_vram_gb(&[gpu("RX 7900 XT", Some(3.9)), gpu("Arc A770", None)]),
            None
        );
    }

    // Visibility-only devices (Hailo NPUs) have no capacity reading, so they
    // take no part in the free pool, exactly as they are left out of
    // `total_gpu_vram_gb`. A busy discrete GPU beside a Hailo card keeps its
    // free-memory figure instead of falling back to total capacity, while a
    // silent card that can hold a model still vetoes the pool.
    #[test]
    fn pooled_free_vram_ignores_visibility_only_devices() {
        let gpu =
            |name: &str, vram_gb: Option<f64>, backend: GpuBackend, free: Option<f64>| GpuInfo {
                name: name.to_string(),
                vram_gb,
                backend,
                count: 1,
                unified_memory: false,
                free_vram_gb: free,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            };

        // A Hailo entry beside a busy discrete GPU must not discard the
        // GPU's free reading.
        assert_eq!(
            pooled_free_vram_gb(&[
                gpu("NVIDIA RTX 4090", Some(24.0), GpuBackend::Cuda, Some(3.5)),
                gpu("Hailo-10H AI Processor", None, GpuBackend::Hailo, None),
            ]),
            Some(3.5)
        );

        // An all-visibility-only list reports no figure, not a claimed zero.
        assert_eq!(
            pooled_free_vram_gb(&[gpu("Hailo-8 AI Processor", None, GpuBackend::Hailo, None)]),
            None
        );

        // The exemption does not weaken all-or-nothing for real cards.
        assert_eq!(
            pooled_free_vram_gb(&[
                gpu("NVIDIA RTX 4090", Some(24.0), GpuBackend::Cuda, Some(3.5)),
                gpu(
                    "AMD Radeon RX 7900 XTX",
                    Some(24.0),
                    GpuBackend::Vulkan,
                    None
                ),
                gpu("Hailo-8 AI Processor", None, GpuBackend::Hailo, None),
            ]),
            None
        );
    }

    // Regression for #303 (wezm): Granite Ridge iGPU ("Radeon Graphics",
    // 2 GB UMA carve-out) enumerated alongside an RX 9060 XT. The iGPU must
    // be filtered out and the discrete card kept.
    #[test]
    fn test_amd_sysfs_igpu_filtered_when_discrete_present() {
        let gpus = SystemSpecs::group_and_filter_amd_sysfs_cards(vec![
            amd_card("Radeon Graphics", Some(2.0)),
            amd_card("Radeon RX 9060 XT", Some(16.0)),
        ]);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "Radeon RX 9060 XT");
        assert_eq!(gpus[0].vram_gb, Some(16.0));
        assert!(!SystemSpecs::is_integrated_gpu_name("Radeon RX 9060 XT"));
    }

    // A discrete card whose mem_info_vram_total is unreadable (None) and
    // whose name isn't in the VRAM estimate table must not be silently
    // dropped when another discrete card is present.
    #[test]
    fn test_amd_sysfs_vramless_discrete_card_kept() {
        let gpus = SystemSpecs::group_and_filter_amd_sysfs_cards(vec![
            amd_card("Radeon RX 7900 XTX", Some(24.0)),
            amd_card("Radeon Pro W7800X Duo", None),
        ]);
        assert_eq!(gpus.len(), 2, "VRAM-less discrete card was dropped");
    }

    // Without any discrete card, the iGPU must survive the filter.
    #[test]
    fn test_amd_sysfs_igpu_kept_when_alone() {
        let gpus = SystemSpecs::group_and_filter_amd_sysfs_cards(vec![amd_card(
            "Radeon Graphics",
            Some(2.0),
        )]);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "Radeon Graphics");
    }

    // lspci line for the RX 9060 XT (Navi 44) as seen in #303.
    #[test]
    fn test_extract_model_navi44_lspci_line() {
        let line = "0000:03:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] Navi 44 [Radeon RX 9060 XT] [1002:7590]";
        assert_eq!(
            SystemSpecs::extract_model_from_lspci_line(line).as_deref(),
            Some("Radeon RX 9060 XT")
        );
    }

    // -- Fixture-backed AMD sysfs scanner tests (#880) ------------------------

    fn sysfs_fixture(name: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("hardware")
            .join("sysfs")
            .join(name)
    }

    // The mixed fixture has card0 (1 GiB iGPU), card1 (24 GiB dGPU), and
    // card2 (NVIDIA vendor 0x10de). The scanner must skip non-AMD cards,
    // filter the iGPU when a discrete card is present, and return only the
    // dGPU with its VRAM and card count.
    #[test]
    fn amd_sysfs_fixture_filters_igpu_when_discrete_gpu_present() {
        let root = sysfs_fixture("mixed");
        let gpus = SystemSpecs::detect_amd_gpu_sysfs_info_from_root(&root, |card, _| match card {
            "card0" => Some("AMD Radeon 780M Graphics".to_string()),
            "card1" => Some("AMD Radeon RX 7900 XTX".to_string()),
            _ => None,
        });

        assert_eq!(gpus.len(), 1);
        let gpu = &gpus[0];
        assert_eq!(gpu.name, "AMD Radeon RX 7900 XTX");
        assert_eq!(gpu.vram_gb, Some(24.0));
        assert_eq!(gpu.count, 1);
        assert_eq!(gpu.backend, GpuBackend::Vulkan);
        // mem_info_vram_used holds 16 GiB of the dGPU's 24; the filtered
        // iGPU's usage must not leak into the figure.
        assert_eq!(gpu.free_vram_gb, Some(8.0));
    }

    // When mem_info_vram_total is absent the scanner must not panic and must
    // leave vram_gb as None (estimate_vram_from_name returns 0.0 for a
    // generic fixture name).
    #[test]
    fn amd_sysfs_fixture_missing_vram_has_defined_fallback() {
        let root = sysfs_fixture("missing-vram");
        let gpus = SystemSpecs::detect_amd_gpu_sysfs_info_from_root(&root, |_, _| {
            Some("AMD Fixture GPU".to_string())
        });

        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "AMD Fixture GPU");
        assert_eq!(gpus[0].vram_gb, None);
    }

    // When mem_info_vram_total contains unparseable text the scanner must
    // not panic and must leave vram_gb as None.
    #[test]
    fn amd_sysfs_fixture_malformed_vram_has_defined_fallback() {
        let root = sysfs_fixture("malformed-vram");
        let gpus = SystemSpecs::detect_amd_gpu_sysfs_info_from_root(&root, |_, _| {
            Some("AMD Fixture GPU".to_string())
        });

        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "AMD Fixture GPU");
        assert_eq!(gpus[0].vram_gb, None);
    }

    // Each invalid lane-width input is tested independently against a valid
    // counterpart, so one malformed field cannot mask another rejection rule.
    #[test]
    fn amd_sysfs_scanner_rejects_each_invalid_pcie_width_input() {
        let root = std::env::temp_dir().join(format!(
            "llmfit-test-amd-pcie-width-cases-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir(&root).unwrap();

        let cases = [
            ("valid", Some("4"), Some("16"), true),
            ("malformed-current", Some("not-a-number"), Some("16"), false),
            ("malformed-max", Some("4"), Some("not-a-number"), false),
            ("zero-current", Some("0"), Some("16"), false),
            ("zero-max", Some("4"), Some("0"), false),
            ("missing-current", None, Some("16"), false),
            ("missing-max", Some("4"), None, false),
            ("overflow-current", Some("256"), Some("16"), false),
            ("overflow-max", Some("4"), Some("256"), false),
        ];

        let mut observed = Vec::new();
        for (case_name, current, max, _) in cases {
            let device = root.join(case_name).join("card0/device");
            std::fs::create_dir_all(&device).unwrap();
            std::fs::write(device.join("vendor"), "0x1002").unwrap();
            std::fs::write(device.join("mem_info_vram_total"), "17179869184").unwrap();
            if let Some(value) = current {
                std::fs::write(device.join("current_link_width"), value).unwrap();
            }
            if let Some(value) = max {
                std::fs::write(device.join("max_link_width"), value).unwrap();
            }

            let case_root = root.join(case_name);
            let gpus = SystemSpecs::detect_amd_gpu_sysfs_info_from_root(&case_root, |_, _| {
                Some("AMD Radeon RX 7900 XT".to_string())
            });
            observed.push((
                case_name,
                gpus.len(),
                gpus.into_iter()
                    .flat_map(|gpu| {
                        gpu.pcie_links
                            .into_iter()
                            .map(|link| (link.width, link.max_width))
                    })
                    .collect::<Vec<_>>(),
            ));
        }

        std::fs::remove_dir_all(&root).unwrap();

        for ((case_name, _, _, expected_valid), (observed_name, gpu_count, links)) in
            cases.into_iter().zip(observed)
        {
            assert_eq!(observed_name, case_name);
            assert_eq!(gpu_count, 1, "{case_name}");
            if expected_valid {
                assert_eq!(links, vec![(Some(4), Some(16))], "{case_name}");
            } else {
                assert!(links.is_empty(), "{case_name}: {links:?}");
            }
        }
    }

    // The AMD sysfs fallback must carry measured lane widths through card
    // scanning and same-model grouping. Width-only data must not invent PCIe
    // generations, and the existing doctor diagnostic must see the x4 link.
    #[test]
    fn amd_sysfs_fixture_preserves_complete_pcie_widths_and_warning() {
        let root = sysfs_fixture("amd-pcie-widths");
        let gpus = SystemSpecs::detect_amd_gpu_sysfs_info_from_root(&root, |card, _| match card {
            "card0" | "card1" => Some("AMD Radeon RX 7900 XT".to_string()),
            "card2" | "card3" => Some("AMD Radeon RX 7800 XT".to_string()),
            "card6" | "card7" => Some("AMD Radeon RX 7600 XT".to_string()),
            "card4" => Some("AMD Radeon Graphics".to_string()),
            _ => None,
        });

        assert_eq!(gpus.len(), 3, "iGPU and non-AMD cards must be filtered");
        let complete = gpus
            .iter()
            .find(|gpu| gpu.name == "AMD Radeon RX 7900 XT")
            .expect("complete AMD group");
        assert_eq!(complete.count, 2);
        let mut widths: Vec<_> = complete
            .pcie_links
            .iter()
            .map(|link| {
                (
                    link.width,
                    link.max_width,
                    link.generation,
                    link.max_generation,
                )
            })
            .collect();
        widths.sort_unstable();
        assert_eq!(
            widths,
            vec![
                (Some(4), Some(16), None, None),
                (Some(16), Some(16), None, None)
            ]
        );

        let serialized = serde_json::to_value(complete).expect("GPU serializes");
        let mut serialized_widths: Vec<_> = serialized["pcie_links"]
            .as_array()
            .expect("serialized PCIe links")
            .iter()
            .map(|link| (link["width"].as_u64(), link["max_width"].as_u64()))
            .collect();
        serialized_widths.sort_unstable();
        assert_eq!(
            serialized_widths,
            vec![(Some(4), Some(16)), (Some(16), Some(16))]
        );

        let specs = SystemSpecs {
            gpus,
            ..make_specs_no_gpu()
        };
        let warnings = specs.narrowed_pcie_warnings();
        assert_eq!(
            warnings,
            vec![
                "AMD Radeon RX 7900 XT reports PCIe x4; the card supports x16. \
                 AMD links can drop at idle; re-check under load before drawing conclusions about slot wiring."
            ]
        );
    }

    #[test]
    fn narrowed_pcie_warnings_keep_non_amd_vulkan_wording() {
        let specs = SystemSpecs {
            gpus: vec![GpuInfo {
                name: "Intel Arc A770".to_string(),
                vram_gb: Some(16.0),
                backend: GpuBackend::Vulkan,
                count: 1,
                unified_memory: false,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: vec![PcieLink {
                    index: None,
                    generation: Some(4),
                    width: Some(8),
                    max_generation: Some(4),
                    max_width: Some(16),
                }],
            }],
            ..make_specs_no_gpu()
        };

        assert_eq!(
            specs.narrowed_pcie_warnings(),
            vec![
                "Intel Arc A770 runs at PCIe x8; the card supports x16. \
                 Expected in laptops, eGPU enclosures and slots wired for fewer lanes."
            ]
        );
    }

    // A same-model group is complete only when every card has valid widths.
    // Missing, malformed and zero sysfs fields must leave the group without a
    // topology instead of fabricating a complete link list from one card.
    #[test]
    fn amd_sysfs_fixture_rejects_partial_malformed_and_zero_width_groups() {
        let root = sysfs_fixture("amd-pcie-widths");
        let gpus = SystemSpecs::detect_amd_gpu_sysfs_info_from_root(&root, |card, _| match card {
            "card0" | "card1" => Some("AMD Radeon RX 7900 XT".to_string()),
            "card2" | "card3" => Some("AMD Radeon RX 7800 XT".to_string()),
            "card6" | "card7" => Some("AMD Radeon RX 7600 XT".to_string()),
            "card4" => Some("AMD Radeon Graphics".to_string()),
            _ => None,
        });

        let partial = gpus
            .iter()
            .find(|gpu| gpu.name == "AMD Radeon RX 7800 XT")
            .expect("partial AMD group");
        assert_eq!(partial.count, 2);
        assert!(partial.pcie_links.is_empty());

        let missing = gpus
            .iter()
            .find(|gpu| gpu.name == "AMD Radeon RX 7600 XT")
            .expect("missing-width AMD group");
        assert_eq!(missing.count, 2);
        assert!(missing.pcie_links.is_empty());
    }

    /// A fresh directory for a sysfs tree built at test time. PCI names
    /// contain `:`, which Windows does not allow in file names, so these trees
    /// can't be committed fixtures.
    #[cfg(unix)]
    fn pcie_tree_root(test: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!(
            "llmfit-test-{test}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    /// Sysfs directory names from the root bus down to the GPU, each with its
    /// `(current_link_width, max_link_width)` when it has one.
    #[cfg(unix)]
    type PcieTreePath<'a> = [(&'a str, Option<(&'a str, &'a str)>)];

    /// Lay out `devices/<path...>` the way sysfs does, with each device's
    /// `(current_link_width, max_link_width)`, and return the last device.
    #[cfg(unix)]
    fn pcie_tree_devices(root: &std::path::Path, path: &PcieTreePath<'_>) -> std::path::PathBuf {
        let mut dir = root.join("devices");
        for (name, widths) in path {
            dir = dir.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            if let Some((current, max)) = widths {
                std::fs::write(dir.join("current_link_width"), current).unwrap();
                std::fs::write(dir.join("max_link_width"), max).unwrap();
            }
        }
        dir
    }

    /// Lay out one AMD card the way sysfs does: the devices of `path`, the GPU
    /// last, and `drm/<card>/device` as a symlink to the GPU.
    #[cfg(unix)]
    fn pcie_tree_card(root: &std::path::Path, card: &str, path: &PcieTreePath<'_>) {
        let dir = pcie_tree_devices(root, path);
        std::fs::write(dir.join("vendor"), "0x1002").unwrap();
        std::fs::write(dir.join("mem_info_vram_total"), "25753026560").unwrap();
        let card_dir = root.join("drm").join(card);
        std::fs::create_dir_all(&card_dir).unwrap();
        std::os::unix::fs::symlink(&dir, card_dir.join("device")).unwrap();
    }

    /// The (width, max width) pairs of every card, sorted.
    #[cfg(unix)]
    fn pcie_widths(gpus: &[GpuInfo]) -> Vec<(Option<u8>, Option<u8>)> {
        let mut widths: Vec<_> = gpus
            .iter()
            .flat_map(|gpu| gpu.pcie_links.iter().map(|l| (l.width, l.max_width)))
            .collect();
        widths.sort_unstable();
        widths
    }

    // Four Navi 31 cards behind their on-card switch (root port, upstream
    // port, downstream port, GPU) in slots wired x4, x16, x16 and x8. The GPU
    // reads 16/16 on every card; the slot link is on the upstream port.
    #[cfg(unix)]
    #[test]
    fn amd_sysfs_reads_slot_link_above_on_card_switch() {
        let root = pcie_tree_root("amd-pcie-on-card-switch");
        let full = Some(("16", "16"));
        // (card, root bus, root port, lanes wired to the slot, card's first bus)
        for (card, bus, root_port, slot, base) in [
            ("card0", "pci0000:00", "0000:00:1b.4", "4", 0x02),
            ("card1", "pci0000:16", "0000:16:00.0", "16", 0x17),
            ("card2", "pci0000:64", "0000:64:00.0", "16", 0x65),
            ("card3", "pci0000:b2", "0000:b2:00.0", "8", 0xb3),
        ] {
            let upstream = format!("0000:{base:02x}:00.0");
            let downstream = format!("0000:{:02x}:00.0", base + 1);
            let gpu = format!("0000:{:02x}:00.0", base + 2);
            pcie_tree_card(
                &root,
                card,
                &[
                    (bus, None),
                    (root_port, Some((slot, slot))),
                    (upstream.as_str(), Some((slot, "16"))),
                    (downstream.as_str(), full),
                    (gpu.as_str(), full),
                ],
            );
        }

        let gpus = SystemSpecs::detect_amd_gpu_sysfs_info_from_root(&root.join("drm"), |_, _| {
            Some("AMD Radeon RX 7900 XTX".to_string())
        });
        std::fs::remove_dir_all(&root).unwrap();

        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].count, 4);
        assert_eq!(
            pcie_widths(&gpus),
            vec![
                (Some(4), Some(16)),
                (Some(8), Some(16)),
                (Some(16), Some(16)),
                (Some(16), Some(16)),
            ]
        );
    }

    // `llmfit doctor` prints `narrowed_pcie_warnings`. A card behind an
    // on-card switch in a slot wired x4 used to read x16 of x16 from the GPU
    // and gave no warning.
    #[cfg(unix)]
    #[test]
    fn doctor_warns_on_narrowed_slot_behind_on_card_switch() {
        let root = pcie_tree_root("amd-pcie-doctor-warning");
        pcie_tree_card(
            &root,
            "card0",
            &[
                ("pci0000:00", None),
                ("0000:00:1b.4", Some(("4", "4"))),
                ("0000:02:00.0", Some(("4", "16"))),
                ("0000:03:00.0", Some(("16", "16"))),
                ("0000:04:00.0", Some(("16", "16"))),
            ],
        );

        let gpus = SystemSpecs::detect_amd_gpu_sysfs_info_from_root(&root.join("drm"), |_, _| {
            Some("AMD Radeon RX 7900 XTX".to_string())
        });
        std::fs::remove_dir_all(&root).unwrap();

        let specs = SystemSpecs {
            gpus,
            ..make_specs_no_gpu()
        };
        assert_eq!(
            specs.narrowed_pcie_warnings(),
            vec![
                "AMD Radeon RX 7900 XTX reports PCIe x4; the card supports x16. \
                 AMD links can drop at idle; re-check under load before drawing conclusions about slot wiring."
            ]
        );
    }

    // Without an on-card switch the GPU is the device below the root port and
    // its own link is the slot link; the root port's widths are not used.
    // When the device below the root port can't be found or has no readable
    // widths, the GPU's own files are read as before.
    #[cfg(unix)]
    #[test]
    fn amd_sysfs_reads_gpu_link_without_switch_and_falls_back_to_it() {
        let gpu = Some(("8", "16"));
        let cases: [(&str, &PcieTreePath<'_>); 5] = [
            (
                "no-switch",
                &[
                    ("pci0000:00", None),
                    ("0000:00:01.1", Some(("8", "8"))),
                    ("0000:01:00.0", gpu),
                ],
            ),
            (
                "on-root-bus",
                &[("pci0000:00", None), ("0000:00:02.0", gpu)],
            ),
            (
                "below-root-port-without-widths",
                &[
                    ("pci0000:00", None),
                    ("0000:00:01.1", Some(("16", "16"))),
                    ("0000:01:00.0", None),
                    ("0000:02:00.0", Some(("16", "16"))),
                    ("0000:03:00.0", gpu),
                ],
            ),
            (
                "non-pci-directory-on-path",
                &[
                    ("pci0000:00", None),
                    ("0000:00:01.1", Some(("16", "16"))),
                    ("bridge", Some(("16", "16"))),
                    ("0000:03:00.0", gpu),
                ],
            ),
            ("no-root-bus", &[("platform", None), ("0000:03:00.0", gpu)]),
        ];

        let root = pcie_tree_root("amd-pcie-fallback");
        let mut observed = Vec::new();
        for (case, path) in cases {
            let case_root = root.join(case);
            pcie_tree_card(&case_root, "card0", path);
            let gpus =
                SystemSpecs::detect_amd_gpu_sysfs_info_from_root(&case_root.join("drm"), |_, _| {
                    Some("AMD Radeon RX 6600".to_string())
                });
            observed.push((case, pcie_widths(&gpus)));
        }
        std::fs::remove_dir_all(&root).unwrap();

        for (case, widths) in observed {
            assert_eq!(widths, vec![(Some(8), Some(16))], "{case}");
        }
    }

    // An Arc card is root port, then the card's upstream port, a downstream
    // port and the GPU. The GPU and the downstream port report Gen1 x1; only
    // the upstream port shows the slot link (Intel support article
    // 000094587). `lspci -nnD` addresses resolve through
    // `bus/pci/devices/<addr>` symlinks, as in sysfs. The integrated GPU gets
    // no link, and neither does a card whose address can't be resolved.
    #[cfg(unix)]
    #[test]
    fn intel_arc_reads_slot_link_above_on_card_switch() {
        let root = pcie_tree_root("intel-pcie-arc");
        let x1 = Some(("1", "1"));
        for (bus, root_port, slot, base) in [
            ("pci0000:00", "0000:00:01.0", "16", 0x01),
            ("pci0000:00", "0000:00:1c.4", "4", 0x05),
        ] {
            let upstream = format!("0000:{base:02x}:00.0");
            let downstream = format!("0000:{:02x}:01.0", base + 1);
            let gpu = format!("0000:{:02x}:00.0", base + 2);
            let dir = pcie_tree_devices(
                &root,
                &[
                    (bus, None),
                    (root_port, Some((slot, slot))),
                    (upstream.as_str(), Some((slot, "16"))),
                    (downstream.as_str(), x1),
                    (gpu.as_str(), x1),
                ],
            );
            let link = root.join("bus/pci/devices").join(&gpu);
            std::fs::create_dir_all(link.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(&dir, link).unwrap();
        }
        // A card whose address doesn't resolve into a PCI tree: its own x1
        // files must not be taken as the slot link.
        let unresolved = root.join("bus/pci/devices/0000:0b:00.0");
        std::fs::create_dir_all(&unresolved).unwrap();
        std::fs::write(unresolved.join("current_link_width"), "1").unwrap();
        std::fs::write(unresolved.join("max_link_width"), "1").unwrap();

        let text = "\
0000:00:02.0 VGA compatible controller [0300]: Intel Corporation Alder Lake-P GT2 [Iris Xe Graphics] [8086:46a6] (rev 0c)
0000:03:00.0 VGA compatible controller [0300]: Intel Corporation DG2 [Arc A770] [8086:56a0] (rev 08)
0000:07:00.0 VGA compatible controller [0300]: Intel Corporation DG2 [Arc A750] [8086:56a1] (rev 08)
0000:0b:00.0 VGA compatible controller [0300]: Intel Corporation Battlemage G21 [Arc B580] [8086:e20b]";
        let devices = root.join("bus/pci/devices");
        let gpus = SystemSpecs::parse_intel_gpus_from_lspci(
            text,
            64.0,
            |_| Some(16.0),
            |addr| SystemSpecs::sysfs_slot_pcie_link(&devices.join(addr)),
        );
        std::fs::remove_dir_all(&root).unwrap();

        let links: Vec<_> = gpus
            .iter()
            .map(|gpu| {
                let widths: Vec<_> = gpu
                    .pcie_links
                    .iter()
                    .map(|l| (l.width, l.max_width))
                    .collect();
                (gpu.name.as_str(), widths)
            })
            .collect();
        assert_eq!(
            links,
            vec![
                (
                    "Intel Alder Lake-P GT2 [Iris Xe Graphics] (integrated)",
                    vec![]
                ),
                ("Intel Arc A770", vec![(Some(16), Some(16))]),
                ("Intel Arc A750", vec![(Some(4), Some(16))]),
                ("Intel Arc B580", vec![]),
            ]
        );

        let specs = SystemSpecs {
            gpus,
            ..make_specs_no_gpu()
        };
        assert_eq!(
            specs.narrowed_pcie_warnings(),
            vec![
                "Intel Arc A750 runs at PCIe x4; the card supports x16. \
                 Expected in laptops, eGPU enclosures and slots wired for fewer lanes."
            ]
        );
    }

    // The link lookup gets the discrete card's address, not the iGPU's, and
    // a card it has nothing for keeps an empty link list.
    #[test]
    fn intel_pcie_link_lookup_is_per_discrete_card() {
        let text = "\
0000:00:02.0 VGA compatible controller [0300]: Intel Corporation Alder Lake-P GT2 [Iris Xe Graphics] [8086:46a6] (rev 0c)
0000:03:00.0 VGA compatible controller [0300]: Intel Corporation Battlemage G21 [Arc Pro B70] [8086:e211]
0000:04:00.0 VGA compatible controller [0300]: Intel Corporation Battlemage G21 [Arc Pro B70] [8086:e211]";
        let asked = std::cell::RefCell::new(Vec::new());
        let gpus = SystemSpecs::parse_intel_gpus_from_lspci(
            text,
            64.0,
            |_| Some(24.0),
            |addr| {
                asked.borrow_mut().push(addr.to_string());
                (addr == "0000:03:00.0").then_some(PcieLink {
                    index: None,
                    generation: None,
                    width: Some(8),
                    max_generation: None,
                    max_width: Some(16),
                })
            },
        );

        assert_eq!(*asked.borrow(), vec!["0000:03:00.0", "0000:04:00.0"]);
        assert_eq!(gpus.len(), 3, "{gpus:?}");
        assert!(gpus[0].pcie_links.is_empty(), "iGPU has no link");
        assert_eq!(
            gpus[1]
                .pcie_links
                .iter()
                .map(|l| (l.width, l.max_width))
                .collect::<Vec<_>>(),
            vec![(Some(8), Some(16))]
        );
        assert!(gpus[2].pcie_links.is_empty());
    }

    #[test]
    fn sysfs_pci_names_are_recognised() {
        use super::{is_sysfs_pci_address, is_sysfs_pci_root_bus};

        for name in ["pci0000:00", "pci0000:b2", "pci10000:e0"] {
            assert!(is_sysfs_pci_root_bus(name), "{name}");
        }
        for name in [
            "pci0000",
            "pci000:00",
            "pci0000:0",
            "pcix0000:00",
            "0000:00",
            "pci0000:zz",
        ] {
            assert!(!is_sysfs_pci_root_bus(name), "{name}");
        }
        for name in ["0000:03:00.0", "0000:00:1b.4", "10000:e1:00.0"] {
            assert!(is_sysfs_pci_address(name), "{name}");
        }
        for name in [
            "0000:03:00",
            "000:03:00.0",
            "0000:3:00.0",
            "0000:03:00.10",
            "card0",
            "pci0000:00",
        ] {
            assert!(!is_sysfs_pci_address(name), "{name}");
        }
    }

    #[test]
    fn test_measured_ram_bandwidth_plausible_and_cached() {
        // May legitimately be None on a starved CI runner; when it measures,
        // the value must sit in the sanity band and be stable across calls.
        if let Some(bw) = super::measured_ram_bandwidth_gbps() {
            assert!((2.0..=4000.0).contains(&bw), "implausible bandwidth: {bw}");
            assert_eq!(super::measured_ram_bandwidth_gbps(), Some(bw));
        }
    }

    #[test]
    fn test_parse_nvidia_smi_does_not_sum_multi_gpu_vram() {
        let text = include_str!("../tests/fixtures/hardware/nvidia/standard-identical.csv");
        let gpus = SystemSpecs::parse_nvidia_smi_list(text);

        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].count, 2);
        let vram = gpus[0]
            .vram_gb
            .expect("VRAM should be parsed for RTX 4090 entries");
        // 24564 MiB ~= 23.99 GiB; must stay single-card VRAM, not 2x summed.
        assert!(vram > 23.0 && vram < 25.0, "unexpected VRAM value: {vram}");
    }

    #[test]
    fn test_parse_nvidia_smi_keeps_distinct_models() {
        let text = include_str!("../tests/fixtures/hardware/nvidia/standard-distinct.csv");
        let gpus = SystemSpecs::parse_nvidia_smi_list(text);

        assert_eq!(gpus.len(), 2);
        assert!(gpus.iter().any(|g| g.name.contains("4090") && g.count == 1));
        assert!(gpus.iter().any(|g| g.name.contains("4080") && g.count == 1));
    }

    #[test]
    fn test_parse_nvidia_smi_gb10_gets_vram_estimate() {
        // DGX Spark reports GB10 with 0 VRAM from nvidia-smi
        let text = "0, NVIDIA GB10\n";
        let gpus = SystemSpecs::parse_nvidia_smi_list(text);

        assert_eq!(gpus.len(), 1);
        assert!(gpus[0].name.contains("GB10"));
        // estimate_vram_from_name should kick in and return 128GB
        let vram = gpus[0].vram_gb.expect("GB10 should have estimated VRAM");
        assert!(vram > 100.0, "GB10 VRAM should be ~128GB, got {vram}");
    }

    #[test]
    fn test_estimate_vram_gb10() {
        assert_eq!(super::estimate_vram_from_name("NVIDIA GB10"), 128.0);
        assert_eq!(super::estimate_vram_from_name("NVIDIA GB20"), 128.0);
    }

    #[test]
    fn test_estimate_vram_rtx_professional() {
        assert_eq!(super::estimate_vram_from_name("NVIDIA RTX A6000"), 48.0);
        assert_eq!(super::estimate_vram_from_name("NVIDIA RTX A5500"), 24.0);
        assert_eq!(super::estimate_vram_from_name("NVIDIA RTX A5000"), 24.0);
        assert_eq!(super::estimate_vram_from_name("NVIDIA RTX A4500"), 20.0);
        assert_eq!(super::estimate_vram_from_name("NVIDIA RTX A4000"), 16.0);
        assert_eq!(super::estimate_vram_from_name("NVIDIA RTX A2000"), 12.0);
    }

    #[test]
    fn test_parse_extended_discrete_gpu_not_unified() {
        // Discrete GPU: addressing_mode is "None", VRAM is reported normally
        let text = "None, 24564, NVIDIA GeForce RTX 4090\n";
        let gpus = SystemSpecs::parse_nvidia_smi_extended(text);

        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
        assert!(
            !gpus[0].unified_memory,
            "discrete GPU should not be unified"
        );
        let vram = gpus[0].vram_gb.expect("VRAM should be present");
        assert!(vram > 23.0 && vram < 25.0, "unexpected VRAM: {vram}");
    }

    #[test]
    fn test_parse_extended_tegra_unified_memory() {
        let text = include_str!("../tests/fixtures/hardware/nvidia/extended-unified.csv");
        let gpus = SystemSpecs::parse_nvidia_smi_extended(text);

        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "NVIDIA Thor");
        assert!(gpus[0].unified_memory, "ATS should set unified_memory=true");
        // VRAM comes from /proc/meminfo; if unavailable, it's None
        // (on Linux test machines it will be Some, on macOS CI it will be None)
    }

    #[test]
    fn test_parse_nvidia_smi_single_and_empty_fixtures() {
        let single = include_str!("../tests/fixtures/hardware/nvidia/standard-single.csv");
        let gpus = SystemSpecs::parse_nvidia_smi_list(single);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(gpus[0].count, 1);
        assert_eq!(gpus[0].backend, super::GpuBackend::Cuda);
        assert!(!gpus[0].unified_memory);

        let empty = include_str!("../tests/fixtures/hardware/nvidia/empty.txt");
        assert!(SystemSpecs::parse_nvidia_smi_list(empty).is_empty());
        assert!(SystemSpecs::parse_nvidia_smi_extended(empty).is_empty());
    }

    #[test]
    fn test_parse_extended_jetson_orin_unified_memory() {
        // Jetson Orin: addressing_mode is "N/A" (legacy nvgpu/gk20a stack, not
        // ATS), and memory.total is also "N/A" since nvidia-smi can't query
        // dedicated VRAM for the on-chip GPU.
        let text = "N/A, [N/A], Orin (nvgpu)\n";
        let gpus = SystemSpecs::parse_nvidia_smi_extended(text);

        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "Orin (nvgpu)");
        assert!(
            super::is_nvidia_unified_memory_gpu(&gpus[0].name),
            "\"(nvgpu)\" name should be recognized as unified memory"
        );
    }

    #[test]
    fn test_is_nvidia_unified_memory_gpu_jetson_names() {
        assert!(super::is_nvidia_unified_memory_gpu("Orin (nvgpu)"));
        assert!(super::is_nvidia_unified_memory_gpu("Xavier (nvgpu)"));
        assert!(!super::is_nvidia_unified_memory_gpu(
            "NVIDIA GeForce RTX 4090"
        ));
    }

    #[test]
    fn test_parse_extended_multi_gpu_discrete() {
        // Two discrete GPUs, no unified memory
        let text = "None, 24564, NVIDIA GeForce RTX 4090\nNone, 24564, NVIDIA GeForce RTX 4090\n";
        let gpus = SystemSpecs::parse_nvidia_smi_extended(text);

        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].count, 2);
        assert!(!gpus[0].unified_memory);
    }

    #[test]
    fn test_gpu_bandwidth_known_gpus() {
        // Spot-check a few well-known GPUs
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA GeForce RTX 4090"),
            Some(1008.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA GeForce RTX 3060"),
            Some(360.0)
        );
        assert_eq!(super::gpu_memory_bandwidth_gbps("Tesla T4"), Some(320.0));
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA H100 SXM"),
            Some(3350.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA A100"),
            Some(1555.0)
        );
    }

    #[test]
    fn test_gpu_bandwidth_apple_silicon() {
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("Apple M1 Max"),
            Some(400.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("Apple M4 Pro"),
            Some(273.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("Apple M5 Max"),
            Some(614.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("Apple M5 Pro"),
            Some(307.0)
        );
        assert_eq!(super::gpu_memory_bandwidth_gbps("Apple M5"), Some(153.6));
    }

    #[test]
    fn test_gpu_bandwidth_unknown_returns_none() {
        assert_eq!(super::gpu_memory_bandwidth_gbps("Some Random GPU"), None);
        assert_eq!(super::gpu_memory_bandwidth_gbps(""), None);
    }

    #[test]
    fn test_gpu_bandwidth_amd() {
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("AMD Radeon RX 7900 XTX"),
            Some(960.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("AMD Instinct MI300X"),
            Some(5300.0)
        );
    }

    #[test]
    fn test_parse_cpu_name_from_cpuinfo_prefers_model_name() {
        let cpuinfo = "\
processor   : 0
model name  : Qualcomm Kryo 680
Hardware    : Qualcomm Technologies, Inc SM8350
";
        assert_eq!(
            SystemSpecs::parse_cpu_name_from_cpuinfo(cpuinfo),
            Some("Qualcomm Kryo 680".to_string())
        );
    }

    #[test]
    fn test_parse_cpu_name_from_cpuinfo_uses_hardware_fallback() {
        let cpuinfo = "\
processor   : 0
Hardware    : Qualcomm Technologies, Inc SM8650
";
        assert_eq!(
            SystemSpecs::parse_cpu_name_from_cpuinfo(cpuinfo),
            Some("Qualcomm Technologies, Inc SM8650".to_string())
        );
    }

    // arm64 and RISC-V kernels print no "model name" or "Hardware" line, only
    // the core index under "processor".
    #[test]
    fn test_parse_cpu_name_from_cpuinfo_skips_core_index() {
        let arm64 = "\
processor\t: 0
BogoMIPS\t: 38.40
CPU implementer\t: 0x51
CPU architecture: 8
CPU variant\t: 0x2
CPU part\t: 0x001
CPU revision\t: 1
";
        assert_eq!(SystemSpecs::parse_cpu_name_from_cpuinfo(arm64), None);

        // Boards with a device tree may add their name at the end.
        let board = format!("{arm64}\nModel\t\t: Raspberry Pi 5 Model B Rev 1.0\n");
        assert_eq!(
            SystemSpecs::parse_cpu_name_from_cpuinfo(&board),
            Some("Raspberry Pi 5 Model B Rev 1.0".to_string())
        );

        // 32-bit ARM kernels before 3.8 put the name under "Processor".
        let old_arm = "\
Processor\t: ARMv7 Processor rev 2 (v7l)
processor\t: 0
";
        assert_eq!(
            SystemSpecs::parse_cpu_name_from_cpuinfo(old_arm),
            Some("ARMv7 Processor rev 2 (v7l)".to_string())
        );
    }

    #[test]
    fn test_parse_vulkan_device_names_from_summary_output() {
        let text = "\
GPU0:
deviceName         = Adreno (TM) 740
GPU1:
deviceName         = llvmpipe (LLVM 17.0.0, 256 bits)
";
        let names = SystemSpecs::parse_vulkan_device_names(text);
        assert_eq!(
            names,
            vec![
                "Adreno (TM) 740".to_string(),
                "llvmpipe (LLVM 17.0.0, 256 bits)".to_string()
            ]
        );
    }

    #[test]
    fn test_parse_vulkan_device_names_from_gpu_id_lines() {
        let text = "\
GPU id = 0 (Adreno (TM) 740)
GPU id = 1 (NVIDIA GeForce RTX 4090)
";
        let names = SystemSpecs::parse_vulkan_device_names(text);
        assert_eq!(
            names,
            vec![
                "Adreno (TM) 740".to_string(),
                "NVIDIA GeForce RTX 4090".to_string()
            ]
        );
    }

    #[test]
    fn test_parse_vulkan_gpus_filters_basic_render_driver_from_summary() {
        // Windows ARM report in #301: Microsoft Basic Render Driver is a CPU
        // renderer, and the Direct3D12 Adreno entry is Mesa's Dozen wrapper
        // around the native Adreno listed in GPU0.
        let text = "\
GPU0:
    deviceType = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
    deviceName = Qualcomm(R) Adreno(TM) X1-85 GPU
GPU1:
    deviceType = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
    deviceName = Microsoft Direct3D12 (Qualcomm(R) Adreno(TM) X1-85 GPU)
GPU2:
    deviceType = PHYSICAL_DEVICE_TYPE_CPU
    deviceName = Microsoft Direct3D12 (Microsoft Basic Render Driver)
";
        let gpus = SystemSpecs::parse_vulkan_gpus(text);
        let names_and_counts: Vec<_> = gpus
            .iter()
            .map(|gpu| (gpu.name.as_str(), gpu.count))
            .collect();
        assert_eq!(
            names_and_counts,
            vec![("Qualcomm(R) Adreno(TM) X1-85 GPU", 1)]
        );
    }

    #[test]
    fn test_parse_vulkan_gpus_keeps_dozen_only_gpu() {
        // With no native driver, the Dozen wrapper is the only entry for the GPU.
        let text = "\
GPU0:
    deviceType = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
    deviceName = Microsoft Direct3D12 (Qualcomm(R) Adreno(TM) X1-85 GPU)
";
        let gpus = SystemSpecs::parse_vulkan_gpus(text);
        assert_eq!(gpus.len(), 1);
        assert_eq!(
            gpus[0].name,
            "Microsoft Direct3D12 (Qualcomm(R) Adreno(TM) X1-85 GPU)"
        );
        assert_eq!(gpus[0].count, 1);
    }

    #[test]
    fn test_parse_vulkan_gpus_filters_basic_render_driver_from_gpu_id_lines() {
        let software_only = "GPU id = 0 (Microsoft Direct3D12 (Microsoft Basic Render Driver))";
        assert!(SystemSpecs::parse_vulkan_gpus(software_only).is_empty());

        let text = "\
GPU id = 0 (Microsoft Direct3D12 (Microsoft Basic Render Driver))
GPU id = 1 (Microsoft Direct3D12 (Qualcomm(R) Adreno(TM) X1-85 GPU))
";
        let gpus = SystemSpecs::parse_vulkan_gpus(text);
        assert_eq!(gpus.len(), 1);
        assert_eq!(
            gpus[0].name,
            "Microsoft Direct3D12 (Qualcomm(R) Adreno(TM) X1-85 GPU)"
        );
        assert_eq!(gpus[0].count, 1);
    }

    #[test]
    fn test_is_software_vulkan_device() {
        assert!(SystemSpecs::is_software_vulkan_device(
            "llvmpipe (LLVM 17.0.0, 256 bits)"
        ));
        assert!(SystemSpecs::is_software_vulkan_device("SwiftShader Device"));
        assert!(!SystemSpecs::is_software_vulkan_device("Adreno (TM) 740"));
        // CPU compute devices exposed by Mesa/RADV must be filtered out
        assert!(SystemSpecs::is_software_vulkan_device(
            "AMD Ryzen 7 9800X3D 8-Core Processor (RADV RAPHAEL_MENDOCINO)"
        ));
        assert!(SystemSpecs::is_software_vulkan_device(
            "AMD Ryzen 5 7600X 6-Core Processor (RADV RAPHAEL)"
        ));
        // Real discrete GPUs must still pass through
        assert!(!SystemSpecs::is_software_vulkan_device(
            "AMD Radeon RX 7900 XTX (RADV NAVI31)"
        ));
    }

    #[test]
    fn test_is_same_gpu_name_uses_normalized_exact_match() {
        assert!(SystemSpecs::is_same_gpu_name(
            "NVIDIA-GeForce RTX 4090",
            "nvidia geforce rtx 4090"
        ));
        assert!(!SystemSpecs::is_same_gpu_name("RTX", "RTX 4090"));
    }

    #[test]
    fn test_is_same_gpu_name_amd_rocm_vs_vulkan_radv() {
        // ROCm reports a family name listing multiple variants; RADV reports the
        // specific model with a driver codename.  They should be treated as the
        // same physical GPU.
        assert!(SystemSpecs::is_same_gpu_name(
            "Radeon RX 7700S/7600/7600S/7600M XT/PRO W7600",
            "AMD Radeon RX 7600 XT (RADV NAVI33)"
        ));
        // A 7700 XT via RADV should also match the same ROCm family name.
        assert!(SystemSpecs::is_same_gpu_name(
            "Radeon RX 7700S/7600/7600S/7600M XT/PRO W7600",
            "AMD Radeon RX 7700 XT (RADV NAVI33)"
        ));
        // Non-AMD GPUs must not be affected.
        assert!(!SystemSpecs::is_same_gpu_name(
            "NVIDIA GeForce RTX 3060",
            "AMD Radeon RX 6600"
        ));
        // Different AMD model numbers must not match.
        assert!(!SystemSpecs::is_same_gpu_name(
            "AMD Radeon RX 6600",
            "AMD Radeon RX 7900 XTX (RADV NAVI31)"
        ));
    }

    // Issue #1471: libdrm has no marketing name for the Ryzen AI 9 HX 470's
    // iGPU, so RADV lists the lspci "Radeon 880M / 890M" without a model
    // number and `llmfit doctor` counted two GPUs on a one-GPU machine.
    #[test]
    fn test_amd_igpu_is_not_counted_again_under_its_radv_name() {
        let lspci = |name: &str| GpuInfo {
            name: name.to_string(),
            vram_gb: Some(0.5),
            backend: GpuBackend::Vulkan,
            count: 1,
            unified_memory: false,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        };
        let vulkan = "GPU0:\n\tdeviceName         = AMD Radeon Graphics (RADV GFX1150)\n\
                      GPU1:\n\tdeviceName         = llvmpipe (LLVM 19.1.7, 256 bits)\n";
        let gpus = SystemSpecs::merge_gpu_sources(
            vec![lspci("Radeon 880M / 890M")],
            SystemSpecs::parse_vulkan_gpus(vulkan),
        );
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert_eq!(gpus[0].name, "Radeon 880M / 890M");
        assert_eq!(gpus[0].vram_gb, Some(0.5));

        // The nameless device is a card of its own when its chip is a discrete
        // one, or when the entry already listed is a discrete card.
        for (listed, radv) in [
            ("Radeon 880M / 890M", "AMD Radeon Graphics (RADV NAVI48)"),
            ("Radeon 880M / 890M", "AMD Radeon Graphics (RADV GFX1200)"),
            ("Radeon 880M / 890M", "AMD Radeon Graphics (RADV GFX1201)"),
            ("Radeon RX 7600", "AMD Radeon Graphics (RADV GFX1150)"),
        ] {
            let vulkan = format!("GPU0:\n\tdeviceName = {radv}\n");
            let gpus = SystemSpecs::merge_gpu_sources(
                vec![lspci(listed)],
                SystemSpecs::parse_vulkan_gpus(&vulkan),
            );
            assert_eq!(gpus.len(), 2, "{gpus:?}");
        }
    }

    #[test]
    fn test_extract_gpu_model_numbers() {
        assert_eq!(
            SystemSpecs::extract_gpu_model_numbers("radeon rx 7700s 7600 7600s 7600m xt pro w7600"),
            vec!["7700", "7600", "7600", "7600", "7600"]
        );
        assert_eq!(
            SystemSpecs::extract_gpu_model_numbers("amd radeon rx 7600 xt radv navi33"),
            vec!["7600"]
        );
        // Numbers shorter than 3 or longer than 5 digits are ignored.
        assert!(SystemSpecs::extract_gpu_model_numbers("rx 42 xt").is_empty());
    }

    #[test]
    fn test_normalize_gpu_name_for_dedupe() {
        assert_eq!(
            SystemSpecs::normalize_gpu_name_for_dedupe(" Adreno (TM) 740 "),
            "adreno tm 740"
        );
    }

    // ── GpuBackend::label ────────────────────────────────────────────

    #[test]
    fn test_gpu_backend_labels() {
        assert_eq!(super::GpuBackend::Cuda.label(), "CUDA");
        assert_eq!(super::GpuBackend::Metal.label(), "Metal");
        assert_eq!(super::GpuBackend::Rocm.label(), "ROCm");
        assert_eq!(super::GpuBackend::Vulkan.label(), "Vulkan");
        assert_eq!(super::GpuBackend::Sycl.label(), "SYCL");
        assert_eq!(super::GpuBackend::CpuArm.label(), "CPU (ARM)");
        assert_eq!(super::GpuBackend::CpuX86.label(), "CPU (x86)");
        assert_eq!(super::GpuBackend::Ascend.label(), "NPU (Ascend)");
        assert_eq!(super::GpuBackend::Hailo.label(), "NPU (Hailo)");
    }

    // ── Hailo NPU detection (issue #154) ────────────────────────────

    // The fixture holds three Hailo devices (1e60:45c4, a Hailo-10H;
    // 1e60:43a2, a Hailo-15L; and 1e60:9999, a made-up ID the name map
    // does not know) beside a Broadcom PCIe bridge (14e4:2712). Only the
    // Hailo-vendor entries are reported, the known IDs get their product
    // names, and the unknown one keeps a generic name with its ID so it
    // still reads as Hailo hardware.
    #[test]
    fn hailo_sysfs_scan_reports_only_hailo_devices() {
        let root = sysfs_fixture("hailo-pci");
        let npus = SystemSpecs::hailo_npus_from_sysfs(&root);

        assert_eq!(npus.len(), 3, "the 14e4 bridge must be skipped");

        let h10 = npus
            .iter()
            .find(|g| g.name == "Hailo-10H AI Processor")
            .expect("1e60:45c4 should be named after the Hailo-10H");
        assert_eq!(h10.backend, super::GpuBackend::Hailo);
        assert_eq!(h10.vram_gb, None, "sysfs exposes no memory size");
        assert!(!h10.unified_memory);
        assert_eq!(h10.count, 1);

        let h15 = npus
            .iter()
            .find(|g| g.name == "Hailo-15L AI Processor")
            .expect("1e60:43a2 should be named after the Hailo-15L");
        assert_eq!(h15.backend, super::GpuBackend::Hailo);
        assert_eq!(h15.vram_gb, None, "sysfs exposes no memory size");

        let unknown = npus
            .iter()
            .find(|g| g.name == "Hailo AI Processor (0x9999)")
            .expect("an unmapped Hailo ID keeps a generic name with the ID");
        assert_eq!(unknown.backend, super::GpuBackend::Hailo);
        assert_eq!(unknown.vram_gb, None);
    }

    #[test]
    fn hailo_sysfs_missing_directory_is_empty() {
        let root = std::env::temp_dir().join(format!(
            "llmfit-test-hailo-missing-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        assert!(SystemSpecs::hailo_npus_from_sysfs(&root).is_empty());
    }

    // The iGPU filter in `prefer_discrete_gpus` classifies by name, and a
    // Hailo NPU's name matches none of the integrated patterns. The filter
    // exempts Hailo entries by backend instead of counting them as the
    // discrete card that drops iGPUs (review on PR #1420), so an NPU-only
    // system keeps its accelerator while a real discrete card still
    // triggers the filter as before.
    #[test]
    fn hailo_entries_are_exempt_from_the_discrete_preference_decision() {
        use super::GpuBackend;
        let gpu = |name: &str, vram_gb: Option<f64>, backend| super::GpuInfo {
            name: name.to_string(),
            vram_gb,
            backend,
            count: 1,
            unified_memory: false,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        };

        // NPU-only system (issue #154): the Hailo entry survives untouched.
        let result = SystemSpecs::prefer_discrete_gpus(vec![gpu(
            "Hailo-10H AI Processor",
            None,
            GpuBackend::Hailo,
        )]);
        assert_eq!(result.len(), 1, "{result:?}");
        assert_eq!(result[0].backend, GpuBackend::Hailo);

        // The exemption removes only the Hailo entry's influence: a real
        // discrete card still drops the iGPU beside it.
        let result = SystemSpecs::prefer_discrete_gpus(vec![
            gpu("Intel(R) UHD Graphics 770", Some(2.0), GpuBackend::Vulkan),
            gpu("NVIDIA GeForce RTX 4090", Some(24.0), GpuBackend::Cuda),
            gpu("Hailo-8 AI Processor", None, GpuBackend::Hailo),
        ]);
        assert_eq!(result.len(), 2, "{result:?}");
        assert!(
            result.iter().all(|g| g.name != "Intel(R) UHD Graphics 770"),
            "the iGPU should still be dropped beside a real dGPU: {result:?}"
        );
    }

    // An Intel mini PC with a Hailo-8 M.2 card: the NPU must not count as
    // the discrete card that drops the iGPU, so the GPU stays first with
    // its memory unchanged and the Hailo entry stays in the list too
    // (review on PR #1420).
    #[test]
    fn test_prefer_discrete_gpus_keeps_intel_igpu_beside_hailo_npu() {
        use super::GpuBackend;
        let gpu = |name: &str, vram_gb: Option<f64>, backend| super::GpuInfo {
            name: name.to_string(),
            vram_gb,
            backend,
            count: 1,
            unified_memory: false,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        };

        let result = SystemSpecs::prefer_discrete_gpus(vec![
            gpu("Intel(R) UHD Graphics 770", Some(2.0), GpuBackend::Vulkan),
            gpu("Hailo-8 AI Processor", None, GpuBackend::Hailo),
        ]);
        assert_eq!(result.len(), 2, "{result:?}");
        assert_eq!(result[0].name, "Intel(R) UHD Graphics 770");
        assert_eq!(
            result[0].vram_gb,
            Some(2.0),
            "the iGPU's memory must be unchanged"
        );
        assert_eq!(result[1].backend, GpuBackend::Hailo);
    }

    // A Ryzen AI MAX (Strix Halo) box with a Hailo M.2 card: the APU's
    // unified-memory entry classifies as integrated, so counting the NPU
    // as discrete would drop the whole pool and leave the machine scored
    // on the CPU. The GPU stays first with its memory unchanged.
    #[test]
    fn test_prefer_discrete_gpus_keeps_ryzen_ai_max_pool_beside_hailo_npu() {
        use super::GpuBackend;
        let result = SystemSpecs::prefer_discrete_gpus(vec![
            super::GpuInfo {
                name: "AMD Ryzen AI MAX+ 395 w/ Radeon 8060S (integrated)".to_string(),
                vram_gb: Some(96.0),
                backend: GpuBackend::Vulkan,
                count: 1,
                unified_memory: true,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            },
            super::GpuInfo {
                name: "Hailo-8 AI Processor".to_string(),
                vram_gb: None,
                backend: GpuBackend::Hailo,
                count: 1,
                unified_memory: false,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            },
        ]);
        assert_eq!(result.len(), 2, "{result:?}");
        assert!(result[0].unified_memory, "the APU stays first: {result:?}");
        assert_eq!(
            result[0].vram_gb,
            Some(96.0),
            "the unified pool must be unchanged"
        );
        assert_eq!(result[1].backend, GpuBackend::Hailo);
    }

    // ── parse_memory_size ────────────────────────────────────────────

    #[test]
    fn test_parse_memory_size_gb() {
        assert_eq!(super::parse_memory_size("32G"), Some(32.0));
        assert_eq!(super::parse_memory_size("32GB"), Some(32.0));
        assert_eq!(super::parse_memory_size("32GiB"), Some(32.0));
        assert_eq!(super::parse_memory_size("24g"), Some(24.0));
        assert_eq!(super::parse_memory_size("24gb"), Some(24.0));
    }

    #[test]
    fn test_parse_memory_size_mb() {
        let result = super::parse_memory_size("16384M").unwrap();
        assert!((result - 16.0).abs() < 0.01);
        let result = super::parse_memory_size("8192MB").unwrap();
        assert!((result - 8.0).abs() < 0.01);
    }

    #[test]
    fn test_parse_memory_size_tb() {
        let result = super::parse_memory_size("1T").unwrap();
        assert!((result - 1024.0).abs() < 0.01);
        let result = super::parse_memory_size("2TB").unwrap();
        assert!((result - 2048.0).abs() < 0.01);
    }

    #[test]
    fn test_parse_memory_size_bare_number() {
        assert_eq!(super::parse_memory_size("16"), Some(16.0));
    }

    #[test]
    fn test_parse_memory_size_whitespace() {
        assert_eq!(super::parse_memory_size("  32G  "), Some(32.0));
    }

    #[test]
    fn test_parse_memory_size_empty() {
        assert_eq!(super::parse_memory_size(""), None);
        assert_eq!(super::parse_memory_size("  "), None);
    }

    #[test]
    fn test_parse_memory_size_invalid_suffix() {
        assert_eq!(super::parse_memory_size("32X"), None);
        assert_eq!(super::parse_memory_size("32KB"), None);
    }

    #[test]
    fn test_parse_memory_size_fractional() {
        assert_eq!(super::parse_memory_size("16.5G"), Some(16.5));
    }

    // ── with_gpu_memory_override ─────────────────────────────────────

    fn make_specs_no_gpu() -> SystemSpecs {
        SystemSpecs {
            total_ram_gb: 32.0,
            available_ram_gb: 24.0,
            total_cpu_cores: 8,
            cpu_name: "Test CPU".to_string(),
            has_gpu: false,
            gpu_vram_gb: None,
            total_gpu_vram_gb: None,
            gpu_available_gb: None,
            gpu_name: None,
            gpu_count: 0,
            unified_memory: false,
            backend: super::GpuBackend::CpuX86,
            gpus: vec![],
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        }
    }

    fn make_specs_with_gpu() -> SystemSpecs {
        SystemSpecs {
            total_ram_gb: 32.0,
            available_ram_gb: 24.0,
            total_cpu_cores: 8,
            cpu_name: "Test CPU".to_string(),
            has_gpu: true,
            gpu_vram_gb: Some(8.0),
            total_gpu_vram_gb: Some(8.0),
            gpu_available_gb: None,
            gpu_name: Some("NVIDIA RTX 3070".to_string()),
            gpu_count: 1,
            unified_memory: false,
            backend: super::GpuBackend::Cuda,
            gpus: vec![super::GpuInfo {
                name: "NVIDIA RTX 3070".to_string(),
                vram_gb: Some(8.0),
                backend: super::GpuBackend::Cuda,
                count: 1,
                unified_memory: false,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            }],
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        }
    }

    #[test]
    fn test_gpu_override_creates_synthetic_gpu_when_none() {
        let specs = make_specs_no_gpu().with_gpu_memory_override(24.0);
        assert!(specs.has_gpu);
        assert_eq!(specs.gpu_vram_gb, Some(24.0));
        assert_eq!(specs.total_gpu_vram_gb, Some(24.0));
        assert_eq!(specs.gpu_count, 1);
        assert_eq!(specs.gpus.len(), 1);
        assert_eq!(specs.gpus[0].name, "User-specified GPU");
    }

    #[test]
    fn test_gpu_override_updates_existing_gpu() {
        let specs = make_specs_with_gpu().with_gpu_memory_override(24.0);
        assert_eq!(specs.gpu_vram_gb, Some(24.0));
        assert_eq!(specs.total_gpu_vram_gb, Some(24.0));
        assert_eq!(specs.gpus[0].vram_gb, Some(24.0));
        assert_eq!(specs.gpus[0].name, "NVIDIA RTX 3070");
    }

    #[test]
    fn test_gpu_override_multi_gpu_scales_total() {
        let mut specs = make_specs_with_gpu();
        specs.gpus[0].count = 2;
        let specs = specs.with_gpu_memory_override(24.0);
        assert_eq!(specs.gpu_vram_gb, Some(24.0));
        assert_eq!(specs.total_gpu_vram_gb, Some(48.0));
    }

    #[test]
    fn test_gpu_override_keeps_other_groups_in_the_fit_pool() {
        let mut specs = make_specs_with_gpu();
        specs.gpus[0].count = 2;
        specs.gpus[0].free_vram_gb = Some(8.0);
        specs.gpus.push(super::GpuInfo {
            count: 2,
            free_vram_gb: Some(3.0),
            ..nvidia_smi_gpu("NVIDIA RTX 2060", 6.0)
        });
        specs.gpu_count = 4;
        specs.total_gpu_vram_gb = Some(28.0);
        specs.gpu_available_gb = Some(11.0);

        let specs = specs.with_gpu_memory_override(12.0);
        assert_eq!(specs.gpus[1].vram_gb, Some(6.0));
        assert_eq!(specs.gpus[1].free_vram_gb, Some(3.0));
        assert_eq!(specs.gpu_available_gb, None);
        assert_eq!(specs.gpu_fit_pool_gb(), 36.0);
    }

    #[test]
    fn test_gpu_override_counts_a_unified_profile_once() {
        let specs = make_specs_with_gpu()
            .with_profile_discrete_gpus(16.0, 2, None)
            .with_profile_capacity(64.0, true)
            .with_gpu_memory_override(32.0);
        assert_eq!(specs.gpu_fit_pool_gb(), 32.0);
    }

    #[test]
    fn test_gpu_override_clears_gpu_available() {
        let mut specs = make_specs_with_gpu();
        specs.gpu_available_gb = Some(11.84);
        let specs = specs.with_gpu_memory_override(24.0);
        assert_eq!(specs.gpu_available_gb, None);
    }

    #[test]
    fn test_gpu_override_clears_detected_free_vram() {
        let mut specs = make_specs_with_gpu();
        specs.gpus[0].free_vram_gb = Some(7.62);
        specs.gpus[0].free_vram_per_card_gb = vec![7.62];
        let specs = specs.with_gpu_memory_override(4.0);
        assert_eq!(specs.gpus[0].free_vram_gb, None);
        assert!(specs.gpus[0].free_vram_per_card_gb.is_empty());
    }

    #[test]
    fn test_gpu_override_synthetic_gpu_clears_gpu_available() {
        let mut specs = make_specs_no_gpu();
        specs.gpu_available_gb = Some(11.84);
        let specs = specs.with_gpu_memory_override(24.0);
        assert_eq!(specs.gpu_available_gb, None);
    }

    // `--memory` on an Apple Silicon box running Asahi Linux (#1267) used to
    // label the synthetic GPU Metal, since that path keyed on aarch64 or an
    // "Apple" CPU name. Metal exists only on macOS.
    #[test]
    fn test_gpu_override_synthetic_gpu_is_metal_only_on_macos() {
        let mut specs = make_specs_no_gpu();
        specs.cpu_name = "Apple M1 Max".to_string();
        let specs = specs.with_gpu_memory_override(49.0);
        let is_metal = specs.backend == GpuBackend::Metal;
        assert_eq!(is_metal, cfg!(target_os = "macos"));
        assert_eq!(specs.gpus[0].backend, specs.backend);

        // An Intel Mac keeps the CUDA fallback it had before.
        let mut intel = make_specs_no_gpu();
        intel.cpu_name = "Intel(R) Core(TM) i9-9980HK CPU @ 2.40GHz".to_string();
        let is_metal = intel.with_gpu_memory_override(8.0).backend == GpuBackend::Metal;
        assert_eq!(
            is_metal,
            cfg!(all(target_os = "macos", target_arch = "aarch64"))
        );
    }

    fn assert_gb(actual: Option<f64>, expected: f64) {
        let actual = actual.expect("expected a capacity");
        assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
    }

    #[test]
    fn test_gpu_memory_percent_scales_detected_vram() {
        let mut specs = make_specs_with_gpu();
        specs.gpu_vram_gb = Some(12.0);
        specs.total_gpu_vram_gb = Some(12.0);
        specs.gpus[0].vram_gb = Some(12.0);
        let specs = specs.with_gpu_memory_percent(90.0);
        assert_gb(specs.gpu_vram_gb, 10.8);
        assert_gb(specs.total_gpu_vram_gb, 10.8);
        assert_gb(specs.gpus[0].vram_gb, 10.8);
        assert_eq!(specs.total_ram_gb, 32.0);
    }

    #[test]
    fn test_gpu_memory_percent_scales_every_card_in_a_mixed_rig() {
        let mut specs = make_specs_with_gpu();
        specs.gpus[0].count = 2;
        specs.gpus.push(super::GpuInfo {
            name: "NVIDIA RTX 3060".to_string(),
            vram_gb: Some(12.0),
            backend: super::GpuBackend::Cuda,
            count: 1,
            unified_memory: false,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        });
        specs.total_gpu_vram_gb = Some(28.0);
        let specs = specs.with_gpu_memory_percent(50.0);
        assert_gb(specs.gpus[0].vram_gb, 4.0);
        assert_gb(specs.gpus[1].vram_gb, 6.0);
        assert_gb(specs.total_gpu_vram_gb, 14.0);
    }

    #[test]
    fn test_gpu_memory_percent_caps_free_vram_at_reduced_capacity() {
        let mut specs = make_specs_with_gpu();
        specs.gpus[0].free_vram_gb = Some(7.5);
        specs.gpu_available_gb = Some(7.5);
        let busy = specs.clone().with_gpu_memory_percent(50.0);
        assert_gb(busy.gpus[0].free_vram_gb, 4.0);
        assert_gb(busy.gpu_available_gb, 4.0);
        assert_gb(Some(busy.gpu_fit_pool_gb()), 4.0);

        let idle = specs.with_gpu_memory_percent(95.0);
        assert_gb(idle.gpu_available_gb, 7.5);

        let mut uneven = make_specs_with_gpu();
        uneven.gpus[0].free_vram_gb = Some(8.0);
        let mut second = uneven.gpus[0].clone();
        second.free_vram_gb = Some(1.0);
        uneven.gpus.push(second);
        uneven.total_gpu_vram_gb = Some(16.0);
        uneven.gpu_available_gb = Some(9.0);
        let uneven = uneven.with_gpu_memory_percent(50.0);
        assert_gb(uneven.gpus[0].free_vram_gb, 4.0);
        assert_gb(uneven.gpus[1].free_vram_gb, 1.0);
        assert_gb(uneven.gpu_available_gb, 5.0);

        let mut grouped = make_specs_with_gpu();
        grouped.gpus[0].count = 2;
        grouped.gpus[0].free_vram_gb = Some(14.0);
        grouped.total_gpu_vram_gb = Some(16.0);
        grouped.gpu_available_gb = Some(14.0);
        let grouped = grouped.with_gpu_memory_percent(50.0);
        assert_gb(grouped.gpus[0].free_vram_gb, 8.0);
        assert_gb(grouped.gpu_available_gb, 8.0);

        let mut grouped_uneven = make_specs_with_gpu();
        grouped_uneven.gpus[0].count = 2;
        grouped_uneven.gpus[0].free_vram_gb = Some(8.0);
        grouped_uneven.gpus[0].free_vram_per_card_gb = vec![8.0, 0.0];
        grouped_uneven.total_gpu_vram_gb = Some(16.0);
        grouped_uneven.gpu_available_gb = Some(8.0);
        let grouped_uneven = grouped_uneven.with_gpu_memory_percent(50.0);
        assert_gb(grouped_uneven.gpus[0].free_vram_gb, 4.0);
        assert_gb(grouped_uneven.gpu_available_gb, 4.0);
    }

    #[test]
    fn test_ram_percent_scales_total_and_caps_available() {
        let specs = make_specs_with_gpu().with_ram_percent(75.0);
        assert_eq!(specs.total_ram_gb, 24.0);
        assert_eq!(specs.available_ram_gb, 24.0);
        let specs = make_specs_with_gpu().with_ram_percent(50.0);
        assert_eq!(specs.total_ram_gb, 16.0);
        assert_eq!(specs.available_ram_gb, 16.0);
        assert_gb(specs.total_gpu_vram_gb, 8.0);
    }

    #[test]
    fn test_ram_percent_on_unified_memory_caps_the_shared_pool() {
        let mut specs = make_specs_with_gpu();
        specs.unified_memory = true;
        specs.gpu_vram_gb = Some(32.0);
        specs.total_gpu_vram_gb = Some(32.0);
        specs.gpu_available_gb = Some(24.0);
        specs.gpus[0].vram_gb = Some(32.0);
        specs.gpus[0].unified_memory = true;
        let specs = specs.with_ram_percent(50.0);
        assert_eq!(specs.total_ram_gb, 16.0);
        assert_gb(specs.gpu_vram_gb, 16.0);
        assert_gb(specs.total_gpu_vram_gb, 16.0);
        assert_gb(specs.gpus[0].vram_gb, 16.0);
        assert_gb(specs.gpu_available_gb, 16.0);
    }

    #[test]
    fn test_gpu_memory_percent_on_unified_memory_leaves_ram() {
        let mut specs = make_specs_with_gpu();
        specs.unified_memory = true;
        specs.gpu_vram_gb = Some(32.0);
        specs.total_gpu_vram_gb = Some(32.0);
        specs.gpus[0].vram_gb = Some(32.0);
        specs.gpus[0].unified_memory = true;
        let specs = specs.with_gpu_memory_percent(80.0);
        assert_gb(specs.total_gpu_vram_gb, 25.6);
        assert_eq!(specs.total_ram_gb, 32.0);
        assert_eq!(specs.available_ram_gb, 24.0);
    }

    // ── format_unified_memory_line ───────────────────────────────────

    #[test]
    fn test_unified_line_shows_gpu_available_when_known() {
        let line = super::format_unified_memory_line("Apple M3", 16.0, Some(11.84), "Metal");
        assert_eq!(
            line,
            "Apple M3 (unified memory, 11.84 GB GPU-available of 16.00 GB shared, Metal)"
        );
    }

    #[test]
    fn test_unified_line_clamps_gpu_available_to_shared_pool() {
        // An iogpu.wired_limit_mb set above physical RAM passes through Metal
        // verbatim; the display must bound it by the shared pool.
        let line = super::format_unified_memory_line("Apple M3", 16.0, Some(976.56), "Metal");
        assert_eq!(
            line,
            "Apple M3 (unified memory, 16.00 GB GPU-available of 16.00 GB shared, Metal)"
        );
    }

    #[test]
    fn test_unified_line_falls_back_when_unknown() {
        let line = super::format_unified_memory_line("Apple M3", 16.0, None, "Metal");
        assert_eq!(line, "Apple M3 (unified memory, 16.00 GB shared, Metal)");
    }

    // ── is_amd_unified_memory_apu ────────────────────────────────────

    #[test]
    fn test_amd_unified_memory_apu_detection() {
        // Only Ryzen AI MAX / MAX+ have true unified memory
        assert!(super::is_amd_unified_memory_apu(
            "AMD Ryzen AI MAX+ 395 w/ Radeon 8060S"
        ));
        assert!(super::is_amd_unified_memory_apu("AMD Ryzen AI MAX 390"));
        // Regular Ryzen AI chips are NOT unified memory APUs
        assert!(!super::is_amd_unified_memory_apu(
            "AMD Ryzen AI 9 HX 370 w/ Radeon 890M"
        ));
        assert!(!super::is_amd_unified_memory_apu("AMD Ryzen AI 7 350"));
        assert!(!super::is_amd_unified_memory_apu("AMD Ryzen 9 7950X"));
        assert!(!super::is_amd_unified_memory_apu("Intel Core i9-14900K"));
    }

    // ── detect_windows_physical_total_ram_gb ─────────────────────────

    #[test]
    #[cfg(not(target_os = "windows"))]
    fn test_windows_physical_total_ram_returns_none_on_non_windows() {
        // On Linux/macOS the function must return None (it is Windows-only).
        assert!(super::detect_windows_physical_total_ram_gb().is_none());
    }

    // ── issue #810: BIOS UMA carveouts on non-MAX AMD APUs ───────────

    #[test]
    fn test_is_amd_apu_matches_igpu_brand_strings() {
        // Any Ryzen with an iGPU baked into the brand string qualifies.
        assert!(super::is_amd_apu(
            "AMD Ryzen 7 8845HS w/ Radeon 780M Graphics"
        ));
        assert!(super::is_amd_apu("AMD Ryzen AI 9 HX 370 w/ Radeon 890M"));
        assert!(super::is_amd_apu("AMD Ryzen AI MAX+ 395 w/ Radeon 8060S"));
        // Desktop parts without an iGPU carveout, and non-AMD, do not.
        assert!(!super::is_amd_apu("AMD Ryzen 9 7950X"));
        assert!(!super::is_amd_apu("Intel Core i9-14900K"));
        assert!(!super::is_amd_apu("Apple M3 Pro"));
    }

    #[test]
    fn test_ram_carveout_override_prefers_physical_on_real_gap() {
        // Fixture from issue #810: 32 GB installed, 8 GB UMA carveout,
        // sysinfo sees 23.82 GB. The physical figure must win.
        let got = super::apply_ram_carveout_override(23.824_016_571_044_922, 32.0);
        assert!((got - 32.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_ram_carveout_override_keeps_sysinfo_on_normal_overhead() {
        // ~0.3 GB firmware reservation is not a carveout; keep the OS view.
        let got = super::apply_ram_carveout_override(31.7, 32.0);
        assert!((got - 31.7).abs() < f64::EPSILON);
        // A physical read *below* the OS view (bad WMI data) must never win.
        let got = super::apply_ram_carveout_override(32.0, 16.0);
        assert!((got - 32.0).abs() < f64::EPSILON);
    }

    // ── issue #964: BIOS UMA carveouts on Linux (Strix Halo) ─────────

    // rocm-smi output from issue #964 (idahomst): Asus ProArt PX13, 128 GB,
    // "UMA Frame Buffer Size: 96GB" in BIOS. Some builds print the
    // low-power warning on stdout ahead of the table.
    const STRIX_HALO_ROCM_VRAM: &str = "\
============================ ROCm System Management Interface ============================
WARNING: AMD GPU device(s) is/are in a low-power state. Check power control/runtime_status

================================== Memory Usage (Bytes) ==================================
GPU[0]          : VRAM Total Memory (B): 103079215104
GPU[0]          : VRAM Total Used Memory (B): 933543936
==========================================================================================
================================== End of ROCm SMI Log ===================================
";
    const STRIX_HALO_ROCM_PRODUCT: &str = "\
============================ ROCm System Management Interface ============================
====================================== Product Info ======================================
GPU[0]          : Card Series:          AMD Radeon 8060S Graphics
GPU[0]          : Card Model:           0x1586
GPU[0]          : Card Vendor:          Advanced Micro Devices, Inc. [AMD/ATI]
GPU[0]          : Card SKU:             STRXLGEN
GPU[0]          : Subsystem ID:         0x1714
GPU[0]          : Device Rev:           0xc1
GPU[0]          : Node ID:              1
GPU[0]          : GUID:                 51717
GPU[0]          : GFX Version:          gfx1151
==========================================================================================
================================== End of ROCm SMI Log ===================================
";
    const STRIX_HALO_CPU: &str = "AMD RYZEN AI MAX+ 395 w/ Radeon 8060S";
    const STRIX_HALO_LEFTOVER_RAM_GB: f64 = 30.977_878_570_556_64;

    #[test]
    fn test_parse_rocm_smi_strix_halo_reports_carveout() {
        let gpus =
            SystemSpecs::parse_rocm_smi_output(STRIX_HALO_ROCM_VRAM, Some(STRIX_HALO_ROCM_PRODUCT));
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        // The gfx suffix is only ever added by the product parser, which is
        // how the doctor dump proves rocm-smi succeeded on that box.
        assert_eq!(gpus[0].name, "AMD Radeon 8060S Graphics (gfx1151)");
        let vram_gb = gpus[0].vram_gb.expect("vram");
        assert!((vram_gb - 96.0).abs() < 1e-9, "{vram_gb}");
    }

    // The doctor dump in #964 showed gpu_vram_gb = 30.98: the override took
    // the rocm-smi card above and replaced its 96 GB with the leftover
    // sysinfo RAM. With the carveout folded back into the RAM total, the
    // pool it substitutes is the installed ~128 GB.
    #[test]
    fn test_unified_apu_override_grades_against_installed_pool() {
        let mut gpus =
            SystemSpecs::parse_rocm_smi_output(STRIX_HALO_ROCM_VRAM, Some(STRIX_HALO_ROCM_PRODUCT));
        let pool = STRIX_HALO_LEFTOVER_RAM_GB + 96.0;
        SystemSpecs::apply_amd_unified_apu_override(&mut gpus, STRIX_HALO_CPU, pool);
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert!(gpus[0].unified_memory);
        assert_eq!(gpus[0].vram_gb, Some(pool));
        assert!(
            pool > 126.0,
            "pool must be the installed total, not leftover RAM: {pool}"
        );
        assert_eq!(gpus[0].name, "AMD Radeon 8060S Graphics (gfx1151)");
    }

    #[test]
    fn test_unified_apu_override_synthesizes_and_renames() {
        // No probe found the iGPU: one is created from the CPU model.
        let mut gpus = Vec::new();
        SystemSpecs::apply_amd_unified_apu_override(&mut gpus, STRIX_HALO_CPU, 128.0);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, format!("{STRIX_HALO_CPU} (integrated)"));
        assert!(gpus[0].unified_memory);
        assert_eq!(gpus[0].vram_gb, Some(128.0));

        // A generic probe name ("N/A" from rocm-smi) is replaced by the APU
        // model, a specific one is kept.
        let mut gpus = vec![super::GpuInfo {
            name: "AMD GPU".to_string(),
            vram_gb: Some(0.5),
            backend: GpuBackend::Rocm,
            count: 1,
            unified_memory: false,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        }];
        SystemSpecs::apply_amd_unified_apu_override(&mut gpus, STRIX_HALO_CPU, 128.0);
        assert_eq!(gpus[0].name, format!("{STRIX_HALO_CPU} (integrated)"));
        assert_eq!(gpus[0].vram_gb, Some(128.0));

        // Not a Ryzen AI MAX: untouched.
        let mut gpus = Vec::new();
        SystemSpecs::apply_amd_unified_apu_override(
            &mut gpus,
            "AMD Ryzen 7 8845HS w/ Radeon 780M Graphics",
            32.0,
        );
        assert!(gpus.is_empty());
    }

    // -- Apple Silicon under Asahi Linux (#1267) -----------------------------

    // The `asahi` fixture is the DRM layout from the #1267 doctor report:
    // card1 bound to `asahi` (the GPU), card2 to `apple-drm` (the display
    // controller). Nothing else reports this GPU, so it is detected here as
    // a unified-memory Vulkan device sized to system RAM.
    #[test]
    fn asahi_drm_fixture_yields_unified_vulkan_gpu() {
        assert!(SystemSpecs::has_asahi_gpu(&sysfs_fixture("asahi")));

        let mut gpus = Vec::new();
        SystemSpecs::apply_asahi_unified_gpu(&mut gpus, 62.66);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "Apple Silicon GPU (Asahi)");
        assert_eq!(gpus[0].backend, GpuBackend::Vulkan);
        assert!(gpus[0].unified_memory);
        assert_eq!(gpus[0].vram_gb, Some(62.66));
        assert_eq!(gpus[0].count, 1);

        // It is the only GPU on these machines, so the discrete-GPU filter
        // must keep it.
        assert_eq!(SystemSpecs::prefer_discrete_gpus(gpus).len(), 1);
    }

    // Other DRM drivers are not the Asahi GPU: a discrete amdgpu card, the
    // firmware framebuffer of a box with no GPU driver, and `apple-drm` on
    // its own (display controller only), plus a missing DRM root.
    #[test]
    fn asahi_drm_scan_ignores_other_drivers() {
        for fixture in [
            "amdgpu-discrete",
            "simpledrm",
            "apple-drm-only",
            "does-not-exist",
        ] {
            assert!(
                !SystemSpecs::has_asahi_gpu(&sysfs_fixture(fixture)),
                "{fixture}"
            );
        }
    }

    // With `vulkaninfo` installed, Mesa's Asahi driver already lists the GPU
    // under the chip's name. That entry is marked unified rather than a
    // second GPU being added.
    #[test]
    fn asahi_marks_the_mesa_vulkan_device_unified() {
        let summary = "\
GPU0:
deviceName         = Apple M1 Max (G13C C0)
";
        let mut gpus = SystemSpecs::parse_vulkan_gpus(summary);
        assert!(!gpus[0].unified_memory);

        SystemSpecs::apply_asahi_unified_gpu(&mut gpus, 62.66);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "Apple M1 Max (G13C C0)");
        assert_eq!(gpus[0].backend, GpuBackend::Vulkan);
        assert!(gpus[0].unified_memory);
        assert_eq!(gpus[0].vram_gb, Some(62.66));
        assert_eq!(SystemSpecs::prefer_discrete_gpus(gpus).len(), 1);
    }

    /// `SystemSpecs` for the #1267 M1 Max (62.66 GB, 10 cores) as `detect`
    /// assembles it from `gpus`, the first being primary.
    fn asahi_m1_max_specs(gpus: Vec<GpuInfo>) -> SystemSpecs {
        let primary = gpus.first().cloned();
        SystemSpecs {
            total_ram_gb: 62.66,
            available_ram_gb: 53.24,
            total_cpu_cores: 10,
            cpu_name: "Icestorm-M1-Max".to_string(),
            has_gpu: primary.is_some(),
            gpu_vram_gb: primary.as_ref().and_then(|g| g.vram_gb),
            total_gpu_vram_gb: primary.as_ref().and_then(|g| g.vram_gb),
            gpu_available_gb: None,
            gpu_name: primary.as_ref().map(|g| g.name.clone()),
            gpu_count: gpus.iter().map(|g| g.count).sum(),
            unified_memory: primary.as_ref().is_some_and(|g| g.unified_memory),
            backend: primary.map_or(GpuBackend::CpuArm, |g| g.backend),
            gpus,
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        }
    }

    /// The same machine on macOS: Metal, named after the chip.
    fn macos_metal_specs(chip: &str) -> SystemSpecs {
        asahi_m1_max_specs(vec![GpuInfo {
            name: chip.to_string(),
            vram_gb: Some(62.66),
            backend: GpuBackend::Metal,
            count: 1,
            unified_memory: true,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        }])
    }

    /// Asahi specs with the GPU as `vulkaninfo` names it, or from the DRM
    /// scan alone when `mesa_name` is `None`.
    fn asahi_specs(mesa_name: Option<&str>) -> SystemSpecs {
        assert!(SystemSpecs::has_asahi_gpu(&sysfs_fixture("asahi")));
        let mut gpus = match mesa_name {
            Some(name) => {
                SystemSpecs::parse_vulkan_gpus(&format!("GPU0:\ndeviceName         = {name}\n"))
            }
            None => Vec::new(),
        };
        SystemSpecs::apply_asahi_unified_gpu(&mut gpus, 62.66);
        asahi_m1_max_specs(gpus)
    }

    fn catalog_model(name: &str) -> crate::models::LlmModel {
        crate::models::ModelDatabase::new()
            .get_all_models()
            .iter()
            .find(|m| m.name == name)
            .cloned()
            .unwrap_or_else(|| panic!("{name} is in the catalog"))
    }

    // llama.cpp's Vulkan backend on Asahi runs well below its Metal backend
    // on the same chip, so the Asahi estimate must not use the Apple
    // bandwidth figure the macOS estimate uses (#1267). With or without
    // Mesa's name, the M1 Max gets the Vulkan constant.
    #[test]
    fn asahi_speed_estimate_stays_below_the_macos_metal_one() {
        use crate::fit::ModelFit;

        let drm_only = asahi_specs(None);
        let mesa = asahi_specs(Some("Apple M1 Max (G13C C0)"));
        let macos = macos_metal_specs("Apple M1 Max");
        assert!(mesa.is_apple_gpu_on_vulkan());
        assert!(!drm_only.is_apple_gpu_on_vulkan());
        assert!(!macos.is_apple_gpu_on_vulkan());

        for name in [
            "meta-llama/Llama-3.1-8B-Instruct",
            "Qwen/Qwen3-32B",
            "Qwen/Qwen3-30B-A3B",
        ] {
            let model = catalog_model(name);
            let metal = ModelFit::analyze_with_forced_runtime(
                &model,
                &macos,
                None,
                Some(crate::fit::InferenceRuntime::LlamaCpp),
            );
            let drm = ModelFit::analyze(&model, &drm_only);
            let named = ModelFit::analyze(&model, &mesa);
            assert_eq!(metal.estimate_basis.method, "gpu_bandwidth_roofline");
            for fit in [&drm, &named] {
                assert_eq!(fit.runtime, crate::fit::InferenceRuntime::LlamaCpp);
                assert_eq!(fit.best_quant, metal.best_quant, "{name}");
                assert_eq!(fit.estimate_basis.method, "backend_constant", "{name}");
                assert_eq!(fit.estimate_basis.gpu_bandwidth_gbps, None, "{name}");
                assert!(
                    fit.estimated_tps < metal.estimated_tps,
                    "{name}: {} vs Metal {}",
                    fit.estimated_tps,
                    metal.estimated_tps
                );
            }
            assert_eq!(drm.estimated_tps, named.estimated_tps, "{name}");
        }
    }

    // On a base M1 the Vulkan constant would beat the chip's own Metal
    // roofline, so the lower roofline is used instead.
    #[test]
    fn asahi_speed_estimate_is_capped_at_the_chip_roofline() {
        use crate::fit::ModelFit;

        let mesa = asahi_specs(Some("Apple M1 (G13G B1)"));
        let macos = macos_metal_specs("Apple M1");
        let model = catalog_model("meta-llama/Llama-3.1-8B-Instruct");
        let metal = ModelFit::analyze_with_forced_runtime(
            &model,
            &macos,
            None,
            Some(crate::fit::InferenceRuntime::LlamaCpp),
        );
        let asahi = ModelFit::analyze(&model, &mesa);
        assert_eq!(asahi.best_quant, metal.best_quant);
        assert_eq!(asahi.estimate_basis.method, "gpu_bandwidth_roofline");
        assert_eq!(asahi.estimate_basis.gpu_bandwidth_gbps, Some(68.0));
        assert!(asahi.estimated_tps <= metal.estimated_tps);
    }

    // The embedded measured runs for the Apple presets come from macOS.
    // Mesa's "Apple M1 Max (G13C C0)" contains the preset's "M1 Max", but
    // those Metal figures must not be attached to the Asahi GPU.
    #[test]
    fn asahi_gpu_does_not_match_the_macos_measured_presets() {
        let macos = macos_metal_specs("Apple M1 Max");
        let preset = crate::benchmarks::cached_preset_for_specs(&macos).expect("M1 Max preset");
        assert_eq!(preset.hardware_name, Some("M1 Max"));

        let mesa = asahi_specs(Some("Apple M1 Max (G13C C0)"));
        assert!(crate::benchmarks::cached_preset_for_specs(&mesa).is_none());
    }

    // The lspci line from the #964 dump must classify as integrated, since
    // that is how the sysfs scan singles out the APU card.
    #[test]
    fn test_strix_halo_lspci_line_is_integrated_class() {
        let line = "c4:00.0 Display controller [0380]: Advanced Micro Devices, Inc. [AMD/ATI] Strix Halo [Radeon Graphics / Radeon 8050S Graphics / Radeon 8060S Graphics] [1002:1586] (rev c1)";
        let name = SystemSpecs::extract_model_from_lspci_line(line).expect("model name");
        assert!(SystemSpecs::is_integrated_gpu_name(&name), "{name}");
    }

    #[test]
    fn test_apu_carveout_requires_one_integrated_measured_card() {
        let pick = SystemSpecs::apu_uma_carveout_from_cards;
        let card = |name: &str, vram: Option<f64>| AmdSysfsCard {
            name: name.to_string(),
            vram_gb: vram,
            free_vram_gb: None,
            gtt_gb: None,
            pcie_link: None,
        };

        // APU + AMD dGPU laptop: the 780M's carveout, not the dGPU's VRAM.
        assert_eq!(
            pick(&[
                card("AMD Radeon 780M Graphics", Some(8.0)),
                card("AMD Radeon RX 7900 XTX", Some(24.0)),
            ]),
            Some(8.0)
        );
        // iGPU disabled in BIOS: the lone card is discrete, its VRAM is not RAM.
        assert_eq!(
            pick(&[card("Radeon RX 7700 XT / 7800 XT", Some(16.0))]),
            None
        );
        // Unreadable mem_info_vram_total: nothing to add.
        assert_eq!(pick(&[card("Radeon Graphics", None)]), None);
        // Two integrated-looking cards: ambiguous, so no guess.
        assert_eq!(
            pick(&[
                card("Radeon Graphics", Some(2.0)),
                card("Radeon Graphics", Some(0.5)),
            ]),
            None
        );
        assert_eq!(pick(&[]), None);
    }

    // sysfs fixture built from the #964 dump: card1 vendor=0x1002
    // device=0x1586 driver=amdgpu mem_info_vram_total=103079215104. Added to
    // the leftover 30.98 GB this recovers the installed 128 GB.
    #[test]
    fn amd_sysfs_fixture_strix_halo_carveout_recovers_installed_ram() {
        let root = sysfs_fixture("strix-halo");
        let cards = SystemSpecs::scan_amd_sysfs_cards(&root, |card, _| {
            assert_eq!(card, "card1");
            Some("Radeon Graphics / Radeon 8050S Graphics / Radeon 8060S Graphics".to_string())
        });
        let carveout = SystemSpecs::apu_uma_carveout_from_cards(&cards).expect("carveout");
        assert!((carveout - 96.0).abs() < 1e-9, "{carveout}");
        let total = STRIX_HALO_LEFTOVER_RAM_GB + carveout;
        assert!((126.9..=128.0).contains(&total), "{total}");
    }

    // Issue #1471: Ryzen AI 9 HX 470 with a 0.5 GiB carveout and the GTT raised
    // to 24 GiB, plus the RADV entry the Vulkan probe adds for the same device.
    #[test]
    fn amd_sysfs_fixture_strix_point_igpu_gets_gtt_pool() {
        let name = "Radeon 880M / 890M";
        let root = sysfs_fixture("strix-point");
        let detect = || {
            let mut gpus = SystemSpecs::detect_amd_gpu_sysfs_info_from_root(&root, |_, _| {
                Some(name.to_string())
            });
            assert_eq!(gpus[0].vram_gb, Some(0.5));
            gpus.push(GpuInfo {
                name: "AMD Radeon Graphics (RADV GFX1150)".to_string(),
                vram_gb: None,
                ..gpus[0].clone()
            });
            gpus
        };
        let cards = SystemSpecs::scan_amd_sysfs_cards(&root, |_, _| Some(name.to_string()));

        let mut gpus = detect();
        SystemSpecs::apply_amd_gtt_pool(&mut gpus, &cards, 31.49);
        assert_eq!(gpus[0].vram_gb, Some(24.5));
        assert!(gpus[0].unified_memory);
        assert_eq!(gpus[0].free_vram_gb, None);

        // Never more than the machine has.
        let mut gpus = detect();
        SystemSpecs::apply_amd_gtt_pool(&mut gpus, &cards, 16.0);
        assert_eq!(gpus[0].vram_gb, Some(16.0));

        // A discrete card has a GTT too, and keeps its own VRAM.
        let mut gpus = detect();
        gpus.truncate(1);
        gpus[0].name = "Radeon RX 7600".to_string();
        gpus[0].vram_gb = Some(8.0);
        let mut discrete = cards.clone();
        discrete[0].name = gpus[0].name.clone();
        SystemSpecs::apply_amd_gtt_pool(&mut gpus, &discrete, 31.49);
        assert_eq!(gpus[0].vram_gb, Some(8.0));
        assert!(!gpus[0].unified_memory);

        // Without a readable GTT the carveout stays, as before.
        let mut unreadable = cards.clone();
        unreadable[0].gtt_gb = None;
        let mut gpus = detect();
        SystemSpecs::apply_amd_gtt_pool(&mut gpus, &unreadable, 31.49);
        assert_eq!(gpus[0].vram_gb, Some(0.5));
    }

    // The measured scan must not fall back to the name-based VRAM estimate:
    // a 8060S without a readable carveout would otherwise "measure" 32 GB.
    #[test]
    fn amd_sysfs_scan_never_estimates_vram() {
        let root = sysfs_fixture("missing-vram");
        let cards = SystemSpecs::scan_amd_sysfs_cards(&root, |_, _| {
            Some("AMD Radeon 8060S Graphics".to_string())
        });
        assert_eq!(
            cards,
            vec![AmdSysfsCard {
                name: "AMD Radeon 8060S Graphics".to_string(),
                vram_gb: None,
                free_vram_gb: None,
                gtt_gb: None,
                pcie_link: None,
            }]
        );
        assert_eq!(SystemSpecs::apu_uma_carveout_from_cards(&cards), None);
    }

    #[test]
    fn test_amd_mobile_igpu_name() {
        assert!(super::SystemSpecs::is_amd_mobile_igpu_name(
            "AMD Radeon 780M Graphics"
        ));
        assert!(super::SystemSpecs::is_amd_mobile_igpu_name(
            "AMD Radeon(TM) 890M"
        ));
        // Discrete mobile parts carry the RX prefix.
        assert!(!super::SystemSpecs::is_amd_mobile_igpu_name(
            "AMD Radeon RX 7900M"
        ));
        // Generic and datacenter names are not the mobile-iGPU shape.
        assert!(!super::SystemSpecs::is_amd_mobile_igpu_name(
            "AMD Radeon Graphics"
        ));
        assert!(!super::SystemSpecs::is_amd_mobile_igpu_name(
            "AMD Instinct MI50"
        ));
    }

    #[test]
    fn test_mobile_igpu_with_large_carveout_stays_integrated() {
        // With the registry fix, a 780M can legitimately report 8 GB+, which
        // used to trip the issue-#638 "generic AMD name with big VRAM is an
        // Instinct" escape hatch and promote it to discrete.
        assert!(super::SystemSpecs::is_integrated_gpu(
            "AMD Radeon 780M Graphics",
            Some(8.25)
        ));
        // The #638 behaviour itself must survive: a generic-named card with
        // datacenter-sized VRAM is still treated as discrete.
        assert!(!super::SystemSpecs::is_integrated_gpu(
            "AMD Radeon Graphics",
            Some(32.0)
        ));
    }

    // ── bandwidth: RTX 20 series ─────────────────────────────────────

    #[test]
    fn test_bandwidth_rtx_20_series() {
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA GeForce RTX 2080 Ti"),
            Some(616.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA GeForce RTX 2060"),
            Some(336.0)
        );
    }

    // ── bandwidth: GTX 16 series ─────────────────────────────────────

    #[test]
    fn test_bandwidth_gtx_16_series() {
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA GeForce GTX 1660 Ti"),
            Some(288.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA GeForce GTX 1650"),
            Some(128.0)
        );
    }

    // ── bandwidth: RTX 50 series ─────────────────────────────────────

    #[test]
    fn test_bandwidth_rtx_50_series() {
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA GeForce RTX 5090"),
            Some(1792.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA GeForce RTX 5080"),
            Some(960.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA GeForce RTX 5070 Ti"),
            Some(896.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA GeForce RTX 5070"),
            Some(672.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA GeForce RTX 5060 Ti"),
            Some(448.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA GeForce RTX 5060"),
            Some(448.0)
        );
    }

    // ── bandwidth: mobile SKUs (#919) ────────────────────────

    // A "Laptop GPU" name must not inherit its desktop namesake's figure.
    // The desktop RTX 5070 reaches 672 GB/s over a 192-bit bus; the laptop
    // part has 128 bits, on which 672 GB/s would need 42 Gbps memory. No
    // mobile table is kept, so these fall back to the fixed constant.
    #[test]
    fn test_bandwidth_mobile_skus_are_unrecognized() {
        for name in [
            "NVIDIA GeForce RTX 5070 Laptop GPU",
            "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
            "NVIDIA GeForce RTX 4090 Laptop GPU",
            "NVIDIA GeForce RTX 3080 Ti Laptop GPU",
            "NVIDIA GeForce RTX 2070 with Max-Q Design",
            "NVIDIA GeForce GTX 1660 Ti Mobile",
        ] {
            assert_eq!(
                super::gpu_memory_bandwidth_gbps(name),
                None,
                "{name} took the desktop card's bandwidth"
            );
        }
    }

    // The guard is keyed on the mobile marker, not on the model number, so
    // the desktop cards keep their entries.
    #[test]
    fn test_bandwidth_desktop_names_unaffected_by_mobile_guard() {
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA GeForce RTX 5070"),
            Some(672.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA GeForce RTX 4090"),
            Some(1008.0)
        );
        // "Max" in an Apple part is not the "Max-Q" marker.
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("Apple M3 Max"),
            Some(400.0)
        );
    }

    // ── vram: mobile SKUs (#919) ───────────────────────────────

    // Same failure mode in the VRAM fallback: the RTX 5070 Laptop GPU ships
    // 8 GB (12 GB on the 2026 refresh), not the desktop card's 12. It must
    // degrade to the generic per-family estimate rather than 0, so callers
    // that only accept a positive estimate still get one.
    #[test]
    fn test_vram_mobile_skus_use_generic_estimate() {
        assert_eq!(
            super::estimate_vram_from_name("NVIDIA GeForce RTX 5070 Laptop GPU"),
            8.0
        );
        assert_eq!(
            super::estimate_vram_from_name("NVIDIA GeForce RTX 4090 Laptop GPU"),
            8.0
        );
        assert_eq!(
            super::estimate_vram_from_name("NVIDIA GeForce GTX 1650 Mobile"),
            4.0
        );
        // Desktop names keep their exact figures.
        assert_eq!(
            super::estimate_vram_from_name("NVIDIA GeForce RTX 5070"),
            12.0
        );
        assert_eq!(
            super::estimate_vram_from_name("NVIDIA GeForce RTX 4090"),
            24.0
        );
    }

    #[test]
    fn the_rtx_a1000_is_not_read_as_an_a100() {
        let name = "NVIDIA RTX A1000";
        assert_eq!(super::gpu_memory_bandwidth_gbps(name), None);
        assert_eq!(super::estimate_vram_from_name(name), 8.0);
    }

    #[test]
    fn integrated_amd_gpus_keep_their_vram_guess() {
        let name = "AMD Radeon 890M Graphics";
        assert_eq!(super::known_vram_from_name(name), None);
        assert_eq!(super::estimate_vram_from_name(name), 16.0);
    }

    #[test]
    fn workstation_cards_are_not_read_as_a_shorter_chip_name() {
        for name in [
            "NVIDIA T400 4GB",
            "Quadro M4000",
            "Quadro M2000",
            "Quadro M1200",
            "AMD FirePro M4000",
            "AMD Radeon R9 M390X",
        ] {
            assert_eq!(super::gpu_memory_bandwidth_gbps(name), None, "{name}");
        }
        for (name, gbps) in [
            ("Tesla T4", 320.0),
            ("Tesla-T4-SHARED", 320.0),
            ("GRID T4-16Q", 320.0),
            ("TU104GL [Tesla T4]", 320.0),
            ("NVIDIA T4G", 320.0),
            ("NVIDIA L4", 300.0),
            ("Apple M4", 120.0),
            ("Apple M4 Max (40 cores)", 546.0),
        ] {
            assert_eq!(super::gpu_memory_bandwidth_gbps(name), Some(gbps), "{name}");
        }
    }

    // ── bandwidth: AMD RX 6000 series ────────────────────────────────

    #[test]
    fn test_bandwidth_amd_rx_6000() {
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("AMD Radeon RX 6950 XT"),
            Some(576.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("AMD Radeon RX 6700 XT"),
            Some(384.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("AMD Radeon RX 6600"),
            Some(224.0)
        );
    }

    // ── bandwidth: NVIDIA professional ───────────────────────────────

    #[test]
    fn test_bandwidth_nvidia_professional() {
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA RTX A6000"),
            Some(768.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA RTX A4000"),
            Some(448.0)
        );
        assert_eq!(super::gpu_memory_bandwidth_gbps("NVIDIA L40S"), Some(864.0));
        assert_eq!(super::gpu_memory_bandwidth_gbps("NVIDIA L4"), Some(300.0));
    }

    // ── bandwidth: NVIDIA Blackwell data center (#1365) ──────────────

    #[test]
    fn test_bandwidth_nvidia_blackwell_datacenter() {
        // Names as nvidia-smi, GPU Feature Discovery and Ray spell them.
        for name in ["NVIDIA B200", "B200", "NVIDIA GB200", "NVIDIA B100"] {
            assert_eq!(
                super::gpu_memory_bandwidth_gbps(name),
                Some(8000.0),
                "{name}"
            );
        }
        for name in ["NVIDIA B300", "GB300"] {
            assert_eq!(
                super::gpu_memory_bandwidth_gbps(name),
                Some(9600.0),
                "{name}"
            );
        }
        assert_eq!(super::gpu_memory_bandwidth_gbps("NVIDIA GB10"), Some(273.0));
        // Neighbouring names keep their own figures.
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("NVIDIA H200"),
            Some(4800.0)
        );
    }

    // ── bandwidth: Apple Silicon all variants ────────────────────────

    #[test]
    fn test_bandwidth_apple_silicon_all() {
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("Apple M4 Ultra"),
            Some(819.0)
        );
        assert_eq!(super::gpu_memory_bandwidth_gbps("Apple M4"), Some(120.0));
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("Apple M3 Ultra"),
            Some(800.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("Apple M3 Max"),
            Some(400.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("Apple M3 Pro"),
            Some(150.0)
        );
        assert_eq!(super::gpu_memory_bandwidth_gbps("Apple M3"), Some(100.0));
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("Apple M1 Pro"),
            Some(200.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("Apple M1 Ultra"),
            Some(800.0)
        );
    }

    // ── bandwidth: AMD CDNA ──────────────────────────────────────────

    #[test]
    fn test_bandwidth_amd_cdna() {
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("AMD Instinct MI250X"),
            Some(3277.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("AMD Instinct MI210"),
            Some(1638.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("AMD Instinct MI100"),
            Some(1229.0)
        );
    }

    // ── bandwidth: AMD RDNA 4 ────────────────────────────────────────

    #[test]
    fn test_bandwidth_amd_rdna4() {
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("AMD Radeon RX 9070 XT"),
            Some(640.0)
        );
        assert_eq!(
            super::gpu_memory_bandwidth_gbps("AMD Radeon RX 9070"),
            Some(640.0)
        );
    }

    // ── compute capability tests ──────────────────────────────────────

    #[test]
    fn test_compute_capability_nvidia_generations() {
        // Pascal
        assert_eq!(super::gpu_compute_capability("Tesla P100"), Some((6, 1)));
        // Volta
        assert_eq!(
            super::gpu_compute_capability("Tesla V100-PCIE-16GB"),
            Some((7, 0))
        );
        // Turing
        assert_eq!(super::gpu_compute_capability("Tesla T4"), Some((7, 5)));
        assert_eq!(
            super::gpu_compute_capability("NVIDIA GeForce RTX 2080 Ti"),
            Some((7, 5))
        );
        assert_eq!(
            super::gpu_compute_capability("NVIDIA GeForce GTX 1660 Ti"),
            Some((7, 5))
        );
        // Ampere
        assert_eq!(super::gpu_compute_capability("NVIDIA A100"), Some((8, 0)));
        assert_eq!(
            super::gpu_compute_capability("NVIDIA GeForce RTX 3090"),
            Some((8, 6))
        );
        // Ada Lovelace
        assert_eq!(
            super::gpu_compute_capability("NVIDIA GeForce RTX 4090"),
            Some((8, 9))
        );
        assert_eq!(super::gpu_compute_capability("NVIDIA L40S"), Some((8, 9)));
        // Hopper
        assert_eq!(
            super::gpu_compute_capability("NVIDIA H100 SXM"),
            Some((9, 0))
        );
        // Blackwell
        assert_eq!(
            super::gpu_compute_capability("NVIDIA GeForce RTX 5090"),
            Some((10, 0))
        );
    }

    #[test]
    fn test_compute_capability_unknown_returns_none() {
        assert_eq!(super::gpu_compute_capability("Some Random GPU"), None);
        assert_eq!(super::gpu_compute_capability("Apple M4 Max"), None);
        assert_eq!(
            super::gpu_compute_capability("AMD Radeon RX 7900 XTX"),
            None
        );
    }

    #[test]
    fn test_is_integrated_gpu_name() {
        // Intel integrated
        assert!(SystemSpecs::is_integrated_gpu_name(
            "Intel(R) UHD Graphics 770"
        ));
        assert!(SystemSpecs::is_integrated_gpu_name(
            "Intel(R) HD Graphics 630"
        ));
        assert!(SystemSpecs::is_integrated_gpu_name(
            "Intel(R) Iris(R) Xe Graphics"
        ));
        assert!(SystemSpecs::is_integrated_gpu_name(
            "Intel(R) Iris(R) Plus Graphics"
        ));
        // Intel discrete should NOT match
        assert!(!SystemSpecs::is_integrated_gpu_name(
            "Intel(R) Arc(TM) A770"
        ));
        assert!(!SystemSpecs::is_integrated_gpu_name(
            "Intel(R) Arc(TM) B580"
        ));
        assert!(!SystemSpecs::is_integrated_gpu_name("Intel Arc A770"));
        // Mobile discrete parts suffix the same code with "m", as in
        // "Intel(R) Arc(TM) A770M Graphics".
        assert!(!SystemSpecs::is_integrated_gpu_name(
            "Intel(R) Arc(TM) A370M Graphics"
        ));
        assert!(!SystemSpecs::is_integrated_gpu_name(
            "Intel(R) Arc(TM) A550M Graphics"
        ));
        assert!(!SystemSpecs::is_integrated_gpu_name(
            "Intel(R) Arc(TM) A730M Graphics"
        ));
        assert!(!SystemSpecs::is_integrated_gpu_name(
            "Intel(R) Arc(TM) A770M Graphics"
        ));
        assert!(!SystemSpecs::is_integrated_gpu_name(
            "Intel(R) Arc(TM) A30M Graphics"
        ));
        assert!(!SystemSpecs::is_integrated_gpu_name(
            "Intel(R) Arc(TM) A60M Graphics"
        ));
        assert!(!SystemSpecs::is_integrated_gpu_name(
            "Intel(R) Arc(TM) Pro A30M Graphics"
        ));
        assert!(!SystemSpecs::is_integrated_gpu_name(
            "Intel(R) Arc(TM) Pro A60M Graphics"
        ));
        // Core Ultra iGPUs name no series at all (issue #1096)
        assert!(SystemSpecs::is_integrated_gpu_name("Intel(R) Graphics"));
        assert!(SystemSpecs::is_integrated_gpu_name(
            "Intel(R) Arc(TM) Graphics"
        ));
        assert!(SystemSpecs::is_integrated_gpu_name(
            "Intel Arc Graphics 130V/140V"
        ));
        assert!(SystemSpecs::is_integrated_gpu_name("Intel Graphics"));
        // Explicit "(integrated)" tag from APU detection
        assert!(SystemSpecs::is_integrated_gpu_name(
            "AMD Ryzen AI 9 HX 370 w/ Radeon 890M (integrated)"
        ));
    }

    #[test]
    fn test_is_integrated_gpu_name_amd() {
        // AMD integrated (generic "Radeon Graphics" with no RX/PRO)
        assert!(SystemSpecs::is_integrated_gpu_name(
            "AMD Radeon(TM) Graphics"
        ));
        assert!(SystemSpecs::is_integrated_gpu_name("AMD Radeon Graphics"));
        // AMD discrete should NOT match
        assert!(!SystemSpecs::is_integrated_gpu_name(
            "AMD Radeon RX 7900 XTX"
        ));
        assert!(!SystemSpecs::is_integrated_gpu_name("AMD Radeon Pro W7900"));
    }

    #[test]
    fn test_is_integrated_gpu_name_nvidia() {
        // NVIDIA GPUs are never integrated in the traditional sense
        assert!(!SystemSpecs::is_integrated_gpu_name(
            "NVIDIA GeForce RTX 4090"
        ));
        assert!(!SystemSpecs::is_integrated_gpu_name(
            "NVIDIA GeForce GTX 1650"
        ));
    }

    #[test]
    fn test_has_intel_arc_product_code_token_shape() {
        // The predicate matches a bare A/B + digits token, so pin the token
        // bounds directly: too short ("a70"), too long ("a770m0"), or a
        // non-digit tail ("a770x") must not match, and the mobile "m"
        // suffix must.
        assert!(SystemSpecs::has_intel_arc_product_code("arc a770"));
        assert!(SystemSpecs::has_intel_arc_product_code("arc a770m"));
        assert!(SystemSpecs::has_intel_arc_product_code("arc pro b70"));
        assert!(SystemSpecs::has_intel_arc_product_code("arc a30m"));
        // Two-digit Arc Pro codes ("B70", "A50") are the 3-char case.
        assert!(SystemSpecs::has_intel_arc_product_code("arc pro a50"));
        // Too short to be a code: one digit after the family prefix.
        assert!(!SystemSpecs::has_intel_arc_product_code("arc a7"));
        assert!(!SystemSpecs::has_intel_arc_product_code("arc b5"));
        // Out-of-shape tails must not be read as a code.
        assert!(!SystemSpecs::has_intel_arc_product_code("arc a7700m"));
        assert!(!SystemSpecs::has_intel_arc_product_code("arc a770m0"));
        assert!(!SystemSpecs::has_intel_arc_product_code("arc a770x"));
        assert!(!SystemSpecs::has_intel_arc_product_code("arc a77x0"));
        // Family name alone is never a code.
        assert!(!SystemSpecs::has_intel_arc_product_code(
            "intel arc graphics"
        ));
        assert!(!SystemSpecs::has_intel_arc_product_code(
            "intel(r) arc(tm) graphics"
        ));
    }

    // Issue #1449: Panther Lake's Xe3 iGPU is named like a discrete card,
    // "Arc B390" or "Arc B370", also with "Pro". A `b3` code with two more
    // digits is that iGPU. Every Battlemage card is still discrete, and so is
    // an Alchemist card with a 3xx number.
    #[test]
    fn test_intel_arc_b3xx_code_is_the_panther_lake_igpu() {
        // The name WMI gives on a Core Ultra X7 358H, lowercased by the caller.
        assert!(!SystemSpecs::has_intel_arc_product_code(
            "intel(r) arc(tm) b390 gpu"
        ));
        assert!(SystemSpecs::has_intel_arc_product_code("arc b580"));
        assert!(SystemSpecs::has_intel_arc_product_code("arc pro b70"));
        // Only the bare token: with an `m` it is still read as a mobile dGPU.
        assert!(SystemSpecs::has_intel_arc_product_code("arc b370m"));

        for name in [
            "Intel(R) Arc(TM) B390 GPU",
            "Intel(R) Arc(TM) B370 GPU",
            "Intel(R) Arc(TM) Pro B390 GPU",
            "Intel(R) Arc(TM) Pro B370 GPU",
        ] {
            assert!(SystemSpecs::is_integrated_gpu_name(name), "{name}");
        }
        for name in [
            "Intel(R) Arc(TM) B570 Graphics",
            "Intel(R) Arc(TM) B580 Graphics",
            "Intel(R) Arc(TM) Pro B50 Graphics",
            "Intel(R) Arc(TM) Pro B60 Graphics",
            "Intel(R) Arc(TM) Pro B70 Graphics",
            "Intel(R) Arc(TM) A380 Graphics",
        ] {
            assert!(!SystemSpecs::is_integrated_gpu_name(name), "{name}");
        }
    }

    #[test]
    fn test_prefer_discrete_gpus_keeps_intel_arc_mobile_alone() {
        // A laptop with a discrete "Arc A370M" plus an Iris Xe iGPU: the
        // mobile part's "m" suffix used to make it read as integrated, so the
        // discrete set came out empty and both cards were kept — pooling the
        // iGPU's shared-memory aperture back in, which is the bug #1096 was
        // about, just on different hardware.
        use super::GpuBackend;
        let result = SystemSpecs::prefer_discrete_gpus(vec![
            super::GpuInfo {
                name: "Intel(R) Arc(TM) A370M Graphics".to_string(),
                vram_gb: Some(4.0),
                backend: GpuBackend::Vulkan,
                count: 1,
                unified_memory: false,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            },
            super::GpuInfo {
                name: "Intel(R) Iris(R) Xe Graphics".to_string(),
                vram_gb: Some(2.0),
                backend: GpuBackend::Vulkan,
                count: 1,
                unified_memory: false,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            },
        ]);
        assert_eq!(result.len(), 1, "{result:?}");
        assert!(
            result[0].name.contains("A370M"),
            "only the discrete Arc mobile part should survive: {result:?}"
        );
    }

    #[test]
    fn test_prefer_discrete_gpus_filters_integrated() {
        use super::GpuBackend;
        let gpus = vec![
            super::GpuInfo {
                name: "Intel(R) UHD Graphics 770".to_string(),
                vram_gb: Some(8.0),
                backend: GpuBackend::Vulkan,
                count: 1,
                unified_memory: false,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            },
            super::GpuInfo {
                name: "NVIDIA GeForce RTX 4090".to_string(),
                vram_gb: Some(4.0), // WMI 32-bit cap may report low value
                backend: GpuBackend::Cuda,
                count: 1,
                unified_memory: false,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            },
        ];
        let result = SystemSpecs::prefer_discrete_gpus(gpus);
        assert_eq!(result.len(), 1);
        assert!(result[0].name.contains("RTX 4090"));
    }

    #[test]
    fn test_prefer_discrete_gpus_keeps_igpu_only() {
        use super::GpuBackend;
        let gpus = vec![super::GpuInfo {
            name: "Intel(R) UHD Graphics 770".to_string(),
            vram_gb: Some(2.0),
            backend: GpuBackend::Vulkan,
            count: 1,
            unified_memory: false,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        }];
        let result = SystemSpecs::prefer_discrete_gpus(gpus);
        assert_eq!(result.len(), 1);
        assert!(result[0].name.contains("UHD"));
    }

    #[test]
    fn test_prefer_discrete_gpus_drops_bare_core_ultra_igpu() {
        // A hybrid Windows laptop reporting the RTX 5070 Laptop GPU alongside
        // the Core Ultra 9 275HX iGPU, which names no series ("Intel(R)
        // Graphics"). Pooling both inflated vramGb and gpuCount in a `bench
        // --share` submission (issue #1096).
        use super::GpuBackend;
        let gpu = |name: &str, vram_gb: f64, backend| super::GpuInfo {
            name: name.to_string(),
            vram_gb: Some(vram_gb),
            backend,
            count: 1,
            unified_memory: false,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        };
        let gpus = vec![
            gpu("Intel(R) Graphics", 2.0, GpuBackend::Vulkan),
            gpu("NVIDIA GeForce RTX 5070 Laptop GPU", 7.96, GpuBackend::Cuda),
        ];
        let result = SystemSpecs::prefer_discrete_gpus(gpus);
        assert_eq!(result.len(), 1, "{result:?}");
        assert!(
            result[0].name.contains("RTX 5070"),
            "only the dGPU should survive: {result:?}"
        );
    }

    #[test]
    fn test_prefer_discrete_gpus_keeps_bare_intel_igpu_alone() {
        // Same adapter on an iGPU-only machine: the filter must not empty the
        // list, which is what the "no discrete GPU found" branch is for.
        use super::GpuBackend;
        let result = SystemSpecs::prefer_discrete_gpus(vec![super::GpuInfo {
            name: "Intel(R) Graphics".to_string(),
            vram_gb: Some(2.0),
            backend: GpuBackend::Vulkan,
            count: 1,
            unified_memory: false,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        }]);
        assert_eq!(result.len(), 1);
        assert!(result[0].name.contains("Intel(R) Graphics"));
    }

    #[test]
    fn test_prefer_discrete_gpus_keeps_intel_arc_igpu_alone() {
        // The lspci name for a Lunar Lake iGPU carries "Arc" with no product
        // code, so the family name alone must not read as discrete.
        use super::GpuBackend;
        let result = SystemSpecs::prefer_discrete_gpus(vec![super::GpuInfo {
            name: "Intel Arc Graphics 130V/140V".to_string(),
            vram_gb: Some(1.5),
            backend: GpuBackend::Vulkan,
            count: 1,
            unified_memory: false,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        }]);
        assert_eq!(result.len(), 1);
        assert!(result[0].name.contains("Intel Arc Graphics"));
    }

    #[test]
    fn test_apple_a18_pro_uses_unified_memory() {
        let text = include_str!("../tests/fixtures/hardware/macos/apple-a18-pro.txt");
        assert_eq!(
            SystemSpecs::parse_apple_gpu_from_system_profiler(text, 8.0),
            Some(8.0)
        );
    }

    #[test]
    fn test_apple_a18_pro_json_preserves_unified_memory() {
        let json = include_bytes!("../tests/fixtures/hardware/macos/apple-a18-pro.json");
        let legacy = String::from_utf8_lossy(json)
            .replace("spdisplays_metal", "spdisplays_mtlgpufamilysupport")
            .replace("spdisplays_supported", "Metal 3");
        // Both Metal schemas identify the same unified device even when a
        // separate text probe cannot run.
        for data in [json.as_slice(), legacy.as_bytes()] {
            let gpus = SystemSpecs::parse_macos_metal_gpus_from_system_profiler_json(data, 8.0);
            assert_eq!(gpus.len(), 1);
            assert_eq!(gpus[0].name, "Apple A18 Pro");
            assert_eq!(gpus[0].backend, super::GpuBackend::Metal);
            assert_eq!(gpus[0].vram_gb, Some(8.0));
            assert!(gpus[0].unified_memory);
        }
    }

    #[test]
    fn test_apple_gpu_chipset_names() {
        for name in [
            "Apple M1",
            "Apple M4 Pro",
            "Apple M5 Max",
            "Apple GPU",
            "APPLE A18 PRO",
        ] {
            let text = format!("Chipset Model: {name}\n");
            assert_eq!(
                SystemSpecs::parse_apple_gpu_from_system_profiler(&text, 16.0),
                Some(16.0),
                "{name}"
            );
        }
        for name in [
            "Intel HD Graphics 630",
            "AMD Radeon Pro 560",
            "Apple Accelerator",
            "Apple Monitor",
        ] {
            let text = format!("Chipset Model: {name}\n");
            assert_eq!(
                SystemSpecs::parse_apple_gpu_from_system_profiler(&text, 16.0),
                None
            );
        }
    }

    #[test]
    fn test_macos_metal_support_status_field() {
        for (status, expected_count) in [
            ("spdisplays_supported", 1),
            ("spdisplays_unsupported", 0),
            ("", 0),
        ] {
            let json = serde_json::json!({
                "SPDisplaysDataType": [{
                    "sppci_model": "Radeon Pro 560",
                    "spdisplays_metal": status,
                    "spdisplays_vram": "4 GB"
                }]
            });
            let gpus = SystemSpecs::parse_macos_metal_gpus_from_system_profiler_json(
                json.to_string().as_bytes(),
                16.0,
            );
            assert_eq!(gpus.len(), expected_count, "{status}");
            if let Some(gpu) = gpus.first() {
                assert_eq!(gpu.backend, super::GpuBackend::Metal);
                assert_eq!(gpu.vram_gb, Some(4.0));
                assert!(!gpu.unified_memory);
            }
        }
    }

    #[test]
    fn test_parse_macos_metal_gpus_from_system_profiler_json() {
        let json = include_bytes!("../tests/fixtures/hardware/macos/intel-amd.json");

        let gpus = SystemSpecs::parse_macos_metal_gpus_from_system_profiler_json(json, 16.0);

        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "Intel HD Graphics 630");
        assert_eq!(gpus[0].backend, super::GpuBackend::Metal);
        assert_eq!(gpus[0].vram_gb, Some(1.5));
        assert!(!gpus[0].unified_memory);
        assert_eq!(gpus[1].name, "Radeon Pro 560");
        assert_eq!(gpus[1].backend, super::GpuBackend::Metal);
        assert_eq!(gpus[1].vram_gb, Some(4.0));
        assert!(!gpus[1].unified_memory);
    }

    #[test]
    fn test_parse_macos_metal_gpu_edge_fixtures() {
        let apple = include_bytes!("../tests/fixtures/hardware/macos/apple-silicon.json");
        let gpus = SystemSpecs::parse_macos_metal_gpus_from_system_profiler_json(apple, 32.0);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "Apple M2");
        assert!(gpus[0].unified_memory);
        // Capacity comes from the detected system pool, not a reported
        // shared-VRAM field that may describe only part of it.
        assert_eq!(gpus[0].vram_gb, Some(32.0));

        let missing_metal = include_bytes!("../tests/fixtures/hardware/macos/missing-metal.json");
        assert!(
            SystemSpecs::parse_macos_metal_gpus_from_system_profiler_json(missing_metal, 16.0)
                .is_empty()
        );

        let missing_vram = include_bytes!("../tests/fixtures/hardware/macos/missing-vram.json");
        let gpus =
            SystemSpecs::parse_macos_metal_gpus_from_system_profiler_json(missing_vram, 16.0);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "Radeon Pro 560");
        assert_eq!(gpus[0].vram_gb, None);
        assert_eq!(gpus[0].backend, super::GpuBackend::Metal);

        for invalid in [
            include_bytes!("../tests/fixtures/hardware/macos/invalid.json").as_slice(),
            include_bytes!("../tests/fixtures/hardware/macos/missing-array.json").as_slice(),
        ] {
            assert!(
                SystemSpecs::parse_macos_metal_gpus_from_system_profiler_json(invalid, 16.0)
                    .is_empty()
            );
        }
    }

    #[test]
    fn test_quant_min_compute_capability() {
        assert_eq!(
            super::quant_min_compute_capability("AWQ-4bit"),
            Some((7, 5))
        );
        assert_eq!(
            super::quant_min_compute_capability("AWQ-8bit"),
            Some((7, 5))
        );
        assert_eq!(
            super::quant_min_compute_capability("GPTQ-Int4"),
            Some((7, 5))
        );
        assert_eq!(
            super::quant_min_compute_capability("GPTQ-Int8"),
            Some((7, 5))
        );
        // GGUF quants have no CC restriction
        assert_eq!(super::quant_min_compute_capability("Q4_K_M"), None);
        assert_eq!(super::quant_min_compute_capability("Q8_0"), None);
        // FP4 formats: Marlin fallback floor, native needs Blackwell
        assert_eq!(super::quant_min_compute_capability("NVFP4"), Some((7, 5)));
        assert_eq!(super::quant_min_compute_capability("MXFP4"), Some((8, 0)));
        assert_eq!(
            super::quant_native_min_compute_capability("NVFP4"),
            Some((10, 0))
        );
        assert_eq!(
            super::quant_native_min_compute_capability("MXFP4"),
            Some((10, 0))
        );
        // AWQ's only kernel path is already its native one
        assert_eq!(super::quant_native_min_compute_capability("AWQ-4bit"), None);
    }

    #[test]
    fn test_quant_kernel_support_nvfp4_by_generation() {
        use super::QuantKernelSupport::*;
        // Issue #1084: a 3080 Ti fits the weights but has no FP4 tensor cores.
        assert_eq!(
            super::quant_kernel_support("NVFP4", "NVIDIA GeForce RTX 3080 Ti"),
            Fallback
        );
        assert_eq!(
            super::quant_kernel_support("NVFP4", "NVIDIA H100 SXM"),
            Fallback
        );
        assert_eq!(
            super::quant_kernel_support("NVFP4", "NVIDIA GeForce RTX 5090"),
            Native
        );
        // Turing runs Marlin FP4 but not Marlin MXFP4.
        assert_eq!(super::quant_kernel_support("NVFP4", "Tesla T4"), Fallback);
        assert_eq!(
            super::quant_kernel_support("MXFP4", "Tesla T4"),
            Unsupported
        );
        assert_eq!(
            super::quant_kernel_support("NVFP4", "Tesla V100-PCIE-16GB"),
            Unsupported
        );
        // AWQ has no separate native tier: meeting the floor is native.
        assert_eq!(
            super::quant_kernel_support("AWQ-4bit", "NVIDIA GeForce RTX 3090"),
            Native
        );
        assert_eq!(
            super::quant_kernel_support("AWQ-4bit", "Tesla V100-PCIE-16GB"),
            Unsupported
        );
        // Unknown GPU or unrestricted format: nothing to say.
        assert_eq!(
            super::quant_kernel_support("NVFP4", "AMD Radeon RX 7900 XTX"),
            Unknown
        );
        assert_eq!(
            super::quant_kernel_support("Q4_K_M", "NVIDIA GeForce RTX 3090"),
            Unknown
        );
    }

    #[test]
    fn test_effective_kernel_format_prefers_name_declared_fp4() {
        // The #1084 repo: catalog says AWQ-4bit, name says NVFP4.
        assert_eq!(
            super::effective_kernel_format(
                "AWQ-4bit",
                "TelperionAI/Qwen3.8-27B-NVFP4-AWQ-AutoRound"
            ),
            "NVFP4"
        );
        assert_eq!(
            super::effective_kernel_format("GPTQ-Int4", "amd/MiniMax-M2.1-MXFP4"),
            "MXFP4"
        );
        assert_eq!(
            super::effective_kernel_format("AWQ-4bit", "Qwen/Qwen2.5-7B-Instruct-AWQ"),
            "AWQ-4bit"
        );
    }

    #[test]
    fn test_ram_override_updates_ram_values() {
        let specs = SystemSpecs {
            total_ram_gb: 32.0,
            available_ram_gb: 24.0,
            total_cpu_cores: 8,
            cpu_name: "Test CPU".to_string(),
            has_gpu: true,
            gpu_vram_gb: Some(16.0),
            total_gpu_vram_gb: Some(16.0),
            gpu_available_gb: None,
            gpu_name: Some("Test GPU".to_string()),
            gpu_count: 1,
            unified_memory: false,
            backend: super::GpuBackend::Cuda,
            gpus: vec![super::GpuInfo {
                name: "Test GPU".to_string(),
                vram_gb: Some(16.0),
                backend: super::GpuBackend::Cuda,
                count: 1,
                unified_memory: false,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            }],
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        };

        let overridden = specs.with_ram_override(128.0);
        assert_eq!(overridden.total_ram_gb, 128.0);
        assert!((overridden.available_ram_gb - 115.2).abs() < 0.01);
        // Discrete GPU VRAM unchanged
        assert_eq!(overridden.gpu_vram_gb, Some(16.0));
        assert_eq!(overridden.total_gpu_vram_gb, Some(16.0));
    }

    /// A unified profile on a host with two discrete GPUs describes one
    /// machine: its whole pool backs the GPU, and it must not be split across
    /// the host's cards the way a cluster's pool is.
    #[test]
    fn test_unified_profile_on_multi_gpu_host_keeps_whole_pool() {
        let card = |name: &str, vram: f64| super::GpuInfo {
            name: name.to_string(),
            vram_gb: Some(vram),
            backend: super::GpuBackend::Cuda,
            count: 1,
            unified_memory: false,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        };
        let specs = SystemSpecs {
            total_ram_gb: 64.0,
            available_ram_gb: 48.0,
            total_cpu_cores: 16,
            cpu_name: "Test CPU".to_string(),
            has_gpu: true,
            gpu_vram_gb: Some(24.0),
            total_gpu_vram_gb: Some(48.0),
            gpu_available_gb: None,
            gpu_name: Some("NVIDIA GeForce RTX 4090".to_string()),
            gpu_count: 2,
            unified_memory: false,
            backend: super::GpuBackend::Cuda,
            gpus: vec![
                card("NVIDIA GeForce RTX 4090", 24.0),
                card("NVIDIA GeForce RTX 3090", 24.0),
            ],
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        };

        let profiled = specs.with_profile_capacity(128.0, true);
        assert_eq!(profiled.gpu_vram_gb, Some(128.0));
        assert_eq!(profiled.total_gpu_vram_gb, Some(128.0));

        let halved = profiled.with_ram_percent(50.0);
        assert_eq!(halved.gpu_vram_gb, Some(64.0));
        assert_eq!(halved.total_gpu_vram_gb, Some(64.0));
    }

    #[test]
    fn test_ram_override_unified_memory_updates_gpu() {
        let specs = SystemSpecs {
            total_ram_gb: 36.0,
            available_ram_gb: 30.0,
            total_cpu_cores: 10,
            cpu_name: "Apple M2 Max".to_string(),
            has_gpu: true,
            gpu_vram_gb: Some(36.0),
            total_gpu_vram_gb: Some(36.0),
            gpu_available_gb: Some(27.0),
            gpu_name: Some("Apple M2 Max".to_string()),
            gpu_count: 1,
            unified_memory: true,
            backend: super::GpuBackend::Metal,
            gpus: vec![super::GpuInfo {
                name: "Apple M2 Max".to_string(),
                vram_gb: Some(36.0),
                backend: super::GpuBackend::Metal,
                count: 1,
                unified_memory: true,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            }],
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        };

        let overridden = specs.with_ram_override(96.0);
        assert_eq!(overridden.total_ram_gb, 96.0);
        assert_eq!(overridden.gpu_vram_gb, Some(96.0));
        assert_eq!(overridden.total_gpu_vram_gb, Some(96.0));
        assert_eq!(overridden.gpus[0].vram_gb, Some(96.0));
        assert_eq!(overridden.gpu_available_gb, None);
    }

    #[test]
    fn test_cpu_core_override() {
        let specs = SystemSpecs {
            total_ram_gb: 32.0,
            available_ram_gb: 24.0,
            total_cpu_cores: 8,
            cpu_name: "Test CPU".to_string(),
            has_gpu: false,
            gpu_vram_gb: None,
            total_gpu_vram_gb: None,
            gpu_available_gb: None,
            gpu_name: None,
            gpu_count: 0,
            unified_memory: false,
            backend: super::GpuBackend::CpuX86,
            gpus: vec![],
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        };

        let overridden = specs.with_cpu_core_override(64);
        assert_eq!(overridden.total_cpu_cores, 64);
        // Other fields unchanged
        assert_eq!(overridden.total_ram_gb, 32.0);
        assert_eq!(overridden.available_ram_gb, 24.0);
        assert!(!overridden.has_gpu);
    }

    #[test]
    fn test_parse_rocm_smi_two_different_gpus() {
        let vram_text = include_str!("../tests/fixtures/hardware/rocm/block-vram.txt");
        let product_text = include_str!("../tests/fixtures/hardware/rocm/block-product.txt");

        let gpus = SystemSpecs::parse_rocm_smi_output(vram_text, Some(product_text));

        assert_eq!(gpus.len(), 2, "should detect two distinct GPUs");
        assert!(
            gpus.iter()
                .any(|g| g.name.contains("RX 7600") && g.count == 1),
            "should find RX 7600"
        );
        assert!(
            gpus.iter()
                .any(|g| g.name.contains("R9700") && g.count == 1),
            "should find R9700"
        );

        let rx7600 = gpus.iter().find(|g| g.name.contains("RX 7600")).unwrap();
        let r9700 = gpus.iter().find(|g| g.name.contains("R9700")).unwrap();
        // RX 7600 ~8 GB, R9700 ~32 GB
        assert!(rx7600.vram_gb.unwrap() > 7.0 && rx7600.vram_gb.unwrap() < 9.0);
        assert!(r9700.vram_gb.unwrap() > 31.0 && r9700.vram_gb.unwrap() < 33.0);
    }

    #[test]
    fn test_parse_rocm_smi_identical_gpus_grouped() {
        let vram_text = "\
GPU[0]          : VRAM Total Memory (B): 34208743424
GPU[0]          : VRAM Total Used Memory (B): 100000
GPU[1]          : VRAM Total Memory (B): 34208743424
GPU[1]          : VRAM Total Used Memory (B): 200000";

        let product_text = "\
GPU[0]          : Card Series:          AMD Radeon AI PRO R9700
GPU[1]          : Card Series:          AMD Radeon AI PRO R9700";

        let gpus = SystemSpecs::parse_rocm_smi_output(vram_text, Some(product_text));

        assert_eq!(gpus.len(), 1, "identical GPUs should be grouped");
        assert_eq!(gpus[0].count, 2);
        assert!(gpus[0].name.contains("R9700"));
    }

    #[test]
    fn test_parse_rocm_smi_igpu_filtered() {
        let vram_text = include_str!("../tests/fixtures/hardware/rocm/mixed-vram.txt");
        let product_text = include_str!("../tests/fixtures/hardware/rocm/mixed-product.txt");

        let gpus = SystemSpecs::parse_rocm_smi_output(vram_text, Some(product_text));

        assert_eq!(gpus.len(), 1, "iGPU should be filtered out");
        assert!(gpus[0].name.contains("R9700"));
    }

    #[test]
    fn test_parse_rocm_smi_no_product_text() {
        let vram_text = include_str!("../tests/fixtures/hardware/rocm/block-vram.txt");

        let gpus = SystemSpecs::parse_rocm_smi_output(vram_text, None);

        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "AMD GPU");
        assert_eq!(gpus[0].count, 2);
        assert!(gpus[0].vram_gb.unwrap() > 31.0);
    }

    // Strix Halo (AMD Ryzen AI MAX+) with libdrm_amdgpu.so missing: rocm-smi
    // reports `Card Series: N/A` for the marketing name. That "N/A" must not
    // become the GPU identity — it falls back to a generic "AMD GPU" so the
    // APU-unify step (and, ultimately, the leaderboard) can name it properly.
    #[test]
    fn test_parse_rocm_smi_na_product_name_falls_back() {
        let vram_text = "\
GPU[0]          : VRAM Total Memory (B): 68719476736
GPU[0]          : VRAM Total Used Memory (B): 53637746688";
        let product_text = "\
GPU[0]          : Card Series:            N/A
GPU[0]          : Card Model:             0x1586
GPU[0]          : Card SKU:               STRXLGEN
GPU[0]          : GFX Version:            gfx1151";

        let gpus = SystemSpecs::parse_rocm_smi_output(vram_text, Some(product_text));

        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "AMD GPU", "N/A must not be used as a name");
        assert!(gpus[0].vram_gb.unwrap() > 63.0);
    }

    #[test]
    fn test_is_placeholder_and_generic_amd_gpu_name() {
        assert!(super::is_placeholder_gpu_name("N/A"));
        assert!(super::is_placeholder_gpu_name(" n/a "));
        assert!(super::is_placeholder_gpu_name("unknown"));
        assert!(!super::is_placeholder_gpu_name("Radeon 8060S"));
        assert!(super::is_generic_amd_gpu_name("AMD GPU"));
        assert!(super::is_generic_amd_gpu_name("AMD/ATI"));
        assert!(super::is_generic_amd_gpu_name("Radeon Graphics"));
        assert!(!super::is_generic_amd_gpu_name("AMD Radeon RX 7900 XTX"));
    }

    // Newer rocm-smi emits a tabular layout instead of one line per field.
    // Models the dual Instinct MI50 setup from issue #638 (both cards share
    // the same product name and 32 GB VRAM), which the block-only parser
    // collapsed to a single card.
    #[test]
    fn test_parse_rocm_smi_tabular_identical_gpus() {
        let vram_text = include_str!("../tests/fixtures/hardware/rocm/tabular-vram.txt");
        let product_text = include_str!("../tests/fixtures/hardware/rocm/tabular-product.txt");

        let gpus = SystemSpecs::parse_rocm_smi_output(vram_text, Some(product_text));

        assert_eq!(gpus.len(), 1, "identical tabular GPUs should be grouped");
        assert_eq!(gpus[0].count, 2, "both MI50s should be detected");
        assert!(gpus[0].name.contains("MI50"), "name: {}", gpus[0].name);
        assert!(gpus[0].vram_gb.unwrap() > 31.0 && gpus[0].vram_gb.unwrap() < 33.0);
    }

    #[test]
    fn test_parse_rocm_smi_tabular_two_different_gpus() {
        let vram_text = "\
Device  Node  VRAM Total Memory (B)   VRAM Total Used Memory (B)
0       2     8573157376              60448768
1       1     34208743424             33732509696";

        let product_text = "\
Device  Card Series              Card Model
0       AMD Radeon RX 7600       0x7480
1       AMD Radeon AI PRO R9700  0x7551";

        let gpus = SystemSpecs::parse_rocm_smi_output(vram_text, Some(product_text));

        assert_eq!(gpus.len(), 2, "should detect two distinct tabular GPUs");
        let rx7600 = gpus.iter().find(|g| g.name.contains("RX 7600")).unwrap();
        let r9700 = gpus.iter().find(|g| g.name.contains("R9700")).unwrap();
        assert_eq!(rx7600.count, 1);
        assert_eq!(r9700.count, 1);
        assert!(rx7600.vram_gb.unwrap() > 7.0 && rx7600.vram_gb.unwrap() < 9.0);
        assert!(r9700.vram_gb.unwrap() > 31.0 && r9700.vram_gb.unwrap() < 33.0);
    }

    // Tabular VRAM without parseable product names still yields the right
    // count (names fall back to "AMD GPU" but cards are not lost).
    #[test]
    fn test_parse_rocm_smi_tabular_vram_no_names() {
        let vram_text = include_str!("../tests/fixtures/hardware/rocm/tabular-vram.txt");

        let gpus = SystemSpecs::parse_rocm_smi_output(vram_text, None);

        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].count, 2);
        assert_eq!(gpus[0].name, "AMD GPU");
    }

    #[test]
    fn test_parse_rocm_smi_malformed_fixture() {
        let malformed = include_str!("../tests/fixtures/hardware/rocm/malformed.txt");
        assert!(SystemSpecs::parse_rocm_smi_output(malformed, Some(malformed)).is_empty());
    }

    // Regression for issue #638 (keyz182): verbatim rocm-smi block output
    // from a mixed system — a 32 GB MI50 that reports the generic
    // `Card Series: AMD Radeon Graphics`, a 16 GB MI50 with the proper
    // Instinct name, and a 512 MB Cezanne iGPU. The generic-named 32 GB
    // card must survive both the iGPU VRAM filter and prefer_discrete_gpus,
    // and must not be grouped with the iGPU that shares its generic name.
    #[test]
    fn test_parse_rocm_smi_mixed_mi50s_generic_name_and_igpu() {
        let vram_text = "\
============================ ROCm System Management Interface ============================
================================== Memory Usage (Bytes) ==================================
GPU[0]\t\t: VRAM Total Memory (B): 34342961152
GPU[0]\t\t: VRAM Total Used Memory (B): 25227759616
GPU[1]\t\t: VRAM Total Memory (B): 17163091968
GPU[1]\t\t: VRAM Total Used Memory (B): 7695077376
GPU[2]\t\t: VRAM Total Memory (B): 536870912
GPU[2]\t\t: VRAM Total Used Memory (B): 18165760
==========================================================================================
================================== End of ROCm SMI Log ===================================";

        let product_text = "\
============================ ROCm System Management Interface ============================
====================================== Product Info ======================================
GPU[0]\t\t: Card Series: \t\tAMD Radeon Graphics
GPU[0]\t\t: Card Model: \t\t0x66a0
GPU[0]\t\t: Card Vendor: \t\tAdvanced Micro Devices, Inc. [AMD/ATI]
GPU[0]\t\t: Card SKU: \t\tD1640200
GPU[0]\t\t: Subsystem ID: \t0x081e
GPU[0]\t\t: Device Rev: \t\t0x00
GPU[0]\t\t: Node ID: \t\t1
GPU[0]\t\t: GUID: \t\t45854
GPU[0]\t\t: GFX Version: \t\tgfx906
GPU[1]\t\t: Card Series: \t\tAMD Instinct MI60 / MI50
GPU[1]\t\t: Card Model: \t\t0x66a1
GPU[1]\t\t: Card Vendor: \t\tAdvanced Micro Devices, Inc. [AMD/ATI]
GPU[1]\t\t: Card SKU: \t\tD1631400
GPU[1]\t\t: Subsystem ID: \t0x0834
GPU[1]\t\t: Device Rev: \t\t0x02
GPU[1]\t\t: Node ID: \t\t2
GPU[1]\t\t: GUID: \t\t28640
GPU[1]\t\t: GFX Version: \t\tgfx906
GPU[2]\t\t: Card Series: \t\tAMD Radeon Graphics
GPU[2]\t\t: Card Model: \t\t0x1638
GPU[2]\t\t: Card Vendor: \t\tAdvanced Micro Devices, Inc. [AMD/ATI]
GPU[2]\t\t: Card SKU: \t\tCEZANNE
GPU[2]\t\t: Subsystem ID: \t0x1636
GPU[2]\t\t: Device Rev: \t\t0xc8
GPU[2]\t\t: Node ID: \t\t3
GPU[2]\t\t: GUID: \t\t48746
GPU[2]\t\t: GFX Version: \t\tgfx90c
==========================================================================================
================================== End of ROCm SMI Log ===================================";

        let gpus = SystemSpecs::parse_rocm_smi_output(vram_text, Some(product_text));

        assert_eq!(
            gpus.len(),
            2,
            "both MI50s must be detected, iGPU excluded: {gpus:?}"
        );
        let big = gpus
            .iter()
            .find(|g| g.vram_gb.unwrap_or(0.0) > 30.0)
            .expect("32 GB MI50 missing");
        let small = gpus
            .iter()
            .find(|g| {
                let v = g.vram_gb.unwrap_or(0.0);
                v > 15.0 && v < 17.0
            })
            .expect("16 GB MI50 missing");
        // Generic name disambiguated with the GFX version.
        assert_eq!(big.name, "AMD Radeon Graphics (gfx906)");
        assert!(small.name.contains("MI60 / MI50"));

        // The generic-named 32 GB accelerator must survive the global
        // discrete-preference filter alongside the properly named card.
        let filtered = SystemSpecs::prefer_discrete_gpus(gpus);
        assert_eq!(
            filtered.len(),
            2,
            "prefer_discrete_gpus must not drop a 32 GB accelerator: {filtered:?}"
        );
    }

    #[test]
    fn test_mixed_gpu_fixtures_deduplicate_and_sort_sources() {
        let rocm_vram = include_str!("../tests/fixtures/hardware/mixed/rocm-vram.txt");
        let rocm_product = include_str!("../tests/fixtures/hardware/mixed/rocm-product.txt");
        let vulkan = include_str!("../tests/fixtures/hardware/mixed/vulkan-summary.txt");

        let rocm = SystemSpecs::parse_rocm_smi_output(rocm_vram, Some(rocm_product));
        let vulkan = SystemSpecs::parse_vulkan_gpus(vulkan);
        let gpus = SystemSpecs::merge_gpu_sources(rocm, vulkan);

        assert_eq!(
            gpus.len(),
            3,
            "duplicate AMD reports were not merged: {gpus:?}"
        );
        assert_eq!(gpus[0].name, "AMD Radeon RX 7900 XTX");
        assert_eq!(gpus[0].vram_gb, Some(24.0));
        assert_eq!(gpus[0].count, 1);
        assert_eq!(
            gpus.iter()
                .filter(|gpu| gpu.name.contains("7900 XTX"))
                .count(),
            1,
            "the ROCm and Vulkan reports must merge once"
        );
        assert!(
            gpus.iter()
                .any(|gpu| gpu.name.contains("7800 XT") && gpu.count == 1),
            "a distinct AMD GPU must remain present"
        );
        assert!(
            gpus.iter()
                .any(|gpu| gpu.name == "NVIDIA GeForce RTX 4070" && gpu.count == 1),
            "a distinct NVIDIA GPU must remain present"
        );
    }

    #[test]
    fn test_invalid_gpu_fixture_does_not_remove_valid_source() {
        let rocm_vram = include_str!("../tests/fixtures/hardware/mixed/rocm-vram.txt");
        let rocm_product = include_str!("../tests/fixtures/hardware/mixed/rocm-product.txt");
        let malformed = include_str!("../tests/fixtures/hardware/mixed/vulkan-malformed.txt");

        let rocm = SystemSpecs::parse_rocm_smi_output(rocm_vram, Some(rocm_product));
        let malformed = SystemSpecs::parse_vulkan_gpus(malformed);
        let gpus = SystemSpecs::merge_gpu_sources(rocm, malformed);

        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "AMD Radeon RX 7900 XTX");
        assert_eq!(gpus[0].vram_gb, Some(24.0));
    }

    // Real `lspci -nnD` line from a Lunar Lake laptop (Core Ultra 7 258V,
    // Arc 140V iGPU): must classify as integrated/unified with the RAM pool,
    // not a 0-VRAM discrete device (issue #609 family).
    #[test]
    fn test_parse_intel_igpu_from_lspci_lunar_lake() {
        let text = "0000:00:02.0 VGA compatible controller [0300]: Intel Corporation Core Ultra 200V Series Processors Arc Graphics 130V/140V GPU [8086:64a0] (rev 04)";
        let gpus = SystemSpecs::parse_intel_gpus_from_lspci(text, 32.0, |_| None, |_| None);
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert_eq!(gpus[0].name, "Intel Arc Graphics 130V/140V (integrated)");
        assert!(gpus[0].unified_memory);
        assert_eq!(gpus[0].vram_gb, Some(32.0));
    }

    // Discrete Arc cards enumerate behind a bridge (nonzero bus). Their
    // dedicated VRAM comes from the sysfs lookup keyed by PCI address; when
    // the lookup has nothing (e.g. driver not bound), VRAM stays None but the
    // card must still be detected and named (issue #609).
    #[test]
    fn test_parse_intel_dgpu_from_lspci() {
        let a770 = "0000:03:00.0 VGA compatible controller [0300]: Intel Corporation DG2 [Arc A770] [8086:56a0] (rev 08)";
        let gpus = SystemSpecs::parse_intel_gpus_from_lspci(a770, 32.0, |_| None, |_| None);
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert_eq!(gpus[0].name, "Intel Arc A770");
        assert!(!gpus[0].unified_memory);
        assert_eq!(gpus[0].vram_gb, None);

        let b70 = "0000:03:00.0 VGA compatible controller [0300]: Intel Corporation Battlemage G21 [Arc Pro B70] [8086:e211]";
        let gpus = SystemSpecs::parse_intel_gpus_from_lspci(
            b70,
            32.0,
            |addr| {
                assert_eq!(addr, "0000:03:00.0");
                Some(24.0)
            },
            |_| None,
        );
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert_eq!(gpus[0].name, "Intel Arc Pro B70");
        assert!(!gpus[0].unified_memory);
        assert_eq!(gpus[0].vram_gb, Some(24.0));
    }

    // Dual-card setup from issue #609: each card gets its own entry with
    // per-address VRAM, so total_gpu_vram_gb aggregation sees both.
    #[test]
    fn test_parse_intel_dual_dgpu_from_lspci() {
        let text = "\
0000:03:00.0 VGA compatible controller [0300]: Intel Corporation Battlemage G21 [Arc Pro B70] [8086:e211]
0000:04:00.0 VGA compatible controller [0300]: Intel Corporation Battlemage G21 [Arc Pro B70] [8086:e211]";
        let gpus = SystemSpecs::parse_intel_gpus_from_lspci(text, 32.0, |_| Some(24.0), |_| None);
        assert_eq!(gpus.len(), 2, "{gpus:?}");
        for gpu in &gpus {
            assert_eq!(gpu.name, "Intel Arc Pro B70");
            assert_eq!(gpu.vram_gb, Some(24.0));
            assert!(!gpu.unified_memory);
        }
    }

    #[test]
    fn test_parse_intel_igpu_and_dgpu_together() {
        let text = "\
0000:00:02.0 VGA compatible controller [0300]: Intel Corporation Alder Lake-P GT2 [Iris Xe Graphics] [8086:46a6] (rev 0c)
0000:03:00.0 VGA compatible controller [0300]: Intel Corporation DG2 [Arc A770] [8086:56a0] (rev 08)";
        let gpus = SystemSpecs::parse_intel_gpus_from_lspci(text, 64.0, |_| Some(16.0), |_| None);
        assert_eq!(gpus.len(), 2, "{gpus:?}");
        assert!(gpus[0].unified_memory && gpus[0].name.contains("(integrated)"));
        assert_eq!(gpus[0].vram_gb, Some(64.0), "iGPU shares the RAM pool");
        assert_eq!(gpus[1].name, "Intel Arc A770");
        assert!(!gpus[1].unified_memory);
        assert_eq!(gpus[1].vram_gb, Some(16.0));
    }

    // ── issue #964: legacy Intel iGPUs are not inference GPUs ────────

    // Fixture from issue #964 (sean-abbott): a Coffee Lake UHD 630 at
    // 00:02.0 on a CPU-only box was reported as a 46.88 GB unified-memory
    // SYCL GPU — the whole RAM pool echoed back as VRAM — while every
    // Ollama load ran at 100% CPU. It must not be a GPU at all.
    #[test]
    fn test_parse_intel_lspci_skips_legacy_uhd_igpu() {
        let text = "0000:00:02.0 VGA compatible controller [0300]: Intel Corporation CoffeeLake-S GT2 [UHD Graphics 630] [8086:3e92]";
        let gpus = SystemSpecs::parse_intel_gpus_from_lspci(
            text,
            46.879_173_278_808_594,
            |_| None,
            |_| None,
        );
        assert!(gpus.is_empty(), "{gpus:?}");

        for text in [
            "00:02.0 VGA compatible controller [0300]: Intel Corporation Haswell-ULT Integrated Graphics Controller [8086:0a16] (rev 0b)",
            "00:02.0 VGA compatible controller [0300]: Intel Corporation 2nd Generation Core Processor Family Integrated Graphics Controller [8086:0126]",
            "00:02.0 VGA compatible controller [0300]: Intel Corporation 3rd Gen Core processor Graphics Controller [8086:0166]",
            "00:02.0 VGA compatible controller [0300]: Intel Corporation Xeon E3-1200 v3/4th Gen Core Processor Integrated Graphics Controller [8086:0412]",
        ] {
            let gpus = SystemSpecs::parse_intel_gpus_from_lspci(text, 7.63, |_| None, |_| None);
            assert!(gpus.is_empty(), "{text}: {gpus:?}");
        }

        // Alongside a discrete card the legacy iGPU is dropped and the card
        // is kept, as on Windows (#840).
        let text = "\
0000:00:02.0 VGA compatible controller [0300]: Intel Corporation Raptor Lake-S UHD Graphics [8086:a780] (rev 04)
0000:03:00.0 VGA compatible controller [0300]: Intel Corporation DG2 [Arc A770] [8086:56a0] (rev 08)";
        let gpus = SystemSpecs::parse_intel_gpus_from_lspci(text, 64.0, |_| Some(16.0), |_| None);
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert_eq!(gpus[0].name, "Intel Arc A770");
    }

    #[test]
    fn test_legacy_intel_lspci_does_not_fall_back_to_sysfs() {
        let root = std::env::temp_dir().join(format!(
            "llmfit-test-legacy-intel-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let device = root.join("card0/device");
        std::fs::create_dir_all(&device).unwrap();
        std::fs::write(device.join("vendor"), "0x8086").unwrap();

        let text = "00:02.0 VGA compatible controller [0300]: Intel Corporation Haswell-ULT Integrated Graphics Controller [8086:0a16] (rev 0b)";
        let gpus = SystemSpecs::detect_intel_gpus_with_sources(7.63, Some(text), &root);
        assert!(gpus.is_empty(), "{gpus:?}");

        let fallback = SystemSpecs::detect_intel_gpus_with_sources(7.63, None, &root);
        assert_eq!(fallback.len(), 1, "{fallback:?}");
        assert_eq!(fallback[0].name, "Intel Graphics");
        std::fs::remove_dir_all(root).unwrap();
    }

    // The Vulkan fallback runs after the lspci path and would otherwise
    // re-add the same iGPU under its Mesa name.
    #[test]
    fn test_parse_vulkan_gpus_skips_legacy_intel_igpu() {
        let text = "GPU0:\n\tdeviceName = Intel(R) UHD Graphics 630 (CFL GT2)\n";
        assert!(SystemSpecs::parse_vulkan_gpus(text).is_empty());

        let text = "GPU0:\n\tdeviceName = Intel(R) Arc(tm) Graphics (LNL)\n";
        assert_eq!(SystemSpecs::parse_vulkan_gpus(text).len(), 1);
    }

    #[test]
    fn test_is_legacy_intel_igpu_name() {
        let legacy = SystemSpecs::is_legacy_intel_igpu_name;
        assert!(legacy("Intel(R) HD Graphics 4000"));
        assert!(legacy("Intel CoffeeLake-S GT2 [UHD Graphics 630]"));
        assert!(legacy("Intel(R) UHD Graphics 770"));
        assert!(legacy("Intel Haswell-ULT Integrated Graphics Controller"));
        assert!(legacy(
            "Intel 2nd Generation Core Processor Family Integrated Graphics Controller"
        ));
        assert!(legacy("Intel 3rd Gen Core processor Graphics Controller"));
        assert!(legacy(
            "Intel Xeon E3-1200 v3/4th Gen Core Processor Integrated Graphics Controller"
        ));
        // Capable integrated and discrete parts are untouched.
        assert!(!legacy("Intel Alder Lake-P Integrated Graphics Controller"));
        assert!(!legacy("Intel Alder Lake-P GT2 [Iris Xe Graphics]"));
        assert!(!legacy("Intel Arc Graphics 130V/140V"));
        assert!(!legacy("Intel Arc A770"));
        assert!(!legacy("AMD Radeon Graphics"));
    }

    // xe driver sysfs layout: per-tile physical_vram_size_bytes under the PCI
    // device directory. i915 layout: drm/cardN/lmem_total_bytes. Both must
    // yield the card's dedicated VRAM; an iGPU-like tree (neither file) must
    // yield None.
    #[test]
    fn test_intel_dgpu_vram_from_sysfs_layouts() {
        let root = std::env::temp_dir().join(format!(
            "llmfit-test-intel-sysfs-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));

        // Directory names avoid PCI-address colons — invalid in Windows
        // filenames, and the function only cares about the tree layout.
        // xe: two tiles of 12 GiB each → 24 GiB total.
        let xe_dev = root.join("xe-dev");
        std::fs::create_dir_all(xe_dev.join("tile0")).unwrap();
        std::fs::create_dir_all(xe_dev.join("tile1")).unwrap();
        let tile_bytes = (12u64 * 1024 * 1024 * 1024).to_string();
        std::fs::write(xe_dev.join("tile0/physical_vram_size_bytes"), &tile_bytes).unwrap();
        std::fs::write(xe_dev.join("tile1/physical_vram_size_bytes"), &tile_bytes).unwrap();
        assert_eq!(
            SystemSpecs::intel_dgpu_vram_gb_from_pci_dir(&xe_dev),
            Some(24.0)
        );

        // i915 discrete: lmem_total_bytes under the DRM card node.
        let i915_dev = root.join("i915-dev");
        std::fs::create_dir_all(i915_dev.join("drm/card1")).unwrap();
        std::fs::write(
            i915_dev.join("drm/card1/lmem_total_bytes"),
            (16u64 * 1024 * 1024 * 1024).to_string(),
        )
        .unwrap();
        assert_eq!(
            SystemSpecs::intel_dgpu_vram_gb_from_pci_dir(&i915_dev),
            Some(16.0)
        );

        // iGPU: DRM card node exists but no VRAM files anywhere.
        let igpu_dev = root.join("igpu-dev");
        std::fs::create_dir_all(igpu_dev.join("drm/card0")).unwrap();
        assert_eq!(
            SystemSpecs::intel_dgpu_vram_gb_from_pci_dir(&igpu_dev),
            None
        );

        std::fs::remove_dir_all(&root).ok();
    }

    // Mesa/Vulkan reports Intel devices by codename ("(LNL)") — must dedupe
    // against the lspci-derived integrated entry, but a discrete Arc with a
    // model number must NOT be swallowed by the iGPU entry.
    #[test]
    fn test_is_same_gpu_name_intel_igpu_vs_vulkan_codename() {
        assert!(SystemSpecs::is_same_gpu_name(
            "Intel Arc Graphics 130V/140V (integrated)",
            "Intel(R) Arc(tm) Graphics (LNL)"
        ));
        assert!(!SystemSpecs::is_same_gpu_name(
            "Intel Arc Graphics 130V/140V (integrated)",
            "Intel(R) Arc(tm) A770 Graphics"
        ));
        assert!(SystemSpecs::is_same_gpu_name(
            "Intel Arc A770",
            "Intel(R) Arc(tm) A770 Graphics"
        ));
    }

    // Arc Pro cards have 2-digit model numbers ("B70") that the 3-5 digit
    // extractor drops — the lspci name and the Vulkan/Level Zero name must
    // still dedupe via letter-prefixed model tokens (issue #609).
    #[test]
    fn test_is_same_gpu_name_intel_arc_pro_two_digit_model() {
        assert!(SystemSpecs::is_same_gpu_name(
            "Intel Arc Pro B70",
            "Intel(R) Arc(TM) Pro B70 Graphics"
        ));
        assert!(!SystemSpecs::is_same_gpu_name(
            "Intel Arc Pro B70",
            "Intel(R) Arc(TM) Pro B60 Graphics"
        ));
        // A dGPU with a model token must not be swallowed by an iGPU entry.
        assert!(!SystemSpecs::is_same_gpu_name(
            "Intel Arc Graphics 130V/140V (integrated)",
            "Intel(R) Arc(TM) Pro B70 Graphics"
        ));
    }

    // Issue #1449 on Linux: where lspci has no name for the Panther Lake iGPU
    // it is "Intel Device (integrated)", and Vulkan calls the same chip
    // "Intel(R) Arc(tm) B390 (PTL)" (Mesa's name). That is one GPU, while a
    // discrete Battlemage card beside it is not.
    #[test]
    fn test_is_same_gpu_name_panther_lake_igpu() {
        assert!(SystemSpecs::is_same_gpu_name(
            "Intel Device (integrated)",
            "Intel(R) Arc(tm) B390 (PTL)"
        ));
        assert!(!SystemSpecs::is_same_gpu_name(
            "Intel Device (integrated)",
            "Intel(R) Arc(tm) B580 Graphics (BMG G21)"
        ));

        let lspci = "0000:00:02.0 VGA compatible controller [0300]: \
                     Intel Corporation Device [8086:b080]";
        let vulkan = "GPU0:\n\tdeviceName         = Intel(R) Arc(tm) B390 (PTL)\n";
        let gpus = SystemSpecs::finish_detected_gpus(
            SystemSpecs::merge_gpu_sources(
                SystemSpecs::parse_intel_gpus_from_lspci(lspci, 31.5, |_| None, |_| None),
                SystemSpecs::parse_vulkan_gpus(vulkan),
            ),
            &[],
            31.5,
            None,
        );
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert!(gpus[0].unified_memory, "{gpus:?}");
        assert_eq!(gpus[0].vram_gb, Some(31.5));
    }

    #[test]
    fn test_prefer_discrete_gpus_drops_small_generic_radeon_keeps_large() {
        use super::GpuBackend;
        let mk = |name: &str, vram: f64| super::GpuInfo {
            name: name.to_string(),
            vram_gb: Some(vram),
            backend: GpuBackend::Rocm,
            count: 1,
            unified_memory: false,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        };
        let gpus = vec![
            mk("AMD Radeon Graphics", 32.0), // mislabeled MI50-class accelerator
            mk("AMD Radeon(TM) Graphics", 0.5), // true APU iGPU
            mk("AMD Instinct MI60 / MI50", 16.0),
        ];
        let result = SystemSpecs::prefer_discrete_gpus(gpus);
        assert_eq!(result.len(), 2, "{result:?}");
        assert!(result.iter().any(|g| g.vram_gb == Some(32.0)));
        assert!(result.iter().any(|g| g.name.contains("Instinct")));
    }

    // ── Windows VRAM: WMI 32-bit cap and registry override (#830) ─────

    // Anonymous PowerShell fixture covers direct WMI values, an integrated
    // GPU, the 32-bit AdapterRAM cap, and malformed rows without executing WMI.
    #[test]
    fn test_parse_windows_gpu_fixture() {
        let text = include_str!("../tests/fixtures/hardware/windows/win32-video-controller.txt");
        let gpus = SystemSpecs::parse_windows_gpu_list(text);
        let names = gpus.iter().map(|gpu| gpu.name.as_str()).collect::<Vec<_>>();

        assert_eq!(
            names,
            vec![
                "NVIDIA GeForce RTX 4070",
                "AMD Radeon 780M Graphics",
                "AMD Radeon AI PRO R9700",
                "AMD Radeon PRO V710",
            ],
            "malformed rows must be ignored: {gpus:?}"
        );

        let rtx4070 = &gpus[0];
        assert_eq!(rtx4070.backend, super::GpuBackend::Cuda);
        assert_eq!(rtx4070.vram_gb, Some(12.0));

        let integrated = &gpus[1];
        assert_eq!(integrated.backend, super::GpuBackend::Vulkan);
        assert_eq!(integrated.vram_gb, Some(2.0));
        assert!(SystemSpecs::is_integrated_gpu(
            &integrated.name,
            integrated.vram_gb
        ));

        let capped = &gpus[2];
        assert_eq!(capped.backend, super::GpuBackend::Vulkan);
        assert_eq!(capped.vram_gb, Some(32.0));
        assert!(!SystemSpecs::is_integrated_gpu(
            &capped.name,
            capped.vram_gb
        ));
    }

    // Regression for #840: Win32_VideoController reports its shared-memory
    // aperture as AdapterRAM, but Intel HD Graphics predates the supported
    // oneAPI integrated-GPU generations. It must not create a standalone SYCL
    // memory pool and route model fits through GPU mode.
    #[test]
    fn test_parse_windows_gpu_list_skips_legacy_intel_hd_graphics() {
        let legacy_only =
            SystemSpecs::parse_windows_gpu_list("Intel(R) HD Graphics 4000|2158112768\n");
        assert!(legacy_only.is_empty(), "{legacy_only:?}");

        let gpus = SystemSpecs::parse_windows_gpu_list(
            "Intel(R) HD Graphics 4000|2158112768\n\
             NVIDIA GeForce RTX 4090|4293918720\n",
        );

        assert_eq!(
            gpus.len(),
            1,
            "legacy Intel iGPU was treated as usable: {gpus:?}"
        );
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(gpus[0].backend, super::GpuBackend::Cuda);
    }

    #[test]
    fn test_estimate_vram_radeon_ai_pro_r9700() {
        assert_eq!(
            super::estimate_vram_from_name("AMD Radeon AI PRO R9700"),
            32.0
        );
        // The RDNA 4 consumer parts must keep their own sizes.
        assert_eq!(
            super::estimate_vram_from_name("AMD Radeon RX 9070 XT"),
            16.0
        );
        assert_eq!(
            super::estimate_vram_from_name("AMD Radeon RX 9060 XT"),
            16.0
        );
    }

    #[test]
    fn test_parse_windows_registry_vram_fixture() {
        let text = include_str!("../tests/fixtures/hardware/windows/registry-vram.txt");
        let entries = SystemSpecs::parse_windows_registry_vram(text);

        assert_eq!(
            entries,
            vec![
                ("AMD Radeon PRO V710".to_string(), 30064771072),
                ("NVIDIA GeForce RTX 4070".to_string(), 12884901888),
            ]
        );
    }

    // Issue #1180: one access-denied subkey under the display class makes
    // PowerShell exit 1 even though stdout already holds every adapter's
    // size. The values must still be used rather than discarded.
    #[test]
    #[cfg(any(unix, windows))]
    fn test_registry_vram_output_kept_on_nonzero_exit() {
        #[cfg(unix)]
        let status = {
            use std::os::unix::process::ExitStatusExt;
            std::process::ExitStatus::from_raw(1 << 8)
        };
        #[cfg(windows)]
        let status = {
            use std::os::windows::process::ExitStatusExt;
            std::process::ExitStatus::from_raw(1)
        };
        assert_eq!(status.code(), Some(1));

        let output = std::process::Output {
            status,
            stdout: b"Intel(R) UHD Graphics 770|1073741824\r\n\
                      Intel(R) Arc(TM) A770 Graphics|16106127360\r\n"
                .to_vec(),
            stderr: Vec::new(),
        };
        let entries = super::parse_windows_registry_vram_output(&output);
        assert_eq!(
            entries,
            vec![
                ("Intel(R) UHD Graphics 770".to_string(), 1073741824),
                ("Intel(R) Arc(TM) A770 Graphics".to_string(), 16106127360),
            ]
        );

        let gpus = SystemSpecs::parse_windows_gpu_list(
            "Intel(R) UHD Graphics 770|1073741824\n\
             Intel(R) Arc(TM) A770 Graphics|4293918720\n",
        );
        let gpus = SystemSpecs::apply_registry_vram(gpus, &entries);
        let arc = gpus
            .iter()
            .find(|g| g.name == "Intel(R) Arc(TM) A770 Graphics")
            .expect("Arc A770 should be detected");
        assert_eq!(arc.vram_gb, Some(15.0));
    }

    // The WDK documents HardwareInformation.MemorySize in megabytes while WMI
    // treats the same value as bytes. A driver that writes megabytes must not
    // be allowed to overwrite a sane estimate with a few kilobytes, so values
    // below the plausibility floor are dropped and the estimate survives.
    #[test]
    fn test_parse_windows_registry_vram_rejects_megabyte_units() {
        let entries = SystemSpecs::parse_windows_registry_vram("Some Adapter|8192\n");
        assert!(entries.is_empty(), "{entries:?}");

        let gpus = SystemSpecs::parse_windows_gpu_list("AMD Radeon AI PRO R9700|4293918720\n");
        let gpus = SystemSpecs::apply_registry_vram(gpus, &entries);
        assert_eq!(
            gpus[0].vram_gb,
            Some(32.0),
            "a bogus value overwrote a good one"
        );
    }

    // The registry value is driver-published and 64-bit wide, so it wins over
    // both the capped AdapterRAM and the name-table estimate.
    #[test]
    fn test_registry_vram_overrides_wmi_estimate() {
        let gpus = SystemSpecs::parse_windows_gpu_list("AMD Radeon AI PRO R9700|4293918720\n");
        let registry = vec![("AMD Radeon AI PRO R9700".to_string(), 34359738368u64)];
        let gpus = SystemSpecs::apply_registry_vram(gpus, &registry);
        assert_eq!(gpus[0].vram_gb, Some(32.0));
    }

    // A card the name table does not know at all still gets the right size
    // once the registry fixture is applied.
    #[test]
    fn test_registry_vram_rescues_unknown_card() {
        let wmi = include_str!("../tests/fixtures/hardware/windows/win32-video-controller.txt");
        let registry = include_str!("../tests/fixtures/hardware/windows/registry-vram.txt");
        let gpus = SystemSpecs::parse_windows_gpu_list(wmi);
        let before = gpus
            .iter()
            .find(|gpu| gpu.name == "AMD Radeon PRO V710")
            .expect("fixture GPU should be parsed");
        assert_eq!(before.vram_gb, Some(8.0), "expected the generic guess");

        let registry = SystemSpecs::parse_windows_registry_vram(registry);
        let gpus = SystemSpecs::apply_registry_vram(gpus, &registry);
        let after = gpus
            .iter()
            .find(|gpu| gpu.name == "AMD Radeon PRO V710")
            .expect("fixture GPU should remain present");
        assert_eq!(after.vram_gb, Some(28.0));
    }

    // Drivers that expose the adapter under a slightly different description
    // in WMI than in the registry must still match.
    #[test]
    fn test_registry_vram_matches_on_substring() {
        let gpus = SystemSpecs::parse_windows_gpu_list("AMD Radeon AI PRO R9700|4293918720\n");
        let registry = vec![("Radeon AI PRO R9700".to_string(), 34359738368u64)];
        let gpus = SystemSpecs::apply_registry_vram(gpus, &registry);
        assert_eq!(gpus[0].vram_gb, Some(32.0));
    }

    // An unrelated registry entry must not be applied to the wrong adapter,
    // and an empty dump must leave detection untouched.
    #[test]
    fn test_registry_vram_leaves_unmatched_gpus_alone() {
        let gpus = SystemSpecs::parse_windows_gpu_list("NVIDIA GeForce RTX 4090|4293918720\n");
        assert_eq!(gpus[0].vram_gb, Some(24.0));

        let registry = vec![("AMD Radeon AI PRO R9700".to_string(), 34359738368u64)];
        let matched = SystemSpecs::apply_registry_vram(gpus.clone(), &registry);
        assert_eq!(matched[0].vram_gb, Some(24.0), "matched the wrong adapter");

        let untouched = SystemSpecs::apply_registry_vram(gpus, &[]);
        assert_eq!(untouched[0].vram_gb, Some(24.0));
    }

    // Multi-GPU hosts must pair each adapter with its own registry entry.
    #[test]
    fn test_registry_vram_multi_gpu_pairing() {
        let gpus = SystemSpecs::parse_windows_gpu_list(
            "AMD Radeon AI PRO R9700|4293918720\nNVIDIA GeForce RTX 4090|4293918720\n",
        );
        let registry = vec![
            ("NVIDIA GeForce RTX 4090".to_string(), 25769803776u64),
            ("AMD Radeon AI PRO R9700".to_string(), 34359738368u64),
        ];
        let gpus = SystemSpecs::apply_registry_vram(gpus, &registry);
        assert_eq!(gpus[0].vram_gb, Some(32.0));
        assert_eq!(gpus[1].vram_gb, Some(24.0));
    }

    // An adapter name that partially matches two registry entries is
    // ambiguous; binding it to either one would be a guess, so detection
    // keeps its own estimate instead.
    #[test]
    fn test_registry_vram_ignores_ambiguous_partial_match() {
        let registry = vec![
            ("NVIDIA GeForce RTX 4090 Ti".to_string(), 25769803776u64),
            (
                "NVIDIA GeForce RTX 4090 Laptop GPU".to_string(),
                17179869184,
            ),
        ];
        assert_eq!(
            SystemSpecs::match_registry_vram("NVIDIA GeForce RTX 4090", &registry),
            None
        );
        // With only one of them present the partial match is unambiguous.
        assert_eq!(
            SystemSpecs::match_registry_vram("NVIDIA GeForce RTX 4090", &registry[..1]),
            Some(25769803776)
        );
    }

    // Exact matching must win over a partial that would otherwise be
    // ambiguous, so a real 4090 alongside a 4090 Ti still resolves.
    #[test]
    fn test_registry_vram_exact_match_beats_partial() {
        let registry = vec![
            ("NVIDIA GeForce RTX 4090 Ti".to_string(), 34359738368u64),
            ("NVIDIA GeForce RTX 4090".to_string(), 25769803776),
        ];
        assert_eq!(
            SystemSpecs::match_registry_vram("NVIDIA GeForce RTX 4090", &registry),
            Some(25769803776)
        );
    }

    // WMI and the registry decorate the same adapter differently; neither
    // string contains the other, so normalization has to bridge them.
    #[test]
    fn test_registry_vram_matches_across_trademark_markers() {
        let registry = vec![("AMD Radeon Graphics".to_string(), 2147483648u64)];
        assert_eq!(
            SystemSpecs::match_registry_vram("AMD Radeon(TM)  Graphics", &registry),
            Some(2147483648)
        );
    }

    // The symbol forms of the same decoration. PowerShell 5.1 writes stdout in
    // the console OEM codepage, so a ™ or ® survives the lossy decode as
    // U+FFFD; matching must see through the replacement character too, or the
    // registry override is unreachable for those adapters.
    #[test]
    fn test_registry_vram_matches_across_symbol_and_mangled_markers() {
        let registry = vec![("AMD Radeon Graphics".to_string(), 2147483648u64)];
        for name in [
            "AMD Radeon\u{2122} Graphics",
            "AMD Radeon\u{00ae} Graphics",
            "AMD Radeon\u{fffd} Graphics",
            "AMD  Radeon Graphics",
        ] {
            assert_eq!(
                SystemSpecs::match_registry_vram(name, &registry),
                Some(2147483648),
                "failed to match {name:?}"
            );
        }
    }

    // Stripping punctuation must not fuse "(TM)" into the preceding word,
    // which would leave "radeontm graphics" and break the match it exists
    // to make.
    #[test]
    fn test_normalize_gpu_name_expands_markers_before_stripping() {
        assert_eq!(
            super::normalize_gpu_name_for_match("AMD Radeon(TM) Graphics"),
            "amd radeon graphics"
        );
        assert_eq!(
            super::normalize_gpu_name_for_match("Intel(R) Arc(TM) A770 Graphics"),
            "intel arc a770 graphics"
        );
        // Model identity must survive normalization.
        assert_eq!(
            super::normalize_gpu_name_for_match("AMD Radeon AI PRO R9700"),
            "amd radeon ai pro r9700"
        );
    }

    #[test]
    #[cfg(not(target_os = "windows"))]
    fn test_registry_vram_query_returns_empty_off_windows() {
        assert_eq!(
            super::detect_windows_registry_probe(),
            super::WindowsRegistryProbe::default()
        );
    }

    // ── Windows integrated GPUs as unified memory (#1304) ─────────────

    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

    /// Run fixed `llmfit doctor` text through the steps of `detect_all_gpus`
    /// that a Windows machine reaches, in the same order. The adapter list
    /// goes through `finish_windows_gpus`, is added to `vendor_gpus` (what
    /// `nvidia-smi` found first), passed through the Ryzen AI MAX override,
    /// merged with the `vulkaninfo` devices, and finished by
    /// `finish_detected_gpus`.
    fn windows_gpus_from_probes(
        wmi: &str,
        registry: &str,
        vendor_gpus: &[super::GpuInfo],
        vulkaninfo: &str,
        cpu_name: &str,
        total_ram_gb: f64,
    ) -> Vec<super::GpuInfo> {
        let probe = super::parse_windows_registry_probe_output(&std::process::Output {
            status: std::process::ExitStatus::default(),
            stdout: registry.as_bytes().to_vec(),
            stderr: Vec::new(),
        });
        let wmi_gpus =
            SystemSpecs::finish_windows_gpus(SystemSpecs::parse_windows_gpu_list(wmi), &probe.vram);
        let windows_adapters: Vec<String> = wmi_gpus.iter().map(|gpu| gpu.name.clone()).collect();

        let mut gpus = vendor_gpus.to_vec();
        SystemSpecs::add_windows_adapters(&mut gpus, wmi_gpus);
        SystemSpecs::apply_amd_unified_apu_override(&mut gpus, cpu_name, total_ram_gb);
        let gpus = SystemSpecs::merge_gpu_sources(gpus, SystemSpecs::parse_vulkan_gpus(vulkaninfo));
        let mut gpus = SystemSpecs::finish_detected_gpus(
            gpus,
            &windows_adapters,
            total_ram_gb,
            probe.commit_limit_percent,
        );
        gpus.sort_by(|a, b| {
            let (a, b) = (a.vram_gb.unwrap_or(0.0), b.vram_gb.unwrap_or(0.0));
            b.partial_cmp(&a).unwrap_or(std::cmp::Ordering::Equal)
        });
        gpus
    }

    /// `windows_gpus_from_probes` for a machine with no `vulkaninfo` and a
    /// CPU the Ryzen AI MAX override does not act on.
    fn windows_gpus_from_doctor_text(
        wmi: &str,
        registry: &str,
        vendor_gpus: &[super::GpuInfo],
        total_ram_gb: f64,
    ) -> Vec<super::GpuInfo> {
        windows_gpus_from_probes(wmi, registry, vendor_gpus, "", "", total_ram_gb)
    }

    fn nvidia_smi_gpu(name: &str, vram_gb: f64) -> super::GpuInfo {
        super::GpuInfo {
            name: name.to_string(),
            vram_gb: Some(vram_gb),
            backend: super::GpuBackend::Cuda,
            count: 1,
            unified_memory: false,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        }
    }

    // The reporter's machine: Core Ultra 7 258V, Arc 140V, 32 GB. Both probes
    // hold the same 2 GiB legacy value and the limit is set to 57. The pool
    // must come out at the 17.98 GiB DXGI reports as SharedSystemMemory
    // (19,308,055,019 bytes), and the registry's 2 GiB must not replace it.
    // `vulkaninfo --summary` lists the same chip twice there; it must stay
    // one GPU.
    #[test]
    fn test_windows_intel_igpu_is_unified_with_commit_limit_pool() {
        let total_ram_gb = 33_873_780_736.0 / GIB;
        let gpus = windows_gpus_from_probes(
            "Parsec Virtual Display Adapter|\n\
             Intel(R) Arc(TM) 140V GPU (16GB)|2147479552\n",
            "Intel(R) Arc(TM) 140V GPU (16GB)|2147479552\n\
             SystemPartitionCommitLimitPercentage=57\n",
            &[],
            "GPU0:\n\tdeviceName         = Intel(R) Arc(TM) 140V GPU (16GB)\n\
             GPU1:\n\tdeviceName         = Intel(R) Arc(TM) 140V GPU (16GB)\n",
            "Intel(R) Core(TM) Ultra 7 258V",
            total_ram_gb,
        );

        assert_eq!(gpus.len(), 1, "{gpus:?}");
        let igpu = &gpus[0];
        assert_eq!(igpu.name, "Intel(R) Arc(TM) 140V GPU (16GB)");
        assert_eq!(igpu.backend, super::GpuBackend::Sycl);
        assert_eq!(igpu.count, 1);
        assert!(igpu.unified_memory, "{igpu:?}");
        assert_gb(igpu.vram_gb, total_ram_gb * 0.57);
        let dxgi_shared_gb = 19_308_055_019.0 / GIB;
        let pool_gb = igpu.vram_gb.expect("pool should be set");
        assert!(
            (pool_gb - dxgi_shared_gb).abs() < 1e-6,
            "pool {pool_gb} should match DXGI SharedSystemMemory {dxgi_shared_gb}"
        );
    }

    // Windows uses 50% when the limit is not set. The probe prints "(absent)"
    // for that, and an older report has no such line at all. A value that is
    // not a whole number from 1 to 100 is not a usable limit either, so it
    // falls back to the same default.
    #[test]
    fn test_windows_igpu_pool_uses_half_of_ram_without_a_usable_commit_limit() {
        let adapter = "Intel(R) Arc(TM) 140V GPU (16GB)|2147479552\n";
        let no_line = windows_gpus_from_doctor_text(adapter, adapter, &[], 32.0);
        assert!(no_line[0].unified_memory, "{no_line:?}");
        assert_gb(no_line[0].vram_gb, 16.0);

        for value in ["(absent)", "abc", "0", "250", "-5", "57.5", ""] {
            let registry = format!("{adapter}SystemPartitionCommitLimitPercentage={value}\n");
            assert_eq!(
                super::parse_windows_commit_limit_percent(&registry),
                None,
                "{value:?} was accepted"
            );
            let gpus = windows_gpus_from_doctor_text(adapter, &registry, &[], 32.0);
            assert_eq!(gpus.len(), 1, "{value:?}: {gpus:?}");
            assert!(gpus[0].unified_memory, "{value:?}");
            assert_gb(gpus[0].vram_gb, 16.0);
        }

        for (text, expected) in [
            ("SystemPartitionCommitLimitPercentage=1\n", Some(1)),
            ("SystemPartitionCommitLimitPercentage=57\r\n", Some(57)),
            ("SystemPartitionCommitLimitPercentage=100\n", Some(100)),
            ("SystemPartitionCommitLimitPercentage=101\n", None),
        ] {
            assert_eq!(
                super::parse_windows_commit_limit_percent(text),
                expected,
                "{text:?}"
            );
        }
    }

    // The limit line shares the registry probe's output with the adapter
    // rows. The adapter parser must not read it as an adapter, and the
    // limit parser must look for the line the probe really prints.
    #[test]
    fn test_windows_commit_limit_line_is_not_parsed_as_an_adapter() {
        let text = "Intel(R) Arc(TM) 140V GPU (16GB)|2147479552\n\
                    SystemPartitionCommitLimitPercentage=57\n";
        assert_eq!(
            SystemSpecs::parse_windows_registry_vram(text),
            vec![("Intel(R) Arc(TM) 140V GPU (16GB)".to_string(), 2147479552)]
        );
        assert!(
            super::WINDOWS_REGISTRY_VRAM_PS_COMMAND
                .contains(&format!("'{}'", super::WINDOWS_COMMIT_LIMIT_LINE_PREFIX))
        );
    }

    // A discrete Arc card carries a product code, so it is not integrated:
    // it keeps its registry VRAM and is not marked unified, whatever the
    // limit says.
    #[test]
    fn test_windows_discrete_intel_arc_is_not_unified() {
        let gpus = windows_gpus_from_doctor_text(
            "Intel(R) Arc(TM) A770 Graphics|4293918720\n",
            "Intel(R) Arc(TM) A770 Graphics|16106127360\n\
             SystemPartitionCommitLimitPercentage=57\n",
            &[],
            32.0,
        );
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert!(!gpus[0].unified_memory, "{gpus:?}");
        assert_eq!(gpus[0].vram_gb, Some(15.0));
    }

    // Issue #1232: Ryzen 9 7940HS with a Radeon 780M, 64 GB installed and a
    // 16 GB BIOS carveout. The 780M is integrated by name, so it gets the
    // shared pool in place of the carveout. The Ryzen AI MAX override does
    // not act on this CPU, so nothing sizes the chip a second time.
    #[test]
    fn test_windows_amd_igpu_is_unified_and_sized_once() {
        let gpus = windows_gpus_from_probes(
            "AMD Radeon 780M Graphics|4293918720\n",
            "AMD Radeon 780M Graphics|17179869184\n",
            &[],
            "",
            "AMD Ryzen 9 7940HS w/ Radeon 780M Graphics",
            64.0,
        );

        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert_eq!(gpus[0].name, "AMD Radeon 780M Graphics");
        assert_eq!(gpus[0].backend, super::GpuBackend::Vulkan);
        assert_eq!(gpus[0].count, 1);
        assert!(gpus[0].unified_memory, "{gpus:?}");
        assert_gb(gpus[0].vram_gb, 32.0);
    }

    // A BIOS carveout larger than the shared cap is memory the GPU really
    // has. It is kept, so no machine reports less GPU memory than before.
    #[test]
    fn test_windows_igpu_keeps_a_carveout_larger_than_the_pool() {
        let gpus = windows_gpus_from_doctor_text(
            "AMD Radeon 780M Graphics|4293918720\n",
            "AMD Radeon 780M Graphics|25769803776\n",
            &[],
            32.0,
        );
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert!(gpus[0].unified_memory, "{gpus:?}");
        assert_gb(gpus[0].vram_gb, 24.0);
    }

    // On Ryzen AI MAX the existing override still decides the pool. It runs
    // first and gives the chip the full RAM figure. That is never below the
    // Windows cap, so the shared-pool step keeps it, and no second entry is
    // left behind.
    #[test]
    fn test_windows_ryzen_ai_max_pool_still_comes_from_the_apu_override() {
        let gpus = windows_gpus_from_probes(
            "AMD Radeon(TM) 8060S Graphics|4293918720\n",
            "AMD Radeon(TM) 8060S Graphics|4293918720\n\
             SystemPartitionCommitLimitPercentage=50\n",
            &[],
            "",
            "AMD Ryzen AI MAX+ 395 w/ Radeon 8060S",
            128.0,
        );
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert_eq!(gpus[0].count, 1);
        assert!(gpus[0].unified_memory);
        assert_gb(gpus[0].vram_gb, 128.0);
    }

    // Issue #1096: a hybrid laptop with an RTX 5070 Laptop GPU and a Core
    // Ultra iGPU. The discrete card must stay the only (primary) GPU with
    // exactly the VRAM it has without the iGPU, and no shared pool beside it.
    #[test]
    fn test_windows_igpu_beside_discrete_gpu_adds_no_shared_pool() {
        let registry = "NVIDIA GeForce RTX 5070 Laptop GPU|8585740288\n\
                        Intel(R) Graphics|2147479552\n\
                        SystemPartitionCommitLimitPercentage=57\n";
        let discrete_only = windows_gpus_from_doctor_text(
            "NVIDIA GeForce RTX 5070 Laptop GPU|4293918720\n",
            registry,
            &[],
            32.0,
        );
        assert_eq!(discrete_only[0].vram_gb, Some(8585740288.0 / GIB));

        // When nvidia-smi finds the card first, its figure is the one kept.
        let nvidia_smi = [nvidia_smi_gpu("NVIDIA GeForce RTX 5070 Laptop GPU", 7.96)];
        let none: &[super::GpuInfo] = &[];
        for wmi in [
            "NVIDIA GeForce RTX 5070 Laptop GPU|4293918720\nIntel(R) Graphics|2147479552\n",
            "Intel(R) Graphics|2147479552\nNVIDIA GeForce RTX 5070 Laptop GPU|4293918720\n",
        ] {
            for (vendor_gpus, vram_gb) in [
                (none, discrete_only[0].vram_gb),
                (&nvidia_smi[..], Some(7.96)),
            ] {
                let gpus = windows_gpus_from_doctor_text(wmi, registry, vendor_gpus, 32.0);
                assert_eq!(gpus.len(), 1, "{gpus:?}");
                assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 5070 Laptop GPU");
                assert!(!gpus[0].unified_memory, "{gpus:?}");
                assert_eq!(gpus[0].vram_gb, vram_gb);
            }
        }

        // The discrete card can be missing from the Windows list and still
        // be found by nvidia-smi. The iGPU is then the only Windows adapter,
        // but not the only GPU: it is dropped, and no pool is added.
        let gpus = windows_gpus_from_doctor_text(
            "Intel(R) Graphics|2147479552\n",
            registry,
            &nvidia_smi,
            32.0,
        );
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 5070 Laptop GPU");
        assert!(!gpus[0].unified_memory, "{gpus:?}");
        assert_eq!(gpus[0].vram_gb, Some(7.96));
    }

    // Issue #1449: the Panther Lake iGPU is "Intel(R) Arc(TM) B390 GPU" in
    // WMI. Alone it gets the shared pool, like the 140V. Beside a discrete
    // card it is dropped like any iGPU, and no pool is added.
    #[test]
    fn test_windows_panther_lake_igpu_gets_the_shared_pool() {
        let total_ram_gb = 33_873_780_736.0 / GIB;
        let igpu = "Intel(R) Arc(TM) B390 GPU|2147479552\n";
        let registry = format!("{igpu}SystemPartitionCommitLimitPercentage=57\n");
        let gpus = windows_gpus_from_doctor_text(igpu, &registry, &[], total_ram_gb);
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert!(gpus[0].unified_memory, "{gpus:?}");
        assert_gb(gpus[0].vram_gb, total_ram_gb * 0.57);

        let rtx = "NVIDIA GeForce RTX 5070 Laptop GPU";
        let gpus = windows_gpus_from_doctor_text(
            &format!("{rtx}|4293918720\n{igpu}"),
            &format!("{rtx}|8585740288\n{registry}"),
            &[],
            total_ram_gb,
        );
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert_eq!(gpus[0].name, rtx);
        assert!(!gpus[0].unified_memory, "{gpus:?}");
        assert_eq!(gpus[0].vram_gb, Some(8585740288.0 / GIB));
    }

    // A generic "Radeon Graphics" adapter is integrated by name, but once it
    // reports 8 GB or more `prefer_discrete_gpus` treats it as discrete
    // (issue #638). A shared pool is usually that large, so the pool must
    // never be given to this adapter while a discrete card is present.
    #[test]
    fn test_windows_generic_radeon_gets_a_pool_only_when_alone() {
        // Alone: it is the machine's iGPU.
        let alone = windows_gpus_from_doctor_text(
            "AMD Radeon(TM) Graphics|536870912\n",
            "AMD Radeon(TM) Graphics|536870912\n",
            &[],
            64.0,
        );
        assert!(alone[0].unified_memory, "{alone:?}");
        assert_gb(alone[0].vram_gb, 32.0);

        // Kept beside a discrete card for its 16 GB carveout: as before.
        let pair = windows_gpus_from_doctor_text(
            "AMD Radeon(TM) Graphics|4293918720\n\
             NVIDIA GeForce RTX 4070|12884901888\n",
            "AMD Radeon(TM) Graphics|17179869184\n\
             NVIDIA GeForce RTX 4070|12884901888\n",
            &[],
            64.0,
        );
        assert_eq!(pair.len(), 2, "{pair:?}");
        assert!(pair.iter().all(|g| !g.unified_memory), "{pair:?}");
        assert_eq!(pair[0].vram_gb, Some(16.0));
        assert_eq!(pair[1].vram_gb, Some(12.0));

        // The discrete card is known only from nvidia-smi: the iGPU is
        // dropped at its 0.5 GB. With a 32 GB pool it would have passed the
        // filter as a second discrete card.
        let kept = windows_gpus_from_doctor_text(
            "AMD Radeon(TM) Graphics|536870912\n",
            "AMD Radeon(TM) Graphics|536870912\n",
            &[nvidia_smi_gpu("NVIDIA RTX A6000", 48.0)],
            64.0,
        );
        assert_eq!(kept.len(), 1, "{kept:?}");
        assert_eq!(kept[0].name, "NVIDIA RTX A6000");
        assert!(!kept[0].unified_memory, "{kept:?}");
    }

    // The discrete card can also be known only from `vulkaninfo`, which
    // runs after the Windows probes: `parse_windows_gpu_list` skips an
    // adapter row whose `AdapterRAM` is not a number. The generic Radeon
    // must be filtered at the memory it reported, as it is without this
    // change, and never pooled first.
    #[test]
    fn test_windows_igpu_gets_no_pool_beside_a_vulkan_only_discrete_card() {
        let vulkaninfo = "GPU0:\n\tdeviceName = AMD Radeon(TM) Graphics\n\
                          GPU1:\n\tdeviceName = AMD Radeon RX 7600 XT\n";
        let wmi = "AMD Radeon(TM) Graphics|536870912\n\
                   AMD Radeon RX 7600 XT|\n";

        // A small carveout: the iGPU is dropped for the discrete card.
        let gpus = windows_gpus_from_probes(
            wmi,
            "AMD Radeon(TM) Graphics|536870912\n",
            &[],
            vulkaninfo,
            "AMD Ryzen 7 7700X 8-Core Processor",
            64.0,
        );
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert_eq!(gpus[0].name, "AMD Radeon RX 7600 XT");
        assert!(!gpus[0].unified_memory, "{gpus:?}");
        assert_eq!(gpus[0].vram_gb, None);

        // A 16 GB carveout: both are kept as before, and neither is pooled.
        let gpus = windows_gpus_from_probes(
            wmi,
            "AMD Radeon(TM) Graphics|17179869184\n",
            &[],
            vulkaninfo,
            "AMD Ryzen 7 7700X 8-Core Processor",
            64.0,
        );
        assert_eq!(gpus.len(), 2, "{gpus:?}");
        assert!(gpus.iter().all(|g| !g.unified_memory), "{gpus:?}");
        assert_eq!(gpus[0].name, "AMD Radeon(TM) Graphics");
        assert_eq!(gpus[0].vram_gb, Some(16.0));
        assert_eq!(gpus[1].vram_gb, None);
    }

    // The pool is for an adapter the Windows probe listed. A lone integrated
    // GPU that only `vulkaninfo` reports, or one found on another OS, where
    // the Windows probe returns nothing, stays exactly as it was.
    #[test]
    fn test_windows_shared_pool_needs_an_adapter_the_windows_probe_listed() {
        let vulkan_only = windows_gpus_from_probes(
            "",
            "SystemPartitionCommitLimitPercentage=57\n",
            &[],
            "GPU0:\n\tdeviceName = Intel(R) Arc(TM) 140V GPU (16GB)\n",
            "Intel(R) Core(TM) Ultra 7 258V",
            32.0,
        );
        assert_eq!(vulkan_only.len(), 1, "{vulkan_only:?}");
        assert!(!vulkan_only[0].unified_memory, "{vulkan_only:?}");
        assert_eq!(vulkan_only[0].vram_gb, None);

        let mut linux_igpu = nvidia_smi_gpu("AMD Radeon Graphics", 0.5);
        linux_igpu.backend = super::GpuBackend::Vulkan;
        let gpus = SystemSpecs::finish_detected_gpus(vec![linux_igpu.clone()], &[], 64.0, None);
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert!(!gpus[0].unified_memory, "{gpus:?}");
        assert_eq!(gpus[0].vram_gb, linux_igpu.vram_gb);
    }

    // Two adapters that are both integrated by name (Iris Xe beside Iris Xe
    // MAX) would each be given the one pool, doubling the total. They are
    // left exactly as the probes reported them.
    #[test]
    fn test_windows_two_integrated_adapters_get_no_shared_pool() {
        let wmi = "Intel(R) Iris(R) Xe Graphics|1073741824\n\
                   Intel(R) Iris(R) Xe MAX Graphics|4293918720\n";
        let before = SystemSpecs::parse_windows_gpu_list(wmi);
        let after = windows_gpus_from_doctor_text(
            wmi,
            "SystemPartitionCommitLimitPercentage=57\n",
            &[],
            16.0,
        );
        assert_eq!(after.len(), 2, "{after:?}");
        for before in &before {
            let after = after
                .iter()
                .find(|gpu| gpu.name == before.name)
                .expect("adapter should still be listed");
            assert!(!after.unified_memory, "{after:?}");
            assert_eq!(after.vram_gb, before.vram_gb);
        }
    }

    // Windows lists identical cards as rows with the same name. The adapter
    // rows are from a rig with three R9 380s (NiceHashMiner-Archived#672).
    #[test]
    fn test_windows_identical_cards_are_counted() {
        let wmi = "AMD Radeon (TM) R9 380 Series|4293918720\n\
                   AMD Radeon (TM) R9 380 Series|4293918720\n\
                   AMD Radeon (TM) R9 380 Series|4293918720\n";
        let registry = "AMD Radeon (TM) R9 380 Series|4294967296\n";
        let gpus = windows_gpus_from_doctor_text(wmi, registry, &[], 16.0);
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert_eq!(gpus[0].count, 3);
        assert_eq!(gpus[0].vram_gb, Some(4.0));

        // Cards that nvidia-smi already counted are not added again.
        let mut nvidia = nvidia_smi_gpu("NVIDIA GeForce RTX 3090", 24.0);
        nvidia.count = 2;
        let wmi = "NVIDIA GeForce RTX 3090|4293918720\n\
                   NVIDIA GeForce RTX 3090|4293918720\n";
        let gpus = windows_gpus_from_doctor_text(wmi, "", &[nvidia], 64.0);
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert_eq!(gpus[0].count, 2);
    }

    // "RX 7900 XT" is part of the name "RX 7900 XTX", but they are two cards.
    #[test]
    fn test_windows_card_named_like_another_is_kept() {
        let gpus = windows_gpus_from_doctor_text(
            "AMD Radeon RX 7900 XTX|4293918720\nAMD Radeon RX 7900 XT|4293918720\n",
            "AMD Radeon RX 7900 XTX|25753026560\nAMD Radeon RX 7900 XT|21458059264\n",
            &[],
            64.0,
        );
        let names: Vec<&str> = gpus.iter().map(|gpu| gpu.name.as_str()).collect();
        assert_eq!(names, ["AMD Radeon RX 7900 XTX", "AMD Radeon RX 7900 XT"]);
    }

    // One integrated GPU listed twice must not double the shared pool.
    #[test]
    fn test_windows_repeated_integrated_adapter_is_counted_once() {
        let gpus = windows_gpus_from_doctor_text(
            "AMD Radeon(TM) Graphics|536870912\nAMD Radeon(TM) Graphics|536870912\n",
            "",
            &[],
            32.0,
        );
        assert_eq!(gpus.len(), 1, "{gpus:?}");
        assert_eq!(gpus[0].count, 1);
        assert_eq!(gpus[0].vram_gb, Some(16.0));
    }

    // Issue #840: legacy Intel HD / UHD Graphics is dropped on Windows. The
    // unified-memory change must not bring those adapters back.
    #[test]
    fn test_windows_legacy_intel_igpu_stays_dropped() {
        for wmi in [
            "Intel(R) HD Graphics 4000|2158112768\n",
            "Intel(R) UHD Graphics 770|1073741824\n",
        ] {
            let gpus = windows_gpus_from_doctor_text(
                wmi,
                "Intel(R) HD Graphics 4000|2158112768\n\
                 Intel(R) UHD Graphics 770|1073741824\n\
                 SystemPartitionCommitLimitPercentage=57\n",
                &[],
                16.0,
            );
            assert!(gpus.is_empty(), "legacy iGPU came back: {gpus:?}");
        }
    }

    // Without a RAM figure there is no pool to size, so the adapter is left
    // as the probes reported it.
    #[test]
    fn test_windows_igpu_pool_needs_a_ram_figure() {
        let gpus = windows_gpus_from_doctor_text(
            "Intel(R) Arc(TM) 140V GPU (16GB)|2147479552\n",
            "SystemPartitionCommitLimitPercentage=57\n",
            &[],
            0.0,
        );
        assert_eq!(gpus.len(), 1);
        assert!(!gpus[0].unified_memory);
        assert_eq!(gpus[0].vram_gb, Some(2147479552.0 / GIB));
    }
}
