//! Conservative VRAM calculation without file system or GPU access.
use crate::config::{Architecture, ModelConfig, ModelKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryError {
    InvalidSize,
    MissingWeights,
    InvalidArchitecture,
    Overflow,
}
impl std::fmt::Display for MemoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidSize => "Invalid memory size or load parameters",
            Self::MissingWeights => "Weight size missing",
            Self::InvalidArchitecture => "Invalid architecture",
            Self::Overflow => "Memory calculation exceeds the numeric range",
        })
    }
}
impl std::error::Error for MemoryError {}

pub fn gb_bytes(gb: f64) -> Result<u64, MemoryError> {
    let bytes = gb * 1_000_000_000.0;
    if !bytes.is_finite() || bytes < 0.0 || bytes >= u64::MAX as f64 {
        return Err(MemoryError::InvalidSize);
    }
    Ok(bytes.ceil() as u64)
}
fn product(values: &[u64]) -> Result<u64, MemoryError> {
    values
        .iter()
        .try_fold(1_u64, |a, b| a.checked_mul(*b).ok_or(MemoryError::Overflow))
}
fn sum(values: &[u64]) -> Result<u64, MemoryError> {
    values
        .iter()
        .try_fold(0_u64, |a, b| a.checked_add(*b).ok_or(MemoryError::Overflow))
}

pub fn cache_bytes(arch: &Architecture, context: u32, parallel: u32) -> Result<u64, MemoryError> {
    if context == 0 || parallel == 0 || parallel > context {
        return Err(MemoryError::InvalidSize);
    }
    let swa = arch.swa_layers.unwrap_or(0);
    let linear = arch.linear_layers.unwrap_or(0);
    let full = arch
        .layers
        .checked_sub(swa)
        .and_then(|v| v.checked_sub(linear))
        .ok_or(MemoryError::InvalidArchitecture)?;
    if arch.layers == 0
        || arch.kv_heads == 0
        || arch.head_dim == 0
        || arch.full_kv_heads == Some(0)
        || arch.full_head_dim == Some(0)
    {
        return Err(MemoryError::InvalidArchitecture);
    }
    let full_cache = product(&[
        4,
        full.into(),
        arch.full_kv_heads.unwrap_or(arch.kv_heads).into(),
        arch.full_head_dim.unwrap_or(arch.head_dim).into(),
        context.into(),
    ])?;
    let window_cache = if swa == 0 {
        0
    } else {
        let window = arch
            .window
            .filter(|v| *v > 0)
            .ok_or(MemoryError::InvalidArchitecture)?;
        let tokens = (u64::from(window) * u64::from(parallel) + 2048).min(context.into());
        product(&[
            4,
            swa.into(),
            arch.kv_heads.into(),
            arch.head_dim.into(),
            tokens,
        ])?
    };
    let state = if linear == 0 {
        0
    } else {
        product(&[
            linear.into(),
            parallel.into(),
            arch.state_bytes
                .filter(|v| *v > 0)
                .ok_or(MemoryError::InvalidArchitecture)?,
        ])?
    };
    sum(&[full_cache, window_cache, state])
}

/// Where a memory figure comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    /// Measured in operation.
    Measured,
    /// Fixed by `vram_gb` in the configuration.
    Configured,
    /// Calculated from weights, architecture, context and parallelism.
    Calculated,
}
impl Basis {
    pub fn name(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::Configured => "configured",
            Self::Calculated => "calculated",
        }
    }
}

/// An estimate with its parts; for a measured or configured value the weights carry the whole figure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Breakdown {
    pub total: u64,
    pub weights: u64,
    pub cache: u64,
    pub overhead: u64,
    pub vision: u64,
    pub basis: Basis,
}

/// Measured values describe the whole instance; file sizes are supplied by the caller.
pub fn estimate_parts(
    model: &ModelConfig,
    context: u32,
    parallel: u32,
    file_size: Option<u64>,
    measured: Option<u64>,
) -> Result<Breakdown, MemoryError> {
    if context == 0 || context > model.max_context || parallel == 0 || parallel > context {
        return Err(MemoryError::InvalidSize);
    }
    // A fixed figure has no parts; it is shown as the weights, so that the parts always add up to the total.
    let whole = |total, basis| Breakdown {
        total,
        weights: total,
        cache: 0,
        overhead: 0,
        vision: 0,
        basis,
    };
    if let Some(bytes) = measured {
        return Ok(whole(bytes, Basis::Measured));
    }
    if let Some(gb) = model.vram_gb {
        return Ok(whole(gb_bytes(gb)?, Basis::Configured));
    }
    if matches!(
        model.kind,
        ModelKind::Image | ModelKind::Music | ModelKind::Stt | ModelKind::Tts
    ) {
        return Err(MemoryError::MissingWeights);
    }
    let weights = match model.size_gb {
        Some(gb) => gb_bytes(gb)?,
        None => file_size.ok_or(MemoryError::MissingWeights)?,
    };
    let fallback = Architecture {
        layers: 80,
        kv_heads: 8,
        head_dim: 128,
        swa_layers: None,
        window: None,
        full_kv_heads: None,
        full_head_dim: None,
        linear_layers: None,
        state_bytes: None,
    };
    let cache = if model.kind == ModelKind::Embedding {
        0
    } else {
        cache_bytes(model.arch.as_ref().unwrap_or(&fallback), context, parallel)?
    };
    let overhead = if model.kind == ModelKind::Embedding {
        250_000_000
    } else {
        500_000_000
    };
    let vision = match (model.vision, model.projector_gb) {
        (false, _) => 0,
        (true, Some(gb)) => gb_bytes(gb)?,
        (true, None) => 300_000_000,
    };
    Ok(Breakdown {
        total: sum(&[weights, cache, overhead, vision])?,
        weights,
        cache,
        overhead,
        vision,
        basis: Basis::Calculated,
    })
}

pub fn estimate(
    model: &ModelConfig,
    context: u32,
    parallel: u32,
    file_size: Option<u64>,
    measured: Option<u64>,
) -> Result<u64, MemoryError> {
    estimate_parts(model, context, parallel, file_size, measured).map(|b| b.total)
}

/// The largest context (at most the model's maximum) whose estimate fits into `budget`, or `None`
/// when even the smallest context does not fit. The estimate grows with the context, so this is a
/// binary search.
pub fn max_context_within(
    model: &ModelConfig,
    parallel: u32,
    file_size: Option<u64>,
    measured: Option<u64>,
    budget: u64,
) -> Option<u32> {
    let fits = |context: u32| {
        estimate(model, context, parallel, file_size, measured).is_ok_and(|bytes| bytes <= budget)
    };
    let lowest = parallel.max(1);
    if !fits(lowest) {
        return None;
    }
    let (mut low, mut high) = (lowest, model.max_context);
    while low < high {
        let middle = low + (high - low).div_ceil(2);
        if fits(middle) {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    Some(low)
}

/// The files of a split GGUF model (`name-00001-of-00003.gguf` …) given its first file, in order; a file that is not
/// the first part of a split stands alone.
pub fn split_parts(first: &std::path::Path) -> Vec<std::path::PathBuf> {
    let alone = || vec![first.to_path_buf()];
    let Some(name) = first.file_name().and_then(|n| n.to_str()) else {
        return alone();
    };
    let Some(stem) = name.strip_suffix(".gguf") else {
        return alone();
    };
    // `<base>-00001-of-NNNNN`: five digits each, as llama.cpp's gguf-split writes them.
    let Some((base, tail)) = stem.rsplit_once("-of-") else {
        return alone();
    };
    let Some(base) = base.strip_suffix("-00001") else {
        return alone();
    };
    let Ok(count) = tail.parse::<u32>() else {
        return alone();
    };
    if tail.len() != 5
        || !tail.bytes().all(|b| b.is_ascii_digit())
        || !(2..=99_999).contains(&count)
    {
        return alone();
    }
    (1..=count)
        .map(|i| first.with_file_name(format!("{base}-{i:05}-of-{tail}.gguf")))
        .collect()
}

/// The system memory a llama.cpp model needs beside its GPU share (see `Model::host_bytes` in the supervisor).
/// `ram_gb` gives it outright. Otherwise it is estimated for a model whose GPU share is configured (`vram_gb`) and that
/// keeps weights in RAM (`cpu_moe_layers`) or has further files (a split model whose later parts are read from RAM,
/// such as Qwen4's n-gram table): all its files minus the weights on the GPU. `vram_gb` covers the KV cache and the
/// compute buffers as well; with `arch` known, these (at the default context) are taken off `vram_gb` to leave the
/// weights. 0 for other models. `files` is the size of all its files.
pub fn host_bytes(model: &ModelConfig, parts: usize, files: u64) -> u64 {
    if let Some(gb) = model.ram_gb {
        return gb_bytes(gb).unwrap_or(0);
    }
    let Some(gb) = model.vram_gb else {
        return 0;
    };
    if model.cpu_moe_layers.is_none() && parts < 2 {
        return 0;
    }
    let Ok(share) = gb_bytes(gb) else {
        return 0;
    };
    let beside_weights = model
        .arch
        .as_ref()
        .and_then(|arch| cache_bytes(arch, model.default_context, model.parallel).ok())
        .map_or(0, |cache| cache.saturating_add(500_000_000));
    files.saturating_sub(share.saturating_sub(beside_weights))
}

/// Foreign usage and own leases are not subtracted twice.
pub fn available(budget: u64, reserve: u64, total: u64, used: u64, leases: u64, own: u64) -> u64 {
    budget
        .min(total)
        .saturating_sub(reserve)
        .saturating_sub(leases.max(used.saturating_sub(own)))
}

/// Room the rest of the machine keeps beside a model's share of system memory, when the share is checked at load.
pub const RAM_HEADROOM: u64 = 2_000_000_000;

/// `MemAvailable` of a `/proc/meminfo` text, in bytes. Memory in a tmpfs (`/tmp` on many systems) is not part of it.
pub fn parse_mem_available(meminfo: &str) -> Option<u64> {
    meminfo.lines().find_map(|line| {
        let kib = line
            .strip_prefix("MemAvailable:")?
            .trim()
            .strip_suffix("kB")?
            .trim();
        kib.parse::<u64>().ok()?.checked_mul(1024)
    })
}

/// The system memory the kernel considers available now, if it can be read (Linux).
pub fn available_memory() -> Option<u64> {
    parse_mem_available(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

/// Whether a model that needs `needed` bytes of system memory is short of it: then the kernel drops its pages and
/// reads them from disk again and again, and generation crawls.
pub fn short_of_ram(needed: u64, available: u64) -> bool {
    needed > 0 && needed.saturating_add(RAM_HEADROOM) > available
}
