use eliezer_core::{
    config::{Architecture, Config},
    memory::*,
};
fn arch() -> Architecture {
    Architecture {
        layers: 48,
        kv_heads: 4,
        head_dim: 128,
        swa_layers: None,
        window: None,
        full_kv_heads: None,
        full_head_dim: None,
        linear_layers: None,
        state_bytes: None,
    }
}
#[test]
fn specification_example_and_parallel() {
    assert_eq!(cache_bytes(&arch(), 32768, 1).unwrap(), 3_221_225_472);
    assert_eq!(cache_bytes(&arch(), 32768, 4).unwrap(), 3_221_225_472);
    let config = Config::parse(include_str!("../../packaging/config.example.toml")).unwrap();
    assert_eq!(
        estimate(&config.model[0], 32768, 1, None, None).unwrap(),
        21_021_225_472
    );
    assert_eq!(
        estimate(&config.model[0], 32768, 1, None, Some(42)).unwrap(),
        42
    );
    assert_eq!(
        estimate(&config.model[1], 32768, 1, None, None).unwrap(),
        14_000_000_000
    );
}
#[test]
fn hybrid_architectures_and_overflow() {
    let mut a = arch();
    a.layers = 4;
    a.swa_layers = Some(2);
    a.window = Some(1024);
    a.linear_layers = Some(1);
    a.state_bytes = Some(1000);
    a.full_kv_heads = Some(8);
    a.full_head_dim = Some(256);
    assert_eq!(
        cache_bytes(&a, 32768, 2).unwrap(),
        268_435_456 + 16_777_216 + 2000
    );
    a.window = Some(u32::MAX);
    assert_eq!(
        cache_bytes(&a, 32768, 2).unwrap(),
        268_435_456 + 134_217_728 + 2000
    );
    a.linear_layers = Some(4);
    assert_eq!(
        cache_bytes(&a, 32768, 2),
        Err(MemoryError::InvalidArchitecture)
    );
    a = arch();
    a.layers = u32::MAX;
    a.kv_heads = u32::MAX;
    assert_eq!(cache_bytes(&a, u32::MAX, 1), Err(MemoryError::Overflow));
    assert_eq!(gb_bytes(f64::INFINITY), Err(MemoryError::InvalidSize));
    assert_eq!(cache_bytes(&arch(), 1, 2), Err(MemoryError::InvalidSize));
}
#[test]
fn external_usage_and_reserve() {
    assert_eq!(available(24, 2, 24, 12, 8, 8), 14);
    assert_eq!(available(24, 2, 24, 20, 8, 8), 10);
    assert_eq!(available(24, 2, 8, 0, 0, 0), 6);
    assert_eq!(available(24, 2, 8, 9, 0, 0), 0);
}
#[test]
fn parts_add_up_and_the_largest_fitting_context_is_exact() {
    let config = Config::parse(include_str!("../../packaging/config.example.toml")).unwrap();
    let model = &config.model[0];
    let parts = estimate_parts(model, 32768, 1, None, None).unwrap();
    assert_eq!(parts.basis, Basis::Calculated);
    assert_eq!(parts.cache, 3_221_225_472);
    assert_eq!(
        parts.total,
        parts.weights + parts.cache + parts.overhead + parts.vision
    );
    assert_eq!(
        estimate_parts(model, 32768, 1, None, Some(42))
            .unwrap()
            .basis,
        Basis::Measured
    );
    // The result fits and the next larger context does not.
    let budget = 20_000_000_000;
    let best = max_context_within(model, 1, None, None, budget).unwrap();
    assert!(estimate(model, best, 1, None, None).unwrap() <= budget);
    assert!(
        best == model.max_context || estimate(model, best + 1, 1, None, None).unwrap() > budget
    );
    // Weights alone do not fit: no context fits.
    assert_eq!(
        max_context_within(model, 1, None, None, 1_000_000_000),
        None
    );
}

#[test]
fn a_fixed_figure_is_shown_as_the_weights_so_that_the_parts_add_up() {
    let config = Config::parse(
        r#"
[server]
listen="127.0.0.1:1234"
[gpu]
vendor="none"
[backend.sdcpp]
program="/usr/bin/sd-server"
port_range=[24600,24609]
[[model]]
key="pic"
backend="sdcpp"
kind="image"
source={file="/var/lib/eliezer/models/pic.gguf"}
vram_gb=9.0
"#,
    )
    .unwrap();
    let parts = estimate_parts(&config.model[0], 1024, 1, None, None).unwrap();
    assert_eq!(parts.basis, Basis::Configured);
    assert_eq!(parts.total, 9_000_000_000);
    assert_eq!(parts.weights, 9_000_000_000);
    assert_eq!(
        parts.weights + parts.cache + parts.overhead + parts.vision,
        parts.total
    );
    // a measured value too
    let measured = estimate_parts(&config.model[0], 1024, 1, None, Some(7_000_000_000)).unwrap();
    assert_eq!(
        (measured.basis, measured.weights, measured.total),
        (Basis::Measured, 7_000_000_000, 7_000_000_000)
    );
}

#[test]
fn the_parts_of_a_split_model_follow_from_its_first_file() {
    use std::path::{Path, PathBuf};
    let first = Path::new("/m/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
    assert_eq!(
        split_parts(first),
        vec![
            first.to_path_buf(),
            PathBuf::from("/m/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"),
        ]
    );
    // Not the first part, not a split name, or a broken count: the file stands alone.
    for alone in [
        "/m/model-00002-of-00002.gguf",
        "/m/model.gguf",
        "/m/model-00001-of-2.gguf",
        "/m/model-00001-of-00001.gguf",
        "/m/model-00001-of-0000x.gguf",
        "/m/model-00001-of-00002.bin",
    ] {
        assert_eq!(
            split_parts(Path::new(alone)),
            vec![PathBuf::from(alone)],
            "{alone}"
        );
    }
}

#[test]
fn the_ram_beside_the_gpu_is_all_files_minus_the_gpu_share() {
    let config = |extra: &str| {
        Config::parse(&format!(
            r#"
[server]
listen="127.0.0.1:1234"
[gpu]
vendor="none"
[backend.llamacpp]
enabled=true
[[model]]
key="moe"
backend="llamacpp"
kind="llm"
source={{file="/var/lib/eliezer/models/moe-00001-of-00002.gguf"}}
max_context=32768
default_context=32768
{extra}
"#
        ))
        .unwrap()
    };
    let gb = 1_000_000_000_u64;
    // GPU share 21 GB of 35 GB in two files: 14 GB stay in RAM.
    let offload = config("vram_gb=21.0\ncpu_moe_layers=8");
    assert_eq!(host_bytes(&offload.model[0], 2, 35 * gb), 14 * gb);
    // A split model with a GPU share needs the rest of its files in RAM even without expert offload.
    let split = config("vram_gb=21.0");
    assert_eq!(host_bytes(&split.model[0], 2, 35 * gb), 14 * gb);
    // One file without expert offload, or no configured GPU share: nothing beside the GPU.
    assert_eq!(host_bytes(&split.model[0], 1, 35 * gb), 0);
    assert_eq!(host_bytes(&config("").model[0], 2, 35 * gb), 0);
    // Files smaller than the share never go below zero.
    assert_eq!(host_bytes(&offload.model[0], 2, 20 * gb), 0);
    // With arch known, the KV cache and the 0.5 GB of buffers in vram_gb are not weights: the weights on the GPU are
    // that much smaller, and the RAM share that much larger.
    let with_arch =
        config("vram_gb=21.0\ncpu_moe_layers=8\narch={layers=10,kv_heads=2,head_dim=256}");
    let cache = 2 * 10 * 2 * 256 * 2 * 32768_u64;
    assert_eq!(
        host_bytes(&with_arch.model[0], 2, 35 * gb),
        14 * gb + cache + gb / 2
    );
    // ram_gb, a measured share, replaces the estimate.
    let measured = config("vram_gb=21.0\ncpu_moe_layers=8\nram_gb=13.5");
    assert_eq!(host_bytes(&measured.model[0], 2, 35 * gb), 13_500_000_000);
}

#[test]
fn available_memory_is_read_from_meminfo() {
    use eliezer_core::memory::parse_mem_available;
    let meminfo = "MemTotal:       65000000 kB\nMemFree:          500000 kB\nMemAvailable:   25523144 kB\nShmem:          17884032 kB\n";
    assert_eq!(parse_mem_available(meminfo), Some(25_523_144 * 1024));
    assert_eq!(parse_mem_available("MemTotal: 1 kB\n"), None);
    assert_eq!(parse_mem_available("MemAvailable: lots\n"), None);
}

#[test]
fn a_model_is_short_of_ram_when_its_share_and_the_headroom_do_not_fit() {
    use eliezer_core::memory::{RAM_HEADROOM, short_of_ram};
    let gb = 1_000_000_000;
    // Qwen4 beside the GPU needs about 14 GB.
    assert!(!short_of_ram(14 * gb, 25 * gb));
    assert!(short_of_ram(14 * gb, 14 * gb + RAM_HEADROOM - 1));
    assert!(!short_of_ram(14 * gb, 14 * gb + RAM_HEADROOM));
    // A model without a share in system memory is never short.
    assert!(!short_of_ram(0, 0));
}
