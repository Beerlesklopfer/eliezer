//! Expert offload: the tensor patterns that keep the expert weights of the first layers of a mixture-of-experts model
//! in system memory (llama.cpp `--n-cpu-moe`).

/// The expert tensors of a mixture-of-experts layer, as llama.cpp's `LLM_FFN_EXPS_REGEX` names them.
const FFN_EXPS_REGEX: &str = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps";

/// One tensor pattern per layer whose expert weights stay in system memory: the first `layers` layers, as
/// `--n-cpu-moe` does it. llama.cpp keeps a pointer to each pattern, so they must outlive the model parameters.
pub fn cpu_moe_patterns(layers: u32) -> Vec<std::ffi::CString> {
    (0..layers)
        .filter_map(|i| std::ffi::CString::new(format!(r"blk\.{i}{FFN_EXPS_REGEX}")).ok())
        .collect()
}
