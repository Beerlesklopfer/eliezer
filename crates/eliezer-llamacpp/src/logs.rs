//! Which llama.cpp log lines are noise for the service log.

/// llama.cpp lines that are logged as warnings but report nothing to act on. Qwen4 carries a multi-token prediction
/// layer that llama.cpp does not use and names each of its 30 tensors at every load.
const NOISE: &[&str] = &["model has unused tensor"];

/// Whether a llama.cpp warning is noise and is left out of the service log.
pub fn is_noise(message: &str) -> bool {
    NOISE.iter().any(|noise| message.contains(noise))
}
