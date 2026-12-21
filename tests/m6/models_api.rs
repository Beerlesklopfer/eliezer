use axum::{
    body::{Body, to_bytes},
    http::Request,
};
use eliezer_api::{App, managed_router};
use eliezer_backend::{supervisor::*, *};
use eliezer_core::{config::Config, scheduler::Clock};
use serde_json::Value;
use std::sync::Arc;
use tower::ServiceExt;

struct TestClock;
impl Clock for TestClock {
    fn now_ms(&self) -> u64 {
        0
    }
}

#[tokio::test]
async fn an_image_model_has_a_size_from_its_files_and_no_context_window() {
    let dir = std::env::temp_dir().join(format!("eliezer-models-api-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("models/te")).unwrap();
    let write = |name: &str, bytes: usize| {
        std::fs::write(dir.join("models").join(name), vec![0_u8; bytes]).unwrap()
    };
    write("diffusion.gguf", 4_000);
    write("te/encoder.safetensors", 9_000);
    write("vae.safetensors", 700);
    write("chat.gguf", 1_000);
    write("mmproj-chat.gguf", 300);
    let models = dir.join("models").display().to_string();
    let config = Arc::new(
        Config::parse(&format!(
            r#"
[server]
listen="127.0.0.1:1234"
[storage]
models_dir="{models}"
[gpu]
vendor="none"
measure="none"
[huggingface]
cache_dir="{models}/hf"
[backend.sdcpp]
program="/usr/bin/sd-server"
port_range=[24600,24609]
[backend.llamacpp]
enabled=true
[[model]]
key="pic"
backend="sdcpp"
kind="image"
source={{file="{models}/diffusion.gguf"}}
vram_gb=9.0
extra={{text_encoder="{models}/te/encoder.safetensors",vae="{models}/vae.safetensors"}}
[[model]]
key="chat"
backend="llamacpp"
kind="llm"
vision=true
ocr=true
source={{file="{models}/chat.gguf",projector="{models}/mmproj-chat.gguf"}}
vram_gb=2.0
arch={{layers=2,kv_heads=2,head_dim=64}}
[[model]]
key="sized"
backend="llamacpp"
kind="llm"
source={{file="{models}/chat.gguf"}}
size_gb=4.4
arch={{layers=2,kv_heads=2,head_dim=64}}
"#
        ))
        .unwrap(),
    );
    let supervisor = Supervisor::spawn(
        vec![],
        Arc::new(FakeBackend::new(Default::default())),
        Arc::new(TestClock),
        Settings {
            budget: 1,
            ram_budget: 0,
            idle_ms: 1,
            wait_ms: 1,
            queue_max: 1,
            retry_ms: 1,
        },
    );
    let app = managed_router(App::new(
        config,
        supervisor,
        Arc::new(FakeBackend::new(Default::default())),
        Arc::new(eliezer_gpu::sources(
            eliezer_core::config::GpuVendor::None,
            eliezer_core::config::ProbeMethod::None,
            0,
            1,
            "/nonexistent".into(),
        )),
        vec![],
    ));
    let response = app
        .oneshot(
            Request::builder()
                .uri("/api/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap();
    let by = |key: &str| {
        body["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["key"] == key)
            .unwrap()
            .clone()
    };
    let pic = by("pic");
    assert_eq!(pic["type"], "image");
    // the diffusion model, the text encoder and the VAE
    assert_eq!(pic["size_bytes"], 4_000 + 9_000 + 700);
    assert!(
        pic.get("max_context_length").is_none(),
        "an image model has no context window"
    );
    assert_eq!(pic["capabilities"]["image_generation"], true);
    assert_eq!(pic["capabilities"]["vision"], false);
    assert!(pic["capabilities"].get("ocr").is_none());
    assert!(by("chat")["capabilities"].get("image_generation").is_none());
    // a language model without size_gb: weights and vision projector
    assert_eq!(by("chat")["size_bytes"], 1_300);
    // the text recognition flag the configuration sets
    assert_eq!(by("chat")["capabilities"]["ocr"], true);
    assert!(by("sized")["capabilities"].get("ocr").is_none());
    assert!(by("chat")["max_context_length"].is_number());
    // size_gb wins when it is given
    assert_eq!(by("sized")["size_bytes"], 4_400_000_000_u64);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A GGUF header with a tokenizer and the given chat template; no tensors.
fn gguf_with_template(template: &str) -> Vec<u8> {
    let text = |out: &mut Vec<u8>, s: &str| {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    };
    let mut body = Vec::new();
    for (key, value) in [
        ("general.architecture", "llama"),
        ("tokenizer.ggml.model", "llama"),
        ("tokenizer.chat_template", template),
    ] {
        text(&mut body, key);
        body.extend(8_u32.to_le_bytes());
        text(&mut body, value);
    }
    let mut file = b"GGUF".to_vec();
    file.extend(3_u32.to_le_bytes());
    file.extend(0_u64.to_le_bytes());
    file.extend(3_u64.to_le_bytes());
    file.extend(body);
    file
}

#[tokio::test]
async fn tool_use_comes_from_the_chat_template_unless_the_configuration_says_otherwise() {
    let dir = std::env::temp_dir().join(format!("eliezer-tool-use-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let models = dir.join("models").display().to_string();
    std::fs::write(
        dir.join("models/tools.gguf"),
        gguf_with_template("{%- if tools %}[AVAILABLE_TOOLS]{{ tools | tojson }}{% endif %}"),
    )
    .unwrap();
    std::fs::write(
        dir.join("models/plain.gguf"),
        gguf_with_template("{% for m in messages %}{{ m.content }}{% endfor %}"),
    )
    .unwrap();
    std::fs::write(dir.join("models/junk.gguf"), vec![0_u8; 64]).unwrap();
    std::fs::write(dir.join("models/mmproj.gguf"), vec![0_u8; 64]).unwrap();
    let model = |key: &str, file: &str, extra: &str| {
        // A model that reads images needs its projector.
        let extra_source = if extra.contains("vision") {
            format!(",projector=\"{models}/mmproj.gguf\"")
        } else {
            String::new()
        };
        format!(
            "[[model]]\nkey=\"{key}\"\nbackend=\"llamacpp\"\nkind=\"llm\"\nsource={{file=\"{models}/{file}\"{extra_source}}}\nvram_gb=1.0\n{extra}\n"
        )
    };
    let config = Arc::new(
        Config::parse(&format!(
            "[server]\nlisten=\"127.0.0.1:1234\"\n[storage]\nmodels_dir=\"{models}\"\n[gpu]\nvendor=\"none\"\nmeasure=\"none\"\n[huggingface]\ncache_dir=\"{models}/hf\"\n[backend.llamacpp]\nenabled=true\n{}{}{}{}{}{}",
            model("tooly", "tools.gguf", ""),
            model("plain", "plain.gguf", ""),
            model("junk", "junk.gguf", ""),
            model("forced", "plain.gguf", "tool_use=true"),
            model("denied", "tools.gguf", "tool_use=false"),
            model("reader", "tools.gguf", "vision=true\nocr=true"),
        ))
        .unwrap(),
    );
    let supervisor = Supervisor::spawn(
        vec![],
        Arc::new(FakeBackend::new(Default::default())),
        Arc::new(TestClock),
        Settings {
            budget: 1,
            ram_budget: 0,
            idle_ms: 1,
            wait_ms: 1,
            queue_max: 1,
            retry_ms: 1,
        },
    );
    let app = managed_router(App::new(
        config,
        supervisor,
        Arc::new(FakeBackend::new(Default::default())),
        Arc::new(eliezer_gpu::sources(
            eliezer_core::config::GpuVendor::None,
            eliezer_core::config::ProbeMethod::None,
            0,
            1,
            "/nonexistent".into(),
        )),
        vec![],
    ));
    let list = || async {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 1 << 20).await.unwrap())
                .unwrap();
        body
    };
    let body = list().await;
    let tool_use = |body: &Value, key: &str| {
        body["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["key"] == key)
            .unwrap()["capabilities"]["tool_use"]
            .clone()
    };
    assert_eq!(tool_use(&body, "tooly"), true, "the template renders tools");
    assert_eq!(tool_use(&body, "plain"), false);
    assert_eq!(tool_use(&body, "junk"), false, "an unreadable header");
    assert_eq!(tool_use(&body, "forced"), true, "the configuration wins");
    assert_eq!(tool_use(&body, "denied"), false, "the configuration wins");
    assert_eq!(tool_use(&body, "reader"), false, "text recognition models");
    // A replaced file is read again.
    std::fs::write(
        dir.join("models/plain.gguf"),
        gguf_with_template("{{ tools }} and a longer template"),
    )
    .unwrap();
    assert_eq!(tool_use(&list().await, "plain"), true);
    std::fs::remove_dir_all(&dir).ok();
}
