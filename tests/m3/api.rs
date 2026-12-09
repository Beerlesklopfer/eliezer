use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use eliezer_api::{App, managed_router};
use eliezer_backend::{supervisor::*, *};
use eliezer_core::{
    config::Config,
    scheduler::{Clock, Instance, State},
};
use serde_json::{Value, json};
use std::{sync::Arc, time::Duration};
use tower::ServiceExt;
struct TestClock;
impl Clock for TestClock {
    fn now_ms(&self) -> u64 {
        0
    }
}
fn app(fake: FakeConfig, keys: Vec<String>) -> (Router, Supervisor) {
    app_with(fake, keys, "", 0, 0)
}
/// Like [`app`]: `server`, extra lines for the `[server]` table; `ram_gb`, a RAM budget (with 1 GB reserve), 0 for
/// none; `host`, model a's share beside the GPU in bytes.
fn app_with(
    fake: FakeConfig,
    keys: Vec<String>,
    server: &str,
    ram_gb: u32,
    host: u64,
) -> (Router, Supervisor) {
    let cpu = if ram_gb > 0 {
        format!("[cpu]\nram_budget_gb={ram_gb}.0\nreserve_gb=1.0\n")
    } else {
        String::new()
    };
    let config = Arc::new(
        Config::parse(&format!(
            r#"
{cpu}
[server]
listen="127.0.0.1:1234"
{server}
[gpu]
vendor="none"
measure="none"
vram_budget_gb=8.0
reserve_gb=1.0
[backend.mistralrs]
enabled=true
[[model]]
key="a"
backend="mistralrs"
source={{hf="test/model"}}
kind="llm"
size_gb=1.0
arch={{layers=2,kv_heads=2,head_dim=64}}
reasoning={{options=["none","low","medium","high"],default="none"}}
[[model]]
key="v"
backend="mistralrs"
source={{hf="test/vision"}}
kind="llm"
size_gb=1.0
vision=true
arch={{layers=2,kv_heads=2,head_dim=64}}
"#
        ))
        .unwrap(),
    );
    let m = &config.model[0];
    let bytes =
        eliezer_core::memory::estimate(m, m.default_context, m.parallel, None, None).unwrap();
    let backend: Arc<dyn Backend> = Arc::new(FakeBackend::new(fake));
    let supervisor = Supervisor::spawn(
        vec![Model {
            instance: Instance {
                key: "a".into(),
                state: State::Unloaded,
                bytes,
                priority: 0,
                pinned: false,
                image: false,
                yields_when_idle: false,
                in_flight: 0,
                last_used_ms: 0,
            },
            default_spec: LoadSpec {
                model: "a".into(),
                context: m.default_context,
                parallel: 1,
                bytes,
                device: eliezer_core::config::DevicePolicy::Auto,
            },
            max_context: m.max_context,
            host_bytes: host,
            file_bytes: 0,
        }],
        backend.clone(),
        Arc::new(TestClock),
        Settings {
            budget: 7_000_000_000,
            ram_budget: u64::from(ram_gb.saturating_sub(1)) * 1_000_000_000,
            idle_ms: 1000,
            wait_ms: 100,
            queue_max: 4,
            retry_ms: 30,
        },
    );
    (
        managed_router(App::new(
            config,
            supervisor.clone(),
            backend,
            Arc::new(eliezer_gpu::sources(
                eliezer_core::config::GpuVendor::None,
                eliezer_core::config::ProbeMethod::None,
                0,
                8_000_000_000,
                "/nonexistent".into(),
            )),
            keys,
        )),
        supervisor,
    )
}
async fn call(app: Router, path: &str, body: Option<Value>) -> (StatusCode, Value) {
    let request = Request::builder()
        .uri(path)
        .method(if body.is_some() { "POST" } else { "GET" })
        .header("content-type", "application/json")
        .body(
            body.map(|v| Body::from(v.to_string()))
                .unwrap_or_else(Body::empty),
        )
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}
#[tokio::test]
async fn management_and_both_chat_protocols() {
    let (app, s) = app(Default::default(), vec![]);
    let (status, models) = call(app.clone(), "/api/v1/models", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(models["models"][0]["key"], "a");
    assert!(
        models["models"][0]["loaded_instances"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    let (status, load) = call(
        app.clone(),
        "/api/v1/models/load",
        Some(json!({"model":"a"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(load["status"], "loaded");
    let (_, oa) = call(
        app.clone(),
        "/v1/chat/completions",
        Some(json!({"model":"a","messages":[{"role":"user","content":"Hello"}]})),
    )
    .await;
    let (_, anth) = call(
        app.clone(),
        "/v1/messages",
        Some(json!({"model":"a","messages":[{"role":"user","content":"Hello"}],"max_tokens":10})),
    )
    .await;
    assert_eq!(
        oa["choices"][0]["message"]["content"],
        anth["content"][0]["text"]
    );
    let (status, _) = call(
        app.clone(),
        "/api/v1/models/unload",
        Some(json!({"instance_id":"a"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, bad) = call(
        app.clone(),
        "/v1/messages",
        Some(json!({"model":"unknown","messages":[],"max_tokens":1})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(bad["error"]["type"], "not_found_error");
    let (status, _) = call(
        app.clone(),
        "/v1/chat/completions",
        Some(json!({"model":"a","messages":[],"reasoning_effort":"xhigh"})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // "off" is accepted as "none".
    let (status, body) = call(
        app,
        "/v1/chat/completions",
        Some(json!({"model":"a","messages":[],"reasoning_effort":"off"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    s.shutdown().await;
}
#[tokio::test]
async fn health_is_public_and_auth_is_required() {
    // Random runtime value instead of a key in test data.
    let key = format!("{:?}", std::time::SystemTime::now());
    let (app, s) = app(Default::default(), vec![key.clone()]);
    assert_eq!(
        call(app.clone(), "/api/v1/models", None).await.0,
        StatusCode::UNAUTHORIZED
    );
    let request = Request::builder()
        .uri("/api/v1/models")
        .header("authorization", format!("Bearer {key}"))
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        app.clone().oneshot(request).await.unwrap().status(),
        StatusCode::OK
    );
    let request = Request::builder()
        .uri("/healthz")
        .body(Body::empty())
        .unwrap();
    assert_eq!(app.oneshot(request).await.unwrap().status(), StatusCode::OK);
    s.shutdown().await;
}
#[tokio::test]
async fn first_sse_frame_arrives_before_backend_finishes() {
    use futures_core::Stream;
    let (app, s) = app(
        FakeConfig {
            chunk_delay: Duration::from_millis(100),
            ..Default::default()
        },
        vec![],
    );
    for path in ["/v1/chat/completions", "/v1/messages"] {
        let request=Request::builder().uri(path).method("POST").header("content-type","application/json")
            .body(Body::from(json!({"model":"a","messages":[],"max_tokens":10,"stream":true,"stream_options":{"include_usage":true}}).to_string())).unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut stream = response.into_body().into_data_stream();
        let start = std::time::Instant::now();
        let first = std::future::poll_fn(|cx| std::pin::Pin::new(&mut stream).poll_next(cx))
            .await
            .unwrap()
            .unwrap();
        assert!(start.elapsed() < Duration::from_millis(190));
        assert!(first.starts_with(b"data:") || first.starts_with(b"event:"));
        let mut output = String::from_utf8(first.to_vec()).unwrap();
        while let Some(bytes) =
            std::future::poll_fn(|cx| std::pin::Pin::new(&mut stream).poll_next(cx)).await
        {
            output.push_str(std::str::from_utf8(&bytes.unwrap()).unwrap());
        }
        if path.ends_with("messages") {
            assert!(output.contains("message_stop"));
        } else {
            assert!(output.contains("[DONE]"));
            assert!(output.contains("prompt_tokens"));
        }
    }
    s.shutdown().await;
}
#[tokio::test(start_paused = true)]
async fn a_generation_without_output_is_ended_after_the_stall_timeout() {
    use futures_core::Stream;
    let fake = FakeConfig {
        chunk_delay: Duration::from_millis(1500),
        ..Default::default()
    };
    let abandoned = fake.abandoned.clone();
    let (app, s) = app_with(fake, vec![], "stall_timeout_secs=1", 0, 0);
    for (path, kind) in [
        ("/v1/chat/completions", "stalled"),
        ("/v1/messages", "timeout_error"),
    ] {
        let (status, body) = call(
            app.clone(),
            path,
            Some(json!({"model":"a","messages":[],"max_tokens":10})),
        )
        .await;
        assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{path}: {body}");
        assert_eq!(body["error"]["type"], kind, "{body}");
        assert!(body.to_string().contains("no output for 1 s"), "{body}");

        let request = Request::builder()
            .uri(path)
            .method("POST")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"model":"a","messages":[],"max_tokens":10,"stream":true}).to_string(),
            ))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut stream = response.into_body().into_data_stream();
        let mut output = String::new();
        while let Some(bytes) =
            std::future::poll_fn(|cx| std::pin::Pin::new(&mut stream).poll_next(cx)).await
        {
            output.push_str(std::str::from_utf8(&bytes.unwrap()).unwrap());
        }
        assert!(output.contains(&format!("\"{kind}\"")), "{path}: {output}");
        assert!(!output.contains("[DONE]") && !output.contains("message_stop"));
    }
    // The backend saw every ended request go away, and none of them still counts as running.
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(abandoned.load(std::sync::atomic::Ordering::Relaxed), 4);
    let status = s.status().await.unwrap();
    assert!(status.instances.iter().all(|i| i.in_flight == 0));
    s.shutdown().await;
}
#[tokio::test(start_paused = true)]
async fn waiting_for_a_slot_behind_a_working_model_is_no_stall() {
    // The model admits the request only after 5 s, five times the stall timeout, but it keeps making progress on
    // the requests ahead.
    let gate = Arc::new(tokio::sync::Semaphore::new(0));
    let fake = FakeConfig {
        admit_gate: Some(gate.clone()),
        since_progress: Some(Duration::ZERO),
        ..Default::default()
    };
    let (app, s) = app_with(fake, vec![], "stall_timeout_secs=1", 0, 0);
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(5)).await;
        gate.add_permits(1);
    });
    let (status, body) = call(
        app,
        "/v1/chat/completions",
        Some(json!({"model":"a","messages":[],"max_tokens":10})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    s.shutdown().await;
}
#[tokio::test(start_paused = true)]
async fn waiting_for_a_slot_of_a_model_that_makes_no_progress_is_a_stall() {
    let fake = FakeConfig {
        admit_gate: Some(Arc::new(tokio::sync::Semaphore::new(0))),
        since_progress: Some(Duration::from_secs(2)),
        ..Default::default()
    };
    let (app, s) = app_with(fake, vec![], "stall_timeout_secs=1", 0, 0);
    let (status, body) = call(
        app,
        "/v1/chat/completions",
        Some(json!({"model":"a","messages":[],"max_tokens":10})),
    )
    .await;
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{body}");
    assert_eq!(body["error"]["type"], "stalled", "{body}");
    s.shutdown().await;
}
#[tokio::test(start_paused = true)]
async fn waiting_for_a_slot_of_a_backend_without_progress_reports_is_a_stall() {
    // A backend that cannot say when it last made progress gets the plain limit.
    let fake = FakeConfig {
        admit_gate: Some(Arc::new(tokio::sync::Semaphore::new(0))),
        ..Default::default()
    };
    let (app, s) = app_with(fake, vec![], "stall_timeout_secs=1", 0, 0);
    let (status, body) = call(
        app,
        "/v1/chat/completions",
        Some(json!({"model":"a","messages":[],"max_tokens":10})),
    )
    .await;
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{body}");
    assert_eq!(body["error"]["type"], "stalled", "{body}");
    s.shutdown().await;
}
#[tokio::test(start_paused = true)]
async fn progress_keeps_a_long_generation_from_being_stalled() {
    // Every chunk comes 0.6 s after the last; the work takes 3 s in all, three times the stall timeout.
    let mut chunks = vec![Chunk::Progress; 3];
    chunks.push(Chunk::Text("done".into()));
    chunks.push(Chunk::Done {
        finish_reason: "stop".into(),
        input_tokens: 1,
        output_tokens: 1,
    });
    let (app, s) = app_with(
        FakeConfig {
            chunk_delay: Duration::from_millis(600),
            chunks,
            ..Default::default()
        },
        vec![],
        "stall_timeout_secs=1",
        0,
        0,
    );
    let (status, body) = call(
        app,
        "/v1/chat/completions",
        Some(json!({"model":"a","messages":[],"max_tokens":10})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], "done");
    s.shutdown().await;
}
#[tokio::test]
async fn estimate_reports_the_calculated_memory_with_its_parts() {
    let (app, s) = app(Default::default(), vec![]);
    let (status, body) = call(
        app.clone(),
        "/api/v1/models/estimate",
        Some(json!({"model":"a","context_length":4096})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let e = &body["estimate"];
    // 2 layers x 2 KV heads x 64 dimensions x 2 (K and V) x 2 bytes x 4096 tokens
    assert_eq!(e["kv_cache_bytes"], 2 * 2 * 2 * 64 * 2 * 4096);
    assert_eq!(e["weights_bytes"], 1_000_000_000_u64);
    assert_eq!(e["overhead_bytes"], 500_000_000_u64);
    assert_eq!(
        e["total_bytes"].as_u64().unwrap(),
        1_000_000_000 + 500_000_000 + 2 * 2 * 2 * 64 * 2 * 4096
    );
    assert_eq!(e["basis"], "calculated");
    assert_eq!(body["context_length"], 4096);
    // 8 GB budget minus 1 GB reserve: it fits; the CPU pool is off (no RAM budget).
    let gpu = &body["pools"]["gpu"];
    assert_eq!(gpu["budget_bytes"], 7_000_000_000_u64);
    assert_eq!(gpu["fits_budget"], true);
    assert_eq!(gpu["fits_now"], true);
    assert!(gpu["max_context_length"].as_u64().unwrap() >= 4096);
    assert!(body["pools"].get("cpu").is_none());
    // Unknown models and contexts beyond the model's limit are refused.
    let (status, _) = call(
        app.clone(),
        "/api/v1/models/estimate",
        Some(json!({"model":"nope"})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = call(
        app,
        "/api/v1/models/estimate",
        Some(json!({"model":"a","context_length":0})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    s.shutdown().await;
}

#[tokio::test]
async fn estimate_charges_the_ram_share_beside_the_gpu() {
    let estimate = |app: Router| async move {
        call(
            app,
            "/api/v1/models/estimate",
            Some(json!({"model":"a","context_length":4096})),
        )
        .await
        .1
    };
    // 2 GB beside the GPU, 9 GB of RAM: on the CPU it needs its size plus the share.
    let (app, s) = app_with(Default::default(), vec![], "", 10, 2_000_000_000);
    let body = estimate(app.clone()).await;
    let total = body["estimate"]["total_bytes"].as_u64().unwrap();
    assert_eq!(body["estimate"]["host_bytes"], 2_000_000_000_u64);
    assert_eq!(body["pools"]["gpu"]["needed_bytes"], total);
    assert_eq!(body["pools"]["gpu"]["fits_now"], true);
    let cpu = &body["pools"]["cpu"];
    assert_eq!(cpu["budget_bytes"], 9_000_000_000_u64);
    assert_eq!(cpu["needed_bytes"], total + 2_000_000_000);
    assert_eq!(cpu["fits_now"], true);
    s.shutdown().await;
    // A share larger than the RAM budget does not fit on the GPU either, although the GPU has room.
    let (app, s) = app_with(Default::default(), vec![], "", 10, 10_000_000_000);
    let body = estimate(app).await;
    assert_eq!(body["pools"]["gpu"]["fits_budget"], false);
    assert_eq!(body["pools"]["gpu"]["fits_now"], false);
    assert_eq!(body["pools"]["cpu"]["fits_budget"], false);
    s.shutdown().await;
}
#[tokio::test]
async fn images_are_refused_for_models_that_cannot_read_them() {
    let (app, s) = app(Default::default(), vec![]);
    let image = json!([{"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]);
    let (status, body) = call(
        app.clone(),
        "/v1/chat/completions",
        Some(json!({"model": "a", "messages": [{"role": "user", "content": image}]})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        body["error"]["message"],
        "Model does not support image input"
    );
    // The Anthropic dialect is translated to image parts first and refused the same way.
    let (status, body) = call(
        app.clone(),
        "/v1/messages",
        Some(json!({"model": "a", "max_tokens": 5, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]}]})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        body["error"]["message"],
        "Model does not support image input"
    );
    // A vision model passes this check (the test supervisor does not know it, so it is not found).
    let (_, body) = call(
        app,
        "/v1/chat/completions",
        Some(json!({"model": "v", "messages": [{"role": "user", "content": image}]})),
    )
    .await;
    assert_ne!(
        body["error"]["message"],
        "Model does not support image input"
    );
    s.shutdown().await;
}
