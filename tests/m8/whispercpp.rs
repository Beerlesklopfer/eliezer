use eliezer_backend::{
    Backend, BackendError, ChatRequest, LoadSpec, TranscribedWord, TranscriptionRequest,
};
use eliezer_core::config::DevicePolicy;
use eliezer_whispercpp::{
    GENERATION_BASE, ProgramSettings, SpeechModel, WhispercppBackend, arguments, inference_fields,
    multipart_body, parse_transcription,
};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU16, AtomicU64, Ordering},
    time::Duration,
};

const FAKE: &str = env!("CARGO_BIN_EXE_fake-whisper-server");

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "eliezer-whisper-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A block of ports per test so that tests running side by side do not meet. The blocks lie below Linux's range for
/// outgoing connections (32768–60999), where a client socket of any other process can hold a port, and below the
/// blocks of the image (26000) and audio (28000) backend tests.
fn ports(width: u16) -> (u16, u16) {
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 20000
        + (std::process::id() % 20) as u16 * 200
        + NEXT.fetch_add(width + 1, Ordering::Relaxed);
    (base, base + width - 1)
}

/// A "ggml file" whose first line tells the fake server how to behave.
fn model(dir: &Path, mode: &str) -> SpeechModel {
    let file = dir.join("ggml-test.bin");
    std::fs::write(&file, format!("{mode}\n")).unwrap();
    SpeechModel {
        file,
        language: "de".into(),
        threads: Some(3),
        split_on_word: true,
        max_segment_chars: 0,
    }
}

fn backend_with(model: SpeechModel, ports: (u16, u16), ready: Duration) -> WhispercppBackend {
    let backend = WhispercppBackend::with_timeouts(
        FAKE.into(),
        ports,
        ProgramSettings {
            flash_attn: Some(true),
            gpu_device: Some(1),
        },
        ready,
        Duration::from_secs(10),
    );
    backend.set_models(HashMap::from([("stt".to_owned(), model)]));
    backend
}
fn backend(model: SpeechModel, ports: (u16, u16)) -> WhispercppBackend {
    backend_with(model, ports, Duration::from_secs(10))
}

fn spec(device: DevicePolicy) -> LoadSpec {
    LoadSpec {
        model: "stt".into(),
        context: 1,
        parallel: 1,
        bytes: 1,
        device,
    }
}
fn wav() -> Vec<u8> {
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&[0; 40]);
    wav
}
fn request() -> TranscriptionRequest {
    TranscriptionRequest {
        model: "stt".into(),
        wav: wav(),
        language: Some("de".into()),
        prompt: None,
        temperature: None,
    }
}
fn recorded(dir: &Path, what: &str) -> String {
    std::fs::read_to_string(dir.join(format!("fake.{what}"))).unwrap_or_default()
}
fn private_directory(port: u16) -> PathBuf {
    std::env::temp_dir().join(format!("eliezer-whispercpp-{}-{port}", std::process::id()))
}

#[test]
fn the_arguments_are_a_fixed_list_without_conversion() {
    let model = SpeechModel {
        file: "/m/a b/$(x).bin".into(),
        language: "de".into(),
        threads: Some(4),
        split_on_word: true,
        max_segment_chars: 0,
    };
    let strings = |cpu, settings: &ProgramSettings| -> Vec<String> {
        arguments(&model, 24800, Path::new("/run/x y"), settings, cpu)
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    };
    let gpu = strings(
        false,
        &ProgramSettings {
            flash_attn: Some(false),
            gpu_device: Some(1),
        },
    );
    assert_eq!(
        gpu,
        [
            "--model",
            "/m/a b/$(x).bin",
            "--host",
            "127.0.0.1",
            "--port",
            "24800",
            "--language",
            "de",
            "--public",
            "/run/x y",
            "--threads",
            "4",
            "--device",
            "1",
            "--no-flash-attn"
        ]
    );
    let cpu = strings(
        true,
        &ProgramSettings {
            flash_attn: Some(true),
            gpu_device: Some(1),
        },
    );
    assert!(cpu.contains(&"--no-gpu".to_owned()));
    assert!(!cpu.contains(&"--device".to_owned()) && !cpu.contains(&"--flash-attn".to_owned()));
    assert!(!gpu.iter().chain(&cpu).any(|a| a.contains("convert")));
}

#[test]
fn the_form_carries_the_text_only_as_fields() {
    let hostile = "name \"quoted\" $(touch x)\r\n--boundary";
    let mut request = request();
    request.prompt = Some(hostile.into());
    request.temperature = Some(0.2);
    let fields = inference_fields(&request, true, 0);
    assert!(fields.contains(&("response_format", "verbose_json".to_owned())));
    assert!(
        fields.contains(&("split_on_word", "true".to_owned())),
        "a segment must not end inside a word"
    );
    assert!(
        !fields.iter().any(|(name, _)| *name == "max_len"),
        "0 leaves the program's own wrapping"
    );
    assert!(fields.contains(&("language", "de".to_owned())));
    assert!(fields.contains(&("temperature", "0.2".to_owned())));
    // the settings change the fields
    let fields = inference_fields(&request, false, 120);
    assert!(fields.contains(&("split_on_word", "false".to_owned())));
    assert!(fields.contains(&("max_len", "120".to_owned())));
    let body = multipart_body("XYZ", &fields, b"RIFFdata");
    let text = String::from_utf8_lossy(&body);
    assert!(text.starts_with("--XYZ\r\n"));
    assert!(text.contains("name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFFdata\r\n--XYZ--\r\n"));
    assert!(text.ends_with("--XYZ--\r\n"));
}

#[test]
fn the_answer_of_the_program_is_read_from_verbose_json() {
    let value = serde_json::json!({
        "language": "german",
        "segments": [{"id": 0, "start": 0.0, "end": 2.5, "text": " Hallo Welt "}],
    });
    let parsed = parse_transcription(&value).unwrap();
    assert_eq!(parsed.language.as_deref(), Some("german"));
    assert_eq!(parsed.segments[0].end, 2.5);
    assert_eq!(parsed.segments[0].text, "Hallo Welt");
    assert!(parse_transcription(&serde_json::json!({"text": "x"})).is_none());
    assert!(parse_transcription(&serde_json::json!({"segments": [{"start": 0.0}]})).is_none());
}

type Heard = (String, f64, f64, f64);
fn heard(words: Vec<TranscribedWord>) -> Vec<Heard> {
    words
        .into_iter()
        .map(|w| (w.text, w.start, w.end, w.probability))
        .collect()
}
fn word(text: &str, start: f64, end: f64, probability: f64) -> Heard {
    (text.into(), start, end, probability)
}
/// The words of one segment (0 to 9 s) with the given text and tokens; every token lasts 1 s.
fn words(text: &str, tokens: &[(&str, f64)]) -> Vec<Heard> {
    let entries: Vec<_> = tokens
        .iter()
        .enumerate()
        .map(|(i, (word, p))| serde_json::json!({"word": word, "start": i, "end": i + 1, "t_dtw": -1, "probability": p}))
        .collect();
    let value = serde_json::json!({"segments": [{"start": 0.0, "end": 9.0, "text": text, "words": entries}]});
    heard(
        parse_transcription(&value)
            .unwrap()
            .segments
            .remove(0)
            .words,
    )
}

#[test]
fn a_word_has_the_lowest_probability_of_its_tokens() {
    assert_eq!(
        words(
            " Luis Hornburg",
            &[(" Luis", 0.95), (" Horn", 0.9), ("burg", 0.41)]
        ),
        [
            word("Luis", 0.0, 1.0, 0.95),
            word("Hornburg", 1.0, 3.0, 0.41)
        ]
    );
}

#[test]
fn punctuation_joins_a_word_without_lowering_it() {
    assert_eq!(
        words(
            " Ja, Ost-West.",
            &[
                (" Ja", 0.9),
                (",", 0.1),
                (" Ost", 0.8),
                ("-", 0.1),
                ("West", 0.7),
                (".", 0.1)
            ]
        ),
        [word("Ja,", 0.0, 2.0, 0.9), word("Ost-West.", 2.0, 6.0, 0.7)]
    );
    // an opening mark belongs to the word it opens, a dash between spaces to the word before
    assert_eq!(
        words(
            " Er „kam“ – 5 %",
            &[
                (" Er", 0.9),
                (" „", 0.1),
                ("kam", 0.8),
                ("“", 0.1),
                (" –", 0.1),
                (" 5", 0.9),
                (" %", 0.3)
            ]
        ),
        [
            word("Er", 0.0, 1.0, 0.9),
            word("„kam“ –", 1.0, 5.0, 0.8),
            word("5", 5.0, 6.0, 0.9),
            word("%", 6.0, 7.0, 0.3)
        ]
    );
    // nothing before it
    assert_eq!(
        words(" - Ja", &[(" -", 0.1), (" Ja", 0.9)]),
        [word("-", 0.0, 1.0, 1.0), word("Ja", 1.0, 2.0, 0.9)]
    );
}

#[test]
fn special_and_blank_tokens_are_no_words() {
    assert_eq!(
        words(
            "Ja gut",
            &[
                ("[_BEG_]", 0.1),
                ("Ja", 0.8),
                (" ", 0.1),
                ("gut", 0.7),
                ("", 0.1),
                ("<|endoftext|>", 0.1)
            ]
        ),
        [word("Ja", 1.0, 2.0, 0.8), word("gut", 3.0, 4.0, 0.7)]
    );
}

#[test]
fn a_character_split_over_two_tokens_is_not_lost() {
    // v1.9.5 puts the character together itself
    assert_eq!(
        words(" Größe", &[(" Gr", 0.9), ("ö", 0.6), ("ße", 0.8)]),
        [word("Größe", 0.0, 3.0, 0.6)]
    );
    // a program that does not writes U+FFFD for each half; the text of the segment has the character
    assert_eq!(
        words(
            " Die Größe zählt.",
            &[
                (" Die", 0.9),
                (" Gr", 0.9),
                ("\u{FFFD}", 0.6),
                ("\u{FFFD}", 0.5),
                ("ße", 0.8),
                (" zählt", 0.9),
                (".", 0.9)
            ]
        ),
        [
            word("Die", 0.0, 1.0, 0.9),
            word("Größe", 1.0, 5.0, 0.5),
            word("zählt.", 5.0, 7.0, 0.9)
        ]
    );
    // even when the text cannot help, the word stays
    assert_eq!(
        words("", &[(" Gr", 0.9), ("\u{FFFD}", 0.6)]),
        [word("Gr\u{FFFD}", 0.0, 2.0, 0.6)]
    );
}

#[test]
fn unknown_times_are_replaced_and_missing_token_data_gives_no_words() {
    let parse = |words: serde_json::Value| {
        let value = serde_json::json!({"segments": [{"start": 3.0, "end": 4.0, "text": " Ja", "words": words}]});
        parse_transcription(&value).unwrap().segments.remove(0)
    };
    let unknown = parse(
        serde_json::json!([{"word": " Ja", "start": -0.01, "end": -0.01, "probability": 0.5}]),
    );
    assert_eq!(heard(unknown.words), [word("Ja", 3.0, 3.0, 0.5)]);
    for missing in [
        serde_json::Value::Null,
        serde_json::json!([{"word": " Ja", "start": 3.0, "end": 4.0}]),
        serde_json::json!([{"word": " Ja", "probability": 0.5}]),
    ] {
        let segment = parse(missing);
        assert!(segment.words.is_empty());
        assert_eq!(segment.text, "Ja", "the text is there all the same");
    }
}

#[tokio::test]
async fn the_words_of_several_segments_come_from_the_program() {
    let t = Temp::new();
    let b = backend(model(&t.0, "tokens"), ports(1));
    let running = b.start(&spec(DevicePolicy::Gpu)).await.unwrap();
    let done = b.transcribe(&running, request()).await.unwrap();
    b.stop(&running).await.unwrap();
    let words: Vec<_> = done.segments.into_iter().map(|s| heard(s.words)).collect();
    assert_eq!(
        words,
        [
            vec![
                word("Luis", 0.1, 0.5, 0.95),
                word("Hornburg.", 0.5, 2.0, 0.41)
            ],
            vec![word("Größe", 2.0, 4.0, 0.7)]
        ]
    );
}

#[tokio::test]
async fn a_model_is_started_transcribes_and_is_stopped() {
    let t = Temp::new();
    let range = ports(2);
    let b = backend(model(&t.0, "ok"), range);
    let running = b.start(&spec(DevicePolicy::Gpu)).await.unwrap();
    assert!(running.generation >= GENERATION_BASE);
    assert!(b.health(&running).await.unwrap());
    let mut asked = request();
    asked.prompt = Some("Jesaja".into());
    asked.temperature = Some(0.0);
    let done = b.transcribe(&running, asked).await.unwrap();
    assert_eq!(done.language.as_deref(), Some("german"));
    assert_eq!(done.segments.len(), 2);
    assert_eq!(
        done.segments[0].text,
        "lang=de prompt=Jesaja temperature=0 format=verbose_json"
    );
    assert_eq!(done.segments[1].start, 1.5);
    let sent = recorded(&t.0, "request");
    assert!(sent.contains("name=\"file\"; filename=\"audio.wav\"") && sent.contains("RIFF"));
    // what the program was started with
    let args = recorded(&t.0, "args");
    let args: Vec<&str> = args.lines().collect();
    assert_eq!(args[0], "--model");
    assert_eq!(args[2], "--host");
    assert_eq!(args[3], "127.0.0.1");
    let port: u16 = args[5].parse().unwrap();
    assert!((range.0..=range.1).contains(&port));
    assert!(args.contains(&"--flash-attn") && args.contains(&"--device"));
    assert!(!args.contains(&"--no-gpu") && !args.iter().any(|a| a.contains("convert")));
    // the run directory is private, is the working directory, and is gone after the stop
    let directory = private_directory(port);
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(
        std::fs::metadata(&directory).unwrap().permissions().mode() & 0o777,
        0o700
    );
    assert_eq!(
        std::fs::canonicalize(recorded(&t.0, "cwd")).unwrap(),
        std::fs::canonicalize(&directory).unwrap()
    );
    b.stop(&running).await.unwrap();
    assert!(!directory.exists());
    assert!(!b.health(&running).await.unwrap());
    assert_eq!(
        b.transcribe(&running, request()).await,
        Err(BackendError::Crashed)
    );
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        std::net::TcpListener::bind(("127.0.0.1", port)).is_ok(),
        "the port is free again"
    );
}

#[tokio::test]
async fn a_model_placed_on_the_cpu_is_started_without_the_gpu() {
    let t = Temp::new();
    let b = backend(model(&t.0, "ok"), ports(1));
    let running = b.start(&spec(DevicePolicy::Cpu)).await.unwrap();
    assert_eq!(running.spec.device, DevicePolicy::Cpu);
    let args = recorded(&t.0, "args");
    assert!(args.lines().any(|a| a == "--no-gpu"));
    assert!(!args.lines().any(|a| a == "--device" || a == "--flash-attn"));
    b.stop(&running).await.unwrap();
}

#[tokio::test]
async fn the_child_gets_a_cleared_environment() {
    let t = Temp::new();
    // SAFETY: the variable is set before any child starts and no other test reads it.
    unsafe { std::env::set_var("ELIEZER_SECRET_FOR_TEST", "hf_secret") };
    let b = backend(model(&t.0, "ok"), ports(1));
    let running = b.start(&spec(DevicePolicy::Gpu)).await.unwrap();
    let names = recorded(&t.0, "env");
    assert!(!names.contains("ELIEZER_SECRET_FOR_TEST"), "{names}");
    assert!(!names.contains("HF_TOKEN"));
    b.stop(&running).await.unwrap();
}

#[tokio::test]
async fn bad_requests_and_wrong_use_are_refused() {
    let t = Temp::new();
    let b = backend(model(&t.0, "ok"), ports(1));
    let running = b.start(&spec(DevicePolicy::Gpu)).await.unwrap();
    let mut short = request();
    short.wav = vec![1, 2, 3];
    assert_eq!(
        b.transcribe(&running, short).await,
        Err(BackendError::InvalidRequest)
    );
    let mut bad_language = request();
    bad_language.language = Some("de\r\nx".into());
    assert_eq!(
        b.transcribe(&running, bad_language).await,
        Err(BackendError::InvalidRequest)
    );
    let chat = ChatRequest {
        model: "stt".into(),
        input: "hi".into(),
        reasoning: None,
    };
    assert_eq!(
        b.chat(&running, chat).await.err(),
        Some(BackendError::InvalidRequest)
    );
    b.stop(&running).await.unwrap();
}

#[tokio::test]
async fn answers_that_are_no_transcript_are_mapped_to_errors() {
    for (mode, expected) in [
        ("error-500", BackendError::Crashed),
        ("bad-request", BackendError::InvalidRequest),
        ("no-segments", BackendError::Crashed),
    ] {
        let t = Temp::new();
        let b = backend(model(&t.0, mode), ports(1));
        let running = b.start(&spec(DevicePolicy::Gpu)).await.unwrap();
        assert_eq!(
            b.transcribe(&running, request()).await,
            Err(expected),
            "{mode}"
        );
        b.stop(&running).await.unwrap();
    }
}

#[tokio::test]
async fn a_program_that_dies_is_noticed() {
    let t = Temp::new();
    let b = backend(model(&t.0, "die-after-first"), ports(1));
    let running = b.start(&spec(DevicePolicy::Gpu)).await.unwrap();
    assert!(b.transcribe(&running, request()).await.is_ok());
    for _ in 0..50 {
        if !b.health(&running).await.unwrap() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(!b.health(&running).await.unwrap());
    assert_eq!(
        b.transcribe(&running, request()).await,
        Err(BackendError::Crashed)
    );
    b.stop(&running).await.unwrap();
}

#[tokio::test]
async fn a_slow_load_is_waited_for_and_starting_fails_cleanly() {
    // the program listens only after loading
    let t = Temp::new();
    let b = backend(model(&t.0, "slow-load 800"), ports(1));
    let running = b.start(&spec(DevicePolicy::Gpu)).await.unwrap();
    b.stop(&running).await.unwrap();

    // a program that dies while loading
    let t = Temp::new();
    let range = ports(1);
    let b = backend(model(&t.0, "crash"), range);
    assert_eq!(
        b.start(&spec(DevicePolicy::Gpu)).await.err(),
        Some(BackendError::Crashed)
    );
    assert!(!private_directory(range.0).exists());

    // never ready: gives up at the deadline
    let t = Temp::new();
    let range = ports(1);
    let b = backend_with(
        model(&t.0, "never-ready"),
        range,
        Duration::from_millis(900),
    );
    assert_eq!(
        b.start(&spec(DevicePolicy::Gpu)).await.err(),
        Some(BackendError::Unavailable)
    );
    assert!(!private_directory(range.0).exists());

    // a missing ggml file, an unknown model, a program that does not exist
    let t = Temp::new();
    let mut missing = model(&t.0, "ok");
    missing.file = t.0.join("gone.bin");
    let b = backend(missing, ports(1));
    assert_eq!(
        b.start(&spec(DevicePolicy::Gpu)).await.err(),
        Some(BackendError::ModelFile)
    );
    let mut other = spec(DevicePolicy::Gpu);
    other.model = "unknown".into();
    assert_eq!(b.start(&other).await.err(), Some(BackendError::Unavailable));
    let t = Temp::new();
    let b = WhispercppBackend::new(
        "/nonexistent/whisper-server".into(),
        ports(1),
        ProgramSettings::default(),
    );
    b.set_models(HashMap::from([("stt".to_owned(), model(&t.0, "ok"))]));
    assert_eq!(
        b.start(&spec(DevicePolicy::Gpu)).await.err(),
        Some(BackendError::Unavailable)
    );

    // a language that is not a language code never reaches the command line
    let t = Temp::new();
    let mut hostile = model(&t.0, "ok");
    hostile.language = "de; rm -rf".into();
    let b = backend(hostile, ports(1));
    assert_eq!(
        b.start(&spec(DevicePolicy::Gpu)).await.err(),
        Some(BackendError::InvalidRequest)
    );
}

#[tokio::test]
async fn instances_use_their_own_ports_and_the_range_is_respected() {
    let t1 = Temp::new();
    let t2 = Temp::new();
    let range = ports(2);
    let b = backend(model(&t1.0, "ok"), range);
    b.set_models(HashMap::from([
        ("stt".to_owned(), model(&t1.0, "ok")),
        ("stt2".to_owned(), model(&t2.0, "ok")),
    ]));
    let first = b.start(&spec(DevicePolicy::Gpu)).await.unwrap();
    let mut second_spec = spec(DevicePolicy::Gpu);
    second_spec.model = "stt2".into();
    let second = b.start(&second_spec).await.unwrap();
    assert_ne!(first.generation, second.generation);
    let mut third_spec = spec(DevicePolicy::Gpu);
    third_spec.model = "stt".into();
    assert_eq!(
        b.start(&third_spec).await.err(),
        Some(BackendError::Unavailable),
        "the range holds two"
    );
    b.stop(&first).await.unwrap();
    b.stop(&second).await.unwrap();
}

#[tokio::test]
async fn the_segment_settings_of_the_model_reach_the_program() {
    let t = Temp::new();
    let mut custom = model(&t.0, "ok");
    custom.split_on_word = false;
    custom.max_segment_chars = 90;
    let b = backend(custom, ports(1));
    let running = b.start(&spec(DevicePolicy::Gpu)).await.unwrap();
    b.transcribe(&running, request()).await.unwrap();
    let sent = recorded(&t.0, "request");
    assert!(sent.contains("name=\"split_on_word\"\r\n\r\nfalse\r\n"));
    assert!(sent.contains("name=\"max_len\"\r\n\r\n90\r\n"));
    b.stop(&running).await.unwrap();
}

#[tokio::test]
async fn the_stop_grace_time_is_a_setting() {
    let t = Temp::new();
    let b = backend(model(&t.0, "ok"), ports(1)).with_stop_grace(Duration::from_secs(2));
    let running = b.start(&spec(DevicePolicy::Gpu)).await.unwrap();
    b.stop(&running).await.unwrap();
}
