use eliezer_backend::{supervisor::*, *};
use eliezer_core::scheduler::{Clock, Instance, State};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
#[derive(Default)]
struct TestClock(AtomicU64);
impl Clock for TestClock {
    fn now_ms(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}
fn model(key: &str) -> Model {
    Model {
        instance: Instance {
            key: key.into(),
            state: State::Unloaded,
            bytes: 6,
            priority: 1,
            pinned: false,
            image: false,
            yields_when_idle: false,
            in_flight: 0,
            last_used_ms: 0,
        },
        default_spec: LoadSpec {
            model: key.into(),
            context: 1024,
            parallel: 1,
            bytes: 6,
            device: eliezer_core::config::DevicePolicy::Auto,
        },
        max_context: 4096,
    }
}
fn setup(config: FakeConfig) -> (Supervisor, Arc<TestClock>) {
    let clock = Arc::new(TestClock::default());
    (
        Supervisor::spawn(
            vec![model("a"), model("b")],
            Arc::new(FakeBackend::new(config)),
            clock.clone(),
            Settings {
                budget: 10,
                ram_budget: 0,
                idle_ms: 1000,
                wait_ms: 100,
                queue_max: 4,
                retry_ms: 30,
            },
        ),
        clock,
    )
}
async fn wait_state(s: &Supervisor, key: &str, state: State) {
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            if s.snapshot()
                .await
                .unwrap()
                .iter()
                .any(|i| i.key == key && i.state == state)
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}
#[tokio::test]
async fn load_evict_idle_and_reload() {
    let (s, clock) = setup(FakeConfig::default());
    s.load(model("a").default_spec).await.unwrap();
    s.load(model("b").default_spec).await.unwrap();
    wait_state(&s, "a", State::Unloaded).await;
    clock.0.store(1001, Ordering::Relaxed);
    s.tick().await.unwrap();
    wait_state(&s, "b", State::Unloaded).await;
    s.load(model("a").default_spec).await.unwrap();
    let mut changed = model("a").default_spec;
    changed.context = 2048;
    assert_eq!(s.load(changed).await.unwrap().context, 2048);
    s.unload("a".into()).await.unwrap();
    wait_state(&s, "a", State::Unloaded).await;
    s.shutdown().await;
}
#[tokio::test]
async fn busy_wait_timeout_and_disconnect() {
    let (s, clock) = setup(FakeConfig::default());
    let lease = s.acquire(model("a").default_spec).await.unwrap();
    let task = tokio::spawn({
        let s = s.clone();
        async move { s.load(model("b").default_spec).await }
    });
    // A second command ensures that the task gets a chance to enqueue.
    for _ in 0..20 {
        tokio::task::yield_now().await;
        s.snapshot().await.unwrap();
    }
    assert!(!task.is_finished());
    clock.0.store(101, Ordering::Relaxed);
    s.tick().await.unwrap();
    assert_eq!(task.await.unwrap(), Err(Error::Timeout));
    let cancelled = tokio::spawn({
        let s = s.clone();
        async move { s.load(model("b").default_spec).await }
    });
    tokio::task::yield_now().await;
    cancelled.abort();
    let _ = cancelled.await;
    s.tick().await.unwrap();
    drop(lease);
    s.unload("a".into()).await.unwrap();
    s.load(model("b").default_spec).await.unwrap();
    s.shutdown().await;
}
#[tokio::test]
async fn failed_start_is_reported_and_retry_uses_clock() {
    let (s, clock) = setup(FakeConfig {
        fail_load: true,
        ..Default::default()
    });
    assert_eq!(s.load(model("a").default_spec).await, Err(Error::Backend));
    wait_state(&s, "a", State::Failed).await;
    clock.0.store(31, Ordering::Relaxed);
    s.tick().await.unwrap();
    wait_state(&s, "a", State::Unloaded).await;
    let mut unknown = model("a").default_spec;
    unknown.model = "unknown".into();
    assert_eq!(s.load(unknown).await, Err(Error::UnknownModel));
    s.shutdown().await;
}
fn placing(ram_budget: u64) -> Supervisor {
    placing_with(ram_budget, false)
}
/// `yields`: the exclusive model behaves like a speech model (gives up the GPU while idle), not like a diffusion model.
fn placing_with(ram_budget: u64, yields: bool) -> Supervisor {
    placing_full(ram_budget, yields, FakeConfig::default()).0
}
fn placing_full(ram_budget: u64, yields: bool, fake: FakeConfig) -> (Supervisor, Arc<TestClock>) {
    placing_models(vec![model("a"), model("b")], ram_budget, yields, fake)
}
/// The language models given, an image (or speech) model "img", a GPU of 10 and no idle unloading: tests that move
/// the clock past the grace period must not see the idle timer do the work instead.
fn placing_models(
    models: Vec<Model>,
    ram_budget: u64,
    yields: bool,
    fake: FakeConfig,
) -> (Supervisor, Arc<TestClock>) {
    let clock = Arc::new(TestClock::default());
    let image = Model {
        instance: Instance {
            image: true,
            yields_when_idle: yields,
            ..model("img").instance
        },
        default_spec: model("img").default_spec,
        max_context: 4096,
    };
    let mut models = models;
    models.push(image);
    let supervisor = Supervisor::spawn(
        models,
        Arc::new(FakeBackend::new(fake)),
        clock.clone(),
        Settings {
            budget: 10,
            ram_budget,
            idle_ms: u64::MAX / 2,
            wait_ms: 100,
            queue_max: 4,
            retry_ms: 30,
        },
    );
    (supervisor, clock)
}
async fn place_of(s: &Supervisor, key: &str) -> eliezer_core::scheduler::Place {
    let status = s.status().await.unwrap();
    status.places.into_iter().find(|(k, _)| k == key).unwrap().1
}
#[tokio::test]
async fn a_language_model_goes_to_the_cpu_while_an_image_model_holds_the_gpu() {
    use eliezer_core::scheduler::Place;
    let s = placing(20);
    s.load(model("img").default_spec).await.unwrap();
    // 6 + 6 would not fit next to the image model; the language model takes the CPU instead.
    s.load(model("a").default_spec).await.unwrap();
    assert_eq!(place_of(&s, "a").await, Place::Cpu);
    assert_eq!(place_of(&s, "img").await, Place::Gpu);
    let status = s.status().await.unwrap();
    assert_eq!(status.ram_used, 6);
    // The image model stays loaded.
    wait_state(&s, "img", State::Loaded).await;
    s.shutdown().await;
}
#[tokio::test]
async fn a_language_model_evicts_an_idle_speech_model_instead_of_using_the_cpu() {
    use eliezer_core::scheduler::Place;
    let (s, clock) = placing_full(20, true, FakeConfig::default());
    s.load(model("img").default_spec).await.unwrap();
    // Within the grace period after its last use the speech model keeps the GPU; b goes to the CPU.
    s.load(model("b").default_spec).await.unwrap();
    assert_eq!(place_of(&s, "b").await, Place::Cpu);
    clock
        .0
        .store(eliezer_core::scheduler::YIELD_GRACE_MS, Ordering::Relaxed);
    s.load(model("a").default_spec).await.unwrap();
    assert_eq!(place_of(&s, "a").await, Place::Gpu);
    wait_state(&s, "img", State::Unloaded).await;
    // Only b, placed during the grace period, holds system memory.
    assert_eq!(s.status().await.unwrap().ram_used, 6);
    s.shutdown().await;
}
/// A supervisor whose loads each wait for a permit of the returned gate.
fn gated(
    ram_budget: u64,
    yields: bool,
) -> (Supervisor, Arc<TestClock>, Arc<tokio::sync::Semaphore>) {
    let gate = Arc::new(tokio::sync::Semaphore::new(0));
    let (s, clock) = placing_full(
        ram_budget,
        yields,
        FakeConfig {
            load_gate: Some(gate.clone()),
            ..FakeConfig::default()
        },
    );
    (s, clock, gate)
}
async fn state_of(s: &Supervisor, key: &str) -> State {
    let status = s.status().await.unwrap();
    status
        .instances
        .into_iter()
        .find(|i| i.key == key)
        .map(|i| i.state)
        .unwrap()
}
#[tokio::test]
async fn a_model_waits_while_a_conflicting_model_is_still_loading() {
    use eliezer_core::scheduler::Place;
    // Without a RAM budget the language model needs the GPU the image model is loading onto: it waits for the load
    // instead of being refused.
    let (s, _clock, gate) = gated(0, false);
    let loading = {
        let s = s.clone();
        tokio::spawn(async move { s.load(model("img").default_spec).await })
    };
    wait_state(&s, "img", State::Loading).await;
    let waiting = {
        let s = s.clone();
        tokio::spawn(async move { s.load(model("a").default_spec).await })
    };
    // However long img takes, a stays queued: neither refused nor started.
    for _ in 0..5 {
        s.tick().await.unwrap();
        tokio::task::yield_now().await;
    }
    assert_eq!(state_of(&s, "img").await, State::Loading);
    assert_eq!(state_of(&s, "a").await, State::Unloaded);
    assert!(!waiting.is_finished());
    gate.add_permits(2);
    loading.await.unwrap().unwrap();
    waiting.await.unwrap().unwrap();
    assert_eq!(place_of(&s, "a").await, Place::Gpu);
    s.shutdown().await;
}
#[tokio::test]
async fn a_request_waiting_for_a_conflicting_load_still_times_out() {
    let (s, clock, gate) = gated(0, false);
    let loading = {
        let s = s.clone();
        tokio::spawn(async move { s.load(model("img").default_spec).await })
    };
    wait_state(&s, "img", State::Loading).await;
    let waiting = {
        let s = s.clone();
        tokio::spawn(async move { s.load(model("a").default_spec).await })
    };
    for _ in 0..3 {
        s.tick().await.unwrap();
        tokio::task::yield_now().await;
    }
    assert!(!waiting.is_finished());
    clock.0.store(100, Ordering::Relaxed);
    s.tick().await.unwrap();
    assert!(matches!(waiting.await.unwrap(), Err(Error::Timeout)));
    // img's own request waited as long, so it times out too; the load itself goes on.
    assert!(matches!(loading.await.unwrap(), Err(Error::Timeout)));
    gate.add_permits(1);
    wait_state(&s, "img", State::Loaded).await;
    s.shutdown().await;
}
#[tokio::test]
async fn a_cpu_model_moves_to_the_gpu_with_its_next_request_once_the_image_model_is_gone() {
    use eliezer_core::scheduler::Place;
    let s = placing(20);
    s.load(model("a").default_spec).await.unwrap();
    assert_eq!(place_of(&s, "a").await, Place::Gpu);
    s.unload("a".into()).await.unwrap();
    wait_state(&s, "a", State::Unloaded).await;
    s.load(model("img").default_spec).await.unwrap();
    s.load(model("b").default_spec).await.unwrap();
    assert_eq!(place_of(&s, "b").await, Place::Cpu);
    // The image model goes away: b stays on the CPU until it is used again, then it moves to the free GPU.
    s.unload("img".into()).await.unwrap();
    wait_state(&s, "img", State::Unloaded).await;
    assert_eq!(place_of(&s, "b").await, Place::Cpu);
    s.load(model("b").default_spec).await.unwrap();
    assert_eq!(place_of(&s, "b").await, Place::Gpu);
    assert_eq!(s.status().await.unwrap().ram_used, 0);
    s.shutdown().await;
}
#[tokio::test]
async fn a_language_model_on_the_cpu_does_not_evict_another_one_to_move() {
    use eliezer_core::scheduler::Place;
    let s = placing(20);
    s.load(model("img").default_spec).await.unwrap();
    s.load(model("b").default_spec).await.unwrap();
    assert_eq!(place_of(&s, "b").await, Place::Cpu);
    s.unload("img".into()).await.unwrap();
    wait_state(&s, "img", State::Unloaded).await;
    // a takes the GPU (6 of 10); b would only fit by evicting a, so it stays on the CPU.
    s.load(model("a").default_spec).await.unwrap();
    assert_eq!(place_of(&s, "a").await, Place::Gpu);
    s.load(model("b").default_spec).await.unwrap();
    assert_eq!(place_of(&s, "b").await, Place::Cpu);
    assert_eq!(place_of(&s, "a").await, Place::Gpu);
    s.shutdown().await;
}
#[tokio::test]
async fn after_the_grace_period_a_language_model_moves_from_the_cpu_to_the_gpu() {
    use eliezer_core::scheduler::Place;
    let (s, clock) = placing_full(20, true, FakeConfig::default());
    s.load(model("img").default_spec).await.unwrap();
    s.load(model("b").default_spec).await.unwrap();
    assert_eq!(place_of(&s, "b").await, Place::Cpu);
    // Still within the grace period: b stays on the CPU.
    s.load(model("b").default_spec).await.unwrap();
    assert_eq!(place_of(&s, "b").await, Place::Cpu);
    clock
        .0
        .store(eliezer_core::scheduler::YIELD_GRACE_MS, Ordering::Relaxed);
    s.load(model("b").default_spec).await.unwrap();
    assert_eq!(place_of(&s, "b").await, Place::Gpu);
    wait_state(&s, "img", State::Unloaded).await;
    assert_eq!(s.status().await.unwrap().ram_used, 0);
    s.shutdown().await;
}
/// b placed on the CPU while the speech model img held the GPU, and the clock past the grace period.
async fn b_on_the_cpu_after_the_grace(s: &Supervisor, clock: &TestClock) {
    use eliezer_core::scheduler::Place;
    s.load(model("img").default_spec).await.unwrap();
    s.load(model("b").default_spec).await.unwrap();
    assert_eq!(place_of(s, "b").await, Place::Cpu);
    clock
        .0
        .store(eliezer_core::scheduler::YIELD_GRACE_MS, Ordering::Relaxed);
}
#[tokio::test]
async fn a_pinned_language_model_on_the_cpu_does_not_move() {
    use eliezer_core::scheduler::Place;
    let mut b = model("b");
    b.instance.pinned = true;
    let (s, clock) = placing_models(vec![model("a"), b], 20, true, FakeConfig::default());
    b_on_the_cpu_after_the_grace(&s, &clock).await;
    s.load(model("b").default_spec).await.unwrap();
    assert_eq!(place_of(&s, "b").await, Place::Cpu);
    // The speech model can still have the GPU.
    s.load(model("img").default_spec).await.unwrap();
    assert_eq!(state_of(&s, "img").await, State::Loaded);
    s.shutdown().await;
}
#[tokio::test]
async fn requests_queued_during_a_move_each_get_one_answer() {
    use eliezer_core::scheduler::Place;
    let (s, clock) = placing_full(
        20,
        true,
        FakeConfig {
            load_delay: std::time::Duration::from_millis(20),
            ..FakeConfig::default()
        },
    );
    b_on_the_cpu_after_the_grace(&s, &clock).await;
    let requests: Vec<_> = (0..3)
        .map(|_| {
            let s = s.clone();
            tokio::spawn(async move {
                s.acquire(model("b").default_spec)
                    .await
                    .map(|l| l.running.generation)
            })
        })
        .collect();
    let mut generations = Vec::new();
    for request in requests {
        generations.push(request.await.unwrap().unwrap());
    }
    // All three are served by the one load on the GPU.
    generations.dedup();
    assert_eq!(generations.len(), 1, "{generations:?}");
    assert_eq!(place_of(&s, "b").await, Place::Gpu);
    assert_eq!(s.status().await.unwrap().ram_used, 0);
    s.shutdown().await;
}
#[tokio::test]
async fn a_move_waits_for_the_evicted_speech_model_to_unload_instead_of_loading_on_the_cpu() {
    use eliezer_core::scheduler::Place;
    // One permit: b's unload from the CPU goes through, the speech model's unload is held.
    let stops = Arc::new(tokio::sync::Semaphore::new(1));
    let (s, clock) = placing_full(
        20,
        true,
        FakeConfig {
            stop_gate: Some(stops.clone()),
            ..FakeConfig::default()
        },
    );
    b_on_the_cpu_after_the_grace(&s, &clock).await;
    let request = {
        let s = s.clone();
        tokio::spawn(async move {
            s.acquire(model("b").default_spec)
                .await
                .map(|l| l.running.generation)
        })
    };
    wait_state(&s, "img", State::Unloading).await;
    // Commands reaching the supervisor meanwhile (status polls, the tick) must not load b on the CPU.
    for _ in 0..5 {
        s.tick().await.unwrap();
        assert_eq!(state_of(&s, "b").await, State::Unloaded);
    }
    stops.add_permits(1);
    // img and b were started before (generations 0 and 1); the move's load on the GPU is the only other one.
    assert_eq!(request.await.unwrap().unwrap(), 2);
    assert_eq!(place_of(&s, "b").await, Place::Gpu);
    // The shutdown unloads b.
    stops.add_permits(1);
    s.shutdown().await;
}
#[tokio::test]
async fn an_explicit_unload_during_a_move_is_honoured_and_the_request_still_served() {
    use eliezer_core::scheduler::Place;
    let gate = Arc::new(tokio::sync::Semaphore::new(2));
    let (s, clock) = placing_full(
        20,
        true,
        FakeConfig {
            load_gate: Some(gate.clone()),
            ..FakeConfig::default()
        },
    );
    b_on_the_cpu_after_the_grace(&s, &clock).await;
    let request = {
        let s = s.clone();
        tokio::spawn(async move { s.load(model("b").default_spec).await })
    };
    // The move unloads b from the CPU and starts it on the GPU, where the gate holds it.
    wait_state(&s, "b", State::Loading).await;
    assert_eq!(place_of(&s, "b").await, Place::Gpu);
    let unload = {
        let s = s.clone();
        tokio::spawn(async move { s.unload("b".into()).await })
    };
    gate.add_permits(2);
    unload.await.unwrap().unwrap();
    request.await.unwrap().unwrap();
    assert_eq!(state_of(&s, "b").await, State::Loaded);
    s.shutdown().await;
}
#[tokio::test]
async fn a_failed_load_after_a_move_answers_the_request_with_an_error() {
    let fake = FakeConfig::default();
    let fail_on_gpu = fake.fail_on_gpu.clone();
    let (s, clock) = placing_full(20, true, fake);
    b_on_the_cpu_after_the_grace(&s, &clock).await;
    fail_on_gpu.store(true, Ordering::Relaxed);
    assert!(matches!(
        s.load(model("b").default_spec).await,
        Err(Error::Backend)
    ));
    assert_eq!(state_of(&s, "b").await, State::Failed);
    // Nothing still holds system memory for it.
    assert_eq!(s.status().await.unwrap().ram_used, 0);
    s.shutdown().await;
}
#[tokio::test]
async fn a_model_that_has_just_loaded_serves_its_request_before_another_plan_evicts_it() {
    // No RAM budget: a and b (6 each) do not fit the GPU (10) together; b's plan would evict an idle a.
    let (s, _clock) = placing_full(
        0,
        false,
        FakeConfig {
            load_delay: std::time::Duration::from_millis(20),
            ..FakeConfig::default()
        },
    );
    let first = {
        let s = s.clone();
        tokio::spawn(async move {
            s.acquire(model("a").default_spec)
                .await
                .map(|l| l.running.generation)
        })
    };
    wait_state(&s, "a", State::Loading).await;
    let second = {
        let s = s.clone();
        tokio::spawn(async move { s.load(model("b").default_spec).await })
    };
    // a is served by its first load (generation 0), not evicted and loaded again.
    assert_eq!(first.await.unwrap().unwrap(), 0);
    second.await.unwrap().unwrap();
    s.shutdown().await;
}
#[tokio::test]
async fn an_explicit_device_is_respected() {
    use eliezer_core::{config::DevicePolicy, scheduler::Place};
    let s = placing(20);
    let mut spec = model("a").default_spec;
    spec.device = DevicePolicy::Cpu;
    s.load(spec).await.unwrap();
    assert_eq!(place_of(&s, "a").await, Place::Cpu);
    s.shutdown().await;
}
#[tokio::test]
async fn without_a_ram_budget_nothing_moves_to_the_cpu() {
    use eliezer_core::scheduler::Place;
    let s = placing(0);
    s.load(model("img").default_spec).await.unwrap();
    // The old behavior: the language model needs the GPU; 6 + 6 > 10, so the image model is
    // evicted (same priority) or the load is rejected, but never placed on the CPU.
    let _ = s.load(model("a").default_spec).await;
    assert_ne!(place_of(&s, "a").await, Place::Cpu);
    s.shutdown().await;
}
#[tokio::test]
async fn too_little_ram_is_reported_for_the_cpu() {
    use eliezer_core::{config::DevicePolicy, scheduler::Place};
    let s = placing(4);
    let mut spec = model("a").default_spec;
    spec.device = DevicePolicy::Cpu;
    assert_eq!(
        s.load(spec).await,
        Err(Error::InsufficientMemory {
            needed: 6,
            free: 4,
            place: Place::Cpu
        })
    );
    s.shutdown().await;
}

/// A backend whose pictures fail; whether the program still answers is set by the test.
struct Failing {
    inner: FakeBackend,
    error: BackendError,
    alive: bool,
}
impl Backend for Failing {
    fn start<'a>(&'a self, spec: &'a LoadSpec) -> BackendFuture<'a, Running> {
        self.inner.start(spec)
    }
    fn stop<'a>(&'a self, running: &'a Running) -> BackendFuture<'a, ()> {
        self.inner.stop(running)
    }
    fn health<'a>(&'a self, _: &'a Running) -> BackendFuture<'a, bool> {
        let alive = self.alive;
        Box::pin(async move { Ok(alive) })
    }
    fn chat<'a>(
        &'a self,
        running: &'a Running,
        request: ChatRequest,
    ) -> BackendFuture<'a, tokio::sync::mpsc::Receiver<Result<Chunk, BackendError>>> {
        self.inner.chat(running, request)
    }
    fn image<'a>(&'a self, _: &'a Running, _: ImageRequest) -> BackendFuture<'a, Vec<String>> {
        let error = self.error;
        Box::pin(async move { Err(error) })
    }
}
fn picture(key: &str) -> ImageRequest {
    ImageRequest {
        model: key.into(),
        prompt: "x".into(),
        count: 1,
        size: None,
        seed: None,
        references: Vec::new(),
    }
}
async fn failing_picture(error: BackendError, alive: bool) -> (Result<Vec<String>, Error>, State) {
    let backend = Arc::new(Failing {
        inner: FakeBackend::new(FakeConfig::default()),
        error,
        alive,
    });
    let s = Supervisor::spawn(
        vec![model("a")],
        backend.clone(),
        Arc::new(TestClock::default()),
        Settings {
            budget: 10,
            ram_budget: 0,
            idle_ms: 1000,
            wait_ms: 100,
            queue_max: 4,
            retry_ms: 30,
        },
    );
    let lease = s.acquire(model("a").default_spec).await.unwrap();
    let result = s.image(&lease, picture("a"), backend.as_ref()).await;
    // let the supervisor handle a crash report, if there is one
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let state = s
        .snapshot()
        .await
        .unwrap()
        .iter()
        .find(|i| i.key == "a")
        .unwrap()
        .state;
    s.shutdown().await;
    (result, state)
}
#[tokio::test]
async fn a_failed_picture_does_not_take_the_model_down_while_its_program_answers() {
    // a request the program refused: that request's error only
    let (result, state) = failing_picture(BackendError::InvalidRequest, true).await;
    assert_eq!(result, Err(Error::InvalidRequest));
    assert_eq!(state, State::Loaded);
    // a picture that could not be drawn, the program still answers: the model stays loaded for the other jobs
    let (result, state) = failing_picture(BackendError::Crashed, true).await;
    assert_eq!(result, Err(Error::Backend));
    assert_eq!(state, State::Loaded);
    // the program is gone: now it is a crash
    let (result, state) = failing_picture(BackendError::Crashed, false).await;
    assert_eq!(result, Err(Error::Backend));
    assert_eq!(state, State::Failed);
}
