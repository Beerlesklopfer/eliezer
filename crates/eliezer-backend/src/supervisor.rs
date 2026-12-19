//! A single task manages instances; load and unload work runs outside of it.
use crate::{
    Backend, BackendError, ChatRequest, Chunk, EmbedRequest, Embeddings, ImageRequest, LoadSpec,
    MusicRequest, Running, SpeechRequest, Transcription, TranscriptionRequest,
};
use eliezer_core::{
    config::DevicePolicy,
    scheduler::{
        Clock, Instance, Place, Plan, Queue, Queued, State, blocked_by, choose_place,
        free_after_eviction, idle_candidates, image_priority, plan_load,
    },
};
use std::{collections::BTreeMap, sync::Arc, time::Duration};
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    UnknownModel,
    InvalidLoad,
    /// Requirement and the memory that would be free after permitted eviction, in bytes, in the
    /// pool (GPU or CPU memory) the model was meant for.
    InsufficientMemory {
        needed: u64,
        free: u64,
        place: Place,
    },
    /// The model needs the GPU alone (or the GPU holds an image model), and this pinned model holds it.
    BlockedByPinned(String),
    QueueFull,
    Timeout,
    Busy,
    Backend,
    /// The request itself is unusable (for example longer than the context window);
    /// the model is fine.
    InvalidRequest,
    /// The model file is missing or unreadable.
    ModelFile,
    Stopped,
    /// The model sent nothing for this many seconds; the request was ended.
    Stalled(u64),
}
#[derive(Clone)]
pub struct Model {
    pub instance: Instance,
    pub default_spec: LoadSpec,
    pub max_context: u32,
    /// System memory the model needs beside its GPU share when it is placed on the GPU (expert weights kept in RAM,
    /// a table read from a further file of a split model); on the CPU it needs `bytes + host_bytes`. 0 for most models.
    pub host_bytes: u64,
    /// The size of the model's files, which a model on the CPU maps from the page cache; 0 when unknown.
    pub file_bytes: u64,
}
#[derive(Clone)]
pub struct Settings {
    pub budget: u64,
    /// Memory for models placed on the CPU; 0 turns CPU placement off.
    pub ram_budget: u64,
    pub idle_ms: u64,
    pub wait_ms: u64,
    pub queue_max: usize,
    pub retry_ms: u64,
}
/// Everything the status endpoint needs, taken at one instant.
#[derive(Debug, Clone)]
pub struct StatusInfo {
    pub now_ms: u64,
    pub instances: Vec<Instance>,
    /// Where each model lives (the pool of its last or current load).
    pub places: Vec<(String, Place)>,
    /// Bytes the instances on the CPU hold.
    pub ram_used: u64,
    /// Per model: the system memory it needs beside its GPU share (`Model::host_bytes`) and the share it holds now
    /// beside the GPU (0 unless it is loaded, loading or unloading on the GPU).
    pub hosts: Vec<(String, u64, u64)>,
    /// Waiting requests as (model, enqueued_ms), in queue order.
    pub queue: Vec<(String, u64)>,
}
#[derive(Clone)]
pub struct Supervisor {
    tx: mpsc::Sender<Command>,
}
pub struct Lease {
    pub running: Running,
    tx: Option<mpsc::Sender<Command>>,
}
impl Drop for Lease {
    fn drop(&mut self) {
        let Some(tx) = self.tx.clone() else {
            return;
        };
        let key = self.running.spec.model.clone();
        // Releasing must keep working even when the command queue is full.
        tokio::spawn(async move {
            let _ = tx.send(Command::Release(key)).await;
        });
    }
}
struct Pending {
    spec: LoadSpec,
    active: bool,
    reply: oneshot::Sender<Result<Lease, Error>>,
}
enum Command {
    Load(Pending),
    Release(String),
    Unload(String, oneshot::Sender<Result<(), Error>>),
    Snapshot(oneshot::Sender<Vec<Instance>>),
    Loaded(oneshot::Sender<Vec<LoadSpec>>),
    Status(oneshot::Sender<StatusInfo>),
    Reconfigure(Vec<Model>, Settings, oneshot::Sender<()>),
    Tick(oneshot::Sender<()>),
    Started(String, Result<Running, BackendError>),
    Stopped(String, Result<(), BackendError>),
    Crash(String),
    Shutdown(oneshot::Sender<()>),
}
struct Entry {
    model: Model,
    /// The pool of the current or last load.
    place: Place,
    running: Option<Running>,
    failed_ms: u64,
    /// Removed from the configuration: refuses new requests and unloads once idle.
    retired: bool,
    /// Unloaded from the CPU to move to the GPU: the next load takes the GPU only if that evicts no other
    /// language model, else it goes back to the CPU.
    moving: bool,
    /// The system memory beside the GPU charged for the current or last load (the configured share may have
    /// changed since).
    host_held: u64,
}
struct Actor {
    entries: BTreeMap<String, Entry>,
    backend: Arc<dyn Backend>,
    clock: Arc<dyn Clock>,
    settings: Settings,
    queue: Queue<Pending>,
    next_id: u64,
    tx: mpsc::Sender<Command>,
    unload: BTreeMap<String, Vec<oneshot::Sender<Result<(), Error>>>>,
}
impl Supervisor {
    pub fn spawn(
        models: Vec<Model>,
        backend: Arc<dyn Backend>,
        clock: Arc<dyn Clock>,
        settings: Settings,
    ) -> Self {
        let (tx, rx) = mpsc::channel(128);
        let actor = Actor {
            entries: models
                .into_iter()
                .map(|model| {
                    (
                        model.instance.key.clone(),
                        Entry {
                            model,
                            running: None,
                            place: Place::Gpu,
                            failed_ms: 0,
                            retired: false,
                            moving: false,
                            host_held: 0,
                        },
                    )
                })
                .collect(),
            backend,
            clock,
            queue: Queue::new(settings.queue_max),
            settings,
            next_id: 0,
            tx: tx.clone(),
            unload: BTreeMap::new(),
        };
        tokio::spawn(actor.run(rx));
        Self { tx }
    }
    async fn request(&self, spec: LoadSpec, active: bool) -> Result<Lease, Error> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(Command::Load(Pending {
                spec,
                active,
                reply,
            }))
            .await
            .map_err(|_| Error::Stopped)?;
        rx.await.map_err(|_| Error::Stopped)?
    }
    pub async fn load(&self, spec: LoadSpec) -> Result<LoadSpec, Error> {
        let lease = self.request(spec, false).await?;
        Ok(lease.running.spec.clone())
    }
    pub async fn acquire(&self, spec: LoadSpec) -> Result<Lease, Error> {
        self.request(spec, true).await
    }
    pub async fn unload(&self, key: String) -> Result<(), Error> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(Command::Unload(key, tx))
            .await
            .map_err(|_| Error::Stopped)?;
        rx.await.map_err(|_| Error::Stopped)?
    }
    pub async fn snapshot(&self) -> Result<Vec<Instance>, Error> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(Command::Snapshot(tx))
            .await
            .map_err(|_| Error::Stopped)?;
        rx.await.map_err(|_| Error::Stopped)
    }
    /// The configurations actually loaded (context length and parallelism).
    pub async fn loaded(&self) -> Result<Vec<LoadSpec>, Error> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(Command::Loaded(tx))
            .await
            .map_err(|_| Error::Stopped)?;
        rx.await.map_err(|_| Error::Stopped)
    }
    pub async fn status(&self) -> Result<StatusInfo, Error> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(Command::Status(tx))
            .await
            .map_err(|_| Error::Stopped)?;
        rx.await.map_err(|_| Error::Stopped)
    }
    /// Applies a reloaded configuration: new models appear, changed settings take effect,
    /// removed models refuse new requests and are unloaded as soon as they are idle.
    pub async fn reconfigure(&self, models: Vec<Model>, settings: Settings) -> Result<(), Error> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(Command::Reconfigure(models, settings, tx))
            .await
            .map_err(|_| Error::Stopped)?;
        rx.await.map_err(|_| Error::Stopped)
    }
    pub async fn tick(&self) -> Result<(), Error> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(Command::Tick(tx))
            .await
            .map_err(|_| Error::Stopped)?;
        rx.await.map_err(|_| Error::Stopped)
    }
    pub async fn chat(
        &self,
        lease: &Lease,
        request: ChatRequest,
        backend: &dyn Backend,
    ) -> Result<mpsc::Receiver<Result<Chunk, BackendError>>, Error> {
        match backend.chat(&lease.running, request).await {
            Ok(stream) => Ok(stream),
            Err(BackendError::InvalidRequest) => Err(Error::InvalidRequest),
            Err(_) => {
                let _ = self
                    .tx
                    .send(Command::Crash(lease.running.spec.model.clone()))
                    .await;
                Err(Error::Backend)
            }
        }
    }
    pub async fn embed(
        &self,
        lease: &Lease,
        request: EmbedRequest,
        backend: &dyn Backend,
    ) -> Result<Embeddings, Error> {
        match backend.embed(&lease.running, request).await {
            Ok(result) => Ok(result),
            Err(BackendError::InvalidRequest) => Err(Error::InvalidRequest),
            Err(_) => {
                self.report_crash(lease.running.spec.model.clone()).await;
                Err(Error::Backend)
            }
        }
    }
    pub async fn image(
        &self,
        lease: &Lease,
        request: ImageRequest,
        backend: &dyn Backend,
    ) -> Result<Vec<String>, Error> {
        match backend.image(&lease.running, request).await {
            Ok(result) => Ok(result),
            Err(error) => Err(self.generation_failed(lease, error, backend).await),
        }
    }
    pub async fn music(
        &self,
        lease: &Lease,
        request: MusicRequest,
        backend: &dyn Backend,
    ) -> Result<Vec<u8>, Error> {
        match backend.music(&lease.running, request).await {
            Ok(result) => Ok(result),
            Err(error) => Err(self.generation_failed(lease, error, backend).await),
        }
    }
    pub async fn speak(
        &self,
        lease: &Lease,
        request: SpeechRequest,
        backend: &dyn Backend,
    ) -> Result<Vec<u8>, Error> {
        match backend.speak(&lease.running, request).await {
            Ok(result) => Ok(result),
            Err(error) => Err(self.generation_failed(lease, error, backend).await),
        }
    }
    pub async fn transcribe(
        &self,
        lease: &Lease,
        request: TranscriptionRequest,
        backend: &dyn Backend,
    ) -> Result<Transcription, Error> {
        match backend.transcribe(&lease.running, request).await {
            Ok(result) => Ok(result),
            Err(error) => Err(self.generation_failed(lease, error, backend).await),
        }
    }
    /// What a failed request of a generation model (a program of its own) means. A request that the program
    /// refused or could not draw is that request's failure: the program still answers, other requests are being
    /// served by it, and marking the model as crashed would kill their jobs. Only a program that no longer
    /// answers is a crash.
    async fn generation_failed(
        &self,
        lease: &Lease,
        error: BackendError,
        backend: &dyn Backend,
    ) -> Error {
        if error == BackendError::InvalidRequest {
            return Error::InvalidRequest;
        }
        if !matches!(backend.health(&lease.running).await, Ok(true)) {
            self.report_crash(lease.running.spec.model.clone()).await;
        }
        Error::Backend
    }
    pub async fn report_crash(&self, key: String) {
        let _ = self.tx.send(Command::Crash(key)).await;
    }
    pub async fn shutdown(&self) {
        let (tx, rx) = oneshot::channel();
        if self.tx.send(Command::Shutdown(tx)).await.is_ok() {
            let _ = rx.await;
        }
    }
}
impl Actor {
    fn snapshot(&self) -> Vec<Instance> {
        self.entries
            .values()
            .map(|e| e.model.instance.clone())
            .collect()
    }
    fn reconfigure(&mut self, models: Vec<Model>, settings: Settings) {
        let wanted: std::collections::BTreeSet<String> =
            models.iter().map(|m| m.instance.key.clone()).collect();
        for entry in self.entries.values_mut() {
            entry.retired = !wanted.contains(&entry.model.instance.key);
        }
        for model in models {
            match self.entries.get_mut(&model.instance.key) {
                Some(entry) => {
                    let idle =
                        matches!(entry.model.instance.state, State::Unloaded | State::Failed);
                    let instance = &mut entry.model.instance;
                    instance.priority = model.instance.priority;
                    instance.pinned = model.instance.pinned;
                    instance.image = model.instance.image;
                    instance.yields_when_idle = model.instance.yields_when_idle;
                    if idle {
                        instance.bytes = model.instance.bytes;
                    }
                    // Charged from the next load on; the running load keeps what it was charged (`host_held`).
                    entry.model.host_bytes = model.host_bytes;
                    entry.model.default_spec = model.default_spec;
                    entry.model.max_context = model.max_context;
                }
                None => {
                    self.entries.insert(
                        model.instance.key.clone(),
                        Entry {
                            model,
                            running: None,
                            place: Place::Gpu,
                            failed_ms: 0,
                            retired: false,
                            moving: false,
                            host_held: 0,
                        },
                    );
                }
            }
        }
        self.queue.set_max(settings.queue_max);
        self.settings = settings;
    }
    fn stop(&mut self, key: &str) {
        let Some(entry) = self.entries.get_mut(key) else {
            return;
        };
        if entry.model.instance.state != State::Loaded || entry.model.instance.in_flight > 0 {
            return;
        }
        let Some(running) = entry.running.take() else {
            return;
        };
        entry.model.instance.state = State::Unloading;
        let backend = self.backend.clone();
        let tx = self.tx.clone();
        let key = key.to_owned();
        tokio::spawn(async move {
            let result = backend.stop(&running).await;
            let _ = tx.send(Command::Stopped(key, result)).await;
        });
    }
    fn start(&mut self, mut spec: LoadSpec, place: Place) {
        // System memory the other models need from what the kernel reports as available: the file pages they map
        // (counted as available, since the kernel could drop them, but they need them). Their KV caches and buffers
        // are anonymous memory, already taken off `MemAvailable`. A GPU model's share beside the GPU is file pages; for
        // a model on the CPU these are its files, or its whole size when they are not known.
        let others = self.ram_beside_gpu(&spec.model).saturating_add(
            self.entries
                .values()
                .filter(|e| {
                    e.place == Place::Cpu
                        && e.model.instance.key != spec.model
                        && matches!(
                            e.model.instance.state,
                            State::Loaded | State::Loading | State::Unloading
                        )
                })
                .fold(0_u64, |sum, e| {
                    let mapped = match e.model.file_bytes {
                        0 => e.model.instance.bytes,
                        files => files.min(e.model.instance.bytes),
                    };
                    sum.saturating_add(mapped)
                }),
        );
        let Some(entry) = self.entries.get_mut(&spec.model) else {
            return;
        };
        entry.place = place;
        entry.moving = false;
        entry.host_held = entry.model.host_bytes;
        // The backend is told where, never "auto".
        spec.device = place.device();
        entry.model.instance.state = State::Loading;
        // On the CPU the instance holds the whole model, its GPU share included.
        entry.model.instance.bytes = match place {
            Place::Cpu => spec.bytes.saturating_add(entry.model.host_bytes),
            Place::Gpu => spec.bytes,
        };
        // The system memory this load needs: all of it on the CPU, the share beside the GPU otherwise.
        let needed = match place {
            Place::Cpu => entry.model.instance.bytes,
            Place::Gpu => entry.model.host_bytes,
        };
        let backend = self.backend.clone();
        let tx = self.tx.clone();
        tokio::spawn(async move {
            let available = if needed > 0 {
                tokio::task::spawn_blocking(eliezer_core::memory::available_memory)
                    .await
                    .ok()
                    .flatten()
            } else {
                None
            };
            if let Some(available) = available.map(|a| a.saturating_sub(others))
                && eliezer_core::memory::short_of_ram(needed, available)
            {
                tracing::warn!(
                    event = "ram_short",
                    model = %spec.model,
                    needed_gb = needed as f64 / 1e9,
                    available_gb = available as f64 / 1e9,
                    other_models_gb = others as f64 / 1e9,
                    "The model needs more system memory than is available; it will read its weights from disk again \
                     and again and answer very slowly. Free memory (a full tmpfs such as /tmp counts) or move fewer \
                     layers to the CPU"
                );
            }
            let result = backend.start(&spec).await;
            let _ = tx.send(Command::Started(spec.model.clone(), result)).await;
        });
    }
    fn tick(&mut self) {
        let now = self.clock.now_ms();
        self.queue.remove_if(|item| item.value.reply.is_closed());
        for item in self
            .queue
            .remove_if(|item| now.saturating_sub(item.enqueued_ms) >= self.settings.wait_ms)
        {
            let _ = item.value.reply.send(Err(Error::Timeout));
        }
        // A move whose requests are all gone (timed out or cancelled) is over: the next request places the model
        // afresh.
        let queued: Vec<String> = self
            .queue
            .iter()
            .map(|(model, _)| model.to_owned())
            .collect();
        for entry in self.entries.values_mut() {
            if !queued.contains(&entry.model.instance.key) {
                entry.moving = false;
            }
        }
        for entry in self.entries.values_mut() {
            if entry.model.instance.state == State::Failed
                && entry.model.instance.in_flight == 0
                && now.saturating_sub(entry.failed_ms) >= self.settings.retry_ms
            {
                entry.model.instance.state = State::Unloaded;
                // After a failed start or a crash on the CPU it shows its plain size again, as after an unload.
                entry.model.instance.bytes = entry.model.default_spec.bytes;
            }
        }
        for key in idle_candidates(&self.snapshot(), now, self.settings.idle_ms) {
            self.stop(&key);
        }
        let retired: Vec<String> = self
            .entries
            .values()
            .filter(|e| e.retired)
            .map(|e| e.model.instance.key.clone())
            .collect();
        for key in retired {
            self.stop(&key);
            let gone = self.entries.get(&key).is_some_and(|e| {
                matches!(e.model.instance.state, State::Unloaded | State::Failed)
                    && e.model.instance.in_flight == 0
            });
            if gone {
                self.entries.remove(&key);
            }
        }
    }
    /// Plans a load inside one pool of memory: only the instances living there compete for its
    /// budget, and the exclusivity of diffusion models applies to the GPU only. Returns the plan and,
    /// for a rejection, the memory that would be free beside pinned or busy models.
    /// Plans a load in `place`. On the CPU the model needs its whole size (`bytes + host`); on the GPU its share
    /// beside the GPU (`host`) must fit into the RAM budget as well, when there is one.
    /// With a refusal, the shortage says which pool refused: on the GPU, the GPU itself or the RAM for the share.
    fn plan_in(&self, place: Place, request: &Instance, host: u64) -> (Plan, Shortage) {
        if place == Place::Cpu {
            let mut whole = request.clone();
            whole.bytes = whole.bytes.saturating_add(host);
            // As for a share beside the GPU: idle GPU models holding RAM may be evicted for it, busy ones waited for.
            let (plan, free) = self.plan_beside(request, whole.bytes, &[]);
            return (
                plan,
                Shortage {
                    needed: whole.bytes,
                    free,
                    place: Place::Cpu,
                },
            );
        }
        let (plan, free) = self.plan_pool(Place::Gpu, request);
        let on_gpu = Shortage {
            needed: request.bytes,
            free,
            place: Place::Gpu,
        };
        if host == 0 || self.settings.ram_budget == 0 || matches!(plan, Plan::Reject) {
            return (plan, on_gpu);
        }
        let victims = match &plan {
            Plan::LoadAfterUnload(keys) => keys.clone(),
            _ => Vec::new(),
        };
        let (beside, ram_free) = self.plan_beside(request, host, &victims);
        if matches!(beside, Plan::Reject) {
            return (
                Plan::Reject,
                Shortage {
                    needed: host,
                    free: ram_free,
                    place: Place::Cpu,
                },
            );
        }
        (combine(plan, beside), on_gpu)
    }
    /// RAM held beside the GPU by models loaded there; it counts against the RAM budget.
    fn ram_beside_gpu(&self, except: &str) -> u64 {
        self.entries
            .values()
            .filter(|e| {
                e.place == Place::Gpu
                    && e.model.instance.key != except
                    && matches!(
                        e.model.instance.state,
                        State::Loaded | State::Loading | State::Unloading
                    )
            })
            .fold(0_u64, |sum, e| sum.saturating_add(e.host_held))
    }
    /// The RAM beside the GPU that unloading these GPU models frees.
    fn host_freed(&self, keys: &[String]) -> u64 {
        keys.iter()
            .filter_map(|k| self.entries.get(k))
            .filter(|e| e.place == Place::Gpu)
            .fold(0_u64, |sum, e| sum.saturating_add(e.host_held))
    }
    /// Plans the RAM share of a GPU load (or, with `host` the whole size and no victims, a load on the CPU) beside
    /// the models in RAM. Unloading `victims` (the GPU plan's) frees their shares; if that is not enough, idle GPU models holding a share are evicted for it too; if busy, loading or
    /// unloading GPU models hold what is missing, the request waits for them.
    fn plan_beside(&self, request: &Instance, host: u64, victims: &[String]) -> (Plan, u64) {
        let mut share = request.clone();
        share.bytes = host;
        share.image = false;
        let beside = self.ram_beside_gpu(&request.key);
        let with_freed = |keys: &[String]| beside.saturating_sub(self.host_freed(keys));
        let (plan, free) = self.plan_pool_with(Place::Cpu, &share, with_freed(victims));
        if !matches!(plan, Plan::Reject) {
            return (plan, free);
        }
        let may_go = |e: &&Entry| {
            e.place == Place::Gpu
                && e.model.instance.key != request.key
                && !e.model.instance.pinned
                && e.host_held > 0
                && !victims.contains(&e.model.instance.key)
                && (e.model.instance.image || e.model.instance.priority <= request.priority)
        };
        let mut idle: Vec<&Entry> = self
            .entries
            .values()
            .filter(may_go)
            .filter(|e| e.model.instance.state == State::Loaded && e.model.instance.in_flight == 0)
            .collect();
        idle.sort_by_key(|e| {
            (
                e.model.instance.priority,
                e.model.instance.last_used_ms,
                e.model.instance.key.clone(),
            )
        });
        let mut gone: Vec<String> = victims.to_vec();
        let mut extra = Vec::new();
        for e in idle {
            gone.push(e.model.instance.key.clone());
            extra.push(e.model.instance.key.clone());
            let (plan, free) = self.plan_pool_with(Place::Cpu, &share, with_freed(&gone));
            if !matches!(plan, Plan::Reject) {
                return (combine(Plan::LoadAfterUnload(extra), plan), free);
            }
        }
        let held: Vec<String> = self
            .entries
            .values()
            .filter(may_go)
            .filter(|e| {
                matches!(
                    e.model.instance.state,
                    State::Loaded | State::Loading | State::Unloading
                )
            })
            .map(|e| e.model.instance.key.clone())
            .chain(victims.iter().cloned())
            .collect();
        if !matches!(
            self.plan_pool_with(Place::Cpu, &share, with_freed(&held)).0,
            Plan::Reject
        ) {
            return (Plan::Wait, free);
        }
        (Plan::Reject, free)
    }
    fn plan_pool(&self, place: Place, request: &Instance) -> (Plan, u64) {
        let beside = match place {
            Place::Cpu => self.ram_beside_gpu(&request.key),
            Place::Gpu => 0,
        };
        self.plan_pool_with(place, request, beside)
    }
    /// `beside`: RAM held beside the GPU by GPU models, which the CPU pool cannot evict itself.
    fn plan_pool_with(&self, place: Place, request: &Instance, beside: u64) -> (Plan, u64) {
        let pool: Vec<Instance> = self
            .entries
            .values()
            .filter(|e| e.place == place)
            .map(|e| e.model.instance.clone())
            .collect();
        let budget = match place {
            Place::Gpu => self.settings.budget,
            Place::Cpu => self.settings.ram_budget,
        };
        let held =
            |i: &&Instance| matches!(i.state, State::Loaded | State::Loading | State::Unloading);
        let leases = pool
            .iter()
            .filter(held)
            .fold(beside, |sum, i| sum.saturating_add(i.bytes));
        let free = budget.saturating_sub(leases);
        let plan = plan_load(&pool, request, free);
        // Free is what the request could have: the free memory and what the idle models it may evict hold.
        (plan, free_after_eviction(&pool, request, free))
    }
    /// The pinned model on the GPU that this request may not share it with, if any.
    fn gpu_blocker(&self, request: &Instance) -> Option<String> {
        let pool: Vec<Instance> = self
            .entries
            .values()
            .filter(|e| e.place == Place::Gpu)
            .map(|e| e.model.instance.clone())
            .collect();
        blocked_by(&pool, request).map(str::to_owned)
    }
    /// Whether an idle language model left to `auto` that runs on the CPU should move to the GPU: no model has
    /// priority there any more (a speech model's grace period is over), and it fits there as it is or after evicting
    /// idle image, speech or music models. It never evicts another language model for the move.
    fn moves_to_gpu(&self, key: &str, spec: &LoadSpec) -> bool {
        let Some(entry) = self.entries.get(key) else {
            return false;
        };
        let instance = &entry.model.instance;
        if entry.place != Place::Cpu
            || spec.device != DevicePolicy::Auto
            || instance.image
            || instance.pinned
            || instance.in_flight > 0
            || self.unload.contains_key(key)
        {
            return false;
        }
        // Not while another model loads or unloads (another move among them): the plan below would rest on memory
        // that is about to change.
        if self.entries.values().any(|e| {
            e.model.instance.key != key
                && matches!(e.model.instance.state, State::Loading | State::Unloading)
        }) {
            return false;
        }
        let image_waiting = self.queue.iter().any(|(model, _)| {
            self.entries
                .get(model)
                .is_some_and(|e| e.model.instance.image)
        });
        if image_priority(&self.snapshot(), image_waiting, self.clock.now_ms()) {
            return false;
        }
        let mut request = instance.clone();
        request.bytes = spec.bytes;
        request.state = State::Unloaded;
        self.evicts_no_language_model(&self.plan_in(Place::Gpu, &request, entry.model.host_bytes).0)
    }
    /// Whether a plan loads right away or after evicting only image, speech or music models.
    fn evicts_no_language_model(&self, plan: &Plan) -> bool {
        match plan {
            Plan::Load => true,
            Plan::LoadAfterUnload(keys) => keys
                .iter()
                .all(|k| self.entries.get(k).is_some_and(|e| e.model.instance.image)),
            Plan::Wait | Plan::Reject => false,
        }
    }
    /// Whether a model moving to the GPU may follow this plan there: a load that evicts only image, speech or music
    /// models, or a wait that no other language model on the GPU causes (an evicted speech model still unloading).
    fn move_may_follow(&self, key: &str, plan: &Plan) -> bool {
        match plan {
            Plan::Wait => !self.entries.values().any(|e| {
                let i = &e.model.instance;
                i.key != key
                    && e.place == Place::Gpu
                    && !i.image
                    && (matches!(i.state, State::Loading | State::Unloading) || i.in_flight > 0)
            }),
            plan => self.evicts_no_language_model(plan),
        }
    }
    fn drain(&mut self) {
        // Loaded models with waiting requests go first, busy ones before idle ones: a model that has just finished
        // loading serves its own request before another model's plan can evict it.
        let queued: Vec<String> = self
            .queue
            .iter()
            .map(|(model, _)| model.to_owned())
            .collect();
        let loaded_with_queue = |e: &&Entry| {
            e.model.instance.state == State::Loaded && queued.contains(&e.model.instance.key)
        };
        let preferred = self
            .entries
            .values()
            .filter(loaded_with_queue)
            .max_by_key(|e| e.model.instance.in_flight > 0)
            .or_else(|| {
                self.entries.values().find(|e| {
                    e.model.instance.state == State::Loaded && e.model.instance.in_flight > 0
                })
            })
            .map(|e| e.model.instance.key.clone());
        let count = self.queue.len();
        // Requests that must wait go back after the pass, so that each is looked at once and a model whose requests
        // wait does not take every turn of the pass from the others.
        let mut kept = Vec::new();
        for _ in 0..count {
            let Some((key, item)) = self.queue.pop(preferred.as_deref()) else {
                break;
            };
            if item.value.reply.is_closed() {
                continue;
            }
            let pending = item.value;
            let Some(entry) = self.entries.get(&key).filter(|e| !e.retired) else {
                let _ = pending.reply.send(Err(Error::UnknownModel));
                continue;
            };
            let state = entry.model.instance.state;
            let mut keep = true;
            let mut shortage = (pending.spec.bytes, 0, Place::Gpu);
            let mut blocker: Option<String> = None;
            if self.unload.contains_key(&key) {
                // An explicit unload takes precedence over new requests.
            } else if state == State::Loaded && self.moves_to_gpu(&key, &pending.spec) {
                // Placed on the CPU while another model held the GPU; now the GPU is free for it: unload it, and the
                // request loads it again on the GPU.
                if let Some(entry) = self.entries.get_mut(&key) {
                    entry.moving = true;
                }
                self.stop(&key);
            } else if state == State::Loaded {
                if let Some(running) = entry.running.as_ref() {
                    if running.spec.satisfies(&pending.spec) {
                        let running = running.clone();
                        if let Some(entry) = self.entries.get_mut(&key) {
                            if pending.active {
                                entry.model.instance.in_flight += 1;
                            }
                            entry.model.instance.last_used_ms = self.clock.now_ms();
                        }
                        let tx = pending.active.then(|| self.tx.clone());
                        let _ = pending.reply.send(Ok(Lease { running, tx }));
                        continue;
                    } else if entry.model.instance.in_flight == 0 {
                        self.stop(&key);
                    }
                }
            } else if state == State::Unloaded {
                let mut request = entry.model.instance.clone();
                request.bytes = pending.spec.bytes;
                let cpu_enabled = self.settings.ram_budget > 0;
                let image_waiting = self.queue.iter().any(|(model, _)| {
                    self.entries
                        .get(model)
                        .is_some_and(|e| e.model.instance.image)
                });
                let priority = image_priority(&self.snapshot(), image_waiting, self.clock.now_ms());
                let mut place =
                    choose_place(pending.spec.device, request.image, cpu_enabled, priority);
                let host = entry.model.host_bytes;
                let mut outcome = self.plan_in(place, &request, host);
                // A language model left to `auto` that cannot fit on the GPU, even after evicting
                // what may be evicted, uses the CPU instead.
                if matches!(outcome.0, Plan::Reject)
                    && place == Place::Gpu
                    && pending.spec.device == DevicePolicy::Auto
                    && cpu_enabled
                    && !request.image
                {
                    let on_cpu = self.plan_in(Place::Cpu, &request, host);
                    if !matches!(on_cpu.0, Plan::Reject) {
                        place = Place::Cpu;
                        outcome = on_cpu;
                    }
                }
                // A model moving to the GPU does not take it from another language model, nor wait for one: if the
                // GPU no longer fits as it did when the move was decided, it goes back to the CPU. It does wait for
                // the speech model it evicted to finish unloading.
                if self.entries.get(&key).is_some_and(|e| e.moving)
                    && pending.spec.device == DevicePolicy::Auto
                    && place == Place::Gpu
                    && !self.move_may_follow(&key, &outcome.0)
                {
                    let on_cpu = self.plan_in(Place::Cpu, &request, host);
                    if !matches!(on_cpu.0, Plan::Reject) {
                        place = Place::Cpu;
                        outcome = on_cpu;
                    }
                }
                match outcome.0 {
                    Plan::Load => self.start(pending.spec.clone(), place),
                    Plan::LoadAfterUnload(keys) => {
                        for key in keys {
                            self.stop(&key);
                        }
                    }
                    Plan::Wait => {}
                    Plan::Reject => {
                        keep = false;
                        let refused = outcome.1;
                        blocker = match refused.place {
                            Place::Gpu => self.gpu_blocker(&request),
                            Place::Cpu => None,
                        };
                        shortage = (refused.needed, refused.free, refused.place);
                    }
                }
            }
            if keep {
                kept.push((
                    key,
                    Queued {
                        value: pending,
                        id: item.id,
                        enqueued_ms: item.enqueued_ms,
                    },
                ));
            } else {
                let (needed, free, place) = shortage;
                let _ = pending.reply.send(Err(match blocker {
                    Some(key) => Error::BlockedByPinned(key),
                    None => Error::InsufficientMemory {
                        needed,
                        free,
                        place,
                    },
                }));
            }
        }
        for (key, item) in kept {
            let _ = self.queue.push(key, item);
        }
    }
    async fn run(mut self, mut rx: mpsc::Receiver<Command>) {
        let mut interval = tokio::time::interval(Duration::from_secs(1));
        loop {
            let command = tokio::select! { command = rx.recv() => command, _ = interval.tick() => { self.tick(); self.drain(); continue; } };
            let Some(command) = command else {
                break;
            };
            match command {
                Command::Load(pending) => {
                    let key = pending.spec.model.clone();
                    let error = match self.entries.get(&key).filter(|e| !e.retired) {
                        None => Some(Error::UnknownModel),
                        Some(e)
                            if pending.spec.context == 0
                                || pending.spec.context > e.model.max_context
                                || pending.spec.parallel == 0
                                || pending.spec.parallel > pending.spec.context =>
                        {
                            Some(Error::InvalidLoad)
                        }
                        _ => None,
                    };
                    if let Some(error) = error {
                        let _ = pending.reply.send(Err(error));
                    } else {
                        self.next_id = self.next_id.wrapping_add(1);
                        if let Err(item) = self.queue.push(
                            key,
                            Queued {
                                id: self.next_id,
                                enqueued_ms: self.clock.now_ms(),
                                value: pending,
                            },
                        ) {
                            let _ = item.value.reply.send(Err(Error::QueueFull));
                        }
                    }
                }
                Command::Release(key) => {
                    if let Some(e) = self.entries.get_mut(&key) {
                        e.model.instance.in_flight = e.model.instance.in_flight.saturating_sub(1);
                        e.model.instance.last_used_ms = self.clock.now_ms();
                    }
                    if self.unload.contains_key(&key) {
                        self.stop(&key);
                    }
                }
                Command::Unload(key, reply) => {
                    match self.entries.get(&key).map(|e| e.model.instance.state) {
                        None => {
                            let _ = reply.send(Err(Error::UnknownModel));
                        }
                        Some(State::Unloaded | State::Failed) => {
                            let _ = reply.send(Ok(()));
                        }
                        Some(_) => {
                            // An explicit unload ends a move: the next load decides afresh.
                            if let Some(entry) = self.entries.get_mut(&key) {
                                entry.moving = false;
                            }
                            self.unload.entry(key.clone()).or_default().push(reply);
                            self.stop(&key);
                        }
                    }
                }
                Command::Started(key, result) => {
                    let failure = match &result {
                        Err(BackendError::ModelFile) => Error::ModelFile,
                        _ => Error::Backend,
                    };
                    if let Some(entry) = self.entries.get_mut(&key) {
                        match result {
                            Ok(running) => {
                                entry.running = Some(running);
                                entry.model.instance.state = State::Loaded;
                                entry.model.instance.last_used_ms = self.clock.now_ms();
                            }
                            Err(_) => {
                                entry.model.instance.state = State::Failed;
                                entry.failed_ms = self.clock.now_ms();
                            }
                        }
                    }
                    if self
                        .entries
                        .get(&key)
                        .is_some_and(|e| e.model.instance.state == State::Failed)
                    {
                        for item in self.queue.remove_if(|i| i.value.spec.model == key) {
                            let _ = item.value.reply.send(Err(failure.clone()));
                        }
                    }
                    if self.unload.contains_key(&key) {
                        self.stop(&key);
                    }
                }
                Command::Stopped(key, result) => {
                    if let Some(entry) = self.entries.get_mut(&key) {
                        // A model charged with its whole size on the CPU shows its plain size again.
                        entry.model.instance.bytes = entry.model.default_spec.bytes;
                        entry.model.instance.state = if result.is_ok() {
                            State::Unloaded
                        } else {
                            entry.moving = false;
                            State::Failed
                        };
                        entry.failed_ms = self.clock.now_ms();
                    }
                    if let Some(replies) = self.unload.remove(&key) {
                        for reply in replies {
                            let _ = reply.send(result.map_err(|_| Error::Backend));
                        }
                    }
                }
                Command::Crash(key) => {
                    if let Some(entry) = self.entries.get_mut(&key) {
                        entry.model.instance.state = State::Failed;
                        entry.running = None;
                        entry.failed_ms = self.clock.now_ms();
                    }
                }
                Command::Snapshot(reply) => {
                    let _ = reply.send(self.snapshot());
                }
                Command::Loaded(reply) => {
                    let specs = self
                        .entries
                        .values()
                        .filter(|e| e.model.instance.state == State::Loaded)
                        .filter_map(|e| e.running.as_ref().map(|r| r.spec.clone()))
                        .collect();
                    let _ = reply.send(specs);
                }
                Command::Status(reply) => {
                    let _ = reply.send(StatusInfo {
                        now_ms: self.clock.now_ms(),
                        instances: self.snapshot(),
                        places: self
                            .entries
                            .iter()
                            .map(|(key, e)| (key.clone(), e.place))
                            .collect(),
                        hosts: self
                            .entries
                            .iter()
                            .map(|(key, e)| {
                                let held = if e.place == Place::Gpu
                                    && matches!(
                                        e.model.instance.state,
                                        State::Loaded | State::Loading | State::Unloading
                                    ) {
                                    e.host_held
                                } else {
                                    0
                                };
                                (key.clone(), e.model.host_bytes, held)
                            })
                            .collect(),
                        ram_used: self
                            .entries
                            .values()
                            .filter(|e| {
                                e.place == Place::Cpu
                                    && matches!(
                                        e.model.instance.state,
                                        State::Loaded | State::Loading | State::Unloading
                                    )
                            })
                            .fold(self.ram_beside_gpu(""), |sum, e| {
                                sum.saturating_add(e.model.instance.bytes)
                            }),
                        queue: self
                            .queue
                            .iter()
                            .map(|(model, item)| (model.to_owned(), item.enqueued_ms))
                            .collect(),
                    });
                }
                Command::Reconfigure(models, settings, reply) => {
                    self.reconfigure(models, settings);
                    let _ = reply.send(());
                }
                Command::Tick(reply) => {
                    self.tick();
                    let _ = reply.send(());
                }
                Command::Shutdown(reply) => {
                    for item in self.queue.remove_if(|_| true) {
                        let _ = item.value.reply.send(Err(Error::Stopped));
                    }
                    for entry in self.entries.values_mut() {
                        if let Some(running) = entry.running.take() {
                            let _ = self.backend.stop(&running).await;
                        }
                    }
                    let _ = reply.send(());
                    break;
                }
            }
            self.drain();
        }
    }
}

/// What a refused load needed and found free, and in which pool.
#[derive(Debug, Clone, Copy)]
struct Shortage {
    needed: u64,
    free: u64,
    place: Place,
}

/// Both plans must allow the load: a refusal or a wait of either wins, the evictions add up.
fn combine(first: Plan, second: Plan) -> Plan {
    match (first, second) {
        (Plan::Reject, _) | (_, Plan::Reject) => Plan::Reject,
        (Plan::Wait, _) | (_, Plan::Wait) => Plan::Wait,
        (Plan::Load, Plan::Load) => Plan::Load,
        (Plan::LoadAfterUnload(keys), Plan::Load) | (Plan::Load, Plan::LoadAfterUnload(keys)) => {
            Plan::LoadAfterUnload(keys)
        }
        (Plan::LoadAfterUnload(mut keys), Plan::LoadAfterUnload(more)) => {
            for key in more {
                if !keys.contains(&key) {
                    keys.push(key);
                }
            }
            Plan::LoadAfterUnload(keys)
        }
    }
}
