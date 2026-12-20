//! State transitions and load planning without side effects.
use crate::config::DevicePolicy;
use std::collections::{BTreeMap, VecDeque};

pub trait Clock: Send + Sync {
    fn now_ms(&self) -> u64;
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Unloaded,
    Loading,
    Loaded,
    Unloading,
    Failed,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    Load,
    LoadDone,
    LoadFailed,
    Unload,
    UnloadDone,
    Crash,
    Retry,
}
impl State {
    pub fn transition(self, event: Event) -> Result<Self, TransitionError> {
        match (self, event) {
            (Self::Unloaded, Event::Load) => Ok(Self::Loading),
            (Self::Loading, Event::LoadDone) => Ok(Self::Loaded),
            (Self::Loading, Event::LoadFailed)
            | (Self::Loaded, Event::Crash)
            | (Self::Unloading, Event::Crash) => Ok(Self::Failed),
            (Self::Loaded, Event::Unload) => Ok(Self::Unloading),
            (Self::Unloading, Event::UnloadDone) | (Self::Failed, Event::Retry) => {
                Ok(Self::Unloaded)
            }
            _ => Err(TransitionError),
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransitionError;
#[derive(Debug, Clone)]
pub struct Instance {
    pub key: String,
    pub state: State,
    pub bytes: u64,
    pub priority: i32,
    pub pinned: bool,
    pub image: bool,
    /// An exclusive GPU job (speech recognition, speech synthesis, music) that gives up its priority over
    /// language models once it is loaded, has nothing to do and was last used `YIELD_GRACE_MS` ago: a language
    /// model then evicts it instead of running on the CPU. Diffusion models keep their priority while they are
    /// loaded.
    pub yields_when_idle: bool,
    pub in_flight: usize,
    pub last_used_ms: u64,
}
/// The pool of memory an instance lives in: the GPU (VRAM) or the CPU (RAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    Gpu,
    Cpu,
}
impl Place {
    /// The device a backend is told to use.
    pub fn device(self) -> DevicePolicy {
        match self {
            Self::Gpu => DevicePolicy::Gpu,
            Self::Cpu => DevicePolicy::Cpu,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Gpu => "gpu",
            Self::Cpu => "cpu",
        }
    }
}

/// How long a speech, synthesis or music model keeps its GPU priority after its last use. A voice conversation
/// alternates recognition, a language model and synthesis; without the grace the language model would be evicted and
/// loaded again on every turn.
pub const YIELD_GRACE_MS: u64 = 120_000;

/// True while a model with exclusive GPU use has priority there: a diffusion model that is loading or loaded, a
/// speech, synthesis or music model (`yields_when_idle`) only while it loads, has a request in flight or was used in
/// the last [`YIELD_GRACE_MS`], or a request for any of them is waiting. Such models cannot run on the CPU in a useful
/// time (whisper.cpp can, but is then not marked exclusive); language models can.
pub fn image_priority(instances: &[Instance], image_waiting: bool, now_ms: u64) -> bool {
    image_waiting
        || instances.iter().any(|i| {
            i.image
                && match i.state {
                    State::Loading => true,
                    State::Loaded => {
                        !i.yields_when_idle
                            || i.in_flight > 0
                            || now_ms.saturating_sub(i.last_used_ms) < YIELD_GRACE_MS
                    }
                    _ => false,
                }
        })
}

/// Where a model should go. Diffusion models always take the GPU. A language model asks for a
/// device or leaves it to `auto`: it takes the GPU, except when CPU placement is available and
/// a diffusion model has priority there, then it runs on the CPU instead of evicting the image
/// model or waiting for it. A model placed on the CPU that way moves to the GPU with its next
/// request once nothing has priority there and it fits without evicting another language model;
/// the supervisor decides that (no moving back and forth between language models).
pub fn choose_place(
    policy: DevicePolicy,
    image: bool,
    cpu_enabled: bool,
    image_priority: bool,
) -> Place {
    if image {
        return Place::Gpu;
    }
    match policy {
        DevicePolicy::Gpu => Place::Gpu,
        DevicePolicy::Cpu => Place::Cpu,
        DevicePolicy::Auto if cpu_enabled && image_priority => Place::Cpu,
        DevicePolicy::Auto => Place::Gpu,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Plan {
    Load,
    LoadAfterUnload(Vec<String>),
    Wait,
    Reject,
}

/// Whether `i` and `request` cannot share the GPU: one of them is a diffusion model (exclusive GPU use).
fn exclusive_conflict(i: &Instance, request: &Instance) -> bool {
    (request.image || i.image)
        && i.state != State::Unloaded
        && i.state != State::Failed
        && i.key != request.key
}

/// Whether `i` may be unloaded for `request`: loaded, not pinned, and not of a higher priority (image models give way
/// to anything and anything gives way to them).
fn evictable(i: &Instance, request: &Instance) -> bool {
    i.key != request.key
        && i.state == State::Loaded
        && !i.pinned
        && (request.image || i.image || i.priority <= request.priority)
}

/// The pinned model that keeps `request` off the GPU for good: it may not share the GPU with it and is never evicted.
/// The first by key, so the answer does not depend on the order of `instances`.
pub fn blocked_by<'a>(instances: &'a [Instance], request: &Instance) -> Option<&'a str> {
    instances
        .iter()
        .filter(|i| i.pinned && exclusive_conflict(i, request))
        .map(|i| i.key.as_str())
        .min()
}

/// The memory `request` could have right now: `free` plus what idle models it may evict hold. A refusal reports this,
/// so it never claims more free memory than the request needs unless [`blocked_by`] names the reason.
pub fn free_after_eviction(instances: &[Instance], request: &Instance, free: u64) -> u64 {
    instances
        .iter()
        .filter(|i| evictable(i, request) && i.in_flight == 0)
        .fold(free, |sum, i| sum.saturating_add(i.bytes))
}

/// `free` already accounts for the reserve, leases and foreign GPU usage.
pub fn plan_load(instances: &[Instance], request: &Instance, free: u64) -> Plan {
    let exclusive_conflict = |i: &&Instance| exclusive_conflict(i, request);
    if blocked_by(instances, request).is_some() {
        return Plan::Reject;
    }
    let conflicts: Vec<_> = instances.iter().filter(exclusive_conflict).collect();
    let eligible = |i: &&Instance| evictable(i, request);
    let mut candidates: Vec<_> = instances
        .iter()
        .filter(eligible)
        .filter(|i| i.in_flight == 0)
        .collect();
    candidates.sort_by_key(|i| (i.priority, i.last_used_ms, &i.key));
    let mut reclaimed = free;
    let mut victims = Vec::new();
    for candidate in candidates {
        if reclaimed >= request.bytes && conflicts.iter().all(|i| victims.contains(&i.key)) {
            break;
        }
        reclaimed = reclaimed.saturating_add(candidate.bytes);
        victims.push(candidate.key.clone());
    }
    if reclaimed >= request.bytes && conflicts.iter().all(|i| victims.contains(&i.key)) {
        return if victims.is_empty() {
            Plan::Load
        } else {
            Plan::LoadAfterUnload(victims)
        };
    }
    let mut potential = reclaimed;
    for i in instances
        .iter()
        .filter(eligible)
        .filter(|i| i.in_flight > 0)
    {
        potential = potential.saturating_add(i.bytes);
    }
    // A model still loading can be evicted once it is loaded (and has served the request it was loaded for).
    for i in instances.iter().filter(|i| {
        i.key != request.key
            && i.state == State::Loading
            && !i.pinned
            && (request.image || i.image || i.priority <= request.priority)
    }) {
        potential = potential.saturating_add(i.bytes);
    }
    // Something is on its way out, or a conflicting model is still loading (it can be evicted or waited for once
    // it is loaded): wait instead of refusing.
    let pending = instances.iter().any(|i| i.state == State::Unloading)
        || instances
            .iter()
            .filter(exclusive_conflict)
            .any(|i| i.state == State::Loading);
    if (potential >= request.bytes
        && instances.iter().filter(exclusive_conflict).all(|i| {
            !i.pinned && matches!(i.state, State::Loaded | State::Loading | State::Unloading)
        }))
        || pending
    {
        Plan::Wait
    } else {
        Plan::Reject
    }
}

pub fn idle_candidates(instances: &[Instance], now_ms: u64, idle_ms: u64) -> Vec<String> {
    instances
        .iter()
        .filter(|i| {
            i.state == State::Loaded
                && i.in_flight == 0
                && !i.pinned
                && now_ms.saturating_sub(i.last_used_ms) >= idle_ms
        })
        .map(|i| i.key.clone())
        .collect()
}

#[derive(Debug)]
pub struct Queued<T> {
    pub id: u64,
    pub enqueued_ms: u64,
    pub value: T,
}
/// FIFO per model, round-robin across models. Batching is requested explicitly via `preferred`.
pub struct Queue<T> {
    models: BTreeMap<String, VecDeque<Queued<T>>>,
    order: VecDeque<String>,
    len: usize,
    max: usize,
}
impl<T> Queue<T> {
    pub fn new(max: usize) -> Self {
        Self {
            models: BTreeMap::new(),
            order: VecDeque::new(),
            len: 0,
            max,
        }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn set_max(&mut self, max: usize) {
        self.max = max;
    }
    /// Waiting items per model in queue order, for status reports.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Queued<T>)> {
        self.models
            .iter()
            .flat_map(|(model, items)| items.iter().map(move |item| (model.as_str(), item)))
    }
    pub fn push(&mut self, model: String, item: Queued<T>) -> Result<(), Queued<T>> {
        if self.len >= self.max {
            return Err(item);
        }
        if !self.models.contains_key(&model) {
            self.order.push_back(model.clone());
        }
        self.models.entry(model).or_default().push_back(item);
        self.len += 1;
        Ok(())
    }
    pub fn pop(&mut self, preferred: Option<&str>) -> Option<(String, Queued<T>)> {
        let index = preferred
            .and_then(|key| self.order.iter().position(|v| v == key))
            .unwrap_or(0);
        let model = self.order.remove(index)?;
        let queue = self.models.get_mut(&model)?;
        let item = queue.pop_front()?;
        if queue.is_empty() {
            self.models.remove(&model);
        } else {
            self.order.push_back(model.clone());
        }
        self.len -= 1;
        Some((model, item))
    }
    /// The supervisor removes disconnected clients and expired jobs here.
    pub fn remove_if(&mut self, mut predicate: impl FnMut(&Queued<T>) -> bool) -> Vec<Queued<T>> {
        let mut removed = Vec::new();
        for queue in self.models.values_mut() {
            let mut retained = VecDeque::new();
            while let Some(item) = queue.pop_front() {
                if predicate(&item) {
                    removed.push(item);
                } else {
                    retained.push_back(item);
                }
            }
            *queue = retained;
        }
        self.models.retain(|_, queue| !queue.is_empty());
        self.order.retain(|key| self.models.contains_key(key));
        self.len -= removed.len();
        removed
    }
}
