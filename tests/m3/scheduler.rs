use eliezer_core::scheduler::*;
/// A clock reading long after every use in these tests, so that no grace period is still running.
const LATER: u64 = 1_000_000_000;

fn instance(key: &str, priority: i32, bytes: u64) -> Instance {
    Instance {
        key: key.into(),
        priority,
        bytes,
        state: State::Loaded,
        pinned: false,
        image: false,
        yields_when_idle: false,
        in_flight: 0,
        last_used_ms: 0,
    }
}
#[test]
fn eviction_is_atomic_and_obeys_priority_and_pin() {
    let request = instance("new", 5, 10);
    let mut old = instance("old", 1, 6);
    assert_eq!(plan_load(&[], &request, 10), Plan::Load);
    assert_eq!(
        plan_load(&[old.clone()], &request, 4),
        Plan::LoadAfterUnload(vec!["old".into()])
    );
    assert_eq!(plan_load(&[old.clone()], &request, 3), Plan::Reject);
    old.pinned = true;
    assert_eq!(plan_load(&[old.clone()], &request, 4), Plan::Reject);
    old.pinned = false;
    old.priority = 6;
    assert_eq!(plan_load(&[old.clone()], &request, 4), Plan::Reject);
    old.priority = 1;
    old.in_flight = 1;
    assert_eq!(plan_load(&[old], &request, 4), Plan::Wait);
}
#[test]
fn exclusivity_and_idle() {
    let mut request = instance("image", 0, 2);
    request.image = true;
    let mut old = instance("chat", 20, 4);
    assert_eq!(
        plan_load(&[old.clone()], &request, 20),
        Plan::LoadAfterUnload(vec!["chat".into()])
    );
    old.in_flight = 1;
    assert_eq!(plan_load(&[old.clone()], &request, 20), Plan::Wait);
    assert!(idle_candidates(&[old.clone()], 5000, 1000).is_empty());
    old.in_flight = 0;
    assert_eq!(idle_candidates(&[old.clone()], 5000, 1000), vec!["chat"]);
    old.pinned = true;
    assert_eq!(plan_load(&[old], &request, 20), Plan::Reject);
}
#[test]
fn all_state_edges() {
    let states = [
        State::Unloaded,
        State::Loading,
        State::Loaded,
        State::Unloading,
        State::Failed,
    ];
    let events = [
        Event::Load,
        Event::LoadDone,
        Event::LoadFailed,
        Event::Unload,
        Event::UnloadDone,
        Event::Crash,
        Event::Retry,
    ];
    let edges = [
        (State::Unloaded, Event::Load, State::Loading),
        (State::Loading, Event::LoadDone, State::Loaded),
        (State::Loading, Event::LoadFailed, State::Failed),
        (State::Loaded, Event::Crash, State::Failed),
        (State::Unloading, Event::Crash, State::Failed),
        (State::Loaded, Event::Unload, State::Unloading),
        (State::Unloading, Event::UnloadDone, State::Unloaded),
        (State::Failed, Event::Retry, State::Unloaded),
    ];
    for state in states {
        for event in events {
            assert_eq!(
                state.transition(event).ok(),
                edges
                    .iter()
                    .find(|(s, e, _)| *s == state && *e == event)
                    .map(|(_, _, s)| *s)
            );
        }
    }
}
#[test]
fn fifo_round_robin_batch_and_cancel() {
    let mut queue = Queue::new(4);
    for (id, key) in [(1, "a"), (2, "a"), (3, "b"), (4, "b")] {
        queue
            .push(
                key.into(),
                Queued {
                    id,
                    enqueued_ms: id,
                    value: (),
                },
            )
            .unwrap();
    }
    assert!(
        queue
            .push(
                "c".into(),
                Queued {
                    id: 5,
                    enqueued_ms: 0,
                    value: ()
                }
            )
            .is_err()
    );
    assert_eq!(queue.pop(None).unwrap().1.id, 1);
    assert_eq!(queue.pop(None).unwrap().1.id, 3);
    assert_eq!(queue.pop(Some("a")).unwrap().1.id, 2);
    assert_eq!(queue.remove_if(|i| i.enqueued_ms <= 4).len(), 1);
    assert!(queue.is_empty());
    queue
        .push(
            "a".into(),
            Queued {
                id: 6,
                enqueued_ms: 6,
                value: (),
            },
        )
        .unwrap();
    assert_eq!(queue.pop(None).unwrap().1.id, 6);
}
#[test]
fn placement_follows_the_image_priority() {
    use eliezer_core::config::DevicePolicy::*;
    // Diffusion always takes the GPU.
    assert_eq!(choose_place(Cpu, true, true, true), Place::Gpu);
    assert_eq!(choose_place(Auto, true, false, false), Place::Gpu);
    // Explicit devices are kept.
    assert_eq!(choose_place(Gpu, false, true, true), Place::Gpu);
    assert_eq!(choose_place(Cpu, false, false, false), Place::Cpu);
    // Auto: CPU only with a RAM budget and an image model in charge of the GPU.
    assert_eq!(choose_place(Auto, false, true, true), Place::Cpu);
    assert_eq!(choose_place(Auto, false, true, false), Place::Gpu);
    assert_eq!(choose_place(Auto, false, false, true), Place::Gpu);
}
#[test]
fn image_priority_holds_while_an_image_model_loads_loaded_or_waits() {
    let mut image = instance("img", 1, 10);
    image.image = true;
    assert!(image_priority(&[image.clone()], false, LATER));
    image.state = State::Loading;
    assert!(image_priority(&[image.clone()], false, LATER));
    image.state = State::Unloaded;
    assert!(!image_priority(&[image], false, LATER));
    assert!(image_priority(&[], true, LATER));
    assert!(!image_priority(&[instance("llm", 1, 1)], false, LATER));
}
#[test]
fn an_idle_speech_model_gives_up_its_priority() {
    let mut speech = instance("stt", 1, 2);
    speech.image = true;
    speech.yields_when_idle = true;
    assert!(!image_priority(&[speech.clone()], false, LATER));
    speech.in_flight = 1;
    assert!(image_priority(&[speech.clone()], false, LATER));
    speech.in_flight = 0;
    speech.state = State::Loading;
    assert!(image_priority(&[speech.clone()], false, LATER));
    // Used within the grace period it keeps the priority (a voice conversation alternates models).
    speech.state = State::Loaded;
    speech.last_used_ms = LATER - YIELD_GRACE_MS + 1;
    assert!(image_priority(&[speech.clone()], false, LATER));
    speech.last_used_ms = LATER - YIELD_GRACE_MS;
    assert!(!image_priority(&[speech.clone()], false, LATER));
    // A waiting speech request still keeps language models off the GPU.
    speech.state = State::Unloaded;
    assert!(image_priority(&[speech], true, LATER));
}
#[test]
fn a_request_waits_for_a_language_model_that_is_still_loading() {
    let mut loading = instance("old", 1, 6);
    loading.state = State::Loading;
    let request = instance("new", 1, 6);
    // Once loaded, old can be evicted: wait instead of refusing.
    assert_eq!(plan_load(&[loading.clone()], &request, 4), Plan::Wait);
    // Not for a higher priority or pinned model, nor when it would not be enough.
    let mut higher = loading.clone();
    higher.priority = 2;
    assert_eq!(plan_load(&[higher], &request, 4), Plan::Reject);
    let mut pinned = loading.clone();
    pinned.pinned = true;
    assert_eq!(plan_load(&[pinned], &request, 4), Plan::Reject);
    assert_eq!(
        plan_load(&[loading], &instance("big", 1, 20), 4),
        Plan::Reject
    );
}
#[test]
fn an_image_request_waits_for_a_model_that_is_still_loading() {
    // Issue 9: a speech model a client reloads is still loading when a picture is asked for. Once loaded it can be
    // evicted, so the picture waits instead of being refused.
    let mut speech = instance("whisper", 1, 2);
    speech.state = State::Loading;
    let mut picture = instance("image", 0, 10);
    picture.image = true;
    assert_eq!(plan_load(&[speech.clone()], &picture, 20), Plan::Wait);
    assert_eq!(blocked_by(&[speech.clone()], &picture), None);
    // The same the other way round: a language model asked for while an image model loads.
    let mut loading_image = picture.clone();
    loading_image.state = State::Loading;
    assert_eq!(
        plan_load(&[loading_image], &instance("chat", 9, 2), 20),
        Plan::Wait
    );
    // A pinned model that is loading never gives way: refused, and blocked_by names it.
    speech.pinned = true;
    assert_eq!(plan_load(&[speech.clone()], &picture, 20), Plan::Reject);
    assert_eq!(blocked_by(&[speech], &picture), Some("whisper"));
}
#[test]
fn blocked_by_names_only_pinned_models_that_cannot_share_the_gpu() {
    let mut picture = instance("image", 0, 2);
    picture.image = true;
    let mut b = instance("b", 1, 2);
    let mut a = instance("a", 1, 2);
    b.pinned = true;
    a.pinned = true;
    // The first by key, whatever the order.
    assert_eq!(blocked_by(&[b.clone(), a.clone()], &picture), Some("a"));
    // A pinned model beside a language model is no blocker: they share the GPU.
    assert_eq!(blocked_by(&[a.clone()], &instance("chat", 1, 2)), None);
    // Nor is one that is not on the GPU.
    a.state = State::Unloaded;
    b.state = State::Failed;
    assert_eq!(blocked_by(&[a, b], &picture), None);
}
#[test]
fn free_after_eviction_counts_only_what_the_request_may_evict() {
    let request = instance("new", 5, 10);
    let idle = instance("idle", 1, 3);
    let mut busy = instance("busy", 1, 4);
    busy.in_flight = 1;
    let higher = instance("higher", 9, 5);
    let mut pinned = instance("pinned", 1, 6);
    pinned.pinned = true;
    let mut loading = instance("loading", 1, 7);
    loading.state = State::Loading;
    let all = [idle, busy, higher, pinned, loading];
    // Only the idle model of a lower priority counts; a refusal therefore reports 2 + 3 < 10.
    assert_eq!(free_after_eviction(&all, &request, 2), 5);
    assert_eq!(plan_load(&all, &request, 2), Plan::Wait);
}
