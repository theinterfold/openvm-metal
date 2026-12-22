//! Timestamped stage lines on stderr, and a minimal tracing subscriber that times the Halo2 proof's
//! two spans (the SDK has no other hook between its outer proof and its wrapper).

use std::{
    collections::HashMap,
    fmt::Display,
    sync::{
        atomic::{AtomicU64, Ordering},
        LazyLock, Mutex,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use tracing::{
    field::{Field, Visit},
    span::{Attributes, Id, Record},
    subscriber::Interest,
    Event, Metadata, Subscriber,
};

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Starts the clock the stage lines count from. The first call wins.
pub fn start_clock() {
    LazyLock::force(&START);
}

pub fn elapsed() -> Duration {
    START.elapsed()
}

/// `HH:MM:SS` in UTC.
fn wall_clock() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let day = secs % 86_400;
    format!("{:02}:{:02}:{:02}", day / 3600, day % 3600 / 60, day % 60)
}

/// One stage line: the wall clock, the time since the process started, and the message.
pub fn line(message: impl Display) {
    eprintln!(
        "OpenVM: [{} UTC +{:.1}s] {message}",
        wall_clock(),
        elapsed().as_secs_f64()
    );
}

/// Measures one stage and reports it when it ends.
pub struct Stage {
    name: &'static str,
    start: Instant,
}

impl Stage {
    pub fn begin(name: &'static str) -> Self {
        Self {
            name,
            start: Instant::now(),
        }
    }

    /// Reports the stage and returns its duration.
    pub fn end(self, note: impl Display) -> Duration {
        let took = self.start.elapsed();
        let note = note.to_string();
        if note.is_empty() {
            line(format_args!(
                "stage {}: {:.1}s",
                self.name,
                took.as_secs_f64()
            ));
        } else {
            line(format_args!(
                "stage {}: {:.1}s ({note})",
                self.name,
                took.as_secs_f64()
            ));
        }
        took
    }
}

/// The group of the `total_proof` spans the SDK opens around the two Halo2 proofs.
const SPAN: &str = "total_proof";
const HALO2_GROUPS: [&str; 2] = ["halo2_outer", "halo2_wrapper"];

struct Group(Option<String>);

impl Visit for Group {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "group" {
            self.0 = Some(value.to_string());
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "group" && self.0.is_none() {
            self.0 = Some(format!("{value:?}").trim_matches('"').to_string());
        }
    }
}

/// Reports the Halo2 proof's outer and wrapper spans as stages. Every other callsite is disabled
/// at registration, so the rest of the prover pays nothing.
struct Halo2Spans {
    next: AtomicU64,
    open: Mutex<HashMap<u64, (&'static str, Instant)>>,
}

impl Subscriber for Halo2Spans {
    fn register_callsite(&self, meta: &'static Metadata<'static>) -> Interest {
        if meta.is_span() && meta.name() == SPAN {
            Interest::always()
        } else {
            Interest::never()
        }
    }

    fn enabled(&self, meta: &Metadata<'_>) -> bool {
        meta.is_span() && meta.name() == SPAN
    }

    fn new_span(&self, attrs: &Attributes<'_>) -> Id {
        let id = self.next.fetch_add(1, Ordering::Relaxed) + 1;
        let mut group = Group(None);
        attrs.record(&mut group);
        if let Some(name) = HALO2_GROUPS
            .into_iter()
            .find(|g| Some(*g) == group.0.as_deref())
        {
            self.open
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(id, (name, Instant::now()));
        }
        Id::from_u64(id)
    }

    fn record(&self, _: &Id, _: &Record<'_>) {}

    fn record_follows_from(&self, _: &Id, _: &Id) {}

    fn event(&self, _: &Event<'_>) {}

    fn enter(&self, _: &Id) {}

    fn exit(&self, _: &Id) {}

    fn try_close(&self, id: Id) -> bool {
        let entry = self
            .open
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id.into_u64());
        if let Some((name, start)) = entry {
            line(format_args!(
                "stage {name}: {:.1}s",
                start.elapsed().as_secs_f64()
            ));
        }
        true
    }
}

/// Installs the subscriber that times the Halo2 spans. Does nothing if the process already has a
/// global subscriber.
pub fn time_halo2_spans() {
    let _ = tracing::subscriber::set_global_default(Halo2Spans {
        next: AtomicU64::new(0),
        open: Mutex::new(HashMap::new()),
    });
}
