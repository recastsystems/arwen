//! Seconds of every calculation, reading, writing and picture of a run, off unless `RUSTWX_TIMINGS_FILE` names a file.
//!
//! The file is appended to, one JSON object a line, written when the piece ends:
//! `{"kind":"calc","name":"gust","id":12,"in":9,"start":3.101234,"wall":0.812,"cpu":2.301,"own":0.790,"thread":4}`.
//! `in` is the piece this one ran inside of on the same thread (0: none), `start` counts from the first piece of the program,
//! `cpu` is what the whole program used meanwhile and `own` what this thread used (Linux; null elsewhere). While several
//! pieces run at once `cpu` holds the others' too: with `RAYON_NUM_THREADS=1` it is the piece's own, and the pieces nest.
//! Wall seconds are right either way.

use std::cell::RefCell;
use std::io::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

struct Sink {
    file: std::fs::File,
    zero: Instant,
}

fn sink() -> Option<&'static Sink> {
    static SINK: OnceLock<Option<Sink>> = OnceLock::new();
    SINK.get_or_init(|| {
        let path = std::env::var_os("RUSTWX_TIMINGS_FILE").filter(|path| !path.is_empty())?;
        match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            Ok(file) => Some(Sink { file, zero: Instant::now() }),
            Err(err) => {
                eprintln!("warning: RUSTWX_TIMINGS_FILE {}: {err}; nothing is timed", path.to_string_lossy());
                None
            }
        }
    })
    .as_ref()
}

/// Whether the pieces are timed at all: ask before building a name.
pub fn on() -> bool {
    sink().is_some()
}

static NEXT: AtomicU64 = AtomicU64::new(1);
static THREADS: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static OPEN: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    static THREAD: u64 = THREADS.fetch_add(1, Ordering::Relaxed);
}

/// A piece being timed; dropping it writes its line.
pub struct Span {
    kind: &'static str,
    name: String,
    id: u64,
    inside: u64,
    started: Instant,
    cpu: Option<f64>,
    own: Option<f64>,
}

/// Start timing `name`; `None`, at the cost of one load, when nothing is timed. Hold it: `let _timed = span("calc", "gust");`.
pub fn span(kind: &'static str, name: &str) -> Option<Span> {
    sink()?;
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let inside = OPEN.with(|open| {
        let mut open = open.borrow_mut();
        let inside = open.last().copied().unwrap_or(0);
        open.push(id);
        inside
    });
    Some(Span { kind, name: name.to_string(), id, inside, started: Instant::now(), cpu: cpu(CPU_PROCESS), own: cpu(CPU_THREAD) })
}

impl Drop for Span {
    fn drop(&mut self) {
        let wall = self.started.elapsed().as_secs_f64();
        let used = |now: Option<f64>, then: Option<f64>| match (now, then) {
            (Some(now), Some(then)) => format!("{:.6}", now - then),
            _ => "null".to_string(),
        };
        let (all, own) = (used(cpu(CPU_PROCESS), self.cpu), used(cpu(CPU_THREAD), self.own));
        // By number and not from the top: a piece may be dropped after one begun later.
        let _ = OPEN.try_with(|open| open.borrow_mut().retain(|id| *id != self.id));
        let Some(sink) = sink() else { return };
        let start = self.started.saturating_duration_since(sink.zero).as_secs_f64();
        let thread = THREAD.try_with(|thread| *thread).unwrap_or(0);
        line(&format!(
            "{{\"kind\":\"{}\",\"name\":\"{}\",\"id\":{},\"in\":{},\"start\":{start:.6},\"wall\":{wall:.6},\"cpu\":{all},\"own\":{own},\"thread\":{thread}}}",
            self.kind, escaped(&self.name), self.id, self.inside
        ));
    }
}

/// A line of values measured elsewhere, inside the piece open on this thread: `values` is a JSON object.
pub fn row(kind: &str, name: &str, values: &str) {
    if on() {
        let inside = OPEN.with(|open| open.borrow().last().copied().unwrap_or(0));
        line(&format!("{{\"kind\":\"{kind}\",\"name\":\"{}\",\"in\":{inside},\"values\":{values}}}", escaped(name)));
    }
}

/// One write a line, so that lines of several threads (or programs) never mix.
fn line(text: &str) {
    if let Some(sink) = sink() {
        let _ = (&sink.file).write_all(format!("{text}\n").as_bytes());
    }
}

fn escaped(name: &str) -> String {
    name.chars()
        .flat_map(|c| match c {
            '"' | '\\' => vec!['\\', c],
            c if (c as u32) < 0x20 => vec![' '],
            c => vec![c],
        })
        .collect()
}

const CPU_PROCESS: i32 = 2;
const CPU_THREAD: i32 = 3;

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn cpu(clock: i32) -> Option<f64> {
    #[repr(C)]
    struct Timespec {
        seconds: i64,
        nanos: i64,
    }
    unsafe extern "C" {
        fn clock_gettime(clock: i32, out: *mut Timespec) -> i32;
    }
    let mut now = Timespec { seconds: 0, nanos: 0 };
    // SAFETY: the C library std links on this target; `now` is a timespec it may write.
    (unsafe { clock_gettime(clock, &mut now) } == 0).then(|| now.seconds as f64 + now.nanos as f64 * 1e-9)
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
fn cpu(_clock: i32) -> Option<f64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The only test that sets the variable: the sink is opened once a program.
    #[test]
    fn a_piece_inside_another_names_it_and_a_quote_is_kept() {
        let path = std::env::temp_dir().join(format!("rustwx-timings-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);
        // SAFETY: nothing else of this crate's tests reads the environment.
        unsafe { std::env::set_var("RUSTWX_TIMINGS_FILE", &path) };
        {
            let _outer = span("stage", "outer");
            let _inner = span("calc", "a \"b\"");
            row("image", "x", "{\"ms\":3}");
        }
        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3, "{text}");
        assert!(lines[0].starts_with("{\"kind\":\"image\",\"name\":\"x\",\"in\":2,"), "{text}");
        assert!(lines[1].contains("\"name\":\"a \\\"b\\\"\",\"id\":2,\"in\":1,"), "{text}");
        assert!(lines[2].contains("\"name\":\"outer\",\"id\":1,\"in\":0,"), "{text}");
    }
}
