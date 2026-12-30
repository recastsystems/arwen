//! gpuwm local addition (tools/rustwx/VENDOR.md, 2026-12-29): a program may watch how long each reading and each calculation of
//! this crate takes. Nothing is timed, at the cost of one load a piece, until it hands over [`watch`] what opens a piece; the
//! piece ends when the box is dropped.

use std::any::Any;
use std::sync::OnceLock;

/// Opens the piece `(kind, name)`.
pub type Open = fn(&'static str, &str) -> Box<dyn Any>;

static OPEN: OnceLock<Open> = OnceLock::new();

/// Called once, before the first file is opened; a second call changes nothing.
pub fn watch(open: Open) {
    let _ = OPEN.set(open);
}

/// Whether anyone watches: ask before building a name.
pub fn on() -> bool {
    OPEN.get().is_some()
}

/// The piece `name`, held while it runs.
pub fn span(kind: &'static str, name: &str) -> Option<Box<dyn Any>> {
    OPEN.get().map(|open| open(kind, name))
}
