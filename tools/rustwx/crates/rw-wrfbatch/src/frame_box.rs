//! Frame boxes: a history record a running forecast left in shared memory, drawn before its file is written.
//!
//! The box is a classic NetCDF file (`netcdf_writer::frame_box`), so the import reads it as it reads any history
//! file. This module holds the two things that differ: its identity comes from its header and not from a digest of
//! gigabytes of values, and the fields read from it are told to the forecast, which sends the next box only with those.

use std::path::Path;

use sha2::{Digest, Sha256};

/// The identity the running forecast gave the box at `path`; `None` for every other file.
pub fn identity(path: &Path) -> Option<String> {
    let mut magic = [0u8; 4];
    std::io::Read::read_exact(&mut std::fs::File::open(path).ok()?, &mut magic).ok()?;
    if magic != *b"CDF\x02" {
        return None;
    }
    let attribute = netcrust::open(path).ok()?.attribute(wrf_core::frame_box::ID)?;
    attribute.as_string().filter(|id| id.len() >= 32).map(str::to_string)
}

/// The source fingerprint of the box at `path`, from its identity; `None` for every other file, whose bytes are
/// hashed. An identity is random and given once, so two boxes never share it.
pub fn fingerprint(path: &Path, name: &str, length: u64) -> Option<[u8; 32]> {
    let identity = identity(path)?;
    let mut hasher = Sha256::new();
    hasher.update(b"rw-frame-box-v1\0");
    for part in [name, identity.as_str()] {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part.as_bytes());
    }
    hasher.update(length.to_le_bytes());
    Some(hasher.finalize().into())
}

/// The fields read from boxes since the last call: those the box held, and those that were asked and not sent.
pub fn take_reads() -> (Vec<String>, Vec<String>) {
    let mut all = std::collections::BTreeMap::new();
    for (name, held) in wrf_core::frame_box::take_reads().into_iter().chain(netcrust::frame_box::take_reads()) {
        let known = all.entry(name).or_insert(true);
        *known &= held;
    }
    let (held, asked): (Vec<_>, Vec<_>) = all.into_iter().partition(|(_, held)| *held);
    let names = |rows: Vec<(String, bool)>| rows.into_iter().map(|(name, _)| name).collect();
    (names(held), names(asked))
}
