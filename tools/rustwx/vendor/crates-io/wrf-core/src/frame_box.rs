//! Reading a frame box: one history record a running model left in shared memory for its map drawer.
//!
//! A box is a classic file whose header carries [`ID`]. The fields named in [`LEFT_OUT`] were not sent: their bytes
//! are a hole, so a read of one is refused by name and never answered with zeros. What was read of a box, and what
//! was refused, is kept until the drawer asks ([`take_reads`]). `netcdf_reader::classic::frame_box` (netcrust's
//! reader) is the same for the reads that do not go through this crate.

use std::collections::{BTreeMap, HashSet};
use std::sync::Mutex;

use netcdf_reader::NcFile;

use crate::error::{WrfError, WrfResult};

/// The global attribute that marks a box, and its value: an identity no other box has.
pub const ID: &str = "GPUWM_FRAME_BOX";
/// The global attribute that names, comma-separated, the fields the box declares and does not hold.
pub const LEFT_OUT: &str = "GPUWM_FRAME_BOX_LEFT_OUT";

static READS: Mutex<BTreeMap<String, bool>> = Mutex::new(BTreeMap::new());

/// What an open box does not hold; `None` for a file that is no box.
pub(crate) struct FrameBox {
    left_out: HashSet<String>,
}

impl FrameBox {
    pub(crate) fn of(file: &NcFile) -> Option<Self> {
        let text = |name: &str| file.global_attribute(name).ok().and_then(|attribute| attribute.value.as_string());
        text(ID)?;
        let left_out = text(LEFT_OUT).unwrap_or_default();
        Some(Self { left_out: left_out.split(',').filter(|name| !name.is_empty()).map(str::to_string).collect() })
    }

    pub(crate) fn reading(&self, name: &str) -> WrfResult<()> {
        let held = !self.left_out.contains(name);
        READS.lock().unwrap_or_else(|e| e.into_inner()).insert(name.to_string(), held);
        if held {
            Ok(())
        } else {
            Err(WrfError::NetCdf(format!(
                "{name} was not sent with this frame of the running forecast; its file holds it"
            )))
        }
    }
}

/// The fields read from boxes since the last call, each with whether the box held it.
pub fn take_reads() -> Vec<(String, bool)> {
    std::mem::take(&mut *READS.lock().unwrap_or_else(|e| e.into_inner())).into_iter().collect()
}
