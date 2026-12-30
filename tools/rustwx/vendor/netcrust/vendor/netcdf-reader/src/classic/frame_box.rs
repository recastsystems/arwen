//! Reading a frame box: one history record a running model left in shared memory for its map drawer.
//!
//! A box is a classic file whose header carries [`ID`]. The fields named in [`LEFT_OUT`] were not sent: their bytes
//! are a hole, so a read of one is refused by name here and never answered with zeros. What was read of a box, and
//! what was refused, is kept until the drawer asks ([`take_reads`]): it tells the model which fields the next box
//! needs, and that a picture made after a refusal must be drawn from the file instead.

use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::error::{Error, Result};
use crate::types::NcAttribute;

/// The global attribute that marks a box, and its value: an identity no other box has.
pub const ID: &str = "GPUWM_FRAME_BOX";
/// The global attribute that names, comma-separated, the fields the box declares and does not hold.
pub const LEFT_OUT: &str = "GPUWM_FRAME_BOX_LEFT_OUT";

/// Field name to whether the box held it.
static READS: Mutex<BTreeMap<String, bool>> = Mutex::new(BTreeMap::new());

fn text(attributes: &[NcAttribute], name: &str) -> Option<String> {
    attributes.iter().find(|attribute| attribute.name == name).and_then(|attribute| attribute.value.as_string())
}

/// Notes the read of `name` from a file with these global attributes; refused for a field the box does not hold.
/// A file that is no box costs one look through its attributes.
pub(super) fn reading(attributes: &[NcAttribute], name: &str) -> Result<()> {
    if !attributes.iter().any(|attribute| attribute.name == ID) {
        return Ok(());
    }
    let held = !text(attributes, LEFT_OUT).is_some_and(|names| names.split(',').any(|left_out| left_out == name));
    READS.lock().unwrap_or_else(|e| e.into_inner()).insert(name.to_string(), held);
    if held {
        Ok(())
    } else {
        Err(Error::InvalidData(format!("{name} was not sent with this frame of the running forecast; its file holds it")))
    }
}

/// The fields read from boxes since the last call, each with whether the box held it.
pub fn take_reads() -> Vec<(String, bool)> {
    std::mem::take(&mut *READS.lock().unwrap_or_else(|e| e.into_inner())).into_iter().collect()
}
