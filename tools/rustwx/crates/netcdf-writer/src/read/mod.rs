//! Reading NetCDF: classic (CDF-1), 64-bit offset (CDF-2), CDF-5 and NetCDF-4 (HDF5), with no C library.
//!
//! One file handle is `Sync`: any number of threads may read from it at once, and one large read is itself spread
//! over the cores (each chunk is fetched, inflated and unshuffled by one worker, straight into the caller's array
//! when the chunk is whole there).
//!
//! What a damaged or cut-off file gets is a refusal that names the file, the variable and the byte counts. Every
//! length and address is checked against the file before it is used, every checksum HDF5 stores is verified, and an
//! inflated chunk that does not come out at exactly its size is an error. A value is never invented.
//!
//! `model` is what a file says about itself (dimensions, variables, attributes, groups), `classic` and `hdf5` fill
//! it, `slab` reads values, `mask` finds missing values, `capi` is the ctypes seam of `gpuwm/io/ncdata.py`.

pub(crate) mod capi;
pub(crate) mod classic;
pub(crate) mod hdf5;
pub(crate) mod hdf5_index;
pub(crate) mod lay;
pub(crate) mod mask;
pub(crate) mod model;
mod numbers;
mod remote;
pub(crate) mod slab;
pub(crate) mod storage;

pub use model::{Attr, AttrValue, Dim, Group, NcFile, StoredType, Var};
pub use numbers::widen;
pub use slab::SlabRequest;
pub use storage::Storage;

use std::fmt;

/// Why a file, a variable or a request was refused.
#[derive(Debug)]
pub enum ReadError {
    /// No file at the path.
    Missing(String),
    /// The operating system refused the open or a read.
    Io(String),
    /// Not NetCDF, or damaged, or cut off.
    Damaged(String),
    /// Sound, but in a form this reader does not decode (named).
    Unsupported(String),
    /// The caller asked for something that is not there.
    Usage(String),
}

impl ReadError {
    /// The code the ctypes seam hands to Python.
    pub fn code(&self) -> i32 {
        match self {
            ReadError::Missing(_) => 2,
            ReadError::Io(_) => 5,
            ReadError::Damaged(_) => 51,
            ReadError::Unsupported(_) => 52,
            ReadError::Usage(_) => 53,
        }
    }
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReadError::Missing(m)
            | ReadError::Io(m)
            | ReadError::Damaged(m)
            | ReadError::Unsupported(m)
            | ReadError::Usage(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for ReadError {}

pub type Result<T> = std::result::Result<T, ReadError>;

pub(crate) fn damaged<T>(message: impl Into<String>) -> Result<T> {
    Err(ReadError::Damaged(message.into()))
}

pub(crate) fn unsupported<T>(message: impl Into<String>) -> Result<T> {
    Err(ReadError::Unsupported(message.into()))
}
