//! The C ABI of the general writer (`build`), called by `gpuwm/io/ncdata.py`. Messages and codes as in `read::capi`.

use crate::build::{overwrite, refusal, Build, BuildAttr, BuildDim, BuildValue, BuildVar, Kind, Shape, Values};
use crate::read::capi::{fail, guarded, CSlab};
use crate::read::{NcFile, ReadError};
use crate::types::NcType;
use std::path::PathBuf;

/// How a variable is stored.
#[repr(C)]
pub struct CVarOptions {
    /// zlib level, or -1 for none.
    pub deflate: i32,
    pub shuffle: i32,
    pub fletcher32: i32,
    pub big_endian: i32,
    /// 0: the writer chooses; 1: contiguous; 2: `chunks`.
    pub layout: i32,
    pub no_fill: i32,
    pub chunks: *const u64,
    /// One element, native byte order; null: the default fill value.
    pub fill: *const u8,
}

fn usage(message: impl Into<String>) -> i32 {
    fail(&ReadError::Usage(message.into()))
}

unsafe fn bytes<'a>(p: *const u8, n: usize) -> &'a [u8] {
    if n == 0 { &[] } else { unsafe { std::slice::from_raw_parts(p, n) } }
}

unsafe fn name(p: *const u8, n: usize) -> Option<String> {
    std::str::from_utf8(unsafe { bytes(p, n) }).ok().map(str::to_string)
}

unsafe fn path(p: *const u8, n: usize) -> Option<PathBuf> {
    let raw = unsafe { bytes(p, n) };
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Some(PathBuf::from(std::ffi::OsStr::from_bytes(raw)))
    }
    #[cfg(not(unix))]
    {
        std::str::from_utf8(raw).ok().map(PathBuf::from)
    }
}

fn words(block: &[u8]) -> Option<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at < block.len() {
        let n = u64::from_ne_bytes(block.get(at..at + 8)?.try_into().ok()?) as usize;
        out.push(block.get(at + 8..at.checked_add(8)?.checked_add(n)?)?.to_vec());
        at += 8 + n;
    }
    Some(out)
}

/// Start a file: 1, 2, 5 the classic formats, 3 NETCDF4, 4 NETCDF4_CLASSIC. Null for any other number.
#[unsafe(no_mangle)]
pub extern "C" fn gpuwm_ncbuild_new(format: u32) -> *mut Build<'static> {
    let kind = match format {
        1 => Kind::Cdf1,
        2 => Kind::Cdf2,
        5 => Kind::Cdf5,
        3 => Kind::Netcdf4,
        4 => Kind::Netcdf4Classic,
        other => {
            usage(format!("no NetCDF format has the number {other}"));
            return std::ptr::null_mut();
        }
    };
    Box::into_raw(Box::new(Build { kind, dims: Vec::new(), attrs: Vec::new(), vars: Vec::new() }))
}

/// # Safety
/// `build` must come from [`gpuwm_ncbuild_new`] and must not be used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncbuild_free(build: *mut Build<'static>) {
    if !build.is_null() {
        drop(unsafe { Box::from_raw(build) });
    }
}

/// Define a dimension; returns its number, or -1.
///
/// # Safety
/// Pointers must hold what their lengths say.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncbuild_dim(
    build: *mut Build<'static>,
    text: *const u8,
    n: usize,
    len: u64,
    unlimited: i32,
) -> i64 {
    let build = unsafe { &mut *build };
    let Some(name) = (unsafe { name(text, n) }) else {
        usage("a dimension name is not UTF-8");
        return -1;
    };
    build.dims.push(BuildDim { name, len, unlimited: unlimited != 0 });
    build.dims.len() as i64 - 1
}

/// Define a variable; `nc_type` 12 is variable-length text. Returns its number, or -1.
///
/// # Safety
/// Pointers must hold what their lengths say.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncbuild_var(
    build: *mut Build<'static>,
    text: *const u8,
    n: usize,
    nc_type: u32,
    rank: usize,
    dims: *const u64,
    options: *const CVarOptions,
) -> i64 {
    let build = unsafe { &mut *build };
    let o = unsafe { &*options };
    let Some(name) = (unsafe { name(text, n) }) else {
        usage("a variable name is not UTF-8");
        return -1;
    };
    let ty = if nc_type == 12 {
        None
    } else {
        match NcType::from_code(nc_type) {
            Some(t) => Some(t),
            None => {
                usage(format!("variable {name}: no type has the code {nc_type}"));
                return -1;
            }
        }
    };
    let dims: Vec<usize> =
        if rank == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(dims, rank) }.iter().map(|&d| d as usize).collect() };
    if dims.iter().any(|&d| d >= build.dims.len()) {
        usage(format!("variable {name} names a dimension that is not defined"));
        return -1;
    }
    let shape = match o.layout {
        1 => Shape::Contiguous,
        2 if rank > 0 => Shape::Chunks(unsafe { std::slice::from_raw_parts(o.chunks, rank) }.to_vec()),
        _ => Shape::Free,
    };
    let fill = match ty {
        Some(t) if !o.fill.is_null() => Some(unsafe { bytes(o.fill, t.size()) }.to_vec()),
        _ => None,
    };
    build.vars.push(BuildVar {
        name,
        ty,
        dims,
        attrs: Vec::new(),
        deflate: u32::try_from(o.deflate).ok(),
        shuffle: o.shuffle != 0,
        fletcher32: o.fletcher32 != 0,
        big_endian: o.big_endian != 0,
        shape,
        fill,
        no_fill: o.no_fill != 0,
        values: Values::Unwritten,
    });
    build.vars.len() as i64 - 1
}

/// Add an attribute to variable `var` (-1: the file). `n` counts elements; for type 12 `data` is `n` bytes... of a
/// block: per text a u64 length and then its bytes, `n` texts in all.
///
/// # Safety
/// Pointers must hold what their lengths say.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncbuild_att(
    build: *mut Build<'static>,
    var: i64,
    text: *const u8,
    len: usize,
    nc_type: u32,
    n: usize,
    data: *const u8,
) -> i32 {
    guarded(|| {
        let build = unsafe { &mut *build };
        let Some(name) = (unsafe { name(text, len) }) else { return usage("an attribute name is not UTF-8") };
        let value = if nc_type == 12 {
            let mut list = Vec::with_capacity(n);
            let mut p = data;
            for _ in 0..n {
                let size = u64::from_ne_bytes(unsafe { bytes(p, 8) }.try_into().unwrap()) as usize;
                list.push(unsafe { bytes(p.add(8), size) }.to_vec());
                p = unsafe { p.add(8 + size) };
            }
            BuildValue::Text(list)
        } else {
            let Some(ty) = NcType::from_code(nc_type) else {
                return usage(format!("attribute {name}: no type has the code {nc_type}"));
            };
            BuildValue::Plain(ty, unsafe { bytes(data, n * ty.size()) }.to_vec())
        };
        let attr = BuildAttr { name, value };
        if var < 0 {
            build.attrs.push(attr);
        } else if let Some(v) = build.vars.get_mut(var as usize) {
            v.attrs.push(attr);
        } else {
            return usage(format!("no variable number {var}"));
        }
        0
    })
}

/// Give a variable its values: native byte order, row-major, `n` bytes. The memory must stay until the file is written.
///
/// # Safety
/// `data` must hold `n` bytes until [`gpuwm_ncbuild_write`] has returned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncbuild_data(build: *mut Build<'static>, var: u64, data: *const u8, n: usize) -> i32 {
    guarded(|| match unsafe { &mut *build }.vars.get_mut(var as usize) {
        Some(v) => {
            v.values = Values::Memory(unsafe { bytes(data, n) });
            0
        }
        None => usage(format!("no variable number {var}")),
    })
}

/// Give a text variable its values: per value a u64 length and then its bytes.
///
/// # Safety
/// `data` must hold `n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncbuild_text(build: *mut Build<'static>, var: u64, data: *const u8, n: usize) -> i32 {
    guarded(|| {
        let Some(list) = words(unsafe { bytes(data, n) }) else { return usage("a block of texts is cut off") };
        match unsafe { &mut *build }.vars.get_mut(var as usize) {
            Some(v) => {
                v.values = Values::Text(list);
                0
            }
            None => usage(format!("no variable number {var}")),
        }
    })
}

/// Take a variable's values from an open file.
///
/// # Safety
/// `file` must stay open until [`gpuwm_ncbuild_write`] has returned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncbuild_copy(build: *mut Build<'static>, var: u64, file: *const NcFile, from: u64) -> i32 {
    guarded(|| match unsafe { &mut *build }.vars.get_mut(var as usize) {
        Some(v) => {
            v.values = Values::File(unsafe { &*file }, from as usize);
            0
        }
        None => usage(format!("no variable number {var}")),
    })
}

/// Write the file on `threads` cores (0: all); `slack` spare bytes after a classic header.
///
/// # Safety
/// `file_path` must hold `n` bytes; the values given must still be there.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncbuild_write(
    build: *mut Build<'static>,
    file_path: *const u8,
    n: usize,
    slack: u64,
    threads: usize,
) -> i32 {
    guarded(|| {
        let Some(path) = (unsafe { path(file_path, n) }) else { return usage("the path is not UTF-8") };
        match unsafe { &*build }.write(&path, slack, threads) {
            Ok(()) => 0,
            Err(e) => fail(&refusal(e)),
        }
    })
}

/// Put whole variables into the file at `file_path`, which is the one `file` has open, where their values lie. Code
/// 52: a variable is stored in chunks and the file has to be written anew.
///
/// # Safety
/// Pointers must hold what their lengths say; `out` of each slab is read, not written.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_ncedit_slabs(
    file: *const NcFile,
    file_path: *const u8,
    len: usize,
    slabs: *const CSlab,
    n: usize,
    threads: usize,
) -> i32 {
    guarded(|| {
        let Some(path) = (unsafe { path(file_path, len) }) else { return usage("the path is not UTF-8") };
        let slabs = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(slabs, n) } };
        let list: Vec<(usize, &[u8])> =
            slabs.iter().map(|s| (s.var as usize, unsafe { bytes(s.out, s.out_bytes as usize) })).collect();
        match overwrite(unsafe { &*file }, &path, &list, threads) {
            Ok(()) => 0,
            Err(e) => fail(&e),
        }
    })
}
