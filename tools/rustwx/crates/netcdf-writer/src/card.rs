//! What a card holds and which programs hold it, asked of the driver by one call that needs nothing of Python.
//!
//! The memory watch of a forecast asks both beside the thread that steps (`gpuwm/core/gpu_mem_watch.py`). CuPy keeps the
//! interpreter's lock while the driver answers, and the driver answers late while kernels are being launched: the thread
//! that launches them then waited for the lock. The programs on a card came from `nvidia-smi`, two processes every two
//! seconds. The driver's functions come as addresses from the caller, so this library links nothing of CUDA.

use crate::npz::slice;
use crate::read::capi::{fail, guarded};
use crate::read::ReadError;
use std::ffi::{c_char, c_uint, c_void, CStr};
use std::fmt::Write;

/// `cuMemGetInfo_v2` of the driver.
type MemGetInfo = unsafe extern "system" fn(*mut usize, *mut usize) -> i32;

/// Functions of NVML; a null one makes the call fail.
#[repr(C)]
pub struct Nvml {
    count: Option<unsafe extern "C" fn(*mut c_uint) -> i32>,
    handle: Option<unsafe extern "C" fn(c_uint, *mut *mut c_void) -> i32>,
    uuid: Option<unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> i32>,
    mig: Option<unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut c_uint) -> i32>,
    processes: Option<unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut Process) -> i32>,
    memory: Option<unsafe extern "C" fn(*mut c_void, *mut Memory) -> i32>,
}

/// `nvmlProcessInfo_t` of `nvmlDeviceGetComputeRunningProcesses_v3`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Process {
    pid: c_uint,
    used: u64,
    gpu_instance: c_uint,
    compute_instance: c_uint,
}

/// `nvmlMemory_v2_t`.
#[repr(C)]
#[derive(Default)]
struct Memory {
    version: c_uint,
    total: u64,
    reserved: u64,
    free: u64,
    used: u64,
}

const MEMORY_V2: c_uint = std::mem::size_of::<Memory>() as c_uint | 2 << 24;
const NOT_SUPPORTED: i32 = 3;
const TOO_SMALL: i32 = 7;
const MIB: u64 = 1 << 20;

fn said(what: &str, code: i32) -> Result<(), ReadError> {
    if code == 0 { Ok(()) } else { Err(ReadError::Io(format!("NVML answered {code} when asked for {what}"))) }
}

fn missing() -> ReadError {
    ReadError::Unsupported("this NVML has not all the calls".into())
}

/// The rows `nvidia-smi` prints with `--format=csv,noheader,nounits`: `pid, used_memory, gpu_uuid` of every program that
/// computes, or `uuid, memory.used` of every card. It rounds a program's memory down to a MiB and a card's up.
fn rows(nvml: &Nvml, cards: bool) -> Result<String, ReadError> {
    let mut out = String::new();
    let mut count = 0;
    said("the number of cards", unsafe { nvml.count.ok_or_else(missing)?(&mut count) })?;
    for index in 0..count {
        let mut card = std::ptr::null_mut();
        said("a card", unsafe { nvml.handle.ok_or_else(missing)?(index, &mut card) })?;
        let (mut now, mut next) = (0, 0);
        match unsafe { nvml.mig.ok_or_else(missing)?(card, &mut now, &mut next) } {
            0 if now != 0 => return Err(ReadError::Unsupported("a card is divided into instances".into())),
            0 | NOT_SUPPORTED => {}
            code => said("a card's instances", code)?,
        }
        let mut name = [0 as c_char; 96];
        said("a card's UUID", unsafe { nvml.uuid.ok_or_else(missing)?(card, name.as_mut_ptr(), 95) })?;
        let uuid = unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy();
        if cards {
            let mut memory = Memory { version: MEMORY_V2, ..Memory::default() };
            said("a card's memory", unsafe { nvml.memory.ok_or_else(missing)?(card, &mut memory) })?;
            let _ = writeln!(out, "{uuid}, {}", memory.used.div_ceil(MIB));
            continue;
        }
        let ask = nvml.processes.ok_or_else(missing)?;
        let mut list = vec![Process::default(); 64];
        loop {
            let mut held = list.len() as c_uint;
            match unsafe { ask(card, &mut held, list.as_mut_ptr()) } {
                TOO_SMALL if list.len() < 1 << 16 => list.resize(list.len().max(held as usize) * 2, Process::default()),
                code => {
                    said("the programs on a card", code)?;
                    list.truncate(held as usize);
                    break;
                }
            }
        }
        for one in list {
            let _ = match one.used {
                u64::MAX => writeln!(out, "{}, [N/A], {uuid}", one.pid),
                used => writeln!(out, "{}, {}, {uuid}", one.pid, used / MIB),
            };
        }
    }
    Ok(out)
}

/// Ask the driver, through its `cuMemGetInfo_v2` at `ask`, for the free and all bytes of the card whose context is current
/// on this thread. Answers the driver's own code.
///
/// # Safety
/// `ask` must be that function, `free` and `total` have room for one number each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_card_memory(ask: Option<MemGetInfo>, free: *mut u64, total: *mut u64) -> i32 {
    let Some(ask) = ask else { return -1 };
    let (mut left, mut all) = (0, 0);
    let code = unsafe { ask(&mut left, &mut all) };
    if code == 0 {
        unsafe { (*free, *total) = (left as u64, all as u64) };
    }
    code
}

/// The programs that compute on the cards (`cards` 0) or the cards' used memory (1), as `nvidia-smi` prints them, into
/// `text`; `len` takes the length. A text longer than `room` is refused.
///
/// # Safety
/// `nvml` must hold NVML's functions after its `nvmlInit_v2`, `text` have `room` bytes and `len` one number.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gpuwm_card_rows(nvml: *const Nvml, cards: i32, text: *mut u8, room: usize, len: *mut usize) -> i32 {
    guarded(|| match rows(unsafe { &*nvml }, cards != 0) {
        Ok(rows) if rows.len() <= room => {
            let bytes = slice(rows.as_ptr(), rows.len() as u64);
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), text, bytes.len());
                *len = bytes.len();
            }
            0
        }
        Ok(rows) => fail(&ReadError::Usage(format!("the rows take {} bytes, {room} are there", rows.len()))),
        Err(e) => fail(&e),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn count(n: *mut c_uint) -> i32 {
        unsafe { *n = 2 };
        0
    }
    unsafe extern "C" fn handle(i: c_uint, out: *mut *mut c_void) -> i32 {
        unsafe { *out = (i as usize + 1) as *mut c_void };
        0
    }
    unsafe extern "C" fn uuid(card: *mut c_void, out: *mut c_char, _: c_uint) -> i32 {
        for (i, byte) in format!("GPU-{}\0", card as usize).bytes().enumerate() {
            unsafe { *out.add(i) = byte as c_char };
        }
        0
    }
    unsafe extern "C" fn whole(_: *mut c_void, _: *mut c_uint, _: *mut c_uint) -> i32 {
        NOT_SUPPORTED
    }
    unsafe extern "C" fn divided(_: *mut c_void, now: *mut c_uint, _: *mut c_uint) -> i32 {
        unsafe { *now = 1 };
        0
    }
    /// 100 programs on the first card, one on the second whose memory the driver does not say.
    unsafe extern "C" fn processes(card: *mut c_void, held: *mut c_uint, out: *mut Process) -> i32 {
        let there = if card as usize == 1 { 100 } else { 1 };
        let room = unsafe { *held };
        unsafe { *held = there };
        if room < there {
            return TOO_SMALL;
        }
        for i in 0..there {
            let used = if there == 1 { u64::MAX } else { u64::from(i) * MIB + MIB - 1 };
            unsafe { *out.add(i as usize) = Process { pid: 10 + i, used, ..Process::default() } };
        }
        0
    }
    unsafe extern "C" fn memory(card: *mut c_void, out: *mut Memory) -> i32 {
        let out = unsafe { &mut *out };
        assert_eq!(out.version, 0x0200_0028);
        out.used = 7 * MIB + (card as u64 - 1);
        0
    }
    fn nvml() -> Nvml {
        Nvml {
            count: Some(count),
            handle: Some(handle),
            uuid: Some(uuid),
            mig: Some(whole),
            processes: Some(processes),
            memory: Some(memory),
        }
    }

    #[test]
    fn the_rows_are_those_of_nvidia_smi() {
        assert_eq!(rows(&nvml(), true).unwrap(), "GPU-1, 7\nGPU-2, 8\n");
        let programs = rows(&nvml(), false).unwrap();
        assert_eq!(programs.lines().count(), 101);
        assert!(programs.starts_with("10, 0, GPU-1\n11, 1, GPU-1\n"));
        assert!(programs.ends_with("109, 99, GPU-1\n10, [N/A], GPU-2\n"));
    }

    #[test]
    fn what_nvml_cannot_say_is_an_error() {
        assert!(rows(&Nvml { mig: Some(divided), ..nvml() }, false).is_err());
        assert!(rows(&Nvml { memory: None, ..nvml() }, true).is_err());
        let (mut text, mut len) = ([0; 8], 0);
        assert_eq!(unsafe { gpuwm_card_rows(&nvml(), 1, text.as_mut_ptr(), 8, &mut len) }, 53);
    }
}
