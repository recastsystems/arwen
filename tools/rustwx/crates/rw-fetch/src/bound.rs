//! A download ends with the program that started it.
//!
//! The breakage this prevents (29 Dec 2026): a run ended hard while it downloaded its tables left its `rw_fetch` behind,
//! which kept its lock on the partial file, and the next start waited eight minutes behind it without a word.
//!
//! The starter names itself in `GPUWM_PARENT_DEATH_PID` (`gpuwm/parent_death.py`).  A thread here asks four times a second
//! whether that process is still the parent, and ends this one when it is not; what is written stays in the partial file for
//! the next call.  Without the entry nothing is bound: a download started by hand under `nohup` outlives its shell.

use std::io::Write;
use std::time::Duration;

const PARENT_ENV: &str = "GPUWM_PARENT_DEATH_PID";
const EVERY: Duration = Duration::from_millis(250);
/// 128 and SIGTERM, as a stage of the engine ends in the same case.
const ENDED: i32 = 143;

fn end(starter: u32) -> ! {
    // The starter read this pipe: `eprintln!` would panic on its closed end, and leave the download running.
    let _ = writeln!(std::io::stderr(), "\nrw_fetch: the program that started this download (process {starter}) has \
ended, so it ends too; what is here stays for the next one");
    std::process::exit(ENDED)
}

/// Watch the starter named in the environment, if there is one.
pub fn to_starter() {
    let Some(starter) = std::env::var(PARENT_ENV).ok().and_then(|pid| pid.trim().parse::<u32>().ok()) else { return };
    watch(starter);
}

#[cfg(unix)]
fn watch(starter: u32) {
    use std::os::unix::process::parent_id;
    if parent_id() != starter {
        // Gone before this process looked, or a wrapper stands between the two: only the first ends it.
        if !std::path::Path::new("/proc/self").exists() || std::path::Path::new(&format!("/proc/{starter}")).exists() {
            return;
        }
        end(starter);
    }
    std::thread::spawn(move || loop {
        std::thread::sleep(EVERY);
        if parent_id() != starter { end(starter); }
    });
}

#[cfg(windows)]
fn watch(starter: u32) {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
    }
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const SIGNALLED: u32 = 0;
    // The open handle keeps the number from being given to another process.
    let handle = unsafe { OpenProcess(SYNCHRONIZE, 0, starter) } as usize;
    if handle == 0 { return; }
    std::thread::spawn(move || loop {
        if unsafe { WaitForSingleObject(handle as *mut c_void, EVERY.as_millis() as u32) } == SIGNALLED { end(starter); }
        std::thread::sleep(EVERY);
    });
}

#[cfg(not(any(unix, windows)))]
fn watch(_starter: u32) {}
