//! `rw_wrfbatch --worker --commands`: one warm process that answers whole command lines, one after another.
//!
//! The frame worker beside this one (`--worker --worker-host-mib N`) fixes its options at the start and holds itself to
//! four threads and a memory ceiling. This one serves the maps drawn beside a running forecast: each request is the
//! command line a new process would have been started with, and stdout, stderr and the exit code are that process's.
//! What stays between requests is what a new process makes again: the parsed coastlines and counties, the fonts, the
//! projected base map, the thread pool.
//!
//! A request is one line on stdin, `{"id": "...", "args": ["--store-root", ...]}`. Its output is followed by one line
//! `WORKER\t{...}` on stdout and on stderr; the caller reads both until it has them. The threads are
//! `RAYON_NUM_THREADS`, as for any process (all processors when it is not set). There is no memory ceiling: the
//! caller admits each frame by its price before it sends it. After an exit code other than 0 the process ends, so no
//! later frame is drawn by a process a failure left in an unknown state.

use std::io::{BufRead, Write};
use std::process::ExitCode;

use serde::Deserialize;
use serde_json::json;

const SCHEMA: &str = "gpuwm-rw-wrfbatch-commands-v1";

/// Options that change the process for good, or that another command line of this program answers.
const NOT_HERE: [&str; 4] = ["--radar-volumes", "--forecast-start", "--worker", "--cf"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: String,
    args: Vec<String>,
}

fn say(value: &serde_json::Value) -> std::io::Result<()> {
    let line = format!("WORKER\t{value}\n");
    let mut err = std::io::stderr().lock();
    err.write_all(line.as_bytes())?;
    err.flush()?;
    drop(err);
    let mut out = std::io::stdout().lock();
    out.write_all(line.as_bytes())?;
    out.flush()
}

/// The exit code of the process `args` would have started, with its own words on stderr.
fn answer(args: Vec<String>) -> u8 {
    // A process starts with no files of another run at hand.
    rw_wrfbatch::snowfall::HANDED.lock().unwrap_or_else(|e| e.into_inner()).clear();
    let _ = rw_wrfbatch::frame_box::take_reads();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // The hub-height winds and the sunshine maps answer a request file, as in `render_main`.
        if let Some(result) =
            rw_wrfbatch::hubwind_products::cli(&args).or_else(|| rw_wrfbatch::solar_products::cli(&args))
        {
            return result.map_err(|message| super::CliError::Failed(format!("FAILED\t{message}")));
        }
        match super::parse_args_from(args)? {
            super::Invocation::Batch(args) => {
                super::validate_request(&args)?;
                super::run(*args).map_err(super::CliError::Failed)
            }
            super::Invocation::Catalog => super::print_product_catalog(),
            super::Invocation::Abi => {
                println!("{}", super::ABI_MARKER);
                Ok(())
            }
        }
    }));
    match outcome {
        Ok(Ok(())) => 0,
        Ok(Err(super::CliError::Help)) => {
            eprintln!("{}", super::usage());
            0
        }
        Ok(Err(super::CliError::Usage(message))) => {
            eprintln!("{}\n{message}", super::usage());
            super::EXIT_USAGE
        }
        Ok(Err(super::CliError::Failed(message))) => {
            eprintln!("{message}");
            1
        }
        // The panic has said its message on stderr; a process ends with 101.
        Err(_) => 101,
    }
}

/// Memory the last frame needed goes back to the host: between two frames the model needs it more.
fn give_memory_back() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: glibc's own call; it takes no pointer and may run beside other threads.
        unsafe { malloc_trim(0) };
    }
}

fn resident_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = text.lines().find(|line| line.starts_with("VmRSS:"))?;
    line.split_whitespace().nth(1)?.parse::<u64>().ok()?.checked_mul(1024)
}

pub(super) fn main() -> ExitCode {
    let ready = json!({"schema": SCHEMA, "event": "ready", "pid": std::process::id(),
        "threads": rayon::current_num_threads()});
    if say(&ready).is_err() {
        return ExitCode::FAILURE;
    }
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { return ExitCode::FAILURE };
        let request: Request = match serde_json::from_str(&line) {
            Ok(request) => request,
            Err(error) => {
                let _ = say(&json!({"schema": SCHEMA, "event": "refused", "id": null, "error": error.to_string()}));
                return ExitCode::FAILURE;
            }
        };
        if let Some(option) = request.args.iter().find(|arg| NOT_HERE.contains(&arg.as_str())) {
            let error = format!("{option} needs a process of its own");
            if say(&json!({"schema": SCHEMA, "event": "refused", "id": request.id, "error": error})).is_err() {
                return ExitCode::FAILURE;
            }
            continue;
        }
        let started = std::time::Instant::now();
        let code = answer(request.args);
        give_memory_back();
        let (read, not_sent) = rw_wrfbatch::frame_box::take_reads();
        let result = json!({"schema": SCHEMA, "event": "result", "id": request.id, "exit_code": code,
            "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0, "rss_bytes": resident_bytes(),
            "box_read": read, "box_not_sent": not_sent});
        // The caller is gone, or this process is not to be trusted with another frame.
        if say(&result).is_err() || code != 0 {
            return ExitCode::from(code.max(1));
        }
    }
    ExitCode::SUCCESS
}
