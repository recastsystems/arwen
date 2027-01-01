//! The storms of a forecast, for `gpuwm hunt`: one request file in, one JSON document out.
//!
//! `rw_wrfbatch --storms REQUEST.json` reads `{"do": "find" | "again" | "look" | "sum", ...}` and prints the answer on
//! stdout; lines `PROGRESS n of m` go to stderr. Exit code 0: answered. 2: the request is wrong. 3: the files do not hold
//! what is asked for, and stdout has `{"error": "one plain sentence"}`.

use std::process::ExitCode;

use serde_json::{Value, json};

pub mod again;
pub mod fields;
pub mod find;
pub mod look;
pub mod nest;
pub mod sum;
pub mod swath;
pub mod tracks;

/// What `--storms --abi` prints: `gpuwm hunt` asks for it before it starts.
pub const ABI: &str = "gpuwm.storms.v1 find again look sum";

/// `None` when the command line is not this door's.
pub fn door() -> Option<ExitCode> {
    let mut args = std::env::args().skip(1);
    (args.next().as_deref() == Some("--storms")).then(|| main(args.collect()))
}

pub fn main(args: Vec<String>) -> ExitCode {
    std::hint::black_box(ABI);
    let [word] = args.as_slice() else {
        eprintln!("usage: --storms REQUEST.json | --storms --abi");
        return ExitCode::from(2);
    };
    if word == "--abi" {
        println!("{ABI}");
        return ExitCode::SUCCESS;
    }
    let request: Value = match std::fs::read(word).map_err(|e| e.to_string()).and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string())) {
        Ok(request) => request,
        Err(error) => {
            eprintln!("--storms: {word}: {error}");
            return ExitCode::from(2);
        }
    };
    let answer = match request["do"].as_str() {
        Some("find") => find::run(&request),
        Some("again") => again::run(&request),
        Some("look") => look::run(&request),
        Some("sum") => sum::run(&request),
        _ => {
            eprintln!("--storms: \"do\" is one of find, again, look, sum");
            return ExitCode::from(2);
        }
    };
    match answer {
        Ok(answer) => {
            println!("{answer}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            println!("{}", json!({ "error": error }));
            ExitCode::from(3)
        }
    }
}
