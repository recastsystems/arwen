//! The quick set on its own (`rw_wrfbatch::quick`): twelve maps of every five-minute time.
fn main() -> std::process::ExitCode {
    // --look NAME draws in another look, as in every other program of the renderer
    if let Some(code) = rw_wrfbatch::atlas::door() { return code }
    match rw_wrfbatch::quick::cli(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => { eprintln!("FAILED\t{e}"); std::process::ExitCode::FAILURE }
    }
}
