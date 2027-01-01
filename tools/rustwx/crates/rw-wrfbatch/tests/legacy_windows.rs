//! A legacy program path must reach the actual native program under Windows.
#![cfg(windows)]
use std::fs;
use std::process::Command;

#[test]
fn the_old_program_path_finds_the_native_executable_and_returns_its_status() {
    let site = std::env::temp_dir().join(format!("starter wheel {}", std::process::id()));
    fs::create_dir(&site).unwrap();
    let old = site.join("gpuwm/libexec/bridges");
    let native = site.join("gpuwm_native");
    fs::create_dir_all(&old).unwrap();
    fs::create_dir_all(native.join("bridges")).unwrap();
    let launcher = old.join("met_intermediate.exe");
    fs::copy(env!("CARGO_BIN_EXE_rw_ensbatch"), &launcher).unwrap();
    fs::write(old.join("NATIVE_VERSION"), "9.9.8\n").unwrap();
    fs::write(native.join("VERSION"), "9.9.8\r\n").unwrap();
    let run = || {
        Command::new(&launcher)
            .current_dir(&site)
            .arg("--abi-version")
            .output()
            .unwrap()
    };
    assert_eq!(run().status.code(), Some(127));
    fs::copy(
        env!("CARGO_BIN_EXE_rw_wrfbatch"),
        native.join("bridges/met_intermediate.exe"),
    )
    .unwrap();
    let result = run();
    assert!(result.status.success(), "{result:?}");
    assert!(result.stdout.starts_with(b"gpuwm-rw-launcher-abi.v1"));
    fs::write(native.join("VERSION"), "9.9.9").unwrap();
    assert_eq!(run().status.code(), Some(127));
    fs::remove_dir_all(site).unwrap();
}
