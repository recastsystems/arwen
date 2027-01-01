//! The engine wheel puts a copy of the Windows launcher at each pre-3.0.20
//! program path. Outside that directory it remains the renderer launcher.

use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Resolve from the running image, never from argv[0], PATH or the working directory.
pub fn target(current: &Path) -> io::Result<Option<PathBuf>> {
    let mut parts = current.ancestors().skip(1);
    for part in ["bridges", "libexec", "gpuwm"] {
        let name = parts.next().and_then(Path::file_name);
        if !name.is_some_and(|name| name.eq_ignore_ascii_case(OsStr::new(part))) {
            return Ok(None);
        }
    }
    let site = parts
        .next()
        .filter(|path| path.is_absolute())
        .ok_or_else(|| io::Error::other("missing absolute package directory"))?
        .canonicalize()?;
    let native = site.join("gpuwm_native");
    let want = fs::read_to_string(current.with_file_name("NATIVE_VERSION"))?;
    let have = fs::read_to_string(native.join("VERSION"))?;
    if want.trim().is_empty() || want.trim() != have.trim() {
        return Err(io::Error::other(format!(
            "expected gpuwm-native {}, found {}. Reinstall gpuwm-native=={}",
            want.trim(),
            have.trim(),
            want.trim()
        )));
    }
    let name = current
        .file_name()
        .ok_or_else(|| io::Error::other("missing executable name"))?;
    let directory = native.join("bridges");
    let path = directory.join(name).canonicalize()?;
    if path.parent() != Some(&directory) || !path.is_file() {
        return Err(io::Error::other(
            "expected a program in gpuwm_native/bridges",
        ));
    }
    Ok(Some(path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_renderer_launcher_takes_its_ordinary_route() {
        let real = Path::new("gpuwm_native/bridges/rw_ensbatch.exe");
        assert_eq!(target(real).unwrap(), None);
    }

    #[test]
    fn old_program_requires_the_same_name_and_pinned_version_in_the_other_package() {
        let site = std::env::temp_dir().join(format!("legacy program {}", std::process::id()));
        fs::create_dir(&site).unwrap();
        let old = site.join("gpuwm/libexec/bridges");
        let native = site.join("gpuwm_native");
        fs::create_dir_all(&old).unwrap();
        fs::create_dir_all(native.join("bridges")).unwrap();
        let name = "met_intermediate.exe";
        let current = old.join(name);
        let real = native.join("bridges").join(name);
        fs::write(&current, "starter").unwrap();
        fs::write(old.join("NATIVE_VERSION"), "9.9.8\n").unwrap();
        assert!(target(&current).is_err());
        fs::write(native.join("VERSION"), "9.9.8\r\n").unwrap();
        assert!(target(&current).is_err());
        fs::write(&real, "program").unwrap();
        assert_eq!(
            target(&current).unwrap().unwrap(),
            real.canonicalize().unwrap()
        );
        assert_eq!(target(&real).unwrap(), None);
        fs::write(native.join("VERSION"), "9.9.9").unwrap();
        assert!(target(&current).is_err());
        #[cfg(unix)]
        {
            fs::write(native.join("VERSION"), "9.9.8").unwrap();
            fs::remove_file(&real).unwrap();
            std::os::unix::fs::symlink(&current, &real).unwrap();
            assert!(target(&current).is_err());
        }
        fs::remove_dir_all(site).unwrap();
    }
}
