//! Nothing.  zarrs lists `libz-sys` among its build dependencies to fix the version c-blosc would use, and calls nothing
//! in it.  A crate that does call zlib through it fails to compile here, by the name of the function it wants.

#[cfg(test)]
mod tests {
    /// Cargo sets this name for a crate that brings a library of its own to the link.
    #[test]
    fn no_library_is_linked() {
        assert!(option_env!("CARGO_MANIFEST_LINKS").is_none());
    }
}
