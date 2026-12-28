# Offline Zarr reader

Registry dependencies resolve from `../rustwx/vendor/crates-io`, shared with
the other offline workspaces. Existing locally corrected rustwx copies are
retained; `tools/rustwx/VENDOR.md` records those corrections.
`vendor-manifest.json` records each registry checksum and declared licence.
The source reader owns acquisition orchestration, while zarrs owns Zarr and
codec decoding, netcrust owns NetCDF reads, and ArWen's existing NetCDF writer
and mapped engine supply writes and meteorological derivations.

Build from this directory with `cargo build --release --locked --offline`.
No C library is linked. `[patch.crates-io]` puts crates of this repository in
the place of `bzip2-sys`, `blosc-src` (Blosc with LZ4, Snappy, zlib and
Zstandard), `zstd` and `libz-sys`, and TLS is rustls, as in `rw_fetch`; it
trusts Mozilla's roots and the ones the machine is set up with. `cargo update`
must keep the four `+rust` versions in the lock. The release build still
checks every ELF dependency and symbol version against its glibc 2.28 policy.
The new reader must pass that check before a Linux release is sealed.

Add missing crates using the scratch-vendoring instructions in
`tools/rustwx/VENDOR.md`; never regenerate or overwrite the shared registry.
Then run
`python tools/update_zarr_license_notice.py` from the repository root.
The generated notices travel in both distributions and the bridge asset tree.
They include nested native-library licence texts and distinguish the complete
build closure from the packages actually linked into a target binary.
