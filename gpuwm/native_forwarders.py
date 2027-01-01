"""The files at gpuwm's old program folder that hand over to gpuwm-native.

Through 3.0.19 the gpuwm wheel held the native programs in
``gpuwm/libexec/bridges``.  They are in the package gpuwm-native now, and
gpuwm itself never looks in the old folder.  Published packages do: gpuwm-hex
through 0.7.14 and recast-woof-nam through 0.3.3 build the path from
``gpuwm.__file__`` and accept any newer gpuwm, so without these files an
upgrade of gpuwm alone took away their GRIB readers, their WPS writer and
their NetCDF writer.

``setup.py`` writes :func:`contents` into the wheel.  A program's file is a
shell script that becomes the program (``exec``), so the exit code, the
standard streams and signals are the program's own.  A library's file is an
ELF object with no code whose one dependency is the library in gpuwm-native;
``dlopen`` resolves every symbol through it.

On Windows the release build adds the small launcher from the pinned
Windows bundle under the old .exe names. The engine wheel must own these
paths because an upgrade removes the old engine after installing its new
dependencies. The source archive carries no executables. This module
imports nothing of gpuwm, because ``setup.py`` runs it by path.
"""

from __future__ import annotations

import hashlib
import struct
import zipfile

#: Where the wheel holds them, inside the ``gpuwm`` package.
SUBDIR = "libexec/bridges"

#: Every program the 3.0.19 Linux wheel held.  Published packages ask for eight of them; scripts call the others.
PROGRAMS = (
    "arwen-tui",
    "gdt101_remap",
    "gfs_grib2_bridge",
    "gpuwm_mapped_engine",
    "grib1_bridge",
    "grib2_dump",
    "grib2_inventory",
    "hrrr_grib2_bridge",
    "met_intermediate",
    "rw_compare",
    "rw_ensbatch",
    "rw_fetch",
    "rw_globe_pack",
    "rw_grib2export",
    "rw_hex_points",
    "rw_mpas_hostprep",
    "rw_mpas_init",
    "rw_nbm_slr",
    "rw_netcdf",
    "rw_nexrad",
    "rw_nowcast_frames",
    "rw_scorecard",
    "rw_verify",
    "rw_wrfbatch",
    "rw_zarr",
)

#: Every library it held; the published packages load the first.
LIBRARIES = (
    "libnetcdf_writer.so",
    "libarwen_dfi.so",
    "libarwen_nextgen_forcing.so",
    "libgpuwm_preprocess_cpu.so",
    "libgpuwm_tslist.so",
    "libobs_regrid.so",
    "libobs_score.so",
    "libregion_global_dealias.so",
    "librw_cam_tables.so",
    "librw_cu99_launch.so",
    "librw_isobaric.so",
    "librw_p3.so",
    "librw_projected_intermediate.so",
    "librw_superob.so",
    "librw_tempo.so",
    "libstatic_fields.so",
    "libtc_frames_io.so",
)

#: gpuwm-native's programs, seen from the old folder.
_TARGET = "../../../gpuwm_native"

# The version is compared because another release's program must not answer:
# pip keeps the two packages equal, but `pip install --no-deps gpuwm` does not.
# readlink is only for a link to the script, whose own folder is elsewhere, and
# for a system-wide install on Red Hat, Fedora and SUSE, where pip puts the pure
# gpuwm wheel under lib/ and the platform gpuwm-native wheel under lib64/.
_SCRIPT = """\
#!/bin/sh
# gpuwm @GPUWM@: this program is in the package gpuwm-native; this file starts it.
name=@NAME@
want=@VERSION@
home=${0%/*}/@TARGET@
if [ ! -d "$home" ] && link=$(readlink -f -- "$0"); then
    home=${link%/*}/@TARGET@
    site=${link%/gpuwm/libexec/bridges/*}
    case $site in */lib/python3*) [ -d "$home" ] || home=${site%/lib/*}/lib64/${site##*/lib/}/gpuwm_native;; esac
fi
have=
if [ -f "$home/VERSION" ]; then read -r have < "$home/VERSION" || :; fi
if [ "$have" = "$want" ] && [ -f "$home/bridges/$name" ]; then exec "$home/bridges/$name" "$@"; fi
if [ "$have" = "$want" ]; then
    echo "gpuwm @GPUWM@: REFUSED: the installed gpuwm-native $want has no $name for this system. Build it from the gpuwm source and name it by its environment variable." >&2
elif [ -n "$have" ]; then
    echo "gpuwm @GPUWM@: REFUSED: $name comes from gpuwm-native $want, and gpuwm-native $have is installed. Run: python -m pip install gpuwm-native==$want" >&2
else
    echo "gpuwm @GPUWM@: REFUSED: $name comes from the package gpuwm-native, which is not installed beside gpuwm. Run: python -m pip install gpuwm-native==$want" >&2
fi
exit 127
"""


def script(name: str, version: str, native: str | None = None) -> bytes:
    """The file that becomes gpuwm-native's program ``name``.

    ``native`` is the version of gpuwm-native this gpuwm pins, its own unless a release carries an earlier one
    (3.1.1 pins 3.1.0's programs).
    """

    return (_SCRIPT.replace("@NAME@", name).replace("@VERSION@", native or version).replace("@GPUWM@", version)
            .replace("@TARGET@", _TARGET).encode("ascii"))


def library(name: str) -> bytes:
    """An x86-64 shared object that only depends on gpuwm-native's ``name``.

    The dependency is found through this file's run path (``DT_RPATH``):
    gpuwm-native beside this package (``$ORIGIN``), or under ``lib64``, where a
    system-wide pip on Red Hat puts a platform wheel while this pure one goes
    under ``lib``.  A run path is searched before ``LD_LIBRARY_PATH``, so no
    library of the same name elsewhere answers while gpuwm-native is
    installed.  The stack segment is declared without
    execute permission: glibc 2.41 refuses to open a library that does not
    say so.  The one loaded segment is writable because glibc relocates the
    dynamic table in place.
    """

    header, entry, programs = 64, 56, 3
    lib64 = [f"$ORIGIN/../../../../../../lib64/python3.{minor}{build}/site-packages/gpuwm_native/bridges"
             for minor in range(11, 17) for build in ("", "t")]
    run_path = ":".join([f"$ORIGIN/{_TARGET}/bridges", *lib64])
    strings = b"\0" + name.encode("ascii") + b"\0" + run_path.encode("ascii") + b"\0"
    symbols_at = header + entry * programs  # 232, a multiple of 8
    hash_at = symbols_at + 24  # the one symbol every table starts with: the undefined one
    dynamic_at = hash_at + 16
    needed, hash_, strtab, symtab, strsz, syment, rpath = 1, 4, 5, 6, 10, 11, 15
    strings_at = dynamic_at + 16 * 8
    dynamic = b"".join(struct.pack("<qQ", tag, value) for tag, value in (
        (needed, 1), (rpath, 2 + len(name)), (hash_, hash_at), (strtab, strings_at), (symtab, symbols_at),
        (strsz, len(strings)), (syment, 24), (0, 0)))
    size = strings_at + len(strings)
    ident = b"\x7fELF" + bytes((2, 1, 1, 0)) + bytes(8)
    shared_object, x86_64 = 3, 62
    elf = ident + struct.pack("<HHIQQQIHHHHHH", shared_object, x86_64, 1, 0, header, 0, 0,
                              header, entry, programs, 0, 0, 0)
    load, dynamic_type, stack, read_write = 1, 2, 0x6474E551, 6
    table = b"".join(struct.pack("<IIQQQQQQ", kind, read_write, at, at, at, length, length, align)
                     for kind, at, length, align in (
                         (load, 0, size, 0x1000), (dynamic_type, dynamic_at, len(dynamic), 8),
                         (stack, 0, 0, 16)))
    return elf + table + bytes(24) + struct.pack("<4I", 1, 1, 0, 0) + dynamic + strings


def contents(version: str, native: str | None = None) -> dict[str, bytes]:
    """The Linux starter files in :data:`SUBDIR`."""

    files = {name: script(name, version, native) for name in PROGRAMS}
    files.update({name: library(name) for name in LIBRARIES})
    return files


def windows_starters(bundle, pins: dict, native: str) -> dict[str, bytes]:
    """Reuse the Windows launcher's job and argument handling at the old paths."""
    platform = pins.get("platforms", {}).get("win-x86_64", {})
    rows = [row for row in platform.get("binaries", ()) if row.get("filename") == "rw_ensbatch.exe"]
    if pins.get("release") != "v" + native or len(rows) != 1:
        raise SystemExit(f"Windows starters need the launcher pin of gpuwm-native {native}")
    names = {program + ".exe" for program in PROGRAMS}
    with zipfile.ZipFile(bundle) as archive:
        missing = names.difference(archive.namelist())
        if missing:
            raise SystemExit(f"Windows starter targets missing from the bundle: {sorted(missing)}")
        launcher = archive.read("rw_ensbatch.exe")
    if (len(launcher) != rows[0]["bytes"] or hashlib.sha256(launcher).hexdigest() != rows[0]["sha256"]
            or not launcher.startswith(b"MZ") or b"gpuwm-win-forwarder-v1" not in launcher):
        raise SystemExit("Windows starters need the pinned rw_ensbatch.exe with legacy path support")
    return {**dict.fromkeys(sorted(names), launcher), "NATIVE_VERSION": (native + "\n").encode("ascii")}
