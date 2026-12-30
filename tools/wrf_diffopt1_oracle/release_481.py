"""The coordinate-surface fluxes of WRF v4.8.1 on this oracle's own cases.

    python tools/wrf_diffopt1_oracle/release_481.py WRF_SOURCE BUILD_DIRECTORY OUTPUT.npz

Builds v4.8.1's unchanged horizontal_diffusion and horizontal_diffusion_3dmp as build.py builds v4.7.1's, runs the forty
horizontal cases of fixtures.py through them and keeps the words of the eight cases of the south-north wind, the ones the
release changes (module_big_step_utilities_em.F:2854-2855).  The other thirty-two must be v4.7.1's kept words.
"""
from pathlib import Path
import argparse
import tempfile

import numpy as np

from build import ROUTINES
import build_common
from tools.wrf_diffusion_oracle import build_common as shared

COMMIT = "e209f84a1a811424990a8f2f373a0b77c0d35f0d"
PINS = {
    "module_diffusion_em.F": "9b67188623d0f7c45edf4e3a3c57d297bd32c0b92e17804cc226e628a0fce6a4",
    "module_big_step_utilities_em.F": "838f735699db2f6b2a5e8f61873c29da52a2742dcdede8cd7523261c6f8a28de",
    "module_model_constants.F": "5b80377fecdc18a5f0ad38d3b6c15cfc86ad5d76701adbbbb08a08698d0f7062",
}
KEPT = Path(__file__).resolve().parents[2] / "tests/data/wrf471_diff_opt1/wrf471.npz"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wrf_source", type=Path)
    p.add_argument("build", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    shared.SOURCE_PINS.update(PINS)
    shared.WRF_COMMIT = COMMIT
    library = build_common.build(
        a.wrf_source / "dyn_em/module_diffusion_em.F", a.wrf_source / "share/module_model_constants.F",
        Path(__file__).with_name("wrapper.F90"), a.build, ROUTINES,
        extra_sources={a.wrf_source / "dyn_em/module_big_step_utilities_em.F":
                       ["horizontal_diffusion", "horizontal_diffusion_3dmp"]})
    import fixtures
    with tempfile.TemporaryDirectory() as scratch:
        fixtures.build(library, Path(scratch))
        with np.load(Path(scratch) / "wrf471.npz") as new, np.load(KEPT) as kept:
            horizontal = [key for key in kept.files if key.startswith("h")]
            moved = [key for key in horizontal if not np.array_equal(new[key].view("u4"), kept[key].view("u4"))]
            want = {key: new[key] for key in horizontal if key.endswith("_2_0_expected")}
    if sorted(moved) != sorted(want) or len(want) != 8:
        raise SystemExit(f"v4.8.1 moves {sorted(moved)}, not the south-north wind's eight cases alone")
    np.savez_compressed(a.output, **want)
    print(f"{len(horizontal)} arrays read, the {len(want)} of the south-north wind move")


if __name__ == "__main__":
    main()
