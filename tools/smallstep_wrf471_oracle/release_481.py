"""The acoustic mass, omega and heat update of WRF v4.8.1 on this oracle's own real states.

    python tools/smallstep_wrf471_oracle/release_481.py WRF_SOURCE BUILD_DIRECTORY OUTPUT.npz

Builds v4.8.1's unchanged module_small_step_em.F as build.py builds v4.7.1's and runs its advance_mu_t on a specified
domain whose relaxation rows pull the column mass (mu_relax_tend, the release's new argument) and whose outermost row
has a boundary tendency (mu_tend).  The kept words are what the routine takes and writes.  They must differ from the
v4.7.1 way of giving the pull, in mu_tend, in omega and heat and in nothing else.
"""
from pathlib import Path
import argparse
import json

import numpy as np

import build as oracle
from gpuwm.verify.smallstep_horizontal_oracle import _pack_args, make_horizontal_state
from gpuwm.verify.smallstep_oracle import WRFOracle, load_cases

COMMIT = "e209f84a1a811424990a8f2f373a0b77c0d35f0d"
PIN = {
    "dyn_em/module_small_step_em.F": "e75f672441fcaaf559352da711ab17738e482ec270059bbed980b2fff0918cd2",
    "share/module_model_constants.F": "5b80377fecdc18a5f0ad38d3b6c15cfc86ad5d76701adbbbb08a08698d0f7062",
}
CASES = {"real_evolved": True, "steep_terrain": True, "map_extremes": True, "real_initial": False}    # with map factors?
INPUTS = "u_pp v_pp u v mup mub2d mu_pp thp th_pp native_ft c1h c2h fnm fnp dnw rdnw msft msfu msfv".split()
RELAX_ZONE = 3          # of the 7 rows of these states: the outermost row, two relaxed ones and a free one in the middle


def pulls(shape):
    """(the pull of the relaxed rows, the boundary tendency of the outermost row) in Pa/s, of the size a 3 km run has."""
    ny, nx = shape
    j, i = np.mgrid[:ny, :nx]
    depth = np.minimum(np.minimum(i, nx - 1 - i), np.minimum(j, ny - 1 - j))
    wave = np.float32(0.4) * np.cos(np.float32(1.3) * i + np.float32(0.7) * j).astype(np.float32)
    relaxed = (depth >= 1) & (depth < RELAX_ZONE)
    return np.where(relaxed, wave, np.float32(0)), np.where(depth == 0, np.float32(0.05) + wave, np.float32(0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wrf_source", type=Path)
    p.add_argument("build", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    oracle.PIN = PIN      # build.py's own bytes are pinned by the kept oracle, which names v4.7.1 in its receipt
    oracle.build(a.wrf_source.resolve(), a.build.resolve())
    receipt = a.build / "build-receipt.json"
    receipt.write_text(json.dumps(json.loads(receipt.read_text()) | dict(wrf_version="4.8.1", wrf_commit=COMMIT), indent=2) + "\n")
    kept, moved = {}, 0
    for name, raw, meta in load_cases():
        if name not in CASES:
            continue
        data, cfg = make_horizontal_state(raw, meta, boundary="specified", map_factors=CASES[name])
        wrf = WRFOracle(a.build / "libsmallstep_oracle.so", cfg.nx, cfg.ny, cfg.nz)
        relax, ring = pulls((cfg.ny, cfg.nx))
        _, mass = _pack_args(wrf, data, cfg)
        # calc_mu_uv's own order of the four terms (module_big_step_utilities_em.F), which _pack_args sums in pairs.
        mu, mub = np.pad(data["mup"], 1, mode="edge"), np.pad(data["mub2d"], 1, mode="edge")
        half = np.float32(0.5)
        mass["muu"][...] = wrf.array(half * (mu[1:-1, 1:] + mu[1:-1, :-1] + mub[1:-1, 1:] + mub[1:-1, :-1]))
        mass["muv"][...] = wrf.array(half * (mu[1:, 1:-1] + mu[:-1, 1:-1] + mub[1:, 1:-1] + mub[:-1, 1:-1]))
        nothing = wrf.array(np.zeros((cfg.ny, cfg.nx), dtype=np.float32))
        # The omega of the step's own winds, which the routine subtracts at its end.
        own = {k: v.copy(order="F") if isinstance(v, np.ndarray) else v for k, v in mass.items()}
        for key in ("u", "v", "mu", "ww", "t", "t_1", "ft", "mu_tend"):
            own[key].fill(0)
        wrf.call("advance_mu_t", **own, mu_relax_tend=nothing)
        mass["ww_1"][...] = own["ww"]
        mass["t"][...] = wrf.array(data["th_pp"])

        def run(mu_tend, mu_relax_tend):
            args = {k: v.copy(order="F") if isinstance(v, np.ndarray) else v for k, v in mass.items()}
            args["mu_tend"][...] = wrf.array(mu_tend)
            wrf.call("advance_mu_t", **args, mu_relax_tend=wrf.array(mu_relax_tend))
            if not np.array_equal(args["ww_1"].view("u4"), mass["ww_1"].view("u4")):
                raise SystemExit(f"{name}: WRF changed the omega it subtracts")
            like = dict(mu_pp="mu", mudf="mudf", ww_pp="ww", th_pp="t")
            shapes = dict(mu_pp=data["mu_pp"], mudf=data["mu_pp"], ww_pp=data["ww_pp"], th_pp=data["th_pp"])
            return {key: wrf.extract(args[field], shapes[key].shape) for key, field in like.items()}

        later, before = run(ring, relax), run(ring + relax, np.zeros_like(relax))
        differ = {key for key in later if not np.array_equal(later[key].view("u4"), before[key].view("u4"))}
        if differ != {"ww_pp", "th_pp"}:
            raise SystemExit(f"{name}: v4.8.1 moves {sorted(differ)}, not omega and heat alone")
        moved += int((later["ww_pp"].view("u4") != before["ww_pp"].view("u4")).sum())
        kept.update({f"{name}__{key}": data[key] for key in INPUTS})
        kept.update({f"{name}__ww_ref": wrf.extract(own["ww"], data["ww_pp"].shape), f"{name}__relax": relax,
                     f"{name}__ring": ring, f"{name}__spacing": np.float32([cfg.dx, cfg.dy, 0.25]),
                     f"{name}__own_mass": wrf.extract(own["mudf"], (cfg.ny, cfg.nx))})
        kept.update({f"{name}__wrf_{key}": value for key, value in later.items()})
    np.savez_compressed(a.output, **kept)
    print(f"{len(CASES)} states, {moved} words of omega move with the release")


if __name__ == "__main__":
    main()
