"""The card stage of ``receiver = "wsr88d"`` in the simulated radar.

``rw_simradar`` reads the history, lays out each radar's scan and starts this
module once per request (``python -m gpuwm.radar_receiver``).  Each line on
standard input names one site's ``plan.json``; the arrays it lists are raw
little-endian FP32 planes the native has written.  This module hands them to
``gpuwm/core/kernels/radar_receiver.cu`` and writes the Level II codes the
kernel returns.  It computes no field value itself.

Memory: a scan is split into 1, 2, 4 ... 32 azimuth sectors until one sector's
part of the domain fits the card's free memory, less a reserve for whatever else
runs there.  Rays do not depend on one another, so the split changes no gate.
"""
from __future__ import annotations

import argparse
import json
from math import gamma
from pathlib import Path
import sys

import numpy as np

REPLY = "RADAR-RECEIVER "
SECTORS = (1, 2, 4, 8, 16, 32)
#: Levels uploaded at a time.
SLAB = 8
#: Bytes a cell keeps on the card: three float4 and the height.
CELL_BYTES = 52
HORIZON_STEP = 0.5

#: density, shape, fixed intercept, assumed number, fall speed a, b, largest:
#: ``species_parameters`` of the shared S-band operator (wrf_radar_physics.rs),
#: in the order cloud water, rain, cloud ice, snow, graupel, hail.
SPECIES = (
    (1000.0, 2.0, 1.0e16, 1.0e8, 0.01, 2.0, 0.1),
    (1000.0, 0.0, 8.0e6, 0.0, 3.78, 0.67, 10.5),
    (917.0, 1.0, 1.0e13, 0.0, 0.6, 0.25, 2.5),
    (100.0, 0.0, 2.0e7, 0.0, 0.8, 0.2, 3.0),
    (400.0, 0.0, 4.0e6, 0.0, 1.4, 0.45, 9.0),
    (900.0, 0.0, 4.0e4, 0.0, 3.0, 0.5, 25.0),
)


def species_constants() -> np.ndarray:
    """``[6, 12]`` FP32 rows for the kernel: the table and its gamma factors."""
    rows = []
    for density, mu, n0, number, a, b, top in SPECIES:
        rows.append((density, mu, n0, number, a, b, top, gamma(mu + 1), gamma(mu + 4), gamma(mu + 7),
                     gamma(mu + 7 + b) / gamma(mu + 7), gamma(mu + 7 + 2 * b) / gamma(mu + 7)))
    return np.asarray(rows, dtype=np.float32)


def sector_box(cp, azimuth, distance, centre, half, reach, margin):
    """``(j0, j1, i0, i1)`` of the cells one sector's beams can touch, or None."""
    away = cp.abs((azimuth - centre + 180.0) % 360.0 - 180.0)
    near = (distance <= reach) & ((away <= half + 3.0) | (distance <= 10_000.0 + 4.0 * margin))
    rows, cols = cp.flatnonzero(near.any(axis=1)), cp.flatnonzero(near.any(axis=0))
    if rows.size == 0:
        return None
    ny, nx = near.shape
    j0, j1 = max(int(rows[0]) - 2, 0), min(int(rows[-1]) + 3, ny)
    i0, i1 = max(int(cols[0]) - 2, 0), min(int(cols[-1]) + 3, nx)
    return (j0, j1, i0, i1) if j1 - j0 >= 2 and i1 - i0 >= 2 else None


def box_bytes(box, nz, cuts, share):
    """Card bytes one sector needs at its largest."""
    if box is None:
        return 0
    cells = (box[1] - box[0]) * (box[3] - box[2])
    polar = max(cut["gates"] * (cut["rays"] // share + 2) for cut in cuts)
    return cells * (nz * CELL_BYTES + SLAB * 26 * 4 + 6 * 4) + polar * 48 + 720 * 1840 * 4


def free_bytes(cp):
    pool = cp.get_default_memory_pool()
    free, total = cp.cuda.Device().mem_info
    # A forecast on the same card may still grow into free memory.
    reserve = max(total // 12, 1 << 30)
    return free + pool.free_bytes() - reserve


def choose_sectors(cp, azimuth, distance, plan, margin, budget):
    nz = plan["shape"][0]
    need = 0
    for count in SECTORS:
        half = 180.0 / count
        boxes = [sector_box(cp, azimuth, distance, (s + 0.5) * 2 * half, half, plan["reach_m"] + margin, margin)
                 for s in range(count)]
        need = max(box_bytes(box, nz, plan["cuts"], count) for box in boxes)
        if need <= budget:
            return count, boxes, need
    raise MemoryError(
        f"radar_receiver_card_memory: this domain needs {need / 2**30:.1f} GiB of free card memory for one "
        f"{360 // SECTORS[-1]}-degree sector and {max(budget, 0) / 2**30:.1f} GiB is free after the reserve; "
        "run gpuwm simulated-radar on the history when the card is free")


def launch(kernel, items, args, block=128):
    kernel(((int(items) + block - 1) // block,), (block,), args)


def scan_site(plan, *, limit_bytes=None, kernel=None, cp=None):
    """One radar's volume; writes ``plan["output"]`` and returns the run's facts."""
    if cp is None:
        import cupy as cp
    if kernel is None:
        from gpuwm.core.kernels import get_kernel

        def kernel(name):
            return get_kernel("radar_receiver", "radar_receiver_" + name)
    f32, i32 = np.float32, np.int32
    nz, ny, nx = plan["shape"]
    scene, site = Path(plan["scene"]), Path(plan["site"])

    def plane(folder, name, shape):
        return np.memmap(folder / name, dtype="<f4", mode="r", shape=shape)

    host2d = {name: plane(site, name, (ny, nx)) for name in ("east", "north", "cos_turn", "sin_turn")}
    host2d["terrain"] = plane(scene, "terrain", (ny, nx))
    names = ["temperature", "density", "u", "v", "w"]
    host3d = {name: plane(scene, name, (nz, ny, nx)) for name in ("height", *names)}
    own = plane(scene, "reflectivity", (nz, ny, nx)) if plan["model_reflectivity"] else None
    species = [[plane(scene, f"s{kind}_{part}", (nz, ny, nx)) if held else None
                for part, held in enumerate(row)] for kind, row in enumerate(plan["species"])]
    east, north = cp.asarray(np.ascontiguousarray(host2d["east"])), cp.asarray(np.ascontiguousarray(host2d["north"]))
    distance = cp.hypot(east, north)
    azimuth = cp.degrees(cp.arctan2(east, north)) % 360.0
    margin = float(plan["terrain_skip_m"])
    budget = free_bytes(cp)
    if limit_bytes is not None:
        budget = min(budget, int(limit_bytes))
    count, boxes, need = choose_sectors(cp, azimuth, distance, plan, margin, budget)
    del east, north, distance, azimuth

    constants = cp.asarray(species_constants())
    penalty = f32(0.01 if plan["assumption_heavy"] else 0.0)
    cuts = plan["cuts"]
    out = []
    for cut in cuts:
        rays, gr, gv = cut["rays"], cut["reflectivity_gates"], cut["velocity_gates"]
        # 0 is "no data": a sector without a model cell stays so.
        out.append({"ref": np.zeros((rays, gr), "u1"), "zdr": np.zeros((rays, gr), "u1"),
                    "rho": np.zeros((rays, gr), "u1"), "phi": np.zeros((rays, gr), "<u2"),
                    "vel": np.zeros((rays, gv), "u1"), "sw": np.zeros((rays, gv), "u1")})
    null = np.uint64(0)
    for sector, box in enumerate(boxes):
        if box is None:
            continue
        j0, j1, i0, i1 = box
        by, bx = j1 - j0, i1 - i0
        n2d = by * bx

        def put(array):
            return cp.asarray(np.ascontiguousarray(array[..., j0:j1, i0:i1]))

        e, n, cg, sg, terrain = (put(host2d[k]) for k in ("east", "north", "cos_turn", "sin_turn", "terrain"))
        shift = list(plan["fit"])
        shift[0] -= i0
        shift[6] -= j0
        fit = cp.asarray(shift, dtype=cp.float32)
        z = cp.empty((nz, by, bx), cp.float32)
        a, b, c = (cp.empty((nz, by, bx, 4), cp.float32) for _ in range(3))
        for k0 in range(0, nz, SLAB):
            k1 = min(k0 + SLAB, nz)
            z[k0:k1] = put(host3d["height"][k0:k1])
            inputs = [put(host3d[name][k0:k1]) for name in names]
            held = [null if array is None else put(array[k0:k1]) for array in (own, *(a for row in species for a in row))]
            launch(kernel("intrinsic"), n2d * (k1 - k0),
                   (*inputs, cg, sg, *held, constants, a[k0:k1], b[k0:k1], c[k0:k1], penalty, i32(n2d), i32(k1 - k0)))
            cp.cuda.get_current_stream().synchronize()
            del inputs, held

        # Azimuths of the horizon table: this sector's and a few each side.
        turn = int(round(360.0 / HORIZON_STEP))
        width = turn // count
        haz0, hnaz = (0, turn) if count == 1 else (sector * width - 8, width + 16)
        hnr = max(cut["gates"] for cut in cuts) + 16
        horizon = cp.empty((hnaz, hnr), cp.float32)
        launch(kernel("horizon"), hnaz,
               (e, n, terrain, fit, horizon, i32(bx), i32(by), i32(haz0), i32(hnaz), i32(hnr), f32(HORIZON_STEP),
                f32(plan["gate_m"]), f32(plan["terrain_skip_m"]), f32(plan["antenna_m"])))

        for index, (cut, codes) in enumerate(zip(cuts, out)):
            rays, ng = cut["rays"], cut["gates"]
            r0, r1 = sector * rays // count, (sector + 1) * rays // count
            naz = r1 - r0
            step = 360.0 / rays
            angles = cp.asarray((np.arange(r0, r1) + 0.5) * step, dtype=cp.float32)
            quad = cp.asarray(cut["quadrature"], dtype=cp.float32)
            p, m = cp.empty((naz, ng, 4), cp.float32), cp.empty((naz, ng, 4), cp.float32)
            d = cp.empty((naz, ng, 2), cp.float32)
            launch(kernel("sample"), naz * ng,
                   (e, n, fit, z, a, b, c, horizon, angles, quad, p, m, d, i32(bx), i32(by), i32(nz), i32(naz), i32(ng),
                    i32(haz0), i32(hnaz), i32(hnr), f32(HORIZON_STEP), f32(plan["first_gate_m"]), f32(plan["gate_m"]),
                    f32(cut["elevation_deg"]), f32(plan["antenna_m"])))
            launch(kernel("propagate"), naz,
                   (p, m, i32(naz), i32(ng), f32(plan["gate_m"] / 1000.0), f32(plan["first_gate_m"] / 1000.0),
                    f32(plan["system_phase_deg"])))
            gr, gv = cut["reflectivity_gates"], cut["velocity_gates"]
            has = {"ref": gr, "zdr": gr, "phi": gr, "rho": gr, "vel": gv, "sw": gv}
            made = {name: cp.empty((naz, ng), codes[name].dtype) if gates else null for name, gates in has.items()}
            launch(kernel("detect"), naz * ng,
                   (p, d, *(made[name] for name in ("ref", "zdr", "phi", "rho", "vel", "sw")), i32(naz), i32(ng), i32(r0),
                    i32(gr), i32(gv), i32(cut["trip_gates"]), i32(cut["sz2"]), f32(plan["first_gate_m"]),
                    f32(plan["gate_m"]), f32(plan["wavelength_m"]), f32(plan["noise_dbz_1km"]),
                    f32(plan["turbulence_m_s"]), f32(cut["surveillance_prt_s"]), f32(cut["surveillance_pulses"]),
                    f32(cut["doppler_prt_s"]), f32(cut["doppler_pulses"]), i32(cut["reflectivity_from_doppler"]),
                    f32(plan["snr_db"]), f32(plan["velocity_snr_db"]), f32(plan["overlay_db"]),
                    np.uint32((plan["seed"] + 7919 * index) & 0xFFFFFFFF)))
            for name, gates in has.items():
                if gates:
                    codes[name][r0:r1] = cp.asnumpy(made[name][:, :gates])
            del p, m, d, made, angles, quad
        del e, n, cg, sg, terrain, z, a, b, c, horizon, fit
    with open(plan["output"], "wb") as stream:
        for cut, codes in zip(cuts, out):
            for name in (("ref", "zdr", "rho", "phi") if cut["reflectivity_gates"] else ()) + (
                    ("vel", "sw") if cut["velocity_gates"] else ()):
                stream.write(codes[name].tobytes())
    return {"sectors": count, "sector_bytes": int(need)}


def roomiest_card(cp):
    """The visible card with the most free memory: with several, the one a forecast leaves idle."""
    count = cp.cuda.runtime.getDeviceCount()
    if count == 1:
        return cp.cuda.Device(0)
    return cp.cuda.Device(max(range(count), key=lambda k: (cp.cuda.Device(k).mem_info[0], -k)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gpuwm.radar_receiver", description=__doc__.splitlines()[0])
    parser.add_argument("--card-limit-mib", type=int, default=None,
                        help="use at most this much card memory (default: what is free, less a reserve)")
    args = parser.parse_args(argv)
    limit = None if args.card_limit_mib is None else args.card_limit_mib << 20
    for line in sys.stdin:
        path = line.strip()
        if not path:
            continue
        try:
            import cupy as cp
            with roomiest_card(cp):
                pool = cp.get_default_memory_pool()
                if limit is not None:
                    pool.set_limit(size=limit)
                reply = scan_site(json.loads(Path(path).read_text(encoding="utf-8")), limit_bytes=limit)
                reply["peak_pool_bytes"] = int(pool.total_bytes())
                pool.free_all_blocks()
        except Exception as error:  # noqa: BLE001 - the native reports it as this volume's failure
            reply = {"error": f"radar card stage: {type(error).__name__}: {error}"}
        print(REPLY + json.dumps(reply), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
