"""Random programs of NetCDF definitions and assignments, run through netCDF4-python and through gpuwm.io.ncdata.

``python -m tests.ncdata_programs FIRST LAST`` runs a range of them; ``python -m tests.ncdata_programs FILE ...``
compares how both read existing files (structure, attributes, whole variables, random keys).
"""
from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
import time
import traceback
import warnings

import netCDF4
import numpy as np

from gpuwm.io import ncdata

def same(a, b):
    if isinstance(a, (str, bytes)) or isinstance(b, (str, bytes)):
        return type(a) == type(b) and a == b
    if (a is np.ma.masked) != (b is np.ma.masked):
        return False
    if a is np.ma.masked:
        return True
    if isinstance(a, np.ma.MaskedArray) != isinstance(b, np.ma.MaskedArray):
        return False
    a0, b0 = np.asarray(np.ma.getdata(a)), np.asarray(np.ma.getdata(b))
    if a0.dtype.newbyteorder("=") != b0.dtype.newbyteorder("=") or a0.shape != b0.shape:
        return False
    if a0.dtype.kind in "OUS":
        if not (a0 == b0).all(): return False
    elif a0.astype(a0.dtype.newbyteorder("=")).tobytes() != b0.astype(b0.dtype.newbyteorder("=")).tobytes():
        return False
    if isinstance(a, np.ma.MaskedArray):
        if not np.array_equal(np.ma.getmaskarray(a), np.ma.getmaskarray(b)): return False
        fa, fb = np.asarray(a.fill_value), np.asarray(b.fill_value)
        if a0.dtype.kind not in "OUS" and np.ma.getmaskarray(a).any() and fa.tobytes() != fb.tobytes(): return False
    return True

def attsame(a, b):
    if type(a) != type(b): return False
    if isinstance(a, np.ndarray): return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if isinstance(a, np.generic): return a.dtype == b.dtype and a.tobytes() == b.tobytes()
    return a == b

def key_for(shape, rng):
    key = []
    for n in shape:
        r = rng.random()
        if n == 0: key.append(slice(None)); continue
        if r < 0.25: key.append(rng.randrange(-n, n))
        elif r < 0.45: key.append(slice(None))
        elif r < 0.7:
            a = rng.randrange(0, n); b = rng.randrange(a, min(n, a + 200)) + 1
            key.append(slice(a, b, rng.choice([None, 1, 2, 3, 7])))
        elif r < 0.8: key.append(slice(None, None, -1) if n < 3000 else slice(min(n - 1, 500), None, -1))
        elif r < 0.9: key.append(np.array(sorted(rng.sample(range(n), min(n, rng.randrange(1, 9))))))
        elif r < 0.95: key.append(np.array([rng.random() < 0.3 for _ in range(n)]) if n < 3000 else slice(0, 5))
        else: key.append(slice(-min(n, 5), None))
    if rng.random() < 0.15 and len(key) > 1: key = key[:rng.randrange(1, len(key))]
    elif rng.random() < 0.1: key = [Ellipsis] + key[-1:]
    return tuple(key) if len(key) != 1 or rng.random() < .5 else key[0]

def compare(path, keys=6, whole_limit=400 << 20, seed=0):
    rng = random.Random(seed); bad = []; t = [0.0, 0.0]; nbytes = 0
    try:
        c = netCDF4.Dataset(path)
    except Exception as e:
        try:
            ncdata.Dataset(path); return [f"C refuses ({e}), we open"], t, 0
        except Exception as e2:
            return [], t, 0
    try:
        r = ncdata.Dataset(path)
    except Exception as e:
        return [f"OPEN: {type(e).__name__}: {e}"], t, 0
    def walk(gc, gr, where):
        nonlocal nbytes
        if gc.data_model != r.data_model if where == "/" else False: bad.append(f"data_model {gc.data_model} {gr.data_model}")
        if gc.ncattrs() != gr.ncattrs(): bad.append(f"{where} attrs {gc.ncattrs()} {gr.ncattrs()}")
        for a in gc.ncattrs():
            if a in gr.ncattrs() and not attsame(gc.getncattr(a), gr.getncattr(a)): bad.append(f"{where}@{a}: {gc.getncattr(a)!r} {gr.getncattr(a)!r}")
        if [(d, len(x), x.isunlimited()) for d, x in gc.dimensions.items()] != [(d, len(x), x.isunlimited()) for d, x in gr.dimensions.items()]:
            bad.append(f"{where} dims {[(d,len(x),x.isunlimited()) for d,x in gc.dimensions.items()]} {[(d,len(x),x.isunlimited()) for d,x in gr.dimensions.items()]}")
        if list(gc.variables) != list(gr.variables): bad.append(f"{where} vars {list(gc.variables)[:9]} {list(gr.variables)[:9]}")
        for n, vc in gc.variables.items():
            vr = gr.variables.get(n)
            if vr is None: continue
            tag = f"{where}{n}"
            if vc.dtype != vr.dtype or vc.shape != vr.shape or vc.dimensions != vr.dimensions: bad.append(f"{tag} {vc.dtype}{vc.shape}{vc.dimensions} {vr.dtype}{vr.shape}{vr.dimensions}"); continue
            if vc.ncattrs() != vr.ncattrs(): bad.append(f"{tag} attrs {vc.ncattrs()} {vr.ncattrs()}")
            for a in vc.ncattrs():
                try: x = vc.getncattr(a)
                except KeyError: continue
                if a in vr.ncattrs() and not attsame(x, vr.getncattr(a)): bad.append(f"{tag}@{a}: {x!r} {vr.getncattr(a)!r}")
            if vc.chunking() != vr.chunking(): bad.append(f"{tag} chunking {vc.chunking()} {vr.chunking()}")
            fc, fr = vc.filters(), vr.filters()
            if fc is not None and any(fc[k] != fr[k] for k in ("zlib", "shuffle", "complevel", "fletcher32")): bad.append(f"{tag} filters {fc} {fr}")
            if vc.endian() != vr.endian(): bad.append(f"{tag} endian {vc.endian()} {vr.endian()}")
            size = vc.size * (vc.dtype.itemsize if vc.dtype is not str else 16)
            todo = []
            if size <= whole_limit: todo.append(Ellipsis)
            for _ in range(keys): todo.append(key_for(vc.shape, rng))
            for auto in (True, False) if size < 50 << 20 else (True,):
                vc.set_auto_maskandscale(auto); vr.set_auto_maskandscale(auto)
                for k in todo:
                    if size > whole_limit:
                        k = tuple([0] * (vc.ndim - 1)) if vc.ndim > 1 else slice(0, 1000)
                    try:
                        t0 = time.perf_counter(); x = vc[k]; t1 = time.perf_counter(); ex = None
                    except Exception as e: x, ex, t1 = None, e, time.perf_counter()
                    try: y = vr[k]; ey = None
                    except Exception as e: y, ey = None, e
                    t2 = time.perf_counter()
                    if k is Ellipsis and auto: t[0] += t1 - t0; t[1] += t2 - t1; nbytes += size
                    if (ex is None) != (ey is None): bad.append(f"{tag}[{k}] auto={auto} C:{ex!r} R:{ey!r}")
                    elif ex is None and not same(x, y):
                        bad.append(f"{tag}[{k}] auto={auto} differ {type(x)}{np.shape(x)} {getattr(x,'dtype','')} {type(y)}{np.shape(y)} {getattr(y,'dtype','')} fv {getattr(x,'fill_value','')} {getattr(y,'fill_value','')}")
        for g in gc.groups: walk(gc.groups[g], gr.groups[g], f"{where}{g}/")
    walk(c, r, "/")
    c.close(); r.close()
    return bad, t, nbytes


OLD = ["i1", "S1", "i2", "i4", "f4", "f8"]; NEW = OLD + ["u1", "u2", "u4", "i8", "u8"]
DUMP = shutil.which("ncdump") is not None
FMT = ["NETCDF4", "NETCDF4_CLASSIC", "NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"]

def values(rng, nrng, dtype, shape):
    if dtype == "S1": return nrng.choice(np.array([b"a", b"Z", b" ", b"9"], "S1"), size=shape)
    if dtype == "str": 
        a = np.empty(shape, object)
        for i in np.ndindex(*shape): a[i] = rng.choice(["", "x", "h\u00e9llo", "long text " * 5])
        return a
    if dtype[0] == "f": x = nrng.normal(size=shape).astype(dtype)
    else:
        info = np.iinfo(dtype); x = nrng.integers(max(info.min, -1000), min(info.max, 1000), size=shape).astype(dtype)
    if rng.random() < .25: x = np.ma.masked_array(x, mask=nrng.random(size=shape) < .2)
    return x

def attval(rng, nrng, fmt):
    pool = ["text", "", "a b c", 3, 2.5, np.float32(1.5), np.int16(4), np.arange(3, dtype="i4"), np.arange(4, dtype="f4"), [1.0, 2.0], [1, 2, 3], np.int64(7), b"bytes"]
    if fmt == "NETCDF4": pool += ["\u00e5ngstr\u00f6m", ["one", "two"], np.uint8(3), np.arange(3, dtype="u4"), ["", "x"]]
    return rng.choice(pool)

def program(seed):
    """A list of steps as plain data, so that both sides do the same."""
    rng = random.Random(seed); nrng = np.random.default_rng(seed); fmt = rng.choice(FMT)
    big = rng.random() < .15
    steps = [("fmt", fmt)]
    for _ in range(rng.randrange(0, 5)): steps.append(("gatt", f"g{rng.randrange(8)}", attval(rng, nrng, fmt)))
    dims = {}
    for i in range(rng.randrange(1, 6)):
        dims[f"d{i}"] = rng.choice([1, 2, 5, 19, 33] + ([700, 1200] if big else []))
    unl = []
    if rng.random() < .7: unl.append("Time")
    if fmt == "NETCDF4" and rng.random() < .3: unl.append("Extra")
    order = list(dims) + unl; rng.shuffle(order)
    for d in order: steps.append(("dim", d, None if d in unl else dims[d]))
    types = NEW if fmt in ("NETCDF4", "NETCDF3_64BIT_DATA") else OLD
    if fmt == "NETCDF4": types = types + ["str"]
    size = {**dims, **{u: rng.randrange(0, 4) for u in unl}}
    vars_ = []
    for i in range(rng.randrange(1, 8)):
        rank = rng.randrange(0, 4); vd = [rng.choice(list(dims)) for _ in range(rank)]
        if fmt.startswith("NETCDF4"): vd = list(dict.fromkeys(vd))
        if big and len(vd) > 2: vd = vd[:2]
        if unl and rng.random() < .6: vd = [rng.choice(unl)] + [d for d in vd]
        ty = rng.choice(types); kw = {}
        name = f"v{i}"
        if rng.random() < .15: 
            c = rng.choice(order)
            if c not in [v[0] for v in vars_]: name = c; vd = [c] if rng.random() < .7 else vd
        if ty != "str":
            if rng.random() < .3: kw["fill_value"] = {"S1": b"-"}.get(ty, 99)
            elif rng.random() < .1: kw["fill_value"] = False
            if fmt.startswith("NETCDF4") and rng.random() < .6:
                kw.update(zlib=True, complevel=rng.choice([1, 4, 9]), shuffle=rng.random() < .7)
            if fmt.startswith("NETCDF4") and rng.random() < .15 and vd: kw["fletcher32"] = True
            if fmt.startswith("NETCDF4") and rng.random() < .25 and vd: kw["chunksizes"] = [min(dims.get(d, 3), rng.choice([1, 3, 10, 400])) for d in vd]
            if fmt.startswith("NETCDF4") and rng.random() < .15: kw["endian"] = rng.choice(["big", "little"])
        vars_.append((name, ty, vd)); steps.append(("var", name, ty, vd, kw))
        if kw.get("fill_value") is False:
            shape = tuple(size[d] for d in vd)
            if 0 in shape or set(vd) & set(unl): kw.pop("fill_value")  # what is never written has no defined value
            else: steps.append(("put", name, Ellipsis if not vd else tuple(slice(0, n) if d in unl else slice(None) for d, n in zip(vd, shape)), np.ma.filled(values(rng, nrng, ty, shape))))
        if ty not in ("str", "S1") and rng.random() < .15: steps.append(("vatt", name, "scale_factor", 0.5)); steps.append(("vatt", name, "add_offset", 10.0))
        for _ in range(rng.randrange(0, 3)): steps.append(("vatt", name, f"a{rng.randrange(5)}", attval(rng, nrng, fmt)))
    for name, ty, vd in rng.sample(vars_, len(vars_)):
        r = rng.random()
        shape = tuple(size[d] for d in vd)
        if r < .15: continue
        if 0 in shape: continue
        if r < .6 or not vd: steps.append(("put", name, Ellipsis if not vd else tuple(slice(0, n) if d in unl else slice(None) for d, n in zip(vd, shape)), values(rng, nrng, ty, shape)))
        elif vd[0] in unl:
            for t in rng.sample(range(shape[0]), shape[0]): steps.append(("put", name, t, values(rng, nrng, ty, shape[1:]) if len(shape) > 1 else values(rng, nrng, ty, (1,))[0]))
        else:
            k = tuple(slice(a := rng.randrange(n), rng.randrange(a, n) + 1) for n in shape)
            steps.append(("put", name, k, values(rng, nrng, ty, tuple(s.stop - s.start for s in k))))
    if rng.random() < .3: steps.append(("sync",))
    late = []
    for _ in range(rng.randrange(0, 5)):
        r = rng.random(); name, ty, vd = rng.choice(vars_); shape = tuple(size[d] for d in vd)
        if r < .2: late.append(("gatt", "late", attval(rng, nrng, fmt)))
        elif r < .35: late.append(("vatt", name, "late", attval(rng, nrng, fmt)))
        elif r < .5 and unl and vd and vd[0] in unl and 0 not in shape[1:] and ty != "str" :
            late.append(("put", name, size[vd[0]], values(rng, nrng, ty, shape[1:]) if len(shape) > 1 else values(rng, nrng, ty, (1,))[0])); size[vd[0]] += 1
        elif r < .8 and 0 not in shape: late.append(("put", name, Ellipsis if not vd else tuple(slice(0, n) if d in unl else slice(None) for d, n in zip(vd, shape)), values(rng, nrng, ty, shape)))
        elif r < .9: late.append(("var", f"n{len(late)}", rng.choice(types[:-1]), [d for d in vd if d not in unl][:2], {}))
    return steps, late

def run(lib, path, steps, late):
    fmt = steps[0][1]; ds = lib.Dataset(path, "w", format=fmt); log = []
    def do(ds, s):
        try:
            if s[0] == "gatt": ds.setncattr(s[1], s[2])
            elif s[0] == "dim": ds.createDimension(s[1], s[2])
            elif s[0] == "var": ds.createVariable(s[1], str if s[2] == "str" else s[2], tuple(s[3]), **s[4])
            elif s[0] == "vatt": ds.variables[s[1]].setncattr(s[2], s[3])
            elif s[0] == "put": ds.variables[s[1]][s[2]] = s[3]
            elif s[0] == "sync": ds.sync()
            log.append(None)
        except Exception as e: log.append(f"{type(e).__name__}: {e}")
    for s in steps[1:]: do(ds, s)
    ds.close()
    if late:
        ds = lib.Dataset(path, "a")
        for s in late: do(ds, s)
        ds.close()
    return log

def check(pa, pb):
    """Both files through netCDF4-python."""
    a, b = netCDF4.Dataset(pa), netCDF4.Dataset(pb); bad = []
    if a.data_model != b.data_model: bad.append("model")
    if sorted(a.ncattrs()) != sorted(b.ncattrs()): bad.append(f"gatts {a.ncattrs()} {b.ncattrs()}")
    for n in a.ncattrs():
        if n in b.ncattrs() and not attsame(a.getncattr(n), b.getncattr(n)): bad.append(f"@{n} {a.getncattr(n)!r} {b.getncattr(n)!r}")
    da, db = ([(n, len(d), d.isunlimited()) for n, d in x.dimensions.items()] for x in (a, b))
    if da != db: bad.append(f"dims {da} {db}")
    if list(a.variables) != list(b.variables): bad.append(f"vars {list(a.variables)} {list(b.variables)}")
    for n, v in a.variables.items():
        if n not in b.variables: continue
        w = b.variables[n]
        if (v.dtype, v.shape, v.dimensions) != (w.dtype, w.shape, w.dimensions): bad.append(f"{n} {v.dtype}{v.shape}{v.dimensions} {w.dtype}{w.shape}{w.dimensions}"); continue
        if v.ncattrs() != w.ncattrs(): bad.append(f"{n} atts {v.ncattrs()} {w.ncattrs()}")
        for k in v.ncattrs():
            if k in w.ncattrs() and not attsame(v.getncattr(k), w.getncattr(k)): bad.append(f"{n}@{k} {v.getncattr(k)!r} {w.getncattr(k)!r}")
        f, g = v.filters(), w.filters()
        if f != g: bad.append(f"{n} filters {f} {g}")
        if v.endian() != w.endian(): bad.append(f"{n} endian {v.endian()} {w.endian()}")
        if (v.chunking() == "contiguous") != (w.chunking() == "contiguous"): bad.append(f"{n} chunking {v.chunking()} {w.chunking()}")
        try:
            if not same(v[...], w[...]): bad.append(f"{n} values {v.dtype} {v.shape} {v[...]!r:.300} || {w[...]!r:.300}")
        except Exception as e: bad.append(f"{n} read {e}")
    a.close(); b.close()
    return bad


def differences(seeds, folder):
    """What differs, program by program."""
    warnings.simplefilter("ignore")
    out = []
    for seed in seeds:
        steps, late = program(seed)
        theirs, ours = f"{folder}/c-{seeds[0]}.nc", f"{folder}/r-{seeds[0]}.nc"
        try:
            log = run(netCDF4, theirs, steps, late)
        except Exception:  # noqa: BLE001 -- netCDF4 cannot finish this one: there is nothing to compare with
            continue
        bad = []
        try:
            mine = run(ncdata, ours, steps, late)
            bad += [f"step {s!r:.200}: {y}" for s, x, y in zip(steps[1:] + late, log, mine) if x is None and y]
            if not any(log):
                bad += check(theirs, ours)
            done = subprocess.run(["ncdump", ours], capture_output=True) if DUMP else None
            if done is not None and done.returncode:
                bad.append("ncdump: " + done.stderr.decode()[:200])
            bad += ["reading our file: " + x for x in compare(ours, keys=3, seed=seed)[0]]
            bad += ["reading netCDF4's file: " + x for x in compare(theirs, keys=3, seed=seed)[0]]
        except Exception:  # noqa: BLE001 -- the traceback is the finding
            bad = [traceback.format_exc()]
        out += [f"program {seed} ({steps[0][1]}): {b[:600]}" for b in bad]
    return out


if __name__ == "__main__":
    if sys.argv[1].isdigit():
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            found = differences(range(int(sys.argv[1]), int(sys.argv[2])), folder)
    else:
        found = [f"{path}: {b[:400]}" for path in sys.argv[1:] for b in compare(path)[0]]
    print("\n".join(found) or "no difference")
    sys.exit(bool(found))
