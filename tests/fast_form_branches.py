"""Which branches of the fast forms the column tests take, counted on the card, and the receipt that says so.

A test that compares two forms proves only the branches its inputs take.  THE BREAKAGE THIS PREVENTS (21 Dec 2026): the
fused MYNN plume kernel left out what WRF does with a dry plume, and its test passed because no column of it grew one.

``tests/data/fast_form_branches.json`` holds, for each file with kernel text of a fast form, the digest of its conditions and
every side of a condition no column took, with the reason.  ``test_every_fast_form_is_proven.py`` holds the two together: a
fast form with a new branch needs a new receipt, and a side nothing takes needs a reason or a column.  On a card::

    python tests/fast_form_branches.py                    # runs the column tests, prints what is new, writes the receipt
    python tests/fast_form_branches.py --from A.json B.json    # writes it from outcomes counted before
    python tests/fast_form_branches.py --only FILE ... --from A.json B.json    # rerun only the named forms

Every ``if``, ``while``, ``for`` and ``?:`` of a unit is wrapped in a function that stores a byte for each outcome.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
PACKAGE = TESTS.parent / "gpuwm"
RECEIPT = TESTS / "data" / "fast_form_branches.json"
CUDA = re.compile(r"__device__|__global__|__forceinline__")

#: Functions of the math libraries: their other sides are infinities, not-a-numbers and arguments the schemes do not have.
LIBRARY = re.compile(r"^(g64_|gfkx?_|glibc|mynn_glibc|(exp|log)(_inline)?$|pow$|top12$|checkint|zeroinfnan|specialcase|__ieee|scalbn|"
                     r".*_(expf?|powf?|logf?|log10f?|log1pf?|log2f?|cbrtf?|sinf?|cosf?|tanhf?|atanf?|atan2f?|hypot|tgamma|lgamma)$)")

DECL = ("\n__device__ unsigned char __cov_buf[%d];\n"
        "__device__ __forceinline__ bool __cov(int n, bool c){ __cov_buf[2*n+(c?1:0)]=1; return c; }\n")
KEEP = []          # (label, sites, module)


def blank(src):
    """src with comments, strings and preprocessor lines blanked, same length."""
    out = list(src); i = 0; n = len(src)
    def wipe(a, b):
        for q in range(a, b):
            if out[q] != "\n":
                out[q] = " "
    line_start = True
    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i); j = n if j < 0 else j; wipe(i, j); i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2); j = n if j < 0 else j + 2; wipe(i, j); i = j
        elif c in "\"'" and not (c == "'" and i and src[i-1].isalnum()):
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            wipe(i, j + 1); i = j + 1
        elif c == "#" and src[src.rfind("\n", 0, i) + 1:i].strip() == "":
            j = i
            while True:
                e = src.find("\n", j); e = n if e < 0 else e
                if e < n and src[e-1] == "\\":
                    j = e + 1; continue
                break
            wipe(i, e); i = e
        else:
            i += 1
    return "".join(out)


def match_paren(t, i):
    d = 0
    for j in range(i, len(t)):
        if t[j] == "(":
            d += 1
        elif t[j] == ")":
            d -= 1
            if d == 0:
                return j
    raise ValueError("unbalanced")


def ternary_start(t, q):
    """Start of the condition of the ``?`` at q."""
    d = 0; j = q - 1
    while j >= 0:
        c = t[j]
        if c in ")]":
            d += 1
        elif c in "([":
            if d == 0:
                return j + 1
            d -= 1
        elif d == 0:
            if c in ";{},?:" and not (c == ":" and (t[j-1] == ":" or t[j+1] == ":")):
                return j + 1
            if c == "=" and t[j-1] not in "=<>!+-*/|&^" and t[j+1] != "=":
                return j + 1
            if c == "=" and t[j-1] in "+-*/|&^" and t[j+1] != "=":
                return j + 1
            if t[j:j+6] == "return" and not (t[j-1].isalnum() or t[j-1] == "_") and not (t[j+6].isalnum() or t[j+6] == "_"):
                return j + 6
        j -= 1
    return 0


def functions(t):
    """[(start, end, name)] of every function body of blanked text, members of a struct, class or namespace included."""
    out = []; stack = []; head = 0; start = None
    for m in re.finditer(r"[{};]", t):
        c = m.group(0); opaque = bool(stack) and stack[-1] != "scope"
        if c == "{":
            h = t[head:m.start()]
            if opaque:
                stack.append("body"); continue
            bare = h.strip()
            if re.search(r"extern\s*$", bare) or (re.search(r"\b(struct|class|union|namespace)\b", h) and not bare.endswith(")") and "=" not in h):
                stack.append("scope"); head = m.end(); continue
            stack.append("body"); start = (m.start(), head)
        elif c == "}":
            if not stack:
                head = m.end(); continue
            kind = stack.pop()
            if kind == "body" and (not stack or stack[-1] == "scope"):
                at, hd = start; h = t[hd:at]
                g = re.findall(r"([A-Za-z_]\w*)\s*\(", re.sub(r"__launch_bounds__\s*\([^)]*\)", " ", h))
                g = [x for x in g if x not in ("__attribute__", "__align__", "if", "for", "while", "decltype", "bool", "sizeof")
                     and not x.isupper()]           # a macro's name in capitals is no function's
                if h.rstrip().endswith((")", "const")) and g and "constexpr" not in h and "__host__" not in h:
                    out.append((at, m.start(), g[0]))
                head = m.end()
            elif not opaque or kind == "scope":
                head = m.end()
        elif not opaque:
            head = m.end()
    return out


def instrument(src):
    t = blank(src); fns = functions(t); sites = []; ins = []
    def inside(p):
        for a, b, n in fns:
            if a < p < b:
                return n
        return None
    def add(a, b, kind, p):
        fn = inside(p)
        if fn is None:
            return
        n = len(sites)
        sites.append([fn, src.count("\n", 0, p) + 1, kind, " ".join(src[a:b].split())[:110]])
        ins.append((a, 0, f" __cov({n},static_cast<bool>(")); ins.append((b, 1, "))"))
    for m in re.finditer(r"\b(if|while)\s*\(", t):
        a = m.end() - 1; b = match_paren(t, a); cond = t[a+1:b]
        if ";" in cond or re.match(r"\s*(const\s+)?(auto|int|float|double|real|bool)\s+\w+\s*=", cond):
            continue
        add(a + 1, b, m.group(1), m.start())
    for m in re.finditer(r"\bfor\s*\(", t):
        a = m.end() - 1; b = match_paren(t, a); s1 = None; d = 0; semis = []
        for j in range(a + 1, b):
            if t[j] in "([{":
                d += 1
            elif t[j] in ")]}":
                d -= 1
            elif t[j] == ";" and d == 0:
                semis.append(j)
        if len(semis) == 2 and t[semis[0]+1:semis[1]].strip():
            add(semis[0] + 1, semis[1], "for", m.start())
    for m in re.finditer(r"\?", t):
        q = m.start(); a = ternary_start(t, q)
        if t[:a].rstrip().endswith("[") and re.fullmatch(r"\s*[A-Z]+\s*", t[a:q]):
            continue                                # the size of an array by a template's constant: no branch, and no call may stand there
        if t[a:q].strip():
            add(a, q, "?:", q)
    # function entries
    for a, b, n in fns:
        sites.append([n, 0, "fn", "entered"]); ins.append((a + 1, 0, f" __cov({len(sites)-1},true); ")); ins.append((a + 1, 1, ""))
    if not sites:
        return src, sites
    # the innermost wrap first at equal positions: closers before openers, wider openers first
    text = []; last = 0
    opens = {}; closes = {}
    for i in range(0, len(ins), 2):
        a, b = ins[i][0], ins[i+1][0]
        opens.setdefault(a, []).append((b, ins[i][2])); closes.setdefault(b, []).append((a, ins[i+1][2]))
    for p in sorted(set(opens) | set(closes)):
        text.append(src[last:p]); last = p
        for a, s in sorted(closes.get(p, []), reverse=True):
            text.append(s)
        for b, s in sorted(opens.get(p, []), reverse=True):
            text.append(s)
    text.append(src[last:]); body = "".join(text)
    # after the last leading #include/#define block is hard to find in composed text: put the declaration first
    return DECL % (2 * len(sites) + 2) + body, sites


INC = re.compile(r"^[ \t]*#[ \t]*include[^\n]*$", re.M)


QUOTED = re.compile(r'^[ \t]*#[ \t]*include[ \t]+"([^"]+)"[ \t]*$', re.M)


def expanded(src, options):
    """src with each quoted include an ``-I`` folder holds put in its place, once (every such header is ``#pragma once``)."""
    opts = [str(o) for o in options]
    dirs = [o[2:] or opts[n + 1] for n, o in enumerate(opts) if o.startswith("-I")]
    seen = set()

    def one(m):
        for d in dirs:
            p = os.path.join(d, m.group(1))
            if os.path.exists(p):
                if os.path.realpath(p) in seen:
                    return ""
                seen.add(os.path.realpath(p))
                return QUOTED.sub(one, open(p, encoding="utf-8").read())
        return m.group(0)
    return QUOTED.sub(one, src)


def preprocessed(src, options):
    """src with its own conditionals settled and macros expanded, so that every site is text this build holds."""
    import subprocess
    defs, opts = [], list(options)
    for n, o in enumerate(opts):
        if o == "-D":
            defs.append("-D" + opts[n + 1])
        elif o.startswith("-D"):
            defs.append(o)
    r = subprocess.run(["cpp", "-P", "-undef", "-nostdinc", "-D__cplusplus=201703L", "-D__CUDACC__=1", "-D__CUDACC_RTC__=1", "-D__NVCC__=1",
                        "-D__CUDA_ARCH__=890", *defs, "-x", "c++", "-"], input=INC.sub(lambda m: "GPUCOV_INCLUDE " + m.group(0).split("include", 1)[1].strip(), src), capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("cpp: " + r.stderr[-300:])
    # an include stays where the source's own conditionals leave it
    return re.sub(r"(?m)^\s*GPUCOV_INCLUDE\s+(\S+).*$", r"#include \1", r.stdout)


# The ordinary and sparse modules share entry names. Label their distinct
# launch layouts before OR-ing any counters. The compiler can rewrite
# literals or prefix math helpers after nssl2_fast has generated the source.
_NSSL_UNITS = (
    ("nssl2_fused_gs", 1, "if (raw_qc <= 0.0f && raw_qr <="),
    ("nssl2_prepare_ice", 1, "target[idx] = primary_ice_target(qv[idx]"),
    ("nssl2_nucond_scatter", 1, "out_qvolh[idx] = qvolh[idx] / rho;"),
    ("nssl2_scatter_radii", 1, "re_cloud[idx] = cloud_radius *"),
    ("nssl2_driver_support", 4, "const int col = blockIdx.x * 4 + threadIdx.x;"),
    ("nssl2_registry_fall", 8, "const int col = blockIdx.x * 8 + threadIdx.x;"),
    ("nssl2_driver_support", 1, "__syncthreads_or(level < nz && state[species * n + level * ncol + col] > floor)"),
)


_SHIN_FILE = "core/kernels/fast/shinhong_480.cu.diff"
_SHIN_TAG = "[shinhong_480:storm] "


def nssl_tag(text):
    # Do not combine identically named ordinary and resident functions.
    if "void sh8_sweep(" in text and "shinhong480_column" in text:
        return _SHIN_TAG
    if "void nssl2_nucond_storm(" in text:
        return "[nssl2_storm:1] "
    if "nssl2_" in text:
        for unit, width, marker in _NSSL_UNITS:
            if marker in text:
                return f"[{unit}:{width}] "
    return ""


def own_store(root):
    """Stop unless every store used by this count is beside its site lists."""
    beside = Path(root).resolve().parent
    stores = ["CUPY_CACHE_DIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH"]
    if os.environ.get("GPUWM_KERNEL_CACHE"):  # overrides the retained-image store under XDG_CACHE_HOME
        stores.append("GPUWM_KERNEL_CACHE")
    for name in stores:
        if not os.environ.get(name) or Path(os.environ[name]).expanduser().resolve().parent != beside:
            raise SystemExit(f"counted kernels need a store of their own: set {name} to a new folder in {beside}")


def counted_cache(compile_cached):
    """Distinguish the request before CuPy keys it. The counter goes in only after that lookup."""
    @functools.wraps(compile_cached)
    def compile_counted(source, options=(), *args, **kwargs):
        return compile_cached(source, (*options, "-DGPUWM_BRANCH_COUNTER_FINGERPRINT=1"), *args, **kwargs)
    return compile_counted


def install(root):
    """Instrument every unit compiled in this process; ``root`` keeps the site lists by image hash."""
    own_store(root)
    import hashlib
    import cupy
    from cupy.cuda import compiler, function
    os.makedirs(root, exist_ok=True)
    os.environ["GPUWM_AOT"] = "off"             # a ready-made image of the release's packs has no counter
    compiler._compile_with_cache_cuda = counted_cache(compiler._compile_with_cache_cuda)
    raw = compiler._compile_using_nvrtc_no_warning
    real = function.Module
    sha = lambda image: hashlib.sha256(image.encode() if isinstance(image, str) else bytes(image)).hexdigest()

    def patched(source, options=(), *a, **k):
        text = source.decode() if isinstance(source, bytes) else source
        if "__cov_buf" in text or "__global__" not in text or "template <typename T>\n__global__" in text:
            return raw(source, options, *a, **k)
        label = nssl_tag(text) + "+".join(re.findall(r'__global__[^(;]*?(\w+)\s*\(', blank(text))[:400])
        try:
            new, sites = instrument(preprocessed(expanded(text, options), options))
            out = raw(new, options, *a, **k)
        except Exception as e:
            with open(os.path.join(root, "failed.txt"), "a") as f:
                f.write(json.dumps({"kernels": label[:200], "why": str(e)[-900:]}) + "\n")
            print("gpucov: not instrumented:", label[:120], str(e)[-300:].replace("\n", " "), flush=True)
            return raw(source, options, *a, **k)
        image = out[0] if isinstance(out, tuple) else out
        defines = [str(o) for o in options if str(o).startswith("-D") and "FINGERPRINT" not in str(o)]
        label += " {" + " ".join(defines) + "}" if defines else ""
        json.dump({"kernels": label, "options": [str(o) for o in options], "sites": sites}, open(os.path.join(root, sha(image) + ".json"), "w"))
        return out
    compiler._compile_using_nvrtc_no_warning = patched

    class Module(real):
        def load(self, image):
            super().load(image)
            try:
                p = os.path.join(root, sha(image) + ".json")
                if os.path.exists(p):
                    KEEP.append((json.load(open(p)), self))
            except Exception as e:
                print("gpucov:", e)
    function.Module = Module
    cupy.cuda.function.Module = Module


def collect(path):
    """Merge this process's outcomes into ``path``: {first kernels: {"fn|kind|cond#n": [false seen, true seen]}}."""
    import cupy as cp
    prev = json.load(open(path)) if os.path.exists(path) else {}
    for meta, mod in KEEP:
        sites = meta["sites"]
        try:
            g = mod.get_global_var("__cov_buf")
            b = cp.ndarray((2 * len(sites) + 2,), dtype=cp.uint8, memptr=cp.cuda.MemoryPointer(cp.cuda.UnownedMemory(int(g), 2 * len(sites) + 2, None), 0)).get()
        except Exception as e:
            print("gpucov: not read:", meta["kernels"][:80], str(e)[:200], flush=True)
            prev.setdefault("errors", {})[meta["kernels"][:80]] = str(e)[:200]; continue
        p = prev.setdefault(meta["kernels"], {}); count = {}
        for n, (fn, line, kind, cond) in enumerate(sites):
            base = f"{fn}|{kind}|{cond}"; count[base] = count.get(base, 0) + 1; key = f"{base}#{count[base]}"
            q = p.get(key, [0, 0]); p[key] = [q[0] | int(b[2*n]), q[1] | int(b[2*n+1])]
    json.dump(prev, open(path, "w"), indent=0)




if os.environ.get("GPUWM_BRANCHES_ROOT") and __name__ != "__main__":        # as a pytest plugin, and in a test's own child
    import atexit
    install(os.environ["GPUWM_BRANCHES_ROOT"])
    atexit.register(lambda: collect(os.environ["GPUWM_BRANCHES_OUT"]))


def pytest_sessionfinish(session, exitstatus):
    if os.environ.get("GPUWM_BRANCHES_ROOT"):
        collect(os.environ["GPUWM_BRANCHES_OUT"])


# -- the receipt ---------------------------------------------------------------------------------------------------------
_NSSL_FILE = "core/nssl2_fast.py"


def _nssl_sources():
    """Build fast text in isolation even in a strict or WRF-exact CPU test."""
    import subprocess

    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUWM_")}
    env.update(GPUWM_NUMERICS="fast", GPUWM_FAST_DEFAULTS="1",
               GPUWM_NO_LOCAL_GPU="1", CUDA_VISIBLE_DEVICES="-1")
    script = ("import json, os, runpy, sys; sys.path.insert(0, os.getcwd()); "
              "print(json.dumps(list(runpy.run_path(sys.argv[1])['_nssl_raw_sources']())))")
    return json.loads(subprocess.check_output([sys.executable, "-I", "-B", "-c", script, str(Path(__file__).resolve())],
                                              env=env, cwd=PACKAGE.parent))


def _nssl_raw_sources():
    """Compare each generated module with its original, at matching macro settings."""
    from gpuwm.core import nssl2_fast, kernels

    for unit, width, _ in _NSSL_UNITS:
        if unit == "nssl2_prepare_ice":
            old = kernels.module_source_int_defines("nssl2_prepare", (("NSSL2_INLINE_EXNER", 1),))
        elif unit == "nssl2_nucond_scatter":
            old = kernels.module_source_int_defines("nssl2_nucond", (("NSSL2_GRAUPEL_INTERCEPT", 1),))
        else:
            old = kernels.module_source("nssl2_fused_gs" if unit == "nssl2_fused_gs" else "nssl2_driver_support")
        new = nssl2_fast._source(unit, width)
        tag = f"[{unit}:{width}] "
        if nssl_tag(old) or nssl_tag(new) != tag:
            raise ValueError(f"unrecognized NSSL specialization {tag}")
        yield tag, old, new


def _nssl_digest():
    """Pin the actual generated edits, including .cuh insertions and repeated sites.

    CPU validation needs no C++ preprocessor. The generated edits also
    retain the tails of long guards abbreviated in the counter labels.
    """
    from difflib import SequenceMatcher

    changes = []
    for tag, old, new in _nssl_sources():
        a, b = old.splitlines(), new.splitlines()
        for op, i, j, u, v in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op != "equal":
                changes.append((tag, a[i:j], b[u:v]))
    return hashlib.sha256(repr(changes).encode()).hexdigest()[:16]


def _nssl_sites(src):
    """Keep collect()'s occurrence numbers even where a guard repeats."""
    from collections import Counter, defaultdict

    src = preprocessed(src, ())
    bodies = {fn: src[a:b] for a, b, fn in functions(blank(src))}
    rows, seen = defaultdict(list), Counter()
    for fn, line, kind, cond in instrument(src)[1]:
        base = f"{fn}|{kind}|{cond}"
        seen[base] += 1
        rows[fn].append((line, base, f"{base}#{seen[base]}"))
    return bodies, {fn: sorted(row) for fn, row in rows.items()}


def _nssl_open_sides(counted):
    """Count new guards in their own image, never in the plain image of the same name."""
    return _generated_open_sides(counted, _nssl_sources())


def _generated_open_sides(counted, sources):
    """Check entry into each changed function and each new guard in its own compiled image."""
    from difflib import SequenceMatcher

    total, missing = 0, set()
    for tag, old, new in sources:
        images = [row for label, row in counted.items() if label.startswith(tag)]
        if not images:
            raise ValueError(f"missing counters for {tag}")
        previous, before = _nssl_sites(old)
        generated, after = _nssl_sites(new)
        for fn, now in after.items():
            if generated[fn] == previous.get(fn):
                continue
            entry = f"{fn}|fn|entered#1"
            if not any(row.get(entry, (0, 0))[1] for row in images):
                raise ValueError(f"no call to generated {tag}{fn}")
            # A new duplicate can sit between two inherited copies of the
            # same condition. Align in source order, then use its own key.
            edits = SequenceMatcher(None, [s[1] for s in before.get(fn, ())],
                                    [s[1] for s in now], autojunk=False)
            for op, _, _, i, j in edits.get_opcodes():
                if op == "equal":
                    continue
                for _, _, key in now[i:j]:
                    if not any(key in row for row in images):
                        raise ValueError(f"missing counter {tag}{key}")
                    _, kind, condition = key.split("|", 2)
                    if kind == "fn":
                        continue
                    total += 2
                    for side, label in enumerate(("false", "true")):
                        if not any(row.get(key, (0, 0))[side] for row in images):
                            missing.add(f"{tag}{fn}: {condition}: never {label}")
    return total, sorted(missing)


def _shin_sources():
    # Two files supply the workspace, fills and solver. The production
    # launcher applies the resident diff to the assembled module, never
    # to shinhong_480.cu alone. Keep it out of FAST_DIFF_UNITS.
    from gpuwm.core import kernels, shinhong_storm
    return [(_SHIN_TAG, kernels.module_source("shinhong_480"), shinhong_storm.source())]


def texts(name):
    """The kernel text ``name`` (a file from gpuwm/) adds, and the functions of it that are the form's own."""
    import ast
    path = PACKAGE / name
    source = path.read_text(encoding="utf-8")
    if path.suffix == ".py":
        source = "\n".join(node.value for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Constant)
                           and isinstance(node.value, str) and CUDA.search(node.value) and "{" in node.value)
        return source, {fn for _, _, fn in functions(blank(source))}
    if path.suffix != ".diff":
        return source, {fn for _, _, fn in functions(blank(source))}
    if name == _SHIN_FILE:
        _, base, laid = _shin_sources()[0]
        def bodies(text):
            t = blank(text)
            return {fn: " ".join(t[a:b].split()) for a, b, fn in functions(t)}
        old = bodies(base)
        return laid, {fn for fn, body in bodies(laid).items() if old.get(fn) != body}
    from gpuwm.core.regional_speed import apply_fast_diff
    base = (PACKAGE / "core/kernels" / path.name[:-len(".diff")]).read_text(encoding="utf-8")
    laid = apply_fast_diff(path.name[:-len(".diff")], base)
    bodies = lambda text: {fn: " ".join(blank(text)[a:b].split()) for a, b, fn in functions(blank(text))}
    old, new = bodies(base), bodies(laid)
    own = {fn for fn in new if old.get(fn) != new[fn]}
    return source, own or set(new)              # a diff of macros alone changes every function


def digest(name):
    """Of the conditions in the form's own functions: a new or changed branch needs a count, while a changed number is
    what the column tests judge."""
    if name == _NSSL_FILE:
        return _nssl_digest()
    source, own = texts(name)
    if name == _SHIN_FILE:
        # Pin every changed body including removed fills and repeated guards.
        t = blank(source)
        bodies = [(fn, " ".join(t[a:b].split())) for a, b, fn in functions(t) if fn in own]
        return hashlib.sha256(repr(bodies).encode()).hexdigest()[:16]
    if name.endswith(".diff"):
        from gpuwm.core.regional_speed import apply_fast_diff
        unit = Path(name).name[:-len(".diff")]
        source = apply_fast_diff(unit, (PACKAGE / "core/kernels" / unit).read_text(encoding="utf-8"))
    sites = {(fn, kind, " ".join(condition.split())) for fn, _, kind, condition in instrument(source)[1] if fn in own}
    return hashlib.sha256(repr(sorted(sites)).encode()).hexdigest()[:16]


def open_sides(name, counted):
    """``(number of condition sides, those no column took)`` of the form in the file ``name``."""
    if name == _NSSL_FILE:
        return _nssl_open_sides(counted)
    if name == _SHIN_FILE:
        return _generated_open_sides(counted, _shin_sources())
    own, sides = texts(name)[1], {}
    for unit, outcomes in counted.items():
        if unit == "errors":
            continue
        for key, (no, yes) in outcomes.items():
            fn, kind, _ = key.split("|", 2)
            if fn in own and not LIBRARY.match(fn):
                seen = sides.setdefault(key, [0, 0])
                seen[0] |= no
                seen[1] |= yes
    entered = {key.split("|")[0] for key, seen in sides.items() if key.split("|")[1] == "fn" and seen[1]}
    total, missing = 0, {f"{fn}: never called" for fn in own - entered if not LIBRARY.match(fn)}
    for key, (no, yes) in sides.items():
        fn, kind, condition = key.split("|", 2)
        if kind == "fn" or fn not in entered:
            continue
        total += 2
        if no or yes:       # one never asked lies under a side that is listed here, or below a variant's early return
            missing |= {f"{fn}: {condition}: never {side}" for side, seen in (("false", no), ("true", yes)) if not seen}
    return total, sorted(missing)


def held():
    """The files of the table's forms that run unasked and bring kernel text of their own (the converter's is other units')."""
    from fast_forms import FORMS
    return [name for form in FORMS.values() if form.runs != "asked" for name in form.holds
            if "." in name and name != "fp32_source.py" and (name == _NSSL_FILE or texts(name)[1])]


#: Sides no column can take whatever it holds, by file, function and condition: a reason written once for all of a kind.
WHY = [
    (r"/rrtmgp_rte_default[.]cu[.]diff$", r"rrtmgp_sw_2stream_pair|rrtmgp_fused_sw_pair",
     r"^[(]mu0_(lay|top) > 0[.]0f[)]#[1-4]: never false$|^lit_sfc#[12]: never false$|^mu0_lay <= 0[.]0f#1: never true$",
     "the driver supplies a positive solar cosine in daylight and 1 in inactive columns, broadcast over levels"),
    (r"/rrtmgp_rte_default[.]cu[.]diff$", r"rrf_compute_flavor_weight", r"^[(]g0 == 0[)]#1: never true$",
     "the v1.9 LW and SW tables have no zero in the first flavor gas slot"),
    (r"/rrtmgp_rte_default[.]cu[.]diff$", r"rrtmgp_fused_(lw|sw)_pair", r"^[(]im == 0[)]#1: never true$",
     "the v1.9 tables give a minimum gas index of 1 in both the lower and upper minor gas maps"),
    (r"/rrtmgp_rte_default[.]cu[.]diff$", r"rrtmgp_fused_(lw|sw)_pair", r"^b < nband#[12]: never false$",
     "the published tables have 16 LW and 14 SW bands, exactly the respective indexing widths"),
    (r"/mynn_pbl[.]cu[.]diff$", r"mynn_condensation_default_columns", r"^q1k >= -2[.]5f#1: never false$",
     "the preceding fmaxf clips q1k at -2.5 over water and at -2.0 over land"),
    (r"/mynn_pbl[.]cu[.]diff$", r"mynn_expm1f", r"^never called$",
     "its only caller mynn_tanhf returns tanhf immediately in the MYNN_FAST_MATH build"),
    (r"nssl2_fast", r"\[nssl2_nucond_scatter:1\] nssl2_nucond_default",
     r"^cloud_mass > qxmin && nc > cxmin#1: never true$",
     "The dry NUCOND return requires cloud and input_cloud_number both zero before the first radius calculation."),
    (r"core/scalar_pack[.]py$", r"scalar_pack_sweep", r"^nz > begin[+]1#1: never false$",
     "validate_run_config requires nz >= 4. An unmasked sweep begins at 0, an empty mask returns and any first "
     "occupied level is <= nz - 1, so max(first - 3, 0) leaves at least four levels"),
    (r"core/arwen_plus_rk3_slow[.]py$", r"arwen_plus_slow_pgf_buoy_cor", r"^has_msf#[12]: never false$",
     "slow_applies routes domains without map factors to separate launches"),
    (r"core/arwen_plus_rk3_slow[.]py$", r"arwen_plus_slow_pgf_buoy_cor", r"^do_coriolis#[12]: never false$",
     "slow_applies requires has_msf, which sets rotational in DomainState.set_map_coriolis even with zero f and e"),
    (r"core/arwen_plus_rk3_slow[.]py$", r"arwen_plus_slow_pgf_buoy_cor", r"^k > nz#1: never true$",
     "k is blockIdx.z and launch_slow_forcing_fused launches exactly nz + 1 planes, including the top face"),
    (r"core/rk_stage_fused[.]py$", r"stage_b", r"^i == (0|nx)#1: never true$",
     "boundary_x is fixed to 1 and the mapped U rotation only enters for 0 < i < nx, excluding periodic wrap"),
    (r"core/rk_stage_fused[.]py$", r"stage_b", r"^j == (0|ny)#1: never true$",
     "boundary_y is fixed to 1 and the mapped V rotation only enters for 0 < j < ny, excluding periodic wrap"),
    (r"core/rk_stage_fused_dry[.]py$", r"dry_stage_(uv|thw)", r"^has_msf#\d+: never false$",
     "refuses turns away a domain without map factors; the flag is no constant because the compiler contracts across a branch "
     "that it can fold away"),
    (r"core/rk_stage_fused_dry[.]py$", r"dry_stage_thw", r"^has_hdiab#1: never false$",
     "refuses asks for a cloud scheme with ice, so there is always a latent heating rate"),
    (r"", r".*", r"(i|j|k|idx|id|col|tid)(\[\w+\])? >= n\w*( \|\| (i|j|k|idx|id|col|tid) >= n\w*)*#\d+: never true$",
     "the launch grid ends with the array here, so no thread falls outside it"),
    (r"arwen_plus_mixing", r"arwen_plus_diff6_mass_batch4|ap_d6_\w+", r"", "no code calls apply_diff6_rows_batched"),
    (r"/rrtmgp_mcica[.]cu[.]diff$", r"rrtmgp_mcica_maxran_bits", r"^g < ngpt#1: never false$",
     "the block is launched with one thread for each g-point"),
    (r"/rrtmgp_mcica[.]cu[.]diff$", r"rrtmgp_mcica_maxran_bits", r"^[(]r3 > 1u [|][|] s3 == 0u[)].*#1: never false$",
     "a residue of 0 or 1 comes once in several hundred million draws; the walk behind it steps the same two states one by one"),
    (r"ruc_fused_sfctmp", r"RucHeatOwn|give|row|ruc_heat_\w+", r"^never called$",
     "compiled only when GPUWM_RUC_HEAT_BOOKS=1 asks for it: test_ruc_heat_books.py runs it on the processor"),
    (r"ruc_fused_sfctmp", r"ruc_hydraulic_spp", r"^never called$",
     "compiled only for an ensemble member with a soil pattern: test_ruc_spp_gpu.py holds it against the array step"),
    (r"fast_sbm_condense[.]cuh$", r"fsbm_condense_slowly", r"^F[.]hail#[1-5]: never false$",
     "the flags of the scheme always have hail on (fast_sbm_contract.corrected_flags)"),
    (r"scalar_pack[.]cu$", r"scalar_pack_(apply|scale)", r"^0 && active#[12]: never true$",
     "a constant of the third-order build; the fifth-order build takes the other side"),
    (r"scalar_pack[.]cu$", r"scalar_pack_(apply|scale)", r"^long_steps && active#[12]: never true$",
     "asked at run time by the WENO fluxes alone, and those are launched with 0: they sum no whole cells"),
    (r"fast_sbm_transport[.]cu$", r"level", r"^3 == 5 && .*#1: never true$",
     "a constant of the third-order build; the fifth-order build takes the other side"),
    (r"fast_sbm_transport[.]cu$", r"next", r"^qq(0|a) <= .*#1: never true$",
     "a condition of the function of the same name in fast_sbm_condense.cuh; the one here has none"),
]


def why(name, side):
    fn, _, rest = side.partition(": ")
    return next((reason for file, function, condition, reason in WHY
                 if re.search(file, name) and re.fullmatch(function, fn) and re.search(condition, rest)), "")


def written(counted, before, only=None):
    """The receipt of ``counted``, with the reasons ``before`` gave for the sides that are still open, or :data:`WHY`."""
    out = {}
    files = held()
    if only is not None and (not only or only - set(files) or set(before) - set(files)):
        raise ValueError("unknown, empty or retired fast form in a selective replay")
    for name in files:
        if only is not None and name not in only:
            # Never carry a prior count forward across a changed condition.
            if before.get(name, {}).get("conditions") != digest(name):
                raise ValueError(f"{name} also requires new measurements")
            out[name] = before[name]
            continue
        total, missing = open_sides(name, counted)
        if only is not None and not total:
            raise ValueError(f"{name} has no counted branch outcomes")
        reasons = before.get(name, {}).get("open", {})
        out[name] = {"conditions": digest(name), "sides": total, "open": {side: reasons.get(side) or why(name, side) for side in missing}}
    return out


def main(argv):
    import subprocess
    import tempfile
    from fast_forms import FORMS
    counted = {}
    only = None
    if argv[:1] == ["--only"]:
        pos = argv.index("--from")
        only, argv = set(argv[1:pos]), argv[pos:]
    if argv[:1] == ["--from"]:
        for path in argv[1:]:
            for unit, outcomes in json.loads(Path(path).read_text()).items():
                if only is not None and unit == "errors" and outcomes:
                    raise ValueError(f"{path}: failed to read CUDA branch counters")
                known = counted.setdefault(unit, {})
                for key, value in outcomes.items():
                    if unit != "errors":
                        no, yes = known.get(key, (0, 0))
                        known[key] = [no | value[0], yes | value[1]]
    else:
        files = sorted({where.split("::")[0] for form in FORMS.values() for kind, where in form.proof if form.runs != "asked"})
        with tempfile.TemporaryDirectory() as folder:       # its caches too: a kernel compiled without the counter has none
            out = Path(folder, "outcomes.json")
            env = {**os.environ, "GPUWM_BRANCHES_ROOT": folder + "/sites", "GPUWM_BRANCHES_OUT": str(out),
                   "CUPY_CACHE_DIR": folder + "/cupy", "XDG_CACHE_HOME": folder + "/cache", "CUDA_CACHE_PATH": folder + "/driver",
                   "GPUWM_KERNEL_CACHE": folder + "/kernels",
                   "GPUWM_KERNEL_IMAGES_FETCH": "0", "PYTHONPATH": f"{TESTS}{os.pathsep}{TESTS.parent}"}
            for file in files:
                print(file, flush=True)
                subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=line", "-p", "fast_form_branches", str(TESTS / file)],
                               env=env, cwd=TESTS.parent, check=False)
            counted = json.loads(out.read_text())
    before = json.loads(RECEIPT.read_text()) if RECEIPT.exists() else {}
    receipt = written(counted, before, only)
    RECEIPT.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    for name, row in receipt.items():
        new = [side for side, reason in row["open"].items() if not reason]
        print(f"{name}: {row['sides']} sides, {len(row['open'])} open, {len(new)} without a reason")
        for side in new:
            print("   ", side)
    print(f"written: {RECEIPT}.  A side without a reason needs a column that takes it, or the reason why none can.")


if __name__ == "__main__":
    sys.path[:0] = [str(TESTS), str(TESTS.parent)]
    main(sys.argv[1:])
