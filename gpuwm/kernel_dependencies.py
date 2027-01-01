"""Bind literal external includes; refuse dependencies requiring preprocessing.

This performs no compiler or device work. Builtin NVRTC headers are bound by
loaded compiler bytes. All matching external header candidates are hashed,
including nested literal includes, so search-order shadowing changes the key.
Macro includes and forced include options keep the ordinary compiler route.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re


def include_roots(options):
    roots = []
    options = list(map(str, options))
    for i, option in enumerate(options):
        if option in ("-I", "--include-path") and i + 1 < len(options):
            roots.append(Path(options[i + 1]))
        elif option.startswith("-I") and len(option) > 2:
            roots.append(Path(option[2:]))
        elif option.startswith("--include-path="):
            roots.append(Path(option.split("=", 1)[1]))
    return roots


#: CUDA host-library wheels that install their headers into the toolkit's shared
#: include folder (CUDA 13: site-packages/nvidia/cu13/include) beside the compiler's
#: own headers. ``pip install cupy-cuda13x[ctk]`` adds the first six; other stacks add
#: more. A device compile opens none of them unless the kernel source or a bound header
#: names one, so :func:`include_tree_dependencies` with ``source=`` leaves out the
#: unnamed ones. Matched with and without a -cu12/-cu13 suffix.
LIBRARY_HEADER_DISTRIBUTIONS = (
    "nvidia-cublas", "nvidia-cufft", "nvidia-curand", "nvidia-cusolver", "nvidia-cusparse",
    "nvidia-nvjitlink", "nvidia-cusparselt", "nvidia-npp", "nvidia-nvjpeg", "nvidia-cufile",
    "nvidia-nccl", "nvidia-cudnn", "nvidia-cutensor", "nvidia-nvshmem", "nvidia-cuda-cupti",
    "nvidia-nvfatbin", "nvidia-nvml-dev")

_LIBRARY_FILES = None


def library_header_files():
    """Resolved paths of every file the installed library wheels above own."""
    global _LIBRARY_FILES
    if _LIBRARY_FILES is None:
        from importlib import metadata
        owned = set()
        for name in LIBRARY_HEADER_DISTRIBUTIONS:
            for variant in (name, name + "-cu12", name + "-cu13"):
                try:
                    distribution = metadata.distribution(variant)
                except metadata.PackageNotFoundError:
                    continue
                for item in distribution.files or ():
                    owned.add(Path(distribution.locate_file(item)).resolve())
        _LIBRARY_FILES = frozenset(owned)
    return _LIBRARY_FILES


def include_tree_dependencies(options, snapshots, *, exclude_python_bytecode=True, source=None,
                              equal_line_ends=False):
    """Conservative binding for header macros, including CCCL dispatch.

    Python bytecode (``__pycache__``, ``.pyc``/``.pyo``) is never bound: NVRTC
    cannot include it, and an include root that is a Python package directory
    (the regional adjoint's pbl_sfclay_noah and thompson_mp families pass
    theirs) gains bytecode as the process imports, so the binding changed
    between the build and the run and every image there missed
    (header_tree_mismatch: a fresh gpuwm[gpu-cu12,torch-cu12] install compiled
    those units in the PyTorch check's first backward for 100 s, 3.0.8).
    Roots without bytecode bind the same bytes as before.

    NVRTC has no host system-header search. Bind all files in every explicit
    include root, in search order, including extensionless C++ headers. Roots
    are snapshotted once per compiler session, just like its loaded libraries;
    a new process asks every file's state and rehashes the bytes of a tree in
    which a header changed, was added or went (:mod:`gpuwm.kept_digests`).

    With ``source`` (the kernel text), bind what the compile can open rather
    than the whole folder: headers that CUDA library wheels drop into the
    shared toolkit include folder (:data:`LIBRARY_HEADER_DISTRIBUTIONS`) are
    left out unless the source or a bound header names them. THE BREAKAGE
    (2.9.12 R11, 2026-11-04): shipped startup images were built where that
    folder held only the runtime and NVRTC headers; ``pip install
    gpuwm[all-cu13]`` (cupy[ctk]) adds cuBLAS/cuFFT/cuRAND/cuSOLVER/cuSPARSE/
    nvJitLink headers there, the whole-folder hash changed, and every image
    missed (header_tree_mismatch: each module compiled on one core at the
    first forecast step). Every other file stays bound by bytes, so a changed,
    added or shadowing compiler header still misses. A header a compile can
    open is spelled in the source or a bound header, literally or in the
    macro that computes it (thrust's system headers), so the name check is a
    substring check over their bytes. In a folder with no library headers the
    result equals the whole-folder binding, so packs built there need no
    rebuild.

    With ``equal_line_ends`` every file is summed as its text reads with CR LF taken for LF. THE BREAKAGE (3.1.4):
    CuPy 14.2.0's Windows wheel holds 2012 of its 2013 headers with CR LF, the Linux wheel the same ones with LF;
    every image built over CuPy's headers was refused there (header_tree_mismatch) and a Windows install compiled
    nearly all of its kernels at the first start. A folder without CR LF has the same digest either way.
    """
    result = []
    roots = include_roots(options)
    resolved_roots = tuple(root.resolve() for root in roots)
    library = library_header_files() if source is not None else frozenset()
    library_rows = {}
    for root in roots:
        # Match the fold's complete search-root identity and memoized refusals.
        # HIP's bytecode exclusion gets its own cache entry.
        key = (resolved_roots, root.resolve())
        if exclude_python_bytecode:
            key = (key, True)
        if equal_line_ends:
            key = (key, "equal line ends")
        previous = snapshots.get(key)
        if isinstance(previous, ValueError):
            raise ValueError(str(previous)) from None
        if key not in snapshots:
            try:
                rows, escaped, states, ends = _tree_rows(root, resolved_roots, exclude_python_bytecode)
            except ValueError as error:
                snapshots[key] = ValueError(str(error))
                raise
            if equal_line_ends:
                rows, escaped = ([(name, ends.get(name, digest)) for name, digest in part] for part in (rows, escaped))
            from gpuwm.compiler_metadata import _digest
            snapshots[key] = _digest(rows + escaped)
            snapshots[("files", key)] = (root, rows, escaped, states)
        files = snapshots.get(("files", key))
        if library and files is not None:
            library_rows[len(result)] = files
        result.append(dict(tree_sha256=snapshots[key]))
    if not result:
        raise ValueError("computed header dependency has no explicit include roots")
    if library_rows:
        _leave_out_unnamed_library_headers(result, library_rows, library, source, snapshots,
                                           (resolved_roots, exclude_python_bytecode, equal_line_ends))
    return result


def _tree_rows(root, resolved_roots, exclude_python_bytecode):
    """``(rows, escaped, states, ends)`` of one include root: ``(name, sha256)`` of every file in the order of the
    spelling of its path's parts, the rows of the files its headers name outside the roots, every file's state, and
    for each of those files that holds CR LF the sum of its text with LF (:func:`_text_sum`).

    The bytes are read when a file is new, changed or gone since they were last read (:mod:`gpuwm.kept_digests`); the
    names and states are asked every time.  A refusal (ValueError) is kept like an answer."""
    import os
    from gpuwm import kept_digests

    def skip(name, folder):
        return name == "__pycache__" if folder else name.endswith((".pyc", ".pyo"))
    # By the spelling of the path's parts, as Linux orders them: a Windows path sorts without regard to case, and
    # the same headers then gave another tree digest than the packs carry.
    files = sorted(kept_digests.tree(root, skip=skip if exclude_python_bytecode else None),
                   key=lambda row: row[0].split("/"))
    states = [files, kept_digests.path_state(__file__)]
    def unmoved(outside, spelled):
        return (all(kept_digests.path_state(path) == before for path, before in outside)
                and all(os.path.realpath(path) == target for path, target in spelled))
    identity = [str(root.resolve()), [str(base) for base in resolved_roots], bool(exclude_python_bytecode)]
    known = kept_digests.get("include-tree", identity, states)
    if known is not None and unmoved(known["outside"], known["spelled"]):
        if known["refused"] is not None:
            raise ValueError(known["refused"])
        return ([(name, digest) for (name, _state), digest in zip(files, known["sha256"])],
                [tuple(row) for row in known["escaped"]], states, known["line_ends"])

    from gpuwm.io import files_ahead

    outside, spelled = {}, {}
    rows, escaped, ends, refused = [], [], {}, None
    try:
        folder, targets = f"{root}/", set()
        digests, marks = files_ahead.begin([folder + name for name, _state in files],
                                           marks=(*_OUTWARD, b"\r\n")).sums()
        for (name, _state), digest, marked in zip(files, digests, marks):
            rows.append((name, digest))
            if marked >> len(_OUTWARD):
                ends[name] = _text_sum((root / name).read_bytes(), name, digest)
            if marked & ((1 << len(_OUTWARD)) - 1):
                targets.update(_escaping_includes(root / name, (root / name).read_bytes(), resolved_roots, spelled=spelled))
        escaped = _escaped_closure(targets, root.resolve(), resolved_roots, states=outside, spelled=spelled, ends=ends)
    except ValueError as error:
        refused = str(error)
    now = sorted(kept_digests.tree(root, skip=skip if exclude_python_bytecode else None),
                 key=lambda row: row[0].split("/"))
    outside, spelled = sorted(outside.items()), sorted(spelled.items())
    if now == files and unmoved(outside, spelled):
        kept_digests.put("include-tree", identity, states,
                         dict(sha256=[digest for _, digest in rows], escaped=escaped, refused=refused, outside=outside,
                              spelled=spelled, line_ends=ends),
                         file_states=[row[1] for row in files] + [before for _, before in outside])
    if refused is not None:
        raise ValueError(refused)
    return rows, escaped, states, ends


def _text_sum(data, name, digest):
    """The SHA-256 of a header's text with CR LF read as LF; ``data`` must be the bytes ``digest`` was taken of."""
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"header changed while it was read: {name}")
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


#: How a quoted or angled name that can lead outside a folder begins.  A header with none of them names nothing
#: :func:`_escaping_includes` would find, so only the others are taken apart.
_OUTWARD = (b'"/', b'"../', b'</', b'<../')


def _escaping_includes(path, data, resolved_roots, *, beside=False, spelled=None):
    """The files that ``path``'s literal ``#include`` lines name outside the include roots.

    Those are bound by their bytes (with what they name in turn, :func:`_escaped_closure`), so a root holding
    one still serves its images.  TEMPO's headers include ``../glibc_flt64.cuh`` beside their own folder: every
    TEMPO image was refused at build time (unbound_headers) and the TEMPO driver compiled at first use, 26 s on
    the critical path of a fresh install's first forecast (3.0.8, row 7).  A macro naming a header outside the
    roots is computed and still refused, as is an angled name outside them.  ``beside``: ``path`` itself lies
    outside the roots, so its plain quoted names (resolved beside it first) are outside too.  ``spelled`` takes each
    name as it is written, with the file it led to.
    """
    escapes = []
    directives = re.findall(rb'^\s*#\s*(?:include|define)\b[^\n]*', data, re.M)
    for directive in directives:
        # Tokenize whole strings before looking for paths. NVTX's
        # Windows linker pragma contains an escaped "/EXPORT:"
        # inside a string; that is not an absolute header name.
        tokens = re.findall(rb'"((?:\\.|[^"\\\n])*)"|<([^>\n]*)>', directive)
        define = re.match(rb'\s*#\s*define\s+\w+(?:\([^)]*\))?(.*)$', directive)
        if define is not None:
            # A macro can name a header only as its whole body (``#define H "x.h"``,
            # then ``#include H``). The NVTX that PyTorch's cuda-toolkit 13.2.2
            # brings defines MSVC's ``__pragma(comment(linker, "/EXPORT:" ...))``
            # with a plain string: refused here, every image in that
            # environment was unbound and compiled at first use.
            body = re.sub(rb'/\*.*?\*/|//.*$', b'', define.group(1)).strip()
            if not re.fullmatch(rb'"(?:\\.|[^"\\\n])*"|<[^>\n]*>', body):
                continue
        for quoted, angled in tokens:
            name = quoted or angled
            if not (name.startswith((b"/", b"../")) or (beside and quoted)):
                continue
            target = (path.parent / name.decode()).resolve()
            if spelled is not None:
                spelled[str(path.parent / name.decode())] = str(target)
            if any(target.is_relative_to(base) for base in resolved_roots):
                continue
            # A computed dependency outside these roots cannot safely be
            # served from a tree snapshot. Ordinary NVRTC still handles it.
            if define is not None or not quoted:
                raise ValueError(f"header may escape include roots: {path.name}")
            escapes.append(target)
    return escapes


def _escaped_closure(targets, root, resolved_roots, *, states=None, spelled=None, ends=None):
    """Sorted rows ``(<path from root>, sha256 or "absent")`` for the escaped files and the files they include.

    Empty for a root whose headers name nothing outside the roots, so every such binding is unchanged.
    ``states`` takes the state of each file as it was before it was read, ``spelled`` what :func:`_escaping_includes`
    puts there (:mod:`gpuwm.kept_digests`), ``ends`` the sum of the text of each file that holds CR LF."""
    import os
    from gpuwm.kept_digests import path_state
    seen, pending = set(), list(targets)
    while pending:
        target = pending.pop()
        if target in seen:
            continue
        seen.add(target)
        if states is not None:
            states[str(target)] = path_state(target)
        if target.is_file():
            pending.extend(_escaping_includes(target, target.read_bytes(), resolved_roots, beside=True,
                                               spelled=spelled))
    rows = []
    for target in seen:
        data = target.read_bytes() if target.is_file() else None
        digest = "absent" if data is None else hashlib.sha256(data).hexdigest()
        rows.append((Path(os.path.relpath(target, root)).as_posix(), digest))
        if ends is not None and data is not None and b"\r\n" in data:
            ends[rows[-1][0]] = _text_sum(data, rows[-1][0], digest)
    return sorted(rows)


def _real_paths(root, rows):
    """The resolved path of every row of ``root``: a folder is resolved once, a file only where it is a link."""
    import os
    folders, real = {}, []
    for name, _digest_ in rows:
        folder, _, leaf = name.rpartition("/")
        base = folders.get(folder)
        if base is None:
            base = folders[folder] = os.path.realpath(root / folder)
        path = os.path.join(base, leaf)
        real.append(Path(os.path.realpath(path) if os.path.islink(path) else path))
    return real


def _leave_out_unnamed_library_headers(result, library_rows, library, source, snapshots, roots_key):
    """Rebind each root without the library headers nothing names (see above)."""
    from gpuwm.compiler_metadata import _digest
    resolved = snapshots.get(("resolved", roots_key))
    if resolved is None or resolved.keys() != library_rows.keys():
        resolved = {index: _real_paths(root, rows) for index, (root, rows, _e, _s) in library_rows.items()}
        snapshots[("resolved", roots_key)] = resolved
    candidates = {}
    for index, reals in resolved.items():
        for (name, _digest_), real in zip(library_rows[index][1], reals):
            if real in library:
                candidates.setdefault(name.rpartition("/")[2], set()).add(real)
    if not candidates:
        return
    names = tuple(sorted(candidates, key=len, reverse=True))
    pattern = re.compile(b"|".join(re.escape(name.encode()) for name in names))
    # Per compiler session, like the tree snapshot; its answer is kept between runs by the state of every file read.
    session = snapshots.setdefault(("library-names", roots_key, names), {})
    if "mentions" not in session:
        from gpuwm import kept_digests
        identity = [[str(root) for root, *_ in library_rows.values()], list(names)]
        states = [files_states for *_, files_states in library_rows.values()]
        known = kept_digests.get("library-names", identity, states)
        if known is not None:
            mentions = {Path(path): frozenset(found) for path, found in known["mentions"]}
            base = set(known["base"])
        else:
            mentions, base = {}, set()
            for index, (root, rows, _escaped, _states) in library_rows.items():
                for (name, digest), real in zip(rows, resolved[index]):
                    if real not in mentions:
                        data = (root / name).read_bytes()
                        if digest not in (hashlib.sha256(data).hexdigest(),
                                          hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()):
                            raise ValueError(f"header changed while it was read: {name}")
                        mentions[real] = frozenset(match.decode() for match in pattern.findall(data))
                        if real not in library:
                            base |= mentions[real]
            kept_digests.put("library-names", identity, states, dict(
                mentions=[[str(path), sorted(found)] for path, found in mentions.items() if path in library],
                base=sorted(base)), file_states=[row[1] for files, _code in states for row in files])
        session.update(mentions=mentions, base=frozenset(base))
    mentions = session["mentions"]
    # Names spelled by the source or any bound (non-library) header, then
    # every library header those names reach, to a fixed point.
    spelled = frozenset(match.decode() for match in pattern.findall(source.encode("utf-8")))
    digests = session.get(spelled)
    if digests is None:
        named = set(session["base"] | spelled)
        pending = list(named)
        while pending:
            for real in candidates.get(pending.pop(), ()):
                for name in mentions[real] - named:
                    named.add(name)
                    pending.append(name)
        digests = {}
        for index, (_root, rows, escaped, _states) in library_rows.items():
            kept = [row for row, real in zip(rows, resolved[index])
                    if real not in library or row[0].rpartition("/")[2] in named]
            digests[index] = _digest(kept + list(escaped))
        session[spelled] = digests
    for index, digest in digests.items():
        result[index] = dict(tree_sha256=digest)


_BUILTIN = frozenset({"assert.h", "ctype.h", "float.h", "limits.h", "math.h",
    "stddef.h", "stdint.h", "stdbool.h", "stdio.h", "stdlib.h", "string.h",
    "cmath", "cstddef", "cstdint", "cfloat", "climits", "cstring"})


def forced_include(options):
    return any(str(option).startswith(("--pre-include", "-include")) for option in options)


def header_dependencies(source, options=(), filename="kern.cu", *, portable=False, skipped=None):
    """Return actual header digests, or raise when their identity is unbound.

    ``skipped``: a set that collects the names no folder holds, in place of raising.  For a finished image only
    (``gpuwm.kernel_aot.Pack.select``): NVRTC stops at a header it cannot open, so a compile that made an image never
    reached that line.  An absolute or parent path still raises: the machine that built the image may have held it."""
    if forced_include(options):
        raise ValueError("forced include options require the ordinary compiler")
    roots = [Path.cwd()]
    path = Path(str(filename))
    if path.is_absolute():
        roots.insert(0, path.parent)
    options = list(map(str, options))
    for i, option in enumerate(options):
        if option in ("-I", "--include-path") and i + 1 < len(options):
            roots.append(Path(options[i + 1]))
        elif option.startswith("-I") and len(option) > 2:
            roots.append(Path(option[2:]))
        elif option.startswith("--include-path="):
            roots.append(Path(option.split("=", 1)[1]))
    found = {}
    missing = set()
    texts = []
    aliases = {"__has_include"}
    discoveries = set()
    def resolve(name, local, builtin=False):
        candidates = []
        for directory in [local, *roots]:
            candidate = directory / name
            if candidate.is_file():
                resolved = candidate.resolve()
                if resolved not in candidates:
                    candidates.append(resolved)
        if not candidates:
            if builtin and name in _BUILTIN:
                return
            if skipped is not None and not name.startswith(("/", "../")):
                skipped.add(name)
                return
            if not portable:
                raise ValueError(f"external header cannot be bound: {name}")
            # Includes inside false guards (including already inlined headers)
            # are not dependencies. Bind absence too: installing the header
            # must invalidate a previous __has_include decision.
            missing.add(name)
        for candidate in candidates:
            key = str(candidate)
            if key in found:
                continue
            if len(found) >= 4096:
                raise ValueError("header dependency limit exceeded")
            data = candidate.read_bytes()
            found[key] = hashlib.sha256(data).hexdigest()
            visit(data.decode("utf-8", "replace"), candidate.parent)

    def visit(text, local):
        text = re.sub(r"\\\r?\n", "", text)
        if 'R"' in text or '??' in text:
            raise ValueError("nonstandard directive spelling requires the ordinary compiler")
        tokens = re.compile(r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|/\*.*?\*/|//[^\n]*", re.S)
        text = tokens.sub(lambda match: " " + "\n" * match.group().count("\n")
                          if match.group().startswith(("/*", "//")) else match.group(), text)
        text = text.replace("%:", "#")
        if "__has_include" in text and not portable:
            raise ValueError("conditional header discovery requires the ordinary compiler")
        texts.append((text, local))
        for directive, operand in re.findall(r"^[^\S\n]*#[^\S\n]*(include_next|include|import)\b([^\n]*)", text, re.M):
            match = re.fullmatch(r'\s*(?:"([^"\n]+)"|<([^>\n]+)>)\s*', operand)
            if directive != "include" or match is None:
                raise ValueError(f"macro or nonliteral include requires the ordinary compiler: {directive} {operand}")
            name = match.group(1) or match.group(2)
            resolve(name, local, bool(match.group(2)))
    visit(source, roots[0])
    if portable:
        # CCCL wraps __has_include in a single-argument identity macro. Bind
        # every literal discovery, even in an inactive branch; refuse computed
        # names rather than guessing a preprocessor result.
        while True:
            before = (len(texts), len(aliases), len(discoveries))
            for text, local in list(texts):
                for alias, arg, target, value in re.findall(
                        r'^\s*#\s*define\s+(\w+)\((\w+)\)\s+(\w+)\((\w+)\)\s*$', text, re.M):
                    if target in aliases and arg == value:
                        aliases.add(alias)
                for line in text.splitlines():
                    if re.match(r'\s*#\s*define\s+(?:' + '|'.join(aliases) + r')\b', line):
                        continue
                    for operand in re.findall(r'\b(?:' + '|'.join(aliases) + r')\s*\(([^)]*)\)', line):
                        match = re.fullmatch(r'\s*(?:"([^"\n]+)"|<([^>\n]+)>)\s*', operand)
                        if match is None:
                            raise ValueError("computed header discovery requires the ordinary compiler")
                        name = match.group(1) or match.group(2)
                        discovery = (name, str(local))
                        if discovery not in discoveries:
                            discoveries.add(discovery)
                            resolve(name, local, bool(match.group(2)))
            if before == (len(texts), len(aliases), len(discoveries)):
                break
        def portable_path(path):
            for i, root in enumerate(roots):
                try:
                    return f"root{i}/" + Path(path).relative_to(root.resolve()).as_posix()
                except ValueError:
                    pass
            return path
        return ([{"path": portable_path(path), "sha256": digest} for path, digest in sorted(found.items())]
                + [{"missing": name} for name in sorted(missing)])
    return [{"path": path, "sha256": digest} for path, digest in sorted(found.items())]
