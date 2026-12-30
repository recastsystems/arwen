"""Lower the specialized, generated SFCTMP statements to column-local C++.

The generator allocates logical names in order of first use. A scratch
location can have several successive names, even of different types. Use
the names within a launch, and publish only live values at the boundaries.
The pointer table, driver slab, and public outputs keep their original ABI.
"""

from collections import Counter
import re

from gpuwm.core.ruc_sfctmp_layout import _SFCTMP_ARRAYS, _SFCTMP_OUTPUTS

_TYPES = {"float32": "real", "bool": "bool", "int32": "int"}
_OUTPUTS = set(_SFCTMP_OUTPUTS.values())
_TABLES = {"rstbl", "rgltbl", "z0tbl", "lemitbl", "tbq", "zshalf"}
_SLOT = re.compile(r"\ba(\d+)\b")
_CALL = re.compile(r"\{ (ruc_\w+)\((.*)\); \}")
_ASSIGN = re.compile(r"\ba(\d+)\[c\]\s*[-+*/]?=(?!=)")
_STOP = "ruc_sfctmp_zero_outputs(ptrs, n, c); return;"
_BARRIER = "if (failed) { " + _STOP + " }"
_END = "    alive[c] = true;"
_LOOP = "for (int k = 0; k < RUC_NZS; ++k)"
_INDEX = "[k * n + c]"


def _require(condition, where):
    if not condition:
        raise RuntimeError(f"Unexpected RUC short walk source at {where}")


def _scalars(body):
    return {i for i in map(int, _SLOT.findall(body))
            if _SFCTMP_ARRAYS[i][0] not in _TABLES and not _SFCTMP_ARRAYS[i][2]}


def _leaf(source, name, args, scalars):
    """A scalar pointer now addresses one local value. Profiles and lookup
    tables keep their strides. Require the same arg kinds at every call.
    """
    start = 'extern "C" __global__\nvoid ' + name + '('
    _require(source.count(start) == 1, name)
    old = source.split(start)[1].split("\n}")[0]
    head, body = old.split(")\n{")
    params = re.sub(r"//[^\n]*", "", head).split(",")
    _require(len(params) == len(args), name)
    inputs, outputs = set(), set()
    uses = re.sub(r"//[^\n]*", "", body)
    for k, (param, arg) in enumerate(zip(params, args)):
        if arg not in scalars:
            continue
        match = re.fullmatch(r"(const )?(real|int|bool)\* __restrict__ (\w+)", param.strip())
        _require(match, param)
        (inputs if match[1] else outputs).add(k)
        word = match[3]
        pattern = rf"(?<!\.)\b{word}\b"
        _require(not re.search(pattern + r"(?!\[column\])", uses.replace(f"(void){word};", "")), word)
        body = re.sub(pattern + r"\[column\]", word + "[0]", body)
    if name == "ruc_soil_phase_partition":
        # Only the first partition feeds the half levels into soil properties.
        # The second needs just liquid and ice at full levels. Verify below
        # that its six other profiles have no readers, including checks.
        stores = r"\b(?:tav|soilmoism|soiliqwm|soilicem|lwsat|fwsat)\[index\] = "
        body, count = re.subn(stores, r"if (update_smfrkeep) \g<0>", body)
        _require(count == 16, name)
    new = start.replace("__global__", "__device__ __forceinline__") + head + ")\n{" + body
    return source.replace(start + old, new), inputs, outputs


def _coalesce(body):
    """Join adjacent one-line statements under the same immutable mask."""
    result = []
    active = None
    for line in body.splitlines() + [""]:
        match = re.fullmatch(r"    if \((true|a\d+\[c\]|local\d+)\) \{ (.*) \}", line)
        guard = match[1] if match and match[1] != "true" else None
        if active != guard:
            if active:
                result.append("    }")
            if guard:
                result.append(f"    if ({guard}) {{")
            active = guard
        if match:
            if guard:
                _require(f"{guard} = " not in match[2], guard)
            result.append(("        " if guard else "    ") + match[2])
        else:
            result.append(line)
    return "\n".join(result)


def _checks(body):
    """Flush bits at the original barriers. A nonzero word exits, so no
    reset is necessary. Each atomicMin already has a unique destination.
    The trailing output checks set flags without clearing outputs.
    """
    bits = re.compile(r"failed = true; atomicOr\(flags \+ (\d+), 1ull << (\d+)\);")
    parts = body.split(_BARRIER)
    result = []
    needed = set()
    for i, block in enumerate(parts):
        words = sorted({int(w) for w, _ in bits.findall(block)})
        needed.update(words)
        block = bits.sub(r"bad\1 |= 1ull << \2;", block)
        _require("failed" not in block and "atomicOr" not in block, "flag reduction")
        result.append(block)
        last = i == len(parts) - 1
        if not words:
            _require(last, "empty check group")
            continue
        result.append("if (" + " | ".join(f"bad{w}" for w in words) + ") {\n")
        for w in words:
            result.append(f"        if (bad{w}) atomicOr(flags + {w}, bad{w});\n")
        if not last:
            result.append("        " + _STOP + "\n")
        result.append("    }\n")
    return "".join(f"    unsigned long long bad{w} = 0;\n" for w in sorted(needed)) + "".join(result)


def _region(body, incoming, outgoing, writes, stage):
    """Load live-ins together and publish the last definitions. The special
    exit in stage 1 stays ahead of this region, including both selections.
    """
    names = _scalars(body)
    counts = Counter(map(int, _SLOT.findall(body)))
    loads = names & incoming
    stores = names & outgoing & writes
    if stage == 1:
        # After the snow-free exit, exactly one of a218 and a219 is true.
        # These fields have one assignment in each arm and no other use.
        for i in loads & stores:
            if counts[i] == 2 and body.count(f"a{i}[c] = ") == 2:
                loads.remove(i)
    if stage == 2:
        # Leave a single trailing finite check at point of use, to avoid
        # keeping an unchanged field live across the entire soil solve.
        names -= {i for i in loads - writes if counts[i] == 1 and f"isfinite(a{i}[c])" in body}
        loads &= names
    slots = [_SFCTMP_ARRAYS[i][3] for i in stores - _OUTPUTS]
    _require(len(slots) == len(set(slots)), "overlapping live scratch")
    declarations = [f"    auto p{i} = a{i};" for i in sorted(loads)]
    for i in sorted(names):
        typ = _TYPES[_SFCTMP_ARRAYS[i][1]]
        init = f"p{i}[c]" if i in loads else "0"
        if stage == 0 and i == 73:
            init = f"limit > 216 ? {init} : 0"
        if stage == 2 and i in (435, 501):
            # The two snow-book values were produced in different arms.
            init = f"v{214 if i == 435 else 216} ? {init} : 0"
        declarations.append(f"    {typ} v{i} = {init};")

    def replace(m):
        i = int(m[1])
        if i not in names:
            return m[0]
        return f"v{i}" if m[2] else f"&v{i}"

    # Release completed outputs before the long partial-cover solve.
    cut = "    if (!a184[c]) { alive[c] = true; return; }\n"
    early, tail = [], []
    if stage == 0:
        _require(body.count(cut) == 1, "snow-free exit")
        late = set(map(int, _ASSIGN.findall(body.split(cut)[1])))
    body = re.sub(r"\ba(\d+)\b(\[c\])?", replace, body)
    for i in sorted(stores):
        guard = ""
        if stage == 0 and (192 <= i <= 211 or i == 361):
            guard = "if (v184) "
        if stage == 1 and i in (435, 501):
            guard = "if (v218) " if i == 435 else "if (v219) "
        group = early if stage == 0 and not guard and i not in late else tail
        group.append(f"    {guard}a{i}[c] = v{i};")
    if stage == 0:
        body = body.replace(cut.replace("a184[c]", "v184"),
                            "\n".join(early) + "\n    if (v184) {\n") + "    }\n"
    return "\n".join(declarations + [body] + tail)


def _profiles(body, stage, uses):
    """Read whole rows before writes. Only the adjacent mosaic expressions
    get private intermediate rows, with each intrinsic in its original loop.
    """
    # The soil solve snapshots moisture and temperature twice. Both public
    # profiles remain read-only until after the finalizer's last use.
    base = (245, 388, 734)[stage]
    for offset, original in ((4, base + 1), (5, base), (0, 128), (1, 129)):
        target = base + offset
        copy = f"{_LOOP} {{ a{target}{_INDEX} = a{original}{_INDEX}; }}"
        _require(body.count(copy) == 1, copy)
        body = re.sub(rf"\ba{target}\b", f"a{original}", body.replace(copy, ""))

    for i in sorted(set(map(int, _SLOT.findall(body)))):
        if 527 <= i <= 625 and _SFCTMP_ARRAYS[i][2]:
            access = f"a{i}{_INDEX}"
            _require(body.count(access) == uses[i], access)
            body = f"    real blend{i}[RUC_NZS];\n" + body.replace(access, f"blend{i}[k]")

    def rewrite(m):
        target, expr = m.groups()
        i = int(target[1:])
        if uses[i] == 1 and i not in _OUTPUTS:
            return ""  # dead scratch fill
        if _INDEX not in expr:
            return f"{{ auto dest = {target}; {_LOOP} dest{_INDEX} = {expr}; }}"
        return (f"{{ auto dest = {target}; real row[RUC_NZS];\n#pragma unroll\n"
                f"        {_LOOP} row[k] = {expr};\n#pragma unroll\n"
                f"        {_LOOP} dest{_INDEX} = row[k]; }}")

    pattern = re.escape(_LOOP) + r" \{ (a\d+)" + re.escape(_INDEX) + r" = ([^;]+); \}"
    return re.sub(pattern, rewrite, body)


def _driver(source):
    """The driver's finite checks have no intervening consumers."""
    def merge(m):
        name, lines = m.groups()
        admit = name == "D_ADMIT"
        words = set()

        def collect(check):
            word, bit = divmod(int(check[1]), 32)
            words.add(word)
            return f"errors{word} |= 1u << {bit};"

        lines = re.sub(r"d_flag\(flags,(\d+)\);", collect, lines.replace(" admitted=false;", ""))
        _require("d_flag" not in lines and words == ({0, 1, 2} if admit else {33, 34}), name)
        before = [f"unsigned errors{w} = 0;" for w in sorted(words)]
        after = [f"if (errors{w}) atomicOr(flags+{w},errors{w});" for w in sorted(words)]
        if admit:
            after.append("admitted = !(errors0 | errors1 | errors2);")
        return "#define " + name + " " + " \\\n".join(before + [lines] + after) + "\n"

    source, n = re.subn(r"#define (D_ADMIT|D_CHECK_OUTPUT) (.*?)\n(?=#define)", merge, source, flags=re.S)
    _require(n == 2, "driver checks")
    source = source.replace("float* d_storage = (float*)sp[0]", "float* __restrict__ d_storage = (float*)sp[0]")
    for table in ("ip", "cp", "op"):
        source = source.replace(f"long long* {table},", f"long long* __restrict__ {table},")

    # These words are fixed for the whole commit launch.
    gate = ("    for(int word=0;word<36;++word) if(flags[word]) return;\n"
            "    for(int word=0;word<swords;++word) if(sflags[word]) return;")
    _require(source.count(gate) == 1, "commit flags")
    source = source.replace(gate, """
    unsigned failed = 0;
    for(int word=0;word<36;++word) failed |= flags[word];
    unsigned long long failure = failed;
    #pragma unroll 15
    for(int word=0;word<swords;++word) failure |= sflags[word];
    if(failure) return;""")

    # Cache the prologue's scalars between the input copy and publication.
    start = source.index("void ruc_driver_prologue(")
    end = source.index("\n}", start)
    body = source[start:end]
    fields = set(re.findall(r"\bD_F\((\w+)\)", body))
    fields.update(re.findall(r"D_F\((\w+)\)=", source.split("#define D_COPY_INPUT ")[1].split("#define")[0]))
    declare = ["#undef D_F", "#define D_F(name) field_##name"]
    store = []
    for field in sorted(fields):
        declare.append(f"    float field_{field};")
        store.append(f"    d_{field}[i] = field_{field};")
    body = body.replace("    D_COPY_INPUT", "\n".join(declare) + "\n    D_COPY_INPUT")
    return (source[:start] + body + "\n" + "\n".join(store) +
            "\n#undef D_F\n#define D_F(name) d_##name[i]" + source[end:])


def _prefix(stage, index):
    marker = "    bool failed = false;\n"
    _require(stage.count(marker) == 1 and stage.endswith(_END), "stage boundaries")
    head, body = stage[:-len(_END)].split(marker)
    if index == 0:
        # A host-side input error truncates validation at limit. Preserve the
        # original prefix in that cold case, before touching any scalar.
        gate = "    if (true) { if (limit <= 166) { " + _STOP + " } }\n"
        _require(body.count(gate) == 1, "input checks")
        early, rest = body.split(gate)
        head += ("    if (limit <= 166) {\n" + marker + early + "    " + _STOP + "\n    }\n")
        body = "".join(line for line in early.splitlines(True) if "if (limit <=" not in line) + rest
        _require(body.count("if (limit <=") == 1 and "if (limit <= 216)" in body, "ilnb check")
    if index == 1:
        _require("    if (!a184[c]) {\n" in head, "snow-free gate")
        _require("a524[c] = a147[c];\n        a525[c] = a181[c];" in head, "snow-free selections")
        body = body.replace("a184[c]", "true")
    return head, body


def _last_stage(body, incoming):
    # a220, a223 and a225 all require !a184. Keep the two sets of
    # live-ins disjoint and perform the same final checks in either arm.
    split = "    }\n    a715[c] = 0;"
    first = "    if (a184[c]) {\n"
    end = f"    {_LOOP} {{ if (!isfinite(a128{_INDEX}))"
    _require(first in body and body.count(split) == 1 and end in body, "stage 2 arms")
    blends, rest = body.split(first, 1)
    snow, bare = rest.split(split)
    bare, checks = bare.rsplit(end, 1)

    def arm(code):
        dirty = set(map(int, _ASSIGN.findall(code)))
        return _region(_checks(code + end + checks), incoming, _OUTPUTS, dirty, 2)

    return (first + arm(blends + snow.replace("a184[c]", "true")) +
            "\n    } else {\n" + arm("    a715[c] = 0;" + bare) + "\n    }")


def short_walk(source):
    """Apply only after snow specialization and private-scalar allocation."""
    zero = "__device__ __forceinline__ void ruc_sfctmp_zero_outputs(const unsigned long long* ptrs,"
    _require(source.count(zero) == 1, "zero outputs")
    # One cold copy per kernel instead of one per possible check failure.
    cold = zero.replace("__forceinline__", "__noinline__").replace("* ptrs", "* __restrict__ ptrs")
    source = source.replace(zero, cold)
    stages = []
    for i in range(3):
        start = f"void ruc_sfctmp_stage{i}("
        _require(source.count(start) == 1, start)
        stages.append(source.split(start)[1].split("\n}")[0])
    # The two arm optimizations depend on these being complements for
    # every live column. Refuse a changed generator before using that fact.
    for mask in ("a218[c] = (a184[c] && local217)", "local217 = !(local183)",
                 "a219[c] = (a184[c] && local183)", "a220[c] = !(a184[c])",
                 "local221 = !(a184[c])", "a223[c] = (local221 && local222)",
                 "local224 = !(a184[c])", "a225[c] = (local224 && local183)"):
        _require(stages[0].count(mask) == 1, mask)
    uses = Counter(map(int, _SLOT.findall("".join(stages))))
    parts = [_prefix(stage, i) for i, stage in enumerate(stages)]
    names = [_scalars(body) for _, body in parts]
    incoming = {i for i, (binding, *_) in enumerate(_SFCTMP_ARRAYS) if binding}
    leaves = {}
    for i, (head, body) in enumerate(parts):
        scalars = {f"a{j}" for j in names[i]}
        changed = set(map(int, _ASSIGN.findall(body))) & names[i]
        # Reject shifted indexing or a new place where a scalar pointer
        # escapes. The leaf calls below are the only bare pointer uses.
        direct = _CALL.sub("", body)
        for match in _SLOT.finditer(direct):
            if match[0] in scalars:
                _require(direct.startswith("[c]", match.end()), match[0])
        calls = _CALL.findall(body)
        _require(len(calls) == 11, f"stage {i} leaf calls")
        for name, actual in calls:
            args = actual.split(", ")
            if name not in leaves:
                source, inputs, outputs = _leaf(source, name, args, scalars)
                leaves[name] = inputs, outputs
            inputs, outputs = leaves[name]
            _require(inputs | outputs == {k for k, a in enumerate(args) if a in scalars}, name)
            changed.update(int(args[k][1:]) for k in outputs)
            if name == "ruc_soil_phase_partition" and args[8] == "0":
                _require(all(uses[int(a[1:])] == 1 for a in args[-7:-1]), "half levels")
        _require(names[i] <= incoming | changed, "uninitialized scalar")
        body = _profiles(_coalesce(body), i, uses)
        if i == 2:
            body = _last_stage(body, incoming)
        else:
            outgoing = _OUTPUTS.union(*names[i + 1:])
            body = _region(_checks(body), incoming, outgoing, changed, i)
        source = source.replace(stages[i], head + body + "\n" + _END)
        incoming.update(changed)
    return _driver(source)
