"""A program whose #include lines are all switched off is kept on disk; one that reads a header is not.

Grell-Freitas was compiled again at every start (141 to 281 s, NVRTC 13.4.92 and 12.9.86): five
#include lines for the processor's compiler kept it out of the store, though the card's compiler skips them.
"""
import re

import pytest

from gpuwm import nvrtc_ptx_cache as cache

OPTIONS = ("-std=c++17", "--ftz=false")
UNIT = 'extern "C" __global__ void unit(float *a) { a[0] += 1.0f; }\n'
HOST_ONLY = "#ifdef FOR_THE_PROCESSOR\n#include <cmath>\n#endif\n"
SKIPPED_BY_THE_CARD = [
    HOST_ONLY,
    "#if !defined(__CUDACC_RTC__)\n#include <stdint.h>\n#endif\n",
    "#ifndef __CUDACC_RTC__\n#include <stdint.h>\n#else\n#define N 1\n#endif\n",
    "#define CARD\n#if defined(CARD)\n#else\n#include \"host.h\"\n#endif\n",
    "#if 0\n#include HEADER\n#endif\n",
    "// a phys/*.F that opens nothing\n" + HOST_ONLY + "// */\n",
    "const char *a = \"/*\";\n" + HOST_ONLY + "const char *b = \"*/\";\n",
    "#define TEXT \"an ERROR\"\n" + HOST_ONLY,
    "#if \\\n 0\n%: include <host.h>\n#endif\n",
]
READ_BY_THE_CARD = [
    "#include <external.h>\n",
    "#ifndef FOR_THE_PROCESSOR\n#include <external.h>\n#endif\n",
    "#define FOR_THE_PROCESSOR\n" + HOST_ONLY,
    HOST_ONLY + "#include <external.h>\n",
    "#ifdef __CUDACC_RTC__\n#include <external.h>\n#endif\n",
    "#if __CUDA_ARCH__ >= 1000\n#include <external.h>\n#endif\n",
    # The text these two stand in was kept before, header or not: the /* hid the line.
    "// a phys/*.F that opens nothing\n#include <external.h>\n// */\n",
    "const char *a = \"/*\";\n#include <external.h>\nconst char *b = \"*/\";\n",
]
#: Switched off as well, but only a reader of the whole text could tell: not kept, as before.
IN_DOUBT = [
    "#if __has_include(<external.h>)\n#include <external.h>\n#endif\n",
    "#if __LINE__ > 5\n#include <external.h>\n#endif\n",
    "#if __COUNTER__\n#include <external.h>\n#endif\n",
    "#pragma push_macro(\"FOR_THE_PROCESSOR\")\n" + HOST_ONLY,
    "const char *a = R\"(\n#endif\n)\";\n" + HOST_ONLY,
    "int a = 1'000; /* it's\n" + HOST_ONLY + "*/\n",
    "#embed \"table.bin\"\n" + HOST_ONLY,
]


class Asked:
    """A compiler double: it answers with what a preprocessor would do for the few conditions used here."""

    def __init__(self, directory, stops=True):
        self.directory, self.stops, self.built, self.asked = directory, stops, [], []

    def get_cache_dir(self):
        return str(self.directory)

    def _get_arch(self):
        return "120"

    def _preprocess(self, source, options, arch, backend):
        assert backend == "nvrtc" and arch == "120"
        self.asked.append(source)
        known = {"__CUDACC_RTC__", *(o[2:].split("=")[0] for o in options if o.startswith("-D"))}
        on = [True]
        for line in source.splitlines():
            name, _, rest = line.strip().lstrip("#").strip().partition(" ")
            rest = rest.strip()
            if name in ("ifdef", "ifndef", "if"):
                if name == "if":
                    text = re.sub(r"defined\s*\(?\s*(\w+)\s*\)?", lambda m: str(m[1] in known), rest)
                    value = bool(eval(text.replace("!", " not ").replace("__CUDA_ARCH__", "1200"), {}))
                else:
                    value = (rest in known) == (name == "ifdef")
                on.append(on[-1] and value)
            elif name == "else":
                on[-1] = on[-2] and not on[-1]
            elif name == "endif":
                on.pop()
            elif name == "define" and on[-1]:
                known.add(rest.split()[0])
            elif name == "error" and on[-1] and self.stops:
                raise RuntimeError("#error")
        return "// Compiler"

    def compile_using_nvrtc(self, source, options, arch, filename, **kwargs):
        self.built.append((source, options))
        return (source + repr(options)).encode(), None


@pytest.fixture
def start(tmp_path, monkeypatch):
    compiler = Asked(tmp_path / "cache")
    monkeypatch.setattr(cache, "_compiler_runtime", lambda: (None, compiler))
    monkeypatch.setattr(cache, "_cache_identity", lambda cupy, owner, source, options, arch, filename:
                        {"source": source, "options": list(options), "filename": filename})
    monkeypatch.setattr("gpuwm.local_gpu.no_local_gpu", lambda: False)
    monkeypatch.delenv("CUPY_CACHE_IN_MEMORY", raising=False)
    cache.cache_events(clear=True)

    def twice(source, options=OPTIONS):
        first = cache.compile_using_nvrtc(source, options, None, "unit.cu")
        assert cache.compile_using_nvrtc(source, options, None, "unit.cu") == first
        return [row["status"] for row in cache.cache_events(clear=True)]
    twice.compiler = compiler
    return twice


@pytest.mark.parametrize("head", SKIPPED_BY_THE_CARD)
def test_a_program_that_reads_no_header_is_kept(start, head):
    assert start(head + UNIT) == ["miss", "hit"]
    # The compiler gets the text as it is: ready-made kernels are found by it.
    assert start.compiler.built == [(head + UNIT, OPTIONS)]


@pytest.mark.parametrize("head", READ_BY_THE_CARD + IN_DOUBT)
def test_a_program_that_reads_a_header_or_leaves_a_doubt_is_not_kept(start, head):
    assert start(head + UNIT) == ["bypass", "bypass"]
    assert len(start.compiler.built) == 2


def test_an_option_decides_and_makes_an_entry_of_its_own(start):
    source = HOST_ONLY + UNIT
    assert start(source) == ["miss", "hit"]
    assert start(source, (*OPTIONS, "-DN=2")) == ["miss", "hit"]
    assert start(source, (*OPTIONS, "-DFOR_THE_PROCESSOR")) == ["bypass", "bypass"]
    assert start(source, (*OPTIONS, "-Iheaders")) == ["bypass", "bypass"]


def test_a_program_without_an_include_costs_no_question(start):
    assert start(UNIT) == ["miss", "hit"]
    assert start.compiler.asked == []


def test_a_compiler_that_does_not_stop_at_an_error_is_not_believed(start):
    start.compiler.stops = False
    assert start(HOST_ONLY + UNIT) == ["bypass", "bypass"]


# From here on the real compiler, without a card.

@pytest.fixture
def nvrtc(tmp_path, monkeypatch):
    compiler = pytest.importorskip("cupy.cuda.compiler")
    try:
        compiler._get_nvrtc_version()
    except Exception as error:
        pytest.skip(f"no NVRTC here: {error}")
    monkeypatch.setattr(compiler, "_get_arch", lambda: "120")
    monkeypatch.setattr(compiler, "_get_arch_for_options_for_nvrtc", lambda arch=None: (f"-arch=sm_{arch or 120}", "cubin"))
    monkeypatch.setattr("gpuwm.local_gpu.no_local_gpu", lambda: False)
    monkeypatch.setattr(cache, "_cache_directory", lambda compiler: tmp_path)
    monkeypatch.delenv("CUPY_CACHE_IN_MEMORY", raising=False)
    cache.cache_events(clear=True)
    return compiler


@pytest.mark.parametrize("head", SKIPPED_BY_THE_CARD)
def test_nvrtc_builds_and_keeps_what_reads_no_header(nvrtc, head):
    for _ in range(2):
        image = cache.compile_using_nvrtc(head + UNIT, OPTIONS, "120", "unit.cu")
    assert image[0][:4] == b"\x7fELF"
    assert [row["status"] for row in cache.cache_events()] == ["miss", "hit"]


@pytest.mark.parametrize("head", READ_BY_THE_CARD + IN_DOUBT)
def test_nvrtc_is_not_believed_where_a_header_is_read(nvrtc, head):
    assert not cache._includes_switched_off(nvrtc, head + UNIT, OPTIONS, "120")


@pytest.mark.parametrize("closed_heat", [False, True])
def test_the_grell_freitas_program_is_kept(nvrtc, closed_heat):
    from gpuwm.core.gfl_873b414 import cuda_source

    source = cuda_source(closed_heat)
    assert cache._external_dependencies(source, OPTIONS)        # it has #include lines
    assert cache._includes_switched_off(nvrtc, source, OPTIONS, "120")
    assert not cache._includes_switched_off(nvrtc, source, (*OPTIONS, "-DGF_HOST_WITNESS"), "120")
