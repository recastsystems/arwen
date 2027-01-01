"""Fast numerics is the default; strict is the opt-in (owner ruling 2026-10-16).  CPU only."""
# Replaces: test_strict_and_wrf_exact_compile_as_written (now test_strict_preserves_options_and_wrf_exact_normalizes_before_lookup).
import importlib
import subprocess
import sys
import types

import pytest


def _fresh(monkeypatch, **env):
    for name in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    import gpuwm.numerics as numerics
    # Preserve any policy bound by the caller, even if an assertion fails.
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setattr(numerics, "_STATE", numerics._STATE.copy())
    return numerics


def test_default_is_fast_and_drops_only_the_no_contraction_request(monkeypatch):
    numerics = _fresh(monkeypatch)
    assert numerics.mode() == "fast"
    assert numerics.effective_options(("-std=c++17", "--fmad=false", "--ftz=false")) == \
        ("-std=c++17", "--ftz=false")
    assert numerics.effective_options(("-fmad=false",)) == ()


def test_strict_preserves_options_and_wrf_exact_normalizes_before_lookup(monkeypatch):
    # The default (CUDA) backend: strict passes a declared option tuple
    # through unchanged, and WRF-exact normalizes before its lookup.
    tuple_ = ("-std=c++17", "--fmad=false", "--ftz=false")
    numerics = _fresh(monkeypatch, GPUWM_NUMERICS="strict")
    assert numerics.effective_options(tuple_) == tuple_
    numerics = _fresh(monkeypatch, GPUWM_WRF_EXACT="1")
    from gpuwm import wrf_exact
    assert numerics.mode() == "strict"
    assert numerics.effective_options(tuple_) == wrf_exact.effective_options(tuple_)
    assert numerics.effective_options(numerics.effective_options(tuple_)) == \
        numerics.effective_options(tuple_)


def test_strict_preserves_unit_controls_and_wrf_exact_normalizes_before_lookup(monkeypatch):
    tuple_ = ("-std=c++17", "--fmad=false", "--ftz=false")
    monkeypatch.setenv("GPUWM_BACKEND", "amd")
    numerics = _fresh(monkeypatch, GPUWM_NUMERICS="strict")
    assert numerics.effective_options(tuple_) == tuple_
    other = ("--use_fast_math", "--fmad=true", "-ftz=true", "--prec-div=false")
    assert numerics.effective_options(other) == other
    numerics = _fresh(monkeypatch, GPUWM_WRF_EXACT="1")
    from gpuwm import wrf_exact
    assert numerics.mode() == "strict"
    assert numerics.effective_options(tuple_) == wrf_exact.effective_options(tuple_)
    assert numerics.effective_options(numerics.effective_options(tuple_)) == \
        numerics.effective_options(tuple_)


def test_compile_boundary_hook(monkeypatch):
    # The synthetic compiler has no engine image pack. The first engine
    # compile and its image bridge are tested separately.
    monkeypatch.delitem(sys.modules, "gpuwm.core.state", raising=False)
    numerics = _fresh(monkeypatch)
    seen = []

    class Program:
        def compile(self, options=(), log_stream=None):
            seen.append(("program", tuple(options)))

    compiler = types.SimpleNamespace(
        _compile_with_cache_cuda=lambda source, options, *a, **k: seen.append(("cache", tuple(options))),
        _NVRTCProgram=Program)
    numerics.install(compiler)
    numerics.install(compiler)  # idempotent
    compiler._compile_with_cache_cuda("src", ("-std=c++17", "--fmad=false"))
    Program().compile(("--fmad=false", "--ftz=false"))
    assert seen == [("cache", ("-std=c++17",)), ("program", ("--ftz=false",))]


def test_cached_compile_retry_keeps_the_thompson_graupel_search_safe(monkeypatch):
    """A binary32 refusal used to restore the early break on just the first binary64 compile."""
    from gpuwm import fp32, fp32_source
    from gpuwm.core import kernels, regional_speed

    numerics = _fresh(monkeypatch, GPUWM_FAST_DEFAULTS="1", GPUWM_BINARY32="1", CUPY_CACHE_IN_MEMORY="1")
    numerics._STATE["images_installed"] = True
    monkeypatch.setattr(regional_speed, "_SLOW_PATHS", {})
    monkeypatch.setattr(regional_speed, "_DEFAULT_TAKEN", set())
    monkeypatch.setattr(fp32, "_HELD", [])
    for name in ("_CACHE", "_GIVEN", "_REPORT", "_FORMED"):
        monkeypatch.setattr(fp32, name, {})

    class CompileException(Exception):
        pass

    class Program:
        def compile(self, options=(), log_stream=None):
            pass

    attempts = []

    def compile_cached(text, options, *, arch):
        attempts.append((text, options, arch))
        if len(attempts) == 1:
            raise CompileException("thompson.cu: error: rejected binary32 form")
        return text

    compiler = types.SimpleNamespace(_compile_with_cache_cuda=compile_cached, _NVRTCProgram=Program)
    numerics.install(compiler)
    source = kernels.module_source("thompson")
    options = kernels.module_options("thompson")
    symbol = "void thompson_graupel_sediment_levels_64_with_density_and_column_mask_and_shadow("

    def body(text):
        return text.split(symbol, 1)[1].split("\n}", 1)[0]

    assert "break;" in body(source)
    retry = compiler._compile_with_cache_cuda(source, options, arch="89")
    later = compiler._compile_with_cache_cuda(source, options, arch="89")
    assert len(attempts) == 3
    assert fp32_source.MARKER in attempts[0][0] and fp32_source.MARKER not in retry
    for text, controls, arch in attempts:
        assert controls == numerics.effective_options(options) and arch == "89"
        assert "above < nz && !found" in body(text) and "break;" not in body(text)
    assert retry == later


def test_an_engine_process_sends_its_first_cupy_compile_through_the_image_bridge(monkeypatch):
    """CuPy's own kernels that building a domain's state compiles (fill, not_equal, CUB any) ran before the engine's
    first kernel installed the prebuilt-image bridge, so they compiled at every first run although the images held
    them (3.0.8, row 1).  The first CuPy compile of an engine process installs it and goes through it."""
    from gpuwm.core import device_cache
    numerics = _fresh(monkeypatch)
    monkeypatch.setattr(numerics, "_STATE", {})
    seen = []

    class Program:
        def compile(self, options=(), log_stream=None):
            pass

    compiler = types.SimpleNamespace(
        _compile_with_cache_cuda=lambda source, options, *a, **k: seen.append(("compiled", source)),
        _NVRTCProgram=Program)

    def install_bridge():
        below = compiler._compile_with_cache_cuda

        def bridge(source, options, *a, **k):
            if source == "held":
                return seen.append(("served", source))
            return below(source, options, *a, **k)
        compiler._compile_with_cache_cuda = bridge
    monkeypatch.setattr(device_cache, "_install_prebuilt_images", install_bridge)
    numerics.install(compiler)
    monkeypatch.delitem(sys.modules, "gpuwm.core.state", raising=False)
    compiler._compile_with_cache_cuda("before an engine state", ())  # not an engine process (yet): no bridge
    monkeypatch.setitem(sys.modules, "gpuwm.core.state", types.ModuleType("gpuwm.core.state"))
    compiler._compile_with_cache_cuda("held", ())
    compiler._compile_with_cache_cuda("held", ())
    compiler._compile_with_cache_cuda("missing", ())
    assert seen == [("compiled", "before an engine state"), ("served", "held"), ("served", "held"),
                    ("compiled", "missing")]


def test_import_gpuwm_does_not_import_cupy():
    code = "import sys, gpuwm; print('cupy' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env={**__import__("os").environ, "GPUWM_NUMERICS": "fast"})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_preparation_identity_keeps_contraction_disabled_in_fast_mode(monkeypatch):
    numerics = _fresh(monkeypatch)
    options = ("-std=c++17", "-fmad=false", "-DGPUWM_PREPARATION_IDENTITY=1")
    assert numerics.mode() == "fast"
    assert numerics.effective_options(options) == options
    assert numerics.effective_options(numerics.effective_options(options)) == options


def test_the_nest_preparation_unit_leaves_the_subnormal_option_to_cupy(monkeypatch):
    """CuPy adds -ftz=true to every RawModule. This unit asked for --ftz=false as well, which the compiler of CUDA 12.8
    refuses ("defined more than once"): a nested start stopped there on an install with that compiler."""
    cupy = pytest.importorskip("cupy")
    import importlib
    kernel_manifest = importlib.import_module("gpuwm.certify.kernel_manifest")
    from gpuwm.core import diagnostics
    asked = []

    class Module:
        def __init__(self, code, options):
            asked.append(options)

        def compile(self):
            pass

    monkeypatch.setattr(cupy, "RawModule", Module)
    monkeypatch.setattr(kernel_manifest, "record_module", lambda *args, **kwargs: None)
    diagnostics._preparation_module.__wrapped__()
    assert asked and not [option for option in asked[0] if "ftz" in option]


def test_strict_preserves_final_compiler_options_on_hip(monkeypatch):
    # The synthetic compiler has no engine image pack. The first engine
    # compile and its image bridge are tested separately.
    monkeypatch.delitem(sys.modules, "gpuwm.core.state", raising=False)
    monkeypatch.setenv("GPUWM_BACKEND", "amd")
    numerics = _fresh(monkeypatch, GPUWM_NUMERICS="strict")
    seen=[]
    class Program:
        def compile(self,options=(),log_stream=None):seen.append(tuple(options))
    compiler=types.SimpleNamespace(_compile_with_cache_cuda=lambda *a,**kw:None,
                                  _NVRTCProgram=Program,_gpuwm_hip_backend=True)
    numerics.install(compiler)
    Program().compile(("--fmad=true","--ftz=true","--prec-div=false","--prec-sqrt=false"))
    assert seen==[("--fmad=true","--ftz=true","--prec-div=false","--prec-sqrt=false")]


def test_hip_rawmodule_matches_cupy_ftz_append_but_direct_compile_does_not(monkeypatch):
    from gpuwm import hip_backend
    seen = []
    class Module:
        def load(self, image):
            assert image == b'image'
    monkeypatch.setitem(sys.modules, 'cupy.cuda', types.SimpleNamespace(
        function=types.SimpleNamespace(Module=Module)))
    monkeypatch.setattr(hip_backend, 'active', lambda: True)
    monkeypatch.setattr(hip_backend, 'initialize_module', lambda module: module)
    def compile_source(source, options=(), *args, **kwargs):
        seen.append(tuple(options))
        return b'image', None
    monkeypatch.setattr(hip_backend, 'compile_source', compile_source)
    monkeypatch.setattr(hip_backend, '_ORIGINAL_DIRECT', None)
    compiler = types.SimpleNamespace(
        _compile_using_nvrtc_no_warning=lambda *args, **kwargs: None,
        _compile_module_with_cache=lambda *args, **kwargs: None)
    hip_backend.install(compiler)
    options = ('-std=c++17', '--fmad=false', '--ftz=false')
    compiler._compile_module_with_cache('src', options)
    compiler._compile_using_nvrtc_no_warning('src', options)
    assert seen == [options + ('-ftz=true',), options]


def _exact_in_a_new_process(word):
    import os
    code = ("import gpuwm, gpuwm.wrf_exact as w; from gpuwm import numerics; "
            "print(numerics.peek(), w.ENABLED)")
    env = {**os.environ, "GPUWM_WRF_EXACT": word}
    env.pop("GPUWM_NUMERICS", None)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)


def test_every_word_for_on_selects_the_wrf_exact_mode():
    """GPUWM_WRF_EXACT=true ran fast arithmetic without a word."""
    for word in ("1", "true", "Yes", "on", " 1"):
        assert _exact_in_a_new_process(word).stdout.split() == ["strict", "True"], word
    for word in ("", "0", "false", "off"):
        assert _exact_in_a_new_process(word).stdout.split() == ["fast", "False"], word


def test_an_unknown_wrf_exact_word_is_refused_by_name():
    answer = _exact_in_a_new_process("strict")
    assert answer.returncode != 0
    assert "GPUWM_WRF_EXACT must be 1 or 0, not 'strict'" in answer.stderr


@pytest.mark.parametrize("name,word,says", [
    ("GPUWM_WRF_EXACT", "strict", "GPUWM_WRF_EXACT must be 1 or 0, not 'strict'"),
    ("GPUWM_NUMERICS", "bad", "GPUWM_NUMERICS must be fast or strict, not 'bad'"),
])
def test_a_wrong_arithmetic_word_ends_a_command_in_one_line(name, word, says):
    """gpuwm --version and gpuwm check ended in a traceback."""
    import os
    env = {key: value for key, value in os.environ.items() if key not in ("GPUWM_WRF_EXACT", "GPUWM_NUMERICS")}
    answer = subprocess.run([sys.executable, "-m", "gpuwm", "--version"], env={**env, name: word},
                            capture_output=True, text=True)
    assert (answer.returncode, answer.stderr) == (2, f"gpuwm: {says}\n")


def test_a_word_for_off_turns_every_part_of_a_switch_off():
    """GPUWM_FAST_DEFAULTS=off left the land fixes, history and checkpoint paths on; checkpoints stayed compressed
    with GPUWM_RESTART_COMPRESS=off; "set GPUWM_NO_LOCAL_GPU=0 && gpuwm" on Windows ("0 ") hid the card."""
    import os
    code = ("import gpuwm, os; from gpuwm.core import noah_ice_snow, regional_speed; from gpuwm.io import restart; "
            "from gpuwm import local_gpu; print(regional_speed.fast_defaults_active(), noah_ice_snow.applies(), "
            "restart.compresses_checkpoints(), local_gpu.no_local_gpu(), "
            "os.environ['GPUWM_SHARE_TILE_WORKSPACE'], os.environ['GPUWM_DEFER_SWEEP_CHECKS'])")
    names = ("GPUWM_FAST_DEFAULTS", "GPUWM_RESTART_COMPRESS", "GPUWM_NO_LOCAL_GPU", "GPUWM_SHARE_TILE_WORKSPACE",
             "GPUWM_DEFER_SWEEP_CHECKS")
    plain = {name: value for name, value in os.environ.items() if not name.startswith("GPUWM_")}

    def said(word):
        answer = subprocess.run([sys.executable, "-c", code], env={**plain, **dict.fromkeys(names, word)},
                                capture_output=True, text=True)
        return answer.stdout.split()

    for word in ("0", "off", "False", "no", "0 "):
        assert said(word) == ["False", "False", "False", "False", "0", "0"], word
    for word in ("1", "on", "True", "yes", "1 "):
        assert said(word) == ["True", "True", "True", "True", "1", "1"], word


def test_every_fast_part_reads_the_same_word_for_on():
    """GPUWM_FWD_SPEED=true turned the radiation and dynamics parts on and left the gfs_v17 suite's boundary layer,
    convection and drag in their ordinary form."""
    import os
    code = ("import gpuwm; from gpuwm.core import gfs_v17_pbl_conv_gwd_fast as suite, regional_speed; "
            "print(suite.use_fwd_speed_pbl_conv_gwd('fast'), regional_speed.fast_libm_enabled('fast'))")
    plain = {name: value for name, value in os.environ.items() if not name.startswith("GPUWM_")}
    for word, on in (("1", "True"), ("true", "True"), ("on", "True"), ("0", "False"), ("off", "False")):
        answer = subprocess.run([sys.executable, "-c", code], env={**plain, "GPUWM_FWD_SPEED": word},
                                capture_output=True, text=True)
        assert answer.stdout.split() == [on, on], (word, answer.stderr[-400:])


def test_the_regional_adjoints_switches_take_the_words_for_on_and_off():
    """GPUWM_AD_REGIONAL_SPILL=off (and _SWEEP, _SLOTS_ON_HOST) left the path on, and _RTE_LAYERS_EXACT=true left it
    off, without a word."""
    import os
    names = ["GPUWM_AD_REGIONAL_" + part for part in ("SPILL", "SWEEP", "SLOTS_ON_HOST", "RTE_LAYERS_EXACT")]
    plain = {name: value for name, value in os.environ.items() if not name.startswith("GPUWM_")}
    code = f"import gpuwm, os; print(*(os.environ.get(name, '-') for name in {names!r}))"
    for word, read in (("off", "0"), ("False", "0"), ("0 ", "0"), ("true", "1"), ("on", "1"), ("1", "1")):
        answer = subprocess.run([sys.executable, "-c", code], env={**plain, **dict.fromkeys(names, word)},
                                capture_output=True, text=True)
        assert answer.stdout.split() == [read] * 4, (word, answer.stderr[-400:])
