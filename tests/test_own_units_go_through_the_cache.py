"""A unit with compiler options of its own is built through the engine's cache, read from the text: no card, no CuPy."""
import ast
from pathlib import Path


def calls_of_cupy_s_own_compiler(text):
    """The lines that call ``compile_using_nvrtc`` of CuPy.  A name means what the function that holds the call imported it as,
    or a function around it, or the module."""
    functions, found = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda), []

    def scope(node):
        """The nodes of one function or of the module, without those of the functions inside it."""
        waiting = list(ast.iter_child_nodes(node))
        while waiting:
            child = waiting.pop()
            yield child
            if not isinstance(child, functions):
                waiting.extend(ast.iter_child_nodes(child))

    def read(node, cupy_s):
        inside = list(scope(node))
        for item in inside:
            if isinstance(item, (ast.Import, ast.ImportFrom)):
                names = {alias.asname or alias.name for alias in item.names}
                cupy_s = cupy_s | names if getattr(item, "module", None) == "cupy.cuda" else cupy_s - names
        for item in inside:
            if isinstance(item, functions):
                read(item, cupy_s)
            elif isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute) and item.func.attr == "compile_using_nvrtc":
                caller = ast.unparse(item.func.value)
                if caller in cupy_s or caller.endswith("cuda.compiler"):
                    found.append(item.lineno)

    read(ast.parse(text), frozenset())
    return sorted(found)


def test_every_unit_with_its_own_options_goes_through_the_engine_s_cache():
    """THE BREAKAGE (up to 3.1.3): the fire model's units, WSM7, smoke plume rise and three ensemble units
    called CuPy's compiler itself.  No cache keeps what that call builds, so every start of such a run compiled them again,
    and no record named them.  ``gpuwm.nvrtc_ptx_cache`` takes the same call and keeps the image."""
    root = Path(__file__).resolve().parents[1] / "gpuwm"
    own = {"nvrtc_ptx_cache.py", "ad/tempo_gfs/runtime.py"}      # the cache itself; a unit that keeps its image in a file
    found = []
    for path in sorted(root.rglob("*.py")):
        name, text = path.relative_to(root).as_posix(), path.read_text(encoding="utf-8")
        if "compile_using_nvrtc(" not in text or name in own or name.startswith("verify/"):
            continue
        found += [f"{name}:{line}" for line in calls_of_cupy_s_own_compiler(text)]
    assert not found, found


def test_a_call_of_cupy_s_own_compiler_is_seen_beside_the_engine_s_cache():
    text = """
def of_the_card():
    from cupy.cuda import compiler, runtime
    return compiler._get_arch()

def through_the_cache():
    from gpuwm import nvrtc_ptx_cache as compiler
    return compiler.compile_using_nvrtc("a")

def by_itself():
    from cupy.cuda import compiler
    def later():
        return compiler.compile_using_nvrtc("b")
    return compiler.compile_using_nvrtc("c")

def by_its_long_name():
    import cupy
    return cupy.cuda.compiler.compile_using_nvrtc("d")
"""
    assert calls_of_cupy_s_own_compiler(text) == [13, 14, 18]
    assert calls_of_cupy_s_own_compiler("from cupy.cuda import compiler\n" + text) == [14, 15, 19]
    assert calls_of_cupy_s_own_compiler("from cupy.cuda import compiler as c\ndef one():\n    c.compile_using_nvrtc('e')\n") == [3]
