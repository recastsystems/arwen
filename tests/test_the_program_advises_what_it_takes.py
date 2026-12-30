"""What the program advises is what its commands take.

THE BREAKAGE THIS PREVENTS (3.1.2 to 3.1.4): the refusal of a domain that does not fit the card says "or --tiles auto", and
``gpuwm sim PREPARED --tiles auto`` stopped with "Expecting value: line 1 column 1 (char 0)"; on a nested preparation the option was
refused outright; ``gpuwm check`` did not know the word of "or --tiles off"; ``gpuwm fetch --force`` and ``--no-dealias`` were named and
existed nowhere.

The texts are read out of the package's own source (no docstring, no comment), the parsers are the real ones of every command.
"""
import argparse
import ast
import json
import re
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOLE = "\x01"       # what an f-string fills in at run time
OPTION = re.compile(r"(?<![\w-])(--[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*)(?:[ =](?!--)([^\s,;)`'\"]+))?")
#: Programs that are not ours: what follows their name in a text is their option.
FOREIGN = re.compile(r"\b(?:pip|cargo|curl|sh|uv|wsl|winget|nvidia-smi|NVML|gfortran|ld-linux-x86-64\.so\.2|loader|hipcc|nvcc|cmake|git|ssh|"
                     r"TempestExtremes|tools[./]\w+(?:\.py)?|tools\.\w+|rw_\w+|rw-fetch|\w+_bridge)\b")
#: Options of programs beside the commands of this package, by who takes them.
BESIDE = {option: owner for owner, options in {
    "pip": "--force-reinstall --prefer-binary --no-build-isolation --no-deps --upgrade --index-url",
    "cargo": "--locked --offline --release",
    "nvidia-smi": "--query-gpu --query-compute-apps --format",
    "the device compiler": "--ftz --fmad",
    "tools/ensemble_forecast.py, in the source tree alone": "--ens-root --ensemble-config",
    "the nowcast's tools, in the source tree alone": "--background-source",
    "a native program of this package": "--abi --protocol --probe-device --probe-post-device --lead-batch --ensemble-diagnostic-reduce-abi "
                                        "--remap --terrain-authority --views --field-set --pairs-with",
    "the hexagonal model's launcher, gpuwm/nwpsuite/planner.py": "--physics",
    "python -m gpuwm.core.temf_constants, read without a parser": "--cuda --fortran-probe --sha256 --derive",
    "the kernel builder's own argument, gpuwm/core/noahmp_frame_provenance.py": "--fast-libm",
    "TempestExtremes": "--in_fmt --regional",
}.items() for option in options.split()}
#: A word that a text names as another command's: ``gpuwm sim`` writes history always, the nested runner alone takes none.
ELSEWHERE = {("--io-mode", "none")}


def _text(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(part.value if isinstance(part, ast.Constant) else HOLE for part in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _text(node.left), _text(node.right)
        return None if left is None and right is None else (HOLE if left is None else left) + (HOLE if right is None else right)
    return None


@cache
def texts():
    """``(file, line, text)`` of every text of the package that names an option, but kernels and gates."""
    found = []
    for path in sorted((ROOT / "gpuwm").rglob("*.py")):
        name = path.relative_to(ROOT).as_posix()
        if name.startswith(("gpuwm/verify/", "gpuwm/ad/", "gpuwm/core/kernels/")):
            continue
        source = path.read_text(encoding="utf-8")
        if "--" not in source:
            continue
        tree = ast.parse(source)
        skip = {id(node.body[0].value) for node in ast.walk(tree)
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and node.body and isinstance(node.body[0], ast.Expr)}
        for node in ast.walk(tree):
            if id(node) in skip:
                continue
            text = _text(node)
            if text is None:
                continue
            skip.update(id(part) for part in ast.walk(node))
            if "--" in text and " " in text.strip() and not re.search(r"\b(?:float|int|double)\b.*[;{]", text):
                found.append((name, node.lineno, text))
    return found


@cache
def commands():
    from tools.build_cli_options_doc import ALIASES, doors

    table = dict(doors())
    table.update({other: table[name] for other, name in ALIASES.items()})
    return {name: {option: action for action in parser._actions for option in action.option_strings}
            for name, parser in table.items()}


@cache
def subcommands():
    return {name.split(" ", 1)[1] for name in commands() if name.startswith("gpuwm ")}


@cache
def own_options():
    """Every option a command or another program of this tree declares."""
    declared = {option for table in commands().values() for option in table}
    for path in (ROOT / "gpuwm").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        if "add_argument(" in source or "argv" in source:
            for call in re.findall(r"add_argument\(([^)]{0,200})", source):
                declared.update(re.findall(r"\"(--[a-z][\w-]*)\"", call))
    return declared


def takes(action, word) -> bool:
    """Whether the parser takes ``word`` behind the option; a word filled in at run time, or a stand-in, is not judged."""
    if action.nargs == 0 or re.search(r"[\x01<>\[\]{}|*.…]|^[A-Z_]+$", word):
        return True
    try:
        value = action.type(word) if action.type else word
    except (argparse.ArgumentTypeError, TypeError, ValueError):
        return False
    return action.choices is None or value in action.choices


def named_commands(text):
    """``(command, its part of the text)`` for every command of ours written out in ``text``."""
    heads = sorted({name.split()[0] for name in commands()}, key=len, reverse=True)
    for start in re.finditer(r"(?<![\w./-])(" + "|".join(map(re.escape, heads)) + r")(?= )", text):
        command, rest = start.group(1), text[start.end():]
        while (step := re.match(r" ([a-z][\w-]*)", rest)) and f"{command} {step.group(1)}" in commands():
            command, rest = f"{command} {step.group(1)}", rest[step.end():]
        if command != "gpuwm":
            yield command, start.end(), re.split(r"[`;\n\"()]|: |\. |, | -- | (?:and|or|then|which|to|with|for|of|is|where|as|do|does|makes?|gives|beside)\b", rest)[0]


def test_a_command_we_write_out_has_the_options_we_write_behind_it():
    wrong = []
    for name, line, text in texts():
        for command, _at, part in named_commands(text):
            for option, word in OPTION.findall(part):
                action = commands()[command].get(option)
                if option in ("--help", "--help-all", "--version"):
                    continue
                if action is None:
                    wrong.append(f"{name}:{line} {command} has no {option}")
                elif word.rstrip(".:") and not takes(action, word.rstrip(".:")):
                    wrong.append(f"{name}:{line} {command} {option} does not take {word}")
    assert not wrong, "\n".join(wrong)


def test_an_option_we_name_exists():
    wrong = []
    for name, line, text in texts():
        for found in OPTION.finditer(text):
            option, before = found.group(1), text[max(0, found.start() - 160):found.start()]
            if option in own_options() or option in BESIDE or text[found.end():].startswith(("/--", HOLE)) or text[found.end(1):][:2] == "-" + HOLE:
                continue
            if FOREIGN.search(before.split("\n")[-1]) or FOREIGN.search(text[:found.start()][-400:]):
                continue
            wrong.append(f"{name}:{line} {option}: ...{before[-60:]!r}")
    assert not wrong, "\n".join(wrong)


#: The commands that plan, price or run a forecast: a message of the shared core reaches a reader at each of them.
FORECAST = ("gpuwm go", "gpuwm run", "gpuwm sim", "gpuwm downscale", "gpuwm check", "gpuwm resume", "gpuwm import-namelist",
            "gpuwm-prepared-forecast", "gpuwm-prepared-tree-forecast")


def test_a_word_one_forecast_command_takes_is_taken_by_the_others():
    """``--tiles off`` in a refusal is typed at the command that refused, whichever that was."""
    wrong = set()
    for name, line, text in texts():
        if name == "gpuwm/source_cli.py" or any(True for _ in named_commands(text)):     # rw-wps: --source is another thing there
            continue
        for option, word in OPTION.findall(text):
            word = word.rstrip(".:")
            here = {command: commands()[command][option] for command in FORECAST if option in commands()[command]}
            if not word or (option, word) in ELSEWHERE or not any(action.choices and word in map(str, action.choices) for action in here.values()):
                continue
            wrong |= {f"{name}:{line} {option} {word}: not at {command}" for command, action in here.items() if not takes(action, word)}
    assert not wrong, "\n".join(sorted(wrong))


@pytest.mark.parametrize("command", FORECAST)
def test_the_refusal_of_a_domain_that_does_not_fit_can_be_typed(command):
    from gpuwm.core.resident_admission import RESIDENT_REMEDY

    advised = OPTION.findall(RESIDENT_REMEDY)
    assert ("--tiles", "auto") in advised
    for option, word in advised:
        assert option in commands()[command], f"{command} has no {option}"
        assert takes(commands()[command][option], word), f"{command} {option} does not take {word}"


PREPARED = ("gpuwm sim", "gpuwm-prepared-forecast", "gpuwm-prepared-tree-forecast")


@pytest.mark.parametrize("command", PREPARED)
@pytest.mark.parametrize("text", ["off", "auto", "on", '{"mode": "on", "nbuffers": 1}'])
def test_a_prepared_run_takes_a_mode_or_the_whole_table(command, text):
    assert commands()[command]["--tiles"].type(text) == text


@pytest.mark.parametrize("command", PREPARED)
@pytest.mark.parametrize("text", ["atuo", "", "{mode: on}", "[1]"])
def test_anything_else_is_refused_with_the_four_forms(command, text):
    with pytest.raises(argparse.ArgumentTypeError, match=r"takes off, auto, on or the \[tiles\] table as a JSON object"):
        commands()[command]["--tiles"].type(text)


def test_sim_hands_the_words_to_both_runners():
    from gpuwm.stage_cli import StageRefusal, streaming_flags

    for mode in ("off", "auto", "on"):
        flag, table = streaming_flags("single", tiles=mode)
        assert flag == "--tiles" and json.loads(table)["mode"] == mode
        assert streaming_flags("tree", tiles=mode) == ["--tiles", mode]
    assert streaming_flags("tree", tiles_vram_gib=10) == streaming_flags("single", tiles_vram_gib=10) == ["--tiles-vram-gib", "10"]
    assert streaming_flags("single") == streaming_flags("tree") == []
    for layout in ("single", "tree"):
        with pytest.raises(StageRefusal, match="give one of the two"):
            streaming_flags(layout, tiles="off", tiles_vram_gib=10)
    with pytest.raises(StageRefusal, match="--stream-init chooses how a single domain is built"):
        streaming_flags("tree", stream_init="store")


def test_a_limit_alone_stands_in_the_configurations_own_table(tmp_path):
    from gpuwm.prepared_single_domain_forecast import _asked_tiles

    config = tmp_path / "experiment.toml"
    config.write_text("[tiles]\nmode = \"auto\"\nhost_budget_bytes = 7\n", encoding="utf-8")

    def asked(**given):
        return _asked_tiles(argparse.Namespace(**{"tiles": None, "tiles_vram_gib": None, "experiment_config": config, **given}))

    assert asked() is None and asked(tiles="on").mode == "on"
    alone = asked(tiles_vram_gib=2.0)
    assert (alone.mode, alone.host_budget_bytes, alone.vram_budget_bytes) == ("auto", 7, 2 << 30)
    config.write_text("[run]\n", encoding="utf-8")
    assert asked(tiles_vram_gib=2.0).mode == "on"
    assert asked(tiles="auto", tiles_vram_gib=2.0).vram_budget_bytes == 2 << 30
    with pytest.raises(ValueError, match="give one of the two"):
        asked(tiles="off", tiles_vram_gib=2.0)


def test_a_nested_preparation_takes_the_option_as_run_does():
    from gpuwm.core.streaming import with_tiles_mode, with_tiles_text
    from test_downscale_chooses_tiles import _experiment

    exp = _experiment()
    assert with_tiles_text(exp, None) is exp
    for mode in ("off", "auto", "on"):
        assert with_tiles_text(exp, mode, None).tiles == with_tiles_mode(exp, mode).tiles
    assert with_tiles_text(exp, None, 10).tiles == with_tiles_mode(exp, None, 10).tiles
    table = with_tiles_text(exp, '{"mode": "on", "nbuffers": 1}', 10).tiles
    assert (table.mode, table.nbuffers, table.vram_budget_bytes) == ("on", 1, 10 << 30)
