"""Every page a message or a help text of the program names is in the tree and goes out with a release.

THE BREAKAGE THIS PREVENTS (3.1.4): ``gpuwm nests --help`` named docs/public/MANY-NESTS.md, and a form of the tree went out
without the page: the reader was sent to a file that was not there."""
import ast
import fnmatch
import posixpath
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_PAGE = re.compile(r"(?<![\w/.-])docs/[\w./-]+?\.md\b")


def _texts(path):
    """The string constants of a module that are no docstrings."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    notes = {id(node.body[0].value) for node in ast.walk(tree)
             if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
             and node.body and isinstance(node.body[0], ast.Expr)}
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in notes]


def _named():
    pages = {}
    for path in sorted((ROOT / "gpuwm").rglob("*.py")):
        if (ROOT / "gpuwm" / "verify") in path.parents:
            continue        # a gate's receipt names the design note its bound was decided in
        source = path.read_text(encoding="utf-8")
        if "docs/" not in source:
            continue
        for text in _texts(path):
            for page in _PAGE.findall(text):
                pages.setdefault(page, path.relative_to(ROOT).as_posix())
    return pages


def _excluded():
    if not (ROOT / "RELEASE-EXCLUDE.txt").is_file():
        return []           # the public copy: what is in this tree went out
    return [line.strip() for line in (ROOT / "RELEASE-EXCLUDE.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]


def _held(page, excluded):
    return any(page == rule or page.startswith(rule.rstrip("/").removesuffix("/**") + "/") or fnmatch.fnmatch(page, rule)
               for rule in excluded)


def test_every_page_the_program_names_goes_out():
    excluded = _excluded()
    named = _named()
    assert "docs/public/MANY-NESTS.md" in named, "gpuwm nests names its page"
    gone = {page: where for page, where in named.items() if not (ROOT / page).is_file()}
    assert not gone, f"named by the program and not in the tree: {gone}"
    held = {page: where for page, where in named.items() if _held(page, excluded)}
    assert not held, f"named by the program and kept out of a release by RELEASE-EXCLUDE.txt: {held}"


_LINK = re.compile(r"\]\((?!https?://|#|mailto:)([^)#\s]+)")
_CODE = re.compile(r"^(```|~~~).*?^\1|`[^`\n]*`", re.S | re.M)


def test_every_link_of_a_public_page_leads_to_a_file_that_goes_out():
    """THE BREAKAGE THIS PREVENTS (3.1.4): the change list and four pages linked docs/public/MAP-LOOKS.md and
    docs/public/FAST-SBM-RADAR.md, and a form of the tree was handed on without the two."""
    excluded, seen, gone, held = _excluded(), set(), {}, {}
    pages = [ROOT / "README.md", ROOT / "CHANGELOG.md", *sorted((ROOT / "docs" / "public").glob("*.md"))]
    for path in pages:
        name = path.relative_to(ROOT).as_posix()
        if _held(name, excluded):
            continue
        for link in _LINK.findall(_CODE.sub("", path.read_text(encoding="utf-8"))):
            page = posixpath.normpath(posixpath.join(posixpath.dirname(name), link))
            seen.add(page)
            if not (ROOT / page).exists():
                gone.setdefault(page, name)
            elif _held(page, excluded):
                held.setdefault(page, name)
    assert {"docs/public/MAP-LOOKS.md", "docs/public/FAST-SBM-RADAR.md"} <= seen
    assert not gone, f"linked by a public page and not in the tree: {gone}"
    assert not held, f"linked by a public page and kept out of a release by RELEASE-EXCLUDE.txt: {held}"
