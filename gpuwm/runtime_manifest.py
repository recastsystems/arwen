"""One schema validator for the sealed-runtime manifest, and one answer
to "how does THIS install know what it is".

Two things used to be decided independently in six places each, and both
cost a field user a run.

**The manifest.**  ``GPUWM_NATIVE_DISTRIBUTION_MANIFEST`` names the
``gpuwm-native-wrf-runtime-v1`` document a sealed runtime archive writes
beside its artifacts.  Every consumer validated the part it was about to
read and no more: the identity helper checked ``schema``/``status``/
``artifact.gpuwm_version``/``source.worktree_clean``, the preprocessing
selector checked ``contract.platform.backends``, the decoder binder
checked ``payload``.  A hand-authored minimal manifest therefore passed
the first gate, ran a preparation for several minutes, and died at the
third with "sealed native distribution has no valid preprocessing
backend inventory" -- a true sentence about a document that was already
invalid when the run started.  :func:`validate_manifest` is the whole
required schema in one place, and it names EVERY defect at once, so a
manifest is accepted or refused before any work begins.

**The identity.**  A run's provenance receipt asks the same question a
manifest answers, for installs that have no manifest.  The old answer
was ``git rev-parse`` with the working directory set to the directory
containing the ``gpuwm`` package -- which is a checkout for a developer
and ``site-packages`` for everyone else.  On every pip install that is
``CalledProcessError: returned non-zero exit status 128``, and on a venv
nested inside some unrelated repository it is worse: it succeeds and
binds a stranger's commit.  :func:`provenance` resolves the real cases
in order -- sealed manifest, genuine checkout of THIS tree, an editable
install's source tree (by git, or by its content when it has no
``.git``), installed wheel -- and the wheel case is answered from the
distribution metadata and its ``RECORD`` digests, which is exactly the
identity pip installed.

Nothing here imports numpy, cupy, or any ingest module: ``gpuwm doctor``
runs it on a base install to report which path an install has *before*
anything else runs.
"""

from __future__ import annotations

import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import time
from types import MappingProxyType
from typing import Mapping

from gpuwm import DISTRIBUTION_NAMES, __version__

#: The sealed-runtime manifest schema.  Declared here rather than in
#: :mod:`gpuwm.native_wrf_distribution` so the validator is importable
#: without pulling the distribution builder's dependencies; that module
#: re-exports the name it has always published.
RUNTIME_SCHEMA = "gpuwm-native-wrf-runtime-v1"

#: The environment variable a sealed runtime archive's launcher exports.
MANIFEST_ENV = "GPUWM_NATIVE_DISTRIBUTION_MANIFEST"

#: Preprocessing backends a manifest may declare.  Mirrors the
#: ``contract.platform.backends`` inventory
#: :func:`gpuwm.native_wrf_distribution.distribution_contract` writes.
KNOWN_BACKENDS = ("cpu", "cuda")

#: Distributions that may publish the ``gpuwm`` package.  ``rw-wps`` is
#: the preprocessing-only wheel; it ships the same package directory
#: under a different distribution name, so the identity lookup has to
#: recognise both rather than assuming the public one.  The table is the
#: package's own (:data:`gpuwm.DISTRIBUTION_NAMES`), where its version is
#: read too.
_CANDIDATE_DISTRIBUTIONS = DISTRIBUTION_NAMES

_GIT_TIMEOUT_S = 30

#: Appended to every unbindable-identity refusal.  An editable install
#: legitimately has no wheel identity, so "reinstall it with pip" is the
#: wrong advice on its own: what such an install needs is a source tree
#: it can bind instead.
_EDITABLE_REMEDY = (
    ".  If this is an editable install (pip install -e), its identity "
    "binds to the source tree instead -- and every way of reading that "
    "tree has been tried here: git on PATH, git at its default install "
    "location, a direct read of the tree's own .git files, and the file "
    "list pip install -e . writes into a source tree that has no .git "
    "(gpuwm.egg-info/SOURCES.txt).  What is missing is one of those two "
    "beside the gpuwm package: a readable .git, or that file list, which "
    "running pip install -e . in the source folder writes")

#: Where :func:`source_content_identity` keeps the digests it has already
#: read, per source root.  A cache of this user's own measurements and
#: nothing more: a missing, unreadable or foreign file costs one full read
#: of the tree and changes no answer.
_CONTENT_CACHE_SCHEMA = "gpuwm-source-content-cache-v1"

#: A digest is remembered only for a file last modified at least this
#: long before it was read.  Two writes inside one timestamp tick leave
#: the same size and modification time behind (FAT stores even seconds,
#: and Linux stamps from a clock that advances once per scheduler tick),
#: so a digest taken inside that window could outlive the bytes it
#: describes.
_CONTENT_RACY_NS = 2_000_000_000


class ManifestError(ValueError):
    """A sealed-runtime manifest that does not meet the required schema."""


class IdentityError(RuntimeError):
    """This install can prove neither a checkout nor a wheel identity."""


# ---------------------------------------------------------------------------
# The manifest: one required schema, every defect named at once
# ---------------------------------------------------------------------------

def _record_defects(payload: object) -> list[str]:
    """Defects of the per-artifact ``payload`` inventory."""

    if not isinstance(payload, dict) or not payload:
        return ["payload: not a non-empty object of per-artifact records"]
    defects = []
    for relative in sorted(payload)[:5]:
        record = payload[relative]
        if not isinstance(record, dict):
            defects.append(f"payload[{relative}]: not an object")
            continue
        if not isinstance(record.get("sha256"), str):
            defects.append(f"payload[{relative}].sha256: not a string")
        size = record.get("bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            defects.append(
                f"payload[{relative}].bytes: not a non-negative integer")
    return defects


def manifest_defects(payload: object, *,
                     gpuwm_version: str | None = None) -> list[str]:
    """Every way ``payload`` falls short of the required schema.

    An empty list means the document carries the complete inventory every
    consumer reads.  The list is deliberately exhaustive rather than
    first-failure: someone authoring or repairing a manifest should learn
    all of it in one pass, not discover the next missing key after each
    re-run.
    """

    expected_version = __version__ if gpuwm_version is None else gpuwm_version
    if not isinstance(payload, dict):
        return ["the manifest is not a JSON object"]
    defects: list[str] = []
    if payload.get("schema") != RUNTIME_SCHEMA:
        defects.append(
            f"schema: {payload.get('schema')!r} is not {RUNTIME_SCHEMA!r}")
    if payload.get("status") != "READY":
        defects.append(f"status: {payload.get('status')!r} is not 'READY'")

    artifact = payload.get("artifact")
    if not isinstance(artifact, dict):
        defects.append("artifact: missing or not an object")
    elif artifact.get("gpuwm_version") != expected_version:
        defects.append(
            f"artifact.gpuwm_version: {artifact.get('gpuwm_version')!r} is "
            f"not this install's {expected_version!r}")

    source = payload.get("source")
    if not isinstance(source, dict):
        defects.append("source: missing or not an object")
    else:
        for key in ("commit", "tree"):
            if not isinstance(source.get(key), str) or not source[key]:
                defects.append(f"source.{key}: missing or not a string")
        if not source.get("worktree_clean"):
            defects.append("source.worktree_clean: not true")

    contract = payload.get("contract")
    if not isinstance(contract, dict):
        defects.append("contract: missing or not an object")
    else:
        selected = contract.get("platform")
        if not isinstance(selected, dict):
            defects.append("contract.platform: missing or not an object")
        else:
            backends = selected.get("backends")
            if (not isinstance(backends, list) or not backends
                    or any(item not in KNOWN_BACKENDS for item in backends)
                    or len(set(backends)) != len(backends)):
                defects.append(
                    "contract.platform.backends: not a non-empty list of "
                    f"unique names from {list(KNOWN_BACKENDS)} "
                    f"(found {backends!r})")

    defects.extend(_record_defects(payload.get("payload")))
    return defects


def validate_manifest(payload: object, *, path: Path | None = None,
                      gpuwm_version: str | None = None) -> dict:
    """Return ``payload`` when it is a complete manifest; else refuse.

    The refusal names the document and every defect, on its own line, so
    the reader is never sent back for a second run to learn the second
    problem.
    """

    defects = manifest_defects(payload, gpuwm_version=gpuwm_version)
    if not defects:
        return payload  # type: ignore[return-value]
    subject = f"{path}: " if path is not None else ""
    raise ManifestError(
        f"{subject}not a complete {RUNTIME_SCHEMA} document -- "
        f"{len(defects)} problem(s):\n  "
        + "\n  ".join(defects)
        + f"\n  # only a sealed runtime archive's installer writes this "
        f"document.\n  # On a source clone or a pip install, unset "
        f"{MANIFEST_ENV}: those\n  # installs bind their identity from "
        "git or from the installed wheel.")


def load_manifest(path: Path, *,
                  gpuwm_version: str | None = None) -> dict:
    """Read and fully validate one manifest document."""

    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError) as error:
        raise ManifestError(
            f"{path}: {MANIFEST_ENV} does not name a readable JSON "
            f"document: {error}") from error
    return validate_manifest(payload, path=path, gpuwm_version=gpuwm_version)


def manifest_from_environment(
        *, gpuwm_version: str | None = None) -> tuple[Path, dict] | None:
    """``(path, manifest)`` when the sealed runtime bound one, else None.

    Every consumer that used to re-implement the environment lookup and
    its own partial predicate calls this instead, so an invalid document
    is refused identically wherever it is first read.
    """

    raw = os.environ.get(MANIFEST_ENV)
    if not raw:
        return None
    path = Path(raw).resolve()
    return path, load_manifest(path, gpuwm_version=gpuwm_version)


# ---------------------------------------------------------------------------
# The identity: manifest, then a genuine checkout, then the wheel
# ---------------------------------------------------------------------------

def git_checkout_root(root: Path) -> Path | None:
    """The git top level that owns ``root`` -- only when it IS ``root``.

    ``None`` for a pip install (no repository at all) and, just as
    importantly, for a venv created inside somebody else's repository:
    that repository's history is not this code's provenance, and binding
    it would be a receipt that names the wrong tree rather than an
    accurate absence.  Never raises: "is this a checkout" is a question,
    not a failure.
    """

    root = Path(root)
    executable = _git_exe()
    if executable is None:
        return None
    try:
        completed = subprocess.run(
            [executable, "-C", str(root), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=_GIT_TIMEOUT_S,
            check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    try:
        top_level = Path(completed.stdout.strip()).resolve()
        return top_level if top_level == root.resolve() else None
    except OSError:
        return None


def _git_exe() -> str | None:
    """The git this process can launch, resolved in ONE place.

    Every git question in this module and in ``gpuwm.provenance`` goes
    through :func:`gpuwm.provenance.git_executable`, so a box where git
    is installed but absent from a composed ``PATH`` answers the same
    here as it does there.  Two resolutions would be two answers to one
    question, which is the shape of the defect this replaced.
    """

    try:
        from gpuwm.provenance import git_executable

        return git_executable()
    except Exception:                                   # noqa: BLE001
        return None


def _git(root: Path, *arguments: str) -> str:
    executable = _git_exe()
    if executable is None:
        raise OSError("git cannot be executed in this process")
    # GIT_OPTIONAL_LOCKS=0: a status killed at the timeout leaves no
    # .git/index.lock behind (gpuwm.provenance.git_identity, the same rule).
    return subprocess.check_output(
        [executable, "-C", str(root), *arguments], env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}, text=True,
        stderr=subprocess.DEVNULL, timeout=_GIT_TIMEOUT_S).strip()


def installed_distribution(package: str = "gpuwm"):
    """The distribution that installed ``package`` here, or None.

    Resolved by asking each candidate distribution whether its own files
    install the package file that is actually imported
    (:func:`gpuwm.installs_package`), rather than by taking the first name
    that has metadata: two distributions publish this package directory,
    and a stale ``.dist-info`` for the other one must not be mistaken
    for the identity of the code that is running.  Every distribution of
    each name on the path is asked, not the first one: a second install
    of the same name (a venv's beside a ``--user`` one) is found where it
    serves the import, and ``gpuwm.__version__`` reads that distribution
    too (:func:`gpuwm.owning_distribution`).
    """

    from gpuwm import candidate_distributions, installs_package

    anchor = (Path(__file__).resolve().parent / "__init__.py")
    for dist in candidate_distributions():
        if installs_package(dist, anchor, entry=f"{package}/__init__.py"):
            return dist
    return None


def serving_import_root(package: str = "gpuwm") -> Path | None:
    """The folder a fresh interpreter must put on its path to import THIS
    ``package``, or ``None`` when an installed distribution provides it.

    A child started as ``python -P -m gpuwm`` never looks in its working
    folder (a checkout there cannot shadow the installed wheel), so a
    wheel install needs nothing more.  A source tree or an editable
    install is not what the environment's own distribution locates, so
    its root is named here and handed to the child explicitly.
    """

    if installed_distribution(package) is not None:
        return None
    return Path(__file__).resolve().parent.parent


def child_python_env(package: str = "gpuwm") -> dict[str, str]:
    """Environment additions for a ``python -P -m gpuwm`` child of this
    process: the serving source root first on ``PYTHONPATH`` when there
    is one, and nothing for an installed wheel.
    """

    root = serving_import_root(package)
    if root is None:
        return {}
    existing = os.environ.get("PYTHONPATH")
    return {"PYTHONPATH": os.pathsep.join([str(root), existing] if existing else [str(root)])}


def child_module_env(environ=None) -> dict[str, str]:
    """The whole environment of a ``python -m gpuwm...`` child that must run
    the gpuwm this process runs.

    ``-m`` puts the working folder first on the child's import path.  A
    ``gpuwm prep`` typed inside a clone of the repository therefore prepared
    with the clone's code, of whatever version, while the command itself was
    the installed one; a ``numpy.py`` left there stopped it.
    ``PYTHONSAFEPATH`` keeps the folder off that path; relative file names
    still mean the working folder.
    """

    return {**(os.environ if environ is None else environ),
            "PYTHONSAFEPATH": "1", **child_python_env()}


def _is_compiled_bytecode(item) -> bool:
    """True for a ``__pycache__``/``.pyc``/``.pyo`` RECORD entry."""

    text = str(item).replace("\\", "/")
    return text.endswith((".pyc", ".pyo")) or "__pycache__/" in text


def wheel_record_identity(*, verify: bool = False) -> dict[str, object]:
    """This install's identity, read from the wheel pip actually wrote.

    ``RECORD`` carries pip's own digest of every installed file; the
    aggregate over ``name\\0digest`` lines is therefore a stable name for
    the exact artifact set on disk, obtainable without re-reading a
    single payload byte.  ``verify=True`` additionally re-hashes each
    recorded file, which is an integrity check rather than an identity
    one and is left to the caller that wants to pay for it.
    """

    dist = installed_distribution()
    if dist is None:
        raise IdentityError(
            "no installed distribution provides this gpuwm package "
            f"(looked for {', '.join(_CANDIDATE_DISTRIBUTIONS)}), and it is "
            "not a git checkout either, so this run has no provenance to "
            "bind" + _EDITABLE_REMEDY)
    recorded: list[tuple[str, str]] = []
    unhashed = 0
    verified = 0
    for item in dist.files or ():
        if _is_compiled_bytecode(item):
            # Bytecode is DERIVED from the source this identity already
            # binds, and it materializes lazily: `__pycache__` entries
            # appear as modules are first imported, so counting them
            # makes this identity a function of how far the process has
            # got rather than of what is installed.
            #
            # Measured on a fresh `pip install gpuwm[all]`: the count
            # went 109 -> 358 across one process that imported the
            # package tree.  The forecast runner snapshots this identity
            # at the start of a run and compares it at the END, so a
            # long first run died on `RuntimeError: forecast runtime
            # implementation changed during run` with the physics
            # complete and the frames on disk -- reproducibly, on the
            # shipped 1.4.0 wheel, whenever bytecode was not already
            # warm.  That is the new-user path exactly.
            continue
        if _is_installer_file(item):
            continue
        digest = item.hash
        if digest is None:
            unhashed += 1
            continue
        if digest.mode != "sha256":
            raise IdentityError(
                f"unsupported wheel RECORD digest {digest.mode!r} for {item}")
        recorded.append((str(item).replace("\\", "/"), digest.value))
        if verify:
            path = Path(dist.locate_file(item))
            if not path.is_file():
                raise IdentityError(f"installed wheel file is missing: {path}")
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            encoded = _urlsafe_b64_nopad(bytes.fromhex(actual))
            if encoded != digest.value:
                raise IdentityError(
                    f"installed wheel RECORD mismatch for {item}")
            verified += 1
    if not recorded:
        raise IdentityError(
            f"installed distribution {dist.metadata['Name']} has no hashed "
            "RECORD entries, so its identity cannot be bound; reinstall it "
            "with pip" + _EDITABLE_REMEDY)
    aggregate = hashlib.sha256()
    for name, value in sorted(recorded):
        aggregate.update(name.encode("utf-8") + b"\0" + value.encode("ascii")
                         + b"\n")
    identity: dict[str, object] = {
        "distribution_name": dist.metadata["Name"],
        "distribution_version": dist.version,
        "record_file_count": len(recorded),
        "record_unhashed_count": unhashed,
        "record_aggregate_sha256": aggregate.hexdigest(),
    }
    if verify:
        identity["record_verified_file_count"] = verified
    return identity


def _is_installer_file(item) -> bool:
    """Whether the installer wrote this RECORD entry itself, for this install.

    A launch script begins with the path of its environment's Python, and
    pip's own notes name the wheel's folder, so their digests differ for the
    same wheel installed in another folder.  Bound, they refused a checkpoint
    taken in one environment and resumed in another of the same version.
    """

    name = str(item).replace("\\", "/")
    return (name.startswith("../")
            or (name.split("/")[0].endswith(".dist-info")
                and name.rsplit("/", 1)[-1] in _INSTALLER_NOTES))


_INSTALLER_NOTES = frozenset({
    "INSTALLER", "REQUESTED", "direct_url.json", "uv_cache.json"})


def _urlsafe_b64_nopad(raw: bytes) -> str:
    import base64

    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


# ---------------------------------------------------------------------------
# The editable install: the identity is the SOURCE TREE, not a RECORD
# ---------------------------------------------------------------------------

def _is_editable_install(dist) -> bool:
    """Does PEP 610 say pip wired this distribution to a source tree?"""

    if dist is None:
        return False
    try:
        from gpuwm.provenance import editable_root

        return editable_root(dist) is not None
    except Exception:                                   # noqa: BLE001
        return False


def source_tree_identity(*, distribution=None) -> dict[str, object] | None:
    """This install's identity when pip wired it to a source tree.

    An editable install has no wheel identity to bind and never will.
    ``pip install -e`` writes a RECORD whose rows describe a *redirect*
    -- a ``.pth`` and a finder module, or nothing hashed at all -- so
    :func:`wheel_record_identity` either refuses it outright ("no hashed
    RECORD entries") or, worse, succeeds and binds the digest of two
    shim files that say nothing whatsoever about the code that is about
    to run.  Both outcomes were reached in the field; the first killed a
    prepare stage before a byte of the user's data was read.

    What an editable install CAN prove is the source tree it points at,
    which is precisely the identity
    :func:`gpuwm.provenance.describe_provenance` already binds into the
    run-plan receipt.  This resolves it through that module's own
    helpers -- :func:`gpuwm.provenance.editable_root` for the tree and
    :func:`gpuwm.provenance.git_identity` for its commit, branch and
    dirt -- so the run manifest and the run-plan receipt state ONE
    identity in two documents rather than two answers that can drift.

    Returns ``None`` -- never raises -- when no source tree can be
    resolved or git cannot read it.  That is the genuinely unbindable
    case, and :func:`provenance` keeps refusing it.
    """

    from gpuwm.provenance import (editable_root, git_identity,
                                  providing_distribution)

    package = Path(__file__).resolve().parent
    dist = distribution if distribution is not None else installed_distribution()
    if dist is None:
        # ``locate_file`` cannot answer for a PEP 660 editable and
        # answers confidently wrong, so `installed_distribution()`
        # returns None for every one of them -- including the one
        # serving this very import.  `providing_distribution` matches
        # the way an editable install is actually wired.
        try:
            dist = providing_distribution(package)
        except Exception:                               # noqa: BLE001
            dist = None
    declared = None
    if dist is not None:
        try:
            declared = editable_root(dist)
        except Exception:                               # noqa: BLE001
            declared = None

    roots: list[Path] = []
    # The declared root first, deliberately.  Every caller of
    # :func:`provenance` hands it the directory the running package
    # sits in, and reaching the editable branch means
    # :func:`git_checkout_root` has ALREADY refused that directory --
    # so `direct_url.json` is the one thing the caller did not already
    # have.  The running directory stays as the fallback for the
    # editable shapes that leave no `direct_url.json` at all (a legacy
    # `develop` install, or an `.egg-info` beside the source).
    if declared is not None:
        roots.append(declared)
    # `git_identity` refuses any directory that is not the top level of
    # its OWN repository, so neither candidate can bind a stranger's
    # commit from a venv nested in someone else's checkout.
    if package.parent not in roots:
        roots.append(package.parent)

    for candidate in roots:
        try:
            git = git_identity(candidate)
        except Exception:                               # noqa: BLE001
            git = None
        if git is None:
            continue
        return {
            "distribution_name": (
                dist.metadata["Name"] if dist is not None else None),
            "distribution_version": (
                dist.version if dist is not None else None),
            "install_kind": "editable" if dist is not None else "source-tree",
            "source_root": str(candidate),
            "git": dict(git),
        }
    return None


def _git_or_none(root: Path, *arguments: str) -> str | None:
    try:
        return _git(root, *arguments)
    except (OSError, subprocess.SubprocessError):
        return None


def _editable_provenance(identity: dict[str, object]) -> dict[str, object]:
    """The receipt shape every consumer reads, from a source identity."""

    root = Path(str(identity["source_root"]))
    git = identity["git"]
    status = _git_or_none(root, "status", "--short")
    document = {
        "identity_source": "installed-editable-source",
        "git_commit": git["commit_full"],               # type: ignore[index]
        "git_tree": _git_or_none(root, "rev-parse", "HEAD^{tree}"),
        # An editable tree is ALLOWED to be dirty -- a developer's is,
        # by definition -- but a receipt must never claim a clean
        # identity from one, so the lines are reported here and the
        # count under ``installed_editable.git.dirty_files``.
        "git_status_short": None if status is None else status.splitlines(),
        "distribution_manifest_sha256": None,
        "installed_wheel": None,
        "installed_editable": identity,
    }
    # A ``git_status_short`` of None reads as "no lines" to a careless
    # consumer, which is the same mistake as claiming clean.  When the
    # commit was read straight out of ``.git`` because git could not be
    # launched, the receipt says so in as many words rather than
    # leaving the absence to be interpreted.
    unknown = (git.get("dirty_unknown_reason")
               if isinstance(git, dict) else None)
    if unknown:
        document["git_status_unknown_reason"] = unknown
    return document


# ---------------------------------------------------------------------------
# A source tree with no .git: the identity is its CONTENT
# ---------------------------------------------------------------------------

def _content_cache_path(root: Path) -> Path:
    key = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:32]
    requested = os.environ.get("XDG_CACHE_HOME")
    if requested and Path(requested).is_absolute():
        return Path(requested) / "gpuwm" / "source-content" / f"{key}.json"
    return Path.home() / ".gpuwm" / "cache" / "source-content" / f"{key}.json"


def _load_content_cache(path: Path, root: Path) -> dict:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if (not isinstance(document, dict)
            or document.get("schema") != _CONTENT_CACHE_SCHEMA
            or document.get("source_root") != str(root)
            or not isinstance(document.get("entries"), dict)):
        return {}
    return document["entries"]


def _store_content_cache(path: Path, root: Path, entries: dict) -> None:
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(json.dumps(
            {"schema": _CONTENT_CACHE_SCHEMA, "source_root": str(root),
             "entries": entries}, sort_keys=True), encoding="utf-8")
        os.replace(partial, path)
    except OSError:
        try:
            partial.unlink()
        except OSError:
            pass


def _stat_key(status: os.stat_result) -> list[int]:
    return [status.st_size, status.st_mtime_ns, status.st_ctime_ns,
            status.st_ino]


def source_content_identity(root: Path) -> dict[str, object] | None:
    """The identity of a source tree that has no ``.git``, from its bytes.

    An extracted source archive installed with ``pip install -e .`` has
    no commit to name and no RECORD to read, but setuptools leaves the
    distribution's file list in ``gpuwm.egg-info/SOURCES.txt`` beside
    it.  The identity is the SHA-256 over every listed file's current
    bytes: the source tree's counterpart of a wheel's RECORD, measured
    rather than trusted, because an editable tree exists to be edited and
    stage reuse and the end-of-run check both read this answer.  Git fields
    stay ``None``: no commit is claimed.  A listed file that is gone is
    recorded as missing rather than refused, the way ``git status``
    records a deletion.

    Reading 3,000 files costs seconds, so each digest is remembered
    against the file's size, modification time, change time and inode in
    ``~/.gpuwm/cache/source-content`` or an absolute ``XDG_CACHE_HOME``
    under ``gpuwm/source-content``. A later call re-reads only files
    whose stat moved, which is how git keeps ``git status`` cheap, and a
    file written within :data:`_CONTENT_RACY_NS` of its read is never
    remembered.  Returns ``None`` when ``root`` is a checkout (git
    answers for it, including by retry), not a source tree of this
    project, or carries no file list.
    """

    from pathlib import PurePosixPath
    import stat as stat_module
    import time

    from gpuwm.provenance import pyproject_version, source_inventory

    root = Path(root).resolve()
    if (root / ".git").exists() or not (root / "gpuwm" / "__init__.py").is_file():
        return None
    version = pyproject_version(root)[0]
    if version is None:
        return None
    for distribution in metadata.distributions(path=[str(root)]):
        name = str(distribution.metadata.get("Name") or "")
        if name.lower().replace("_", "-") not in _CANDIDATE_DISTRIBUTIONS:
            continue
        inventory = source_inventory(distribution, root)
        if inventory is not None:
            break
    else:
        return None
    cache_path = _content_cache_path(root)
    cached = _load_content_cache(cache_path, root)
    remembered: dict[str, list] = {}
    aggregate = hashlib.sha256()
    listed = missing = 0
    for relative in sorted({item.replace("\\", "/") for item in inventory}):
        if _is_compiled_bytecode(relative):
            continue
        parts = PurePosixPath(relative).parts
        if (not parts or PurePosixPath(relative).is_absolute()
                or ".." in parts or ":" in parts[0]):
            raise IdentityError(
                f"the source file list at {root} names {relative!r}, which "
                "is outside that folder, so the tree cannot be bound by its "
                "content" + _EDITABLE_REMEDY)
        path = root.joinpath(*parts)
        listed += 1
        try:
            before = os.stat(path)
        except FileNotFoundError:
            before = None
        if before is None or not stat_module.S_ISREG(before.st_mode):
            missing += 1
            aggregate.update(relative.encode("utf-8") + b"\0missing\n")
            continue
        key = _stat_key(before)
        entry = cached.get(relative)
        if (isinstance(entry, list) and len(entry) == 5
                and entry[:4] == key and isinstance(entry[4], str)):
            digest = entry[4]
            remembered[relative] = entry
        else:
            started = time.time_ns()
            with open(path, "rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if _stat_key(os.stat(path)) != key:
                raise IdentityError(
                    f"{relative} changed while this source tree's content "
                    "was being read; run again once the edit is saved")
            # Only the modification time decides: any later write moves
            # it, while the change time also moves on a mere utime or
            # chmod, which rewrites no byte.
            if before.st_mtime_ns < started - _CONTENT_RACY_NS:
                remembered[relative] = [*key, digest]
        aggregate.update(relative.encode("utf-8") + b"\0"
                         + digest.encode("ascii") + b"\n")
    if remembered != cached:
        _store_content_cache(cache_path, root, remembered)
    return {
        "distribution_name": name,
        "distribution_version": distribution.version,
        "source_version": version,
        "source_file_count": listed,
        "missing_file_count": missing,
        "content_sha256": aggregate.hexdigest(),
    }


def provenance(root: Path, *,
               gpuwm_version: str | None = None) -> dict[str, object]:
    """What this install is, by the first identity path that applies.

    ``root`` is the directory that contains the ``gpuwm`` package: a
    checkout root for a developer, ``site-packages`` for a wheel.  The
    returned mapping always carries ``identity_source``, ``git_commit``,
    ``git_tree`` and ``git_status_short`` -- the shape every existing
    receipt consumer reads -- plus whichever of
    ``distribution_manifest_sha256`` / ``installed_wheel`` /
    ``installed_editable`` / ``installed_source_content`` the resolved
    path earned.  It raises only when NO path can answer, which is a
    broken install rather than an unusual one.

    The paths, in order: a sealed manifest, a genuine checkout of THIS
    tree, an editable install's git source tree, a source tree with no
    ``.git`` bound by its content (:func:`source_content_identity`),
    then the installed wheel's RECORD.  The editable paths come before
    the wheel because an editable install's RECORD describes the
    redirect pip wrote, not the code -- binding it would be a receipt
    naming two shim files.  A plain wheel install never reaches either
    and so pays for no extra git subprocess and no file reads.
    """

    bound = manifest_from_environment(gpuwm_version=gpuwm_version)
    if bound is not None:
        manifest_path, manifest = bound
        source = manifest["source"]
        return {
            "identity_source": "gpuwm-native-distribution-manifest",
            "git_commit": str(source["commit"]),
            "git_tree": str(source["tree"]),
            "git_status_short": [],
            "distribution_manifest_sha256": hashlib.sha256(
                manifest_path.read_bytes()).hexdigest(),
            "installed_wheel": None,
            "installed_editable": None,
        }
    root = Path(root)
    if git_checkout_root(root) is not None:
        try:
            return {
                "identity_source": "git",
                "git_commit": _git(root, "rev-parse", "HEAD"),
                "git_tree": _git(root, "rev-parse", "HEAD^{tree}"),
                "git_status_short": _git(
                    root, "status", "--short").splitlines(),
                "distribution_manifest_sha256": None,
                "installed_wheel": None,
                "installed_editable": None,
            }
        except (OSError, subprocess.SubprocessError):
            # A checkout with no commits yet, or a git that died between
            # the two calls.  Fall through to the wheel rather than
            # failing a run over a provenance nicety.
            pass
    if _is_editable_install(installed_distribution()):
        source = source_tree_identity()
        if source is not None:
            return _editable_provenance(source)
    content = source_content_identity(root)
    if content is not None:
        return {
            "identity_source": "installed-source-content",
            "git_commit": None,
            "git_tree": None,
            "git_status_short": None,
            "distribution_manifest_sha256": None,
            "installed_wheel": None,
            "installed_editable": None,
            "installed_source_content": content,
        }
    try:
        wheel = wheel_record_identity()
    except IdentityError:
        # No wheel identity.  Before refusing, ask the question the
        # wheel path cannot: is this an install pip wired to a source
        # tree?  Every editable shape lands here -- the PEP 660 one that
        # `installed_distribution()` cannot see at all, and the legacy
        # one whose RECORD carries no digests.
        source = source_tree_identity()
        if source is None:
            raise
        return _editable_provenance(source)
    return {
        "identity_source": "installed-wheel-record",
        "git_commit": None,
        "git_tree": None,
        "git_status_short": None,
        "distribution_manifest_sha256": None,
        "installed_wheel": wheel,
        "installed_editable": None,
    }


# ---------------------------------------------------------------------------
# The same implementation at two moments
# ---------------------------------------------------------------------------

#: Attempts per identity resolution.  The failure this exists for is
#: transient and environmental -- a ``git`` that does not spawn -- not a
#: repository answering "no".  Two retries cost milliseconds on a
#: healthy box and are not paid at all outside the one install shape
#: that can degrade this way (see :func:`settled_provenance`).
IDENTITY_ATTEMPTS = 3
#: An answer slower than this is not a git that failed to launch, so it is not asked for again.
_SLOW_IDENTITY_SECONDS = 10.0

#: The ``identity_source`` values a CHECKOUT can only reach by falling
#: THROUGH the git branch of :func:`provenance`:
#: that branch catches ``(OSError, SubprocessError)`` around its three
#: ``git`` calls and continues down the ladder rather than raising, so
#: one subprocess that fails to start re-answers the whole question from
#: a lower rung.  The manifest rung is deliberately absent -- it is
#: resolved BEFORE git and so is never a fall-through.
_GIT_FALLTHROUGH_SOURCES = frozenset({
    "installed-editable-source",
    "installed-wheel-record",
    "runtime-module-sha256-only",
})

#: The identity of a tree that is neither a manifest, nor a checkout,
#: nor an installed distribution: a source tree someone copied into
#: place.  The per-module digests written beside this identity still
#: bind what ran.
UNRESOLVED_PROVENANCE: Mapping[str, object] = MappingProxyType({
    "git_commit": None, "git_tree": None, "git_status_short": None,
    "identity_source": "runtime-module-sha256-only",
    "distribution_manifest_sha256": None, "installed_wheel": None,
    "installed_editable": None,
})


def settled_provenance(root: Path) -> dict[str, object]:
    """:func:`provenance`, asked so that a git that does not answer cannot rename the install.

    ``provenance`` wraps its three ``git`` calls in ``except (OSError,
    subprocess.SubprocessError): pass`` and CONTINUES to the editable/wheel
    ladder, so a single ``git rev-parse`` that fails to spawn, or a status that
    runs out of its time on a busy machine, moves ``identity_source``,
    ``git_commit``, ``git_tree``, ``git_status_short`` and one of
    ``installed_wheel`` / ``installed_editable`` in one step, with nothing on
    disk changed.  It lost a finished forecast its receipt, and refused the
    added hours of a prepared HRRR start; see :func:`implementation_change`.

    So a checkout that did not answer ``"git"`` is asked again.  The
    precondition is a FILESYSTEM one -- ``.git`` is a name on disk --
    because :func:`git_checkout_root` answers the same question by spawning
    git, and during the outage this exists for it would answer "not a
    checkout" every time and skip the retry that fixes it.  A wheel install
    has no ``.git`` and so pays nothing, and its answer is :func:`provenance`'s
    own, an :class:`IdentityError` included.

    The keys are always the published ones: this mapping is hashed into
    checkpoint headers, so ``git_status_unknown_reason`` stays out of it
    (``git_status_short`` of ``None`` says that nobody could ask).
    """

    root = Path(root)
    checkout = (root / ".git").exists()
    identity: dict[str, object] = dict(UNRESOLVED_PROVENANCE)
    for attempt in range(IDENTITY_ATTEMPTS):
        asked = time.monotonic()
        try:
            identity = dict(provenance(root))
        except IdentityError:
            if not checkout:
                raise
            identity = dict(UNRESOLVED_PROVENANCE)
        if identity.get("identity_source") not in _GIT_FALLTHROUGH_SOURCES:
            break
        if not checkout:
            # Not a checkout at all.  This rung's answer is the truth
            # rather than a degraded one -- pip knows exactly which
            # artifact it wrote, and RECORD says so -- so asking again
            # would only buy the same answer three times.
            break
        if time.monotonic() - asked > _SLOW_IDENTITY_SECONDS:
            # Git was launched and ran out of its time (a copied checkout on a busy machine
            # reads every file again at each status).  Three such waits in a row passed the
            # stall bound, and a finished forecast was stopped for its commit name.
            break
        if attempt + 1 < IDENTITY_ATTEMPTS:
            time.sleep(0.1 * (attempt + 1))
    # A checkout that STILL did not answer "git" has now been asked
    # IDENTITY_ATTEMPTS times, so this is no longer a hiccup: git
    # cannot be launched at all.  The rung that answered instead reports
    # on the tree PIP WAS POINTED AT, which in a linked worktree is a
    # different tree entirely -- measured here: the worktree executing
    # is eada530d and the editable rung answered c1b32d0, the main
    # checkout's HEAD.  Nothing that runs came out of that tree, so the
    # top-level commit is re-read from ``root``'s own ``.git``.
    if checkout and identity.get("identity_source") in _GIT_FALLTHROUGH_SOURCES:
        identity.update(_checkout_head_identity(root))
    identity.pop("git_status_unknown_reason", None)
    return identity


def _checkout_head_identity(root: Path) -> dict[str, object]:
    """The git half of the identity, for ``root`` and no other tree.

    ``git_commit`` is read out of ``.git`` bytes in a format git has not
    changed in its lifetime, so a process that cannot SPAWN git can
    still say which commit is executing.  Worktree-aware, which is what
    matters here: ``.git`` is a FILE in a linked worktree and this
    project's work happens almost entirely in them.

    ``git_tree`` and ``git_status_short`` stay ``None``, and say so: the
    tree id lives inside the commit object and the working tree cannot
    be inspected without git at all.  The comparison reads ``None`` as
    "this was not asked" rather than as an answer.
    """

    from gpuwm.provenance import git_dir_identity

    try:
        head = git_dir_identity(root)
    except Exception:                                   # noqa: BLE001
        head = None
    return {
        "git_commit": None if head is None else str(head["commit_full"]),
        "git_tree": None,
        "git_status_short": None,
    }


def _tracked_status_lines(value: object) -> list[str] | None:
    """``git status --short`` with its untracked (``??``) rows dropped.

    ``None`` in, ``None`` out, because "nobody asked git" and "git found
    nothing" are different statements and the caller reads the
    difference.

    Untracked files are not the forecast implementation.  A run that
    writes anything inside the checkout creates them -- ``runs/`` is not
    ignored, so a single scratch file lands in ``git status --short`` as
    ``?? runs/...`` -- and comparing the raw list made such a run fail
    its own receipt for having produced output.  Measured in this
    worktree: 0 status lines before ``touch runs/probe``, 1 after.

    What survives the filter is every TRACKED path git reports as
    modified, added, deleted or renamed, which is the signal worth
    keeping: it catches an edit to a tracked file anywhere in the tree,
    including the many that ``source_sha256`` does not hash.
    """

    if value is None:
        return None
    return [str(line) for line in value if not str(line).startswith("??")]


def _untracked_blind(value: object, *, unasked: bool = False) -> object:
    """One identity component with its untracked-file COUNT removed.

    ``installed_editable`` carries ``git.untracked_files`` -- an integer
    counting exactly the rows :func:`_tracked_status_lines` drops -- so
    on an editable install one scratch file moves the identity twice.
    ``git.dirty`` and ``git.dirty_files`` count TRACKED changes and are
    left alone, on purpose: they are the same signal the filtered status
    lines carry, arriving from the other install shape.
    ``unasked`` drops them too: git did not answer at one end, so there is
    no working tree to compare, and the commit beside them still holds.
    """

    if not isinstance(value, Mapping):
        return value
    git = value.get("git")
    if not isinstance(git, Mapping) or "untracked_files" not in git:
        return value
    dropped = {"untracked_files"}
    if unasked:
        dropped |= {"branch", "dirty", "dirty_files", "dirty_unknown_reason"}
    return {**value,
            "git": {key: item for key, item in git.items()
                    if key not in dropped}}


def _working_tree_unasked(value: object) -> bool:
    """Whether an editable identity was read with a git that did not answer."""

    git = value.get("git") if isinstance(value, Mapping) else None
    return isinstance(git, Mapping) and git.get("dirty_unknown_reason") is not None


def implementation_change(
        before: Mapping[str, object], after: Mapping[str, object],
) -> str | None:
    """Name the component that moved, or ``None`` if nothing did.

    A plain ``before != after`` conflated unrelated events, and the
    cheap ones destroyed the expensive one.  A finished forecast --
    every step integrated, every ``wrfout`` frame written and verified
    -- loses its receipt to ``forecast runtime implementation changed
    during run`` in two shapes that share no code with an implementation
    change:

    * one ``git rev-parse`` failing to spawn at the end of the run,
      which drops :func:`provenance` through its
      git branch and re-answers ``identity_source``, ``git_commit``,
      ``git_tree``, ``git_status_short`` and ``installed_wheel`` /
      ``installed_editable`` from a lower rung, all at once (that one is
      now also retried -- see :func:`settled_provenance` -- so reaching
      this comparison degraded is rare);
    * the run creating ONE untracked file inside the checkout, which
      appends a ``??`` row to ``git_status_short`` and increments
      ``installed_editable.git.untracked_files``.  ``runs/`` is not
      ignored, so that is not an unusual run: it is a run that writes
      where it was told to.

    So the components are compared on their own terms:

    * ``source_sha256`` is compared ALWAYS and strictly.  It is read
      from bytes on disk, it hashes the modules that ARE the
      implementation, it cannot fail to resolve, and it is what
      makes skipping anything else survivable.
    * ``git_commit`` and ``git_tree`` are compared whenever BOTH ends
      resolved them.  ``None`` means "this was not asked", which is an
      unanswered question rather than a changed answer.
      :func:`settled_provenance` guarantees both describe one tree, so they
      stay comparable even when the rung underneath them changed.
    * ``git_status_short`` is compared, both ends resolved, over TRACKED
      paths only.
    * ``distribution_manifest_sha256``, ``installed_wheel``,
      ``installed_editable`` and ``installed_source_content`` are
      compared only when the SAME rung answered at both ends.  A sealed
      manifest, a wheel RECORD, an editable git tree and a source tree's
      content answer different questions, and one rung's answer
      measured against another's is not a comparison.
    * ``identity_source`` is not compared at all.  It names which
      RESOLVER answered, not which code is executing, and the only way
      it moves while every digest above holds is the fall-through this
      exists for.  An install genuinely replaced mid-run rewrites the
      ten hashed modules and is caught by ``source_sha256``.

    That is narrower than the old test in exactly one case: a commit
    that lands mid-run, touches none of the ten hashed files and no
    tracked file at all, AND coincides with a git failure at one end.
    Every other real change still fails: a tracked edit to a hashed file
    moves ``source_sha256``, a tracked edit anywhere else moves the
    filtered ``git_status_short``, and a HEAD that moves while git works
    moves ``git_commit``.
    """

    if before == after:
        return None
    # 1. The bytes on disk.  Always, strictly.
    first = dict(before.get("source_sha256") or {})
    second = dict(after.get("source_sha256") or {})
    for name in sorted(set(first) | set(second)):
        if first.get(name) != second.get(name):
            return (f"source_sha256 {name} {first.get(name)} -> "
                    f"{second.get(name)}")
    # 2. The commit and the tree, whenever both ends resolved them.
    #    settled_provenance guarantees both describe root and no other
    #    tree, so they stay comparable even across a changed rung.
    for field in ("git_commit", "git_tree"):
        one, other = before.get(field), after.get(field)
        if one is None or other is None:
            continue
        if one != other:
            return f"{field} {one!r} -> {other!r}"
    # 3. The rung's OWN artifact, only when the same rung answered at
    #    both ends.  A wheel RECORD, an editable source tree and a
    #    sealed manifest answer three different questions; comparing one
    #    rung's answer against another's is not a comparison at all.
    if before.get("identity_source") == after.get("identity_source"):
        for field in ("distribution_manifest_sha256", "installed_wheel",
                      "installed_editable", "installed_source_content"):
            unasked = (_working_tree_unasked(before.get(field))
                       or _working_tree_unasked(after.get(field)))
            one = _untracked_blind(before.get(field), unasked=unasked)
            other = _untracked_blind(after.get(field), unasked=unasked)
            if one is None or other is None:
                continue
            if one != other:
                return f"{field} {one!r} -> {other!r}"
    # 4. The working tree, tracked paths only.
    one = _tracked_status_lines(before.get("git_status_short"))
    other = _tracked_status_lines(after.get("git_status_short"))
    if one is not None and other is not None and one != other:
        return f"git_status_short {one!r} -> {other!r}"
    return None


__all__ = [
    "IDENTITY_ATTEMPTS", "IdentityError", "KNOWN_BACKENDS", "MANIFEST_ENV",
    "ManifestError", "RUNTIME_SCHEMA", "UNRESOLVED_PROVENANCE", "git_checkout_root",
    "child_module_env", "child_python_env", "implementation_change", "installed_distribution", "load_manifest", "manifest_defects",
    "manifest_from_environment", "provenance", "serving_import_root", "settled_provenance",
    "source_content_identity", "source_tree_identity",
    "validate_manifest", "wheel_record_identity",
]
