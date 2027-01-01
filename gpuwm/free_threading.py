"""Rank threads that do not take turns: the free-threaded interpreter seam.

THE BREAKAGE THIS PREVENTS, measured 2026-10-03 on the HRRR grid
(1797 x 1057 x 50, full HRRR physics): every ``[devices]`` rank steps its
own card from its own Python thread (:class:`tilestream.ranks.RankedRun`),
and on an ordinary CPython build those threads share one interpreter lock.
CuPy gives the lock up and takes it back around every CUDA call, so one
ordinary step costs each rank about 3,900 hand-offs and a radiation step
about 140,000.  The hand-offs do not shrink when a rank's slab does, so
adding cards adds lock traffic faster than it removes GPU work: on a
two-socket 4 x RTX PRO 6000 box the four rank threads used about 1.2 cores
between them, the cards sat 28-59 % busy, and four cards were slower than
two (333.8 against 257.9 s per forecast hour).  On one build, four cards
took 289 s per forecast hour under the lock (radiation steps 17-40 s) and
121 s without it (4.4 s), with byte-identical histories.

A free-threaded build (``python3.14t``, PEP 703) has no such lock and the
rank threads run at once.  It re-enables the lock the moment any extension
module that has not declared itself free-threading safe is imported, and
one such module among a run's packages is enough to make every rank quietly
go back to taking turns.  (netCDF4 was the one that did; no default run
imports it any more, and an old Python writer asked for by name still
does.)  So a command-line run re-executes itself once with
``PYTHON_GIL=0`` before it imports anything heavy, and such an import can no
longer serialize the ranks.  An explicit ``PYTHON_GIL`` in the environment
is always respected, including ``PYTHON_GIL=1`` to force the lock on.

Windows has no ``exec`` that keeps the process: ``os.execve`` there starts a
new process and lets the caller's pid exit, which orphans whatever a
supervisor was tracking.  So on Windows the command line runs once more as a
child with ``PYTHON_GIL=0``, and this process waits for it and exits with its
status.  The child is held in a job object that kills it when this process's
handle closes, so a supervisor that terminates the pid it started also ends
the forecast; the job lets the child's own children break away, so anything
the forecast starts on purpose keeps its own lifetime.  Ctrl+C reaches both
processes on one console; the child owns the interruption and this process
only waits.  ``PYTHON_GIL`` is never set for the user's whole environment:
every Python 3.13 or later built with the lock refuses to start when it sees
``PYTHON_GIL=0`` ("Disabling the GIL is not supported by this build"); 3.11
and 3.12 ignore it.

Nothing here changes arithmetic: the same kernels run in the same order on
each card's streams, and cards still order against each other only through
CUDA events.  Byte identity across GIL and free-threaded runs is a measured
receipt, not an assumption (CHANGELOG 2.8.6).
"""
from __future__ import annotations

import os
import sys
import sysconfig

#: Set in the re-executed process so a second re-exec can never loop.
REEXEC_MARKER = "GPUWM_FREE_THREADING_REEXEC"


def free_threaded_build() -> bool:
    """True when this interpreter was built without the GIL (PEP 703)."""
    return bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


def gil_enabled() -> bool:
    """Whether the interpreter lock is active right now.

    A GIL build always answers True.  A free-threaded build answers False
    until an extension that has not declared free-threading support is
    imported without ``PYTHON_GIL=0``.
    """
    probe = getattr(sys, "_is_gil_enabled", None)
    return True if probe is None else bool(probe())


# The name is retained for callers. This is advice on speed, never a refusal.
MULTI_CARD_GIL_REFUSAL = "cards take turns"
MULTI_CARD_GIL_WARNING = MULTI_CARD_GIL_REFUSAL


def multi_card_lock_reason() -> str | None:
    """Why this interpreter cannot step several cards at once, or ``None``.

    A GIL build, or a free-threaded build whose lock is on in this process
    (an explicit ``PYTHON_GIL=1``, or an extension that re-enabled it in a
    process that was not started with ``PYTHON_GIL=0``).
    """
    version = ".".join(str(v) for v in sys.version_info[:3])
    if not free_threaded_build():
        return f"Python {version} is a GIL build"
    if gil_enabled():
        env = os.environ.get("PYTHON_GIL")
        why = f"PYTHON_GIL={env}" if env is not None else "PYTHON_GIL is not 0"
        return f"free-threaded Python {version} has the interpreter lock on ({why})"
    return None


def multi_card_setup(*, free_threaded: bool) -> tuple[str, str]:
    """Two commands for the current shell. Keep the active environment intact."""
    from gpuwm import bridges, doctor, gpu_smi

    clear = "$env:PYTHON_GIL = $null" if bridges.WINDOWS_SHELL else "unset PYTHON_GIL"
    if free_threaded:
        # A fresh CLI invocation keeps the lock off unless the user forces it
        # on. Setting PYTHON_GIL=0 shell-wide would break ordinary Python.
        return clear, "gpuwm doctor"
    note = ""
    if gpu_smi.is_amd():
        extra = "rocm"
    else:
        major = doctor._cuda_major_to_install(doctor._toolkit_major())
        extra = doctor._GPU_EXTRA_BY_MAJOR.get(major)
        if extra is None:
            extra, note = "gpu-cu12", "  # For CUDA 13 use gpu-cu13"
    install = f"uv pip install --python .venv-t 'gpuwm[{extra}]'"
    activate = r".\.venv-t\Scripts\Activate.ps1" if bridges.WINDOWS_SHELL else ". .venv-t/bin/activate"
    if os.environ.get("PYTHON_GIL") == "1":
        activate = bridges.run_if_first_succeeds(activate, clear)
    return "uv venv --python 3.14t .venv-t", bridges.run_if_first_succeeds(install, activate) + note


def multi_card_gil_warning(count: int, route: str, *, report=None) -> str | None:
    """Print-ready advice for a split. The same commands apply at every entry point."""
    if int(count or 1) <= 1:
        return None
    if report is None:
        if multi_card_lock_reason() is None:
            return None
        report = host_threads_report()
    elif not report["gil_enabled"]:
        return None
    first, second = multi_card_setup(free_threaded=report["free_threaded_build"])
    return f"{first}  # {int(count)} {MULTI_CARD_GIL_WARNING}. For speed, run both lines.\n{second}"


def refuse_multi_card_under_gil(count: int, route: str, *, report=None) -> None:
    """Warn once per process. A split still runs and writes the same history."""
    if _WARNED:
        return
    line = multi_card_gil_warning(count, route, report=report)
    if line is not None:
        _WARNED.add(line)
        print(line, file=sys.stderr, flush=True)


_WARNED: set[str] = set()


def host_threads_report() -> dict:
    """What the ranked receipts record about the host threads."""
    return dict(python=sys.version.split()[0],
                free_threaded_build=free_threaded_build(),
                gil_enabled=gil_enabled(),
                python_gil_env=os.environ.get("PYTHON_GIL"))


def reexec_command() -> list[str] | None:
    """The command line that re-runs this process with the lock kept off.

    ``None`` when no re-exec is needed or possible: a GIL build, an explicit
    ``PYTHON_GIL`` already in the environment, a process that is itself the
    re-exec, or an interpreter that does not record its own command line.
    """
    if not free_threaded_build():
        return None
    if os.environ.get("PYTHON_GIL") is not None or os.environ.get(REEXEC_MARKER):
        return None
    original = list(getattr(sys, "orig_argv", None) or [])
    if len(original) < 2 or not sys.executable:
        return None
    return [sys.executable, *original[1:]]


#: ``JOBOBJECT_BASIC_LIMIT_INFORMATION.LimitFlags``: the job kills its
#: processes when its last handle closes, and the processes they start are
#: not put in it.
_JOB_KILL_ON_JOB_CLOSE = 0x2000
_JOB_SILENT_BREAKAWAY_OK = 0x1000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9

#: What :func:`keep_gil_disabled` says when Windows will not make the job.
NO_JOB_WARNING = "gpuwm: Windows could not restart Python safely. Several cards may take turns."


def _kill_on_close_job():
    """A Windows job object that ends its processes when this one ends.

    Returns ``(kernel32, handle)``, or ``None`` when the job cannot be made.
    The handle is not inheritable and stays open for this process's life.
    """
    import ctypes
    from ctypes import wintypes

    class _Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _Io(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class _Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _Basic),
                    ("IoInfo", _Io),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    except (AttributeError, OSError):
        return None
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = _Extended()
    info.BasicLimitInformation.LimitFlags = (_JOB_KILL_ON_JOB_CLOSE
                                             | _JOB_SILENT_BREAKAWAY_OK)
    if not kernel32.SetInformationJobObject(
            job, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info), ctypes.sizeof(info)):
        kernel32.CloseHandle(job)
        return None
    return kernel32, job


def run_bound_child(command: list[str], env: dict, job) -> int:
    """Run ``command`` as a child held in ``job``; return its exit status.

    ``job`` is what :func:`_kill_on_close_job` returned.  The child inherits
    this process's console and standard streams.
    """
    import signal
    import subprocess

    # Ctrl+C and Ctrl+Break go to every process on the console: the child
    # owns the interruption, this process only waits for its status.
    for name in ("SIGINT", "SIGBREAK"):
        number = getattr(signal, name, None)
        if number is not None:
            signal.signal(number, signal.SIG_IGN)
    child = subprocess.Popen(command, env=env)
    kernel32, handle = job
    kernel32.AssignProcessToJobObject(handle, int(child._handle))
    return child.wait()


def keep_gil_disabled() -> None:
    """Re-execute a command-line run once with ``PYTHON_GIL=0``.

    Call only from a command-line front door, before any heavy import and
    before any output that a re-exec would duplicate.  On POSIX ``exec``
    keeps the process id, so a supervisor that launched the command keeps
    tracking it; on Windows the run becomes a child this process waits on
    and is bound to (see the module docstring), and this process exits
    with the child's status.
    """
    command = reexec_command()
    if command is None:
        return
    env = dict(os.environ)
    env["PYTHON_GIL"] = "0"
    env[REEXEC_MARKER] = "1"
    # A stage bound to its launcher stays bound in its new image: same pid,
    # same parent, so it re-arms (gpuwm.parent_death).
    from gpuwm.parent_death import reexec_environment
    env.update(reexec_environment())
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (AttributeError, OSError, ValueError):
            pass
    if os.name == "posix":
        os.execve(sys.executable, command, env)
    job = _kill_on_close_job()
    if job is None:
        print(NO_JOB_WARNING, file=sys.stderr)
        return
    raise SystemExit(run_bound_child(command, env, job))


__all__ = ["MULTI_CARD_GIL_REFUSAL", "MULTI_CARD_GIL_WARNING", "NO_JOB_WARNING", "REEXEC_MARKER",
           "free_threaded_build", "gil_enabled", "multi_card_lock_reason",
           "multi_card_gil_warning", "refuse_multi_card_under_gil",
           "host_threads_report", "keep_gil_disabled", "reexec_command",
           "run_bound_child"]
