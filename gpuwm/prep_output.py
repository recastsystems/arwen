"""Human preparation progress, with complete diagnostics beside the bundle."""

from __future__ import annotations

import contextvars
import io
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time

from gpuwm.explain import explain_enabled, split
from gpuwm.command_output import AdapterOutputError, AdvisoryLines, DiagnosticLog, text_chunks
from gpuwm.thread_output import current_stream, redirect_output
# From the render layout, which the standalone preparation wheel stages,
# and at import rather than inside forecast_command: that call runs while
# the preparation's output is still held.
from gpuwm.render_layout import DEFAULT_RENDER_PRODUCTS

HEARTBEAT_SECONDS = 20.0
TAIL_SIZE = 32768

#: Set while a chain hosts this preparation (``gpuwm go``, ``gpuwm run-plan``):
#: the chain goes on to the forecast itself, or, under ``--prepare-only``,
#: names the next command from its one shared place
#: (``gpuwm.go_cli._prepare_only_finished``).  The preparer's own
#: ``gpuwm sim`` handoff line then said a second, different next step (3.0.8
#: usability round: the ICON route printed it and the GFS route printed none).
_HOSTED = contextvars.ContextVar("gpuwm_prep_hosted", default=False)


class hosted_by_chain:
    """Run a preparation as one stage of a chain (see :data:`_HOSTED`)."""

    def __enter__(self):
        self._token = _HOSTED.set(True)
        return self

    def __exit__(self, *_exc):
        _HOSTED.reset(self._token)
        return False


_TRACEBACK = "Traceback (most recent call last):"

#: A line in which a tool says that it failed.
_ERROR_LINE = re.compile(
    r"^(?:\S+: )?(?:error|fatal)\b|\bpanicked at\b", re.M | re.I)
_WARNING_LINE = re.compile(r"(?:\S+: )?(?:warning|note|info)\b", re.I)
_STYLING = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def child_refusal(diagnostic):
    """What a failed tool said before its launcher's ``CalledProcessError``, or "".

    That exception names only a command and its exit code.  It comes last,
    so a reader shown a stage's last lines never saw the tool's reason.
    A launcher that kept its tool's text to itself leaves only lines of its
    own there; with no error among them the exception is quoted as well.
    """

    said, found, launcher = str(diagnostic).rpartition(_TRACEBACK)
    stopped = re.search(
        r"^(?:subprocess\.)?CalledProcessError: .*", launcher, re.M)
    if not found or not said.strip() or not stopped:
        return ""
    words = failure_summary(said).strip()
    if _TRACEBACK in said or _ERROR_LINE.search(words):
        return words
    return f"{words}\n{stopped.group()}".strip()


def failure_summary(diagnostic):
    """Keep a bounded refusal paragraph, omitting Python stack frames."""

    said = child_refusal(diagnostic)
    if said:
        return said
    lines = split(diagnostic)[0].rstrip().splitlines()
    # A traceback's final exception can itself have several lines. Keep
    # all of that message, including its cause and next action.
    tracebacks = [i for i, line in enumerate(lines)
                  if line.startswith(_TRACEBACK)]
    if tracebacks:
        start = tracebacks[-1] + 1
        for index in range(start, len(lines)):
            if re.match(r"^[\w.]+(?::|$)", lines[index]):
                lines = lines[index:]
                break
        else:
            lines = []
    return "\n".join(lines[-8:])


def bounded_line(line, limit=1_000):
    """``line`` cut to ``limit`` characters, keeping its start and its end."""

    if len(line) <= limit:
        return line
    keep = (limit - len(" ... ")) // 2
    return f"{line[:keep]} ... {line[-keep:]}"


def tool_reason(said, tool=""):
    """Why a tool stopped, from its error text: one bounded line, or "".

    The line that says error, or else the last one under the tool's own
    name, opens the reason.  Warnings and progress before it and the usage
    text after it are left out: a reader shown the last lines of a tool
    that prints its usage never saw what it refused.
    """

    if isinstance(said, bytes):
        said = said.decode("utf-8", "replace")
    lines = [line for line in _STYLING.sub("", said or "").splitlines()
             if line.strip() and "RUST_BACKTRACE" not in line]
    if not lines:
        return ""
    if _TRACEBACK not in lines:
        opens = ([i for i, line in enumerate(lines) if _ERROR_LINE.search(line)]
                 or [i for i, line in enumerate(lines)
                     if tool and line.startswith(f"{tool}: ")
                     and not _WARNING_LINE.match(line)])
        if opens:
            lines = lines[opens[-1]:]
            usage = next((i for i, line in enumerate(lines)
                          if i and line.lower().startswith("usage")), 8)
            lines = lines[:min(usage, 8)]
    reason = failure_summary("\n".join(lines)).strip() or lines[-1]
    return bounded_line(" ".join(reason.split()))


class ToolFailed(subprocess.CalledProcessError, RuntimeError):
    """A tool stopped: its message is the tool's own reason.

    ``CalledProcessError`` says a command and an exit code and never the
    captured text.  Still one, for the callers that catch it.
    """

    def __init__(self, returncode, cmd, output=None, stderr=None, about=None):
        super().__init__(returncode, cmd, output, stderr)
        self.about = about

    def __str__(self):
        words = [self.cmd] if isinstance(self.cmd, (str, Path)) else self.cmd
        tool = Path(str(words[0])).name
        reason = tool_reason(self.stderr, tool.removesuffix(".exe"))
        if not reason:
            reason = "it gave no reason"
        elif _WARNING_LINE.match(reason):
            reason = f"it gave no reason; its last words: {reason}"
        how = (f"exit {self.returncode}" if self.returncode >= 0
               else f"signal {-self.returncode}")
        about = f" on {self.about}" if self.about is not None else ""
        return f"{tool} stopped{about} ({how}): {reason}"


def why_it_stopped(done, tool):
    """The sentence a refusal adds when ``tool`` failed its probe, or "".

    A refusal that only says "too old, rebuild it" is wrong for a tool that
    cannot start at all, on a missing system library for example.
    """

    if not done.returncode:
        return ""
    stopped = ToolFailed(done.returncode, [tool], stderr=getattr(done, "stderr", None))
    return f" {str(stopped).rstrip('.')}."


def run_tool(command, *, about=None, **options):
    """``subprocess.run`` for a tool whose text is kept.

    A failure raises :class:`ToolFailed`.  ``about`` names the file the
    tool was given, which its own message often leaves out.  Text is read
    as UTF-8, which the native programs write on every system: Windows
    would read it in its code page and lose a folder with an accent.
    """

    if options.get("text"):
        options.setdefault("encoding", "utf-8")
        options.setdefault("errors", "replace")
    try:
        return subprocess.run(command, check=True, capture_output=True, **options)
    except subprocess.CalledProcessError as error:
        raise ToolFailed(error.returncode, error.cmd, error.stdout,
                         error.stderr, about) from None


#: Characters a PowerShell word may carry unquoted.  Anything else is
#: quoted: # starts a comment, @ a splat, $ a variable, a comma builds an
#: array, and ~ is expanded for a native command on some hosts.
_POWERSHELL_BARE = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./\\:=-")

#: What PowerShell reads as a single quote: the ASCII one and the four
#: typographic ones.  Each is doubled inside a single-quoted string to
#: stand for itself, so a folder named with a curly apostrophe does not
#: end the string early.
_POWERSHELL_SINGLE_QUOTES = "'‘’‚‛"


def host_shell() -> str:
    """The shell a line printed on this machine is pasted into.

    PowerShell on Windows, the shell a Windows terminal opens and the one
    the install guide uses there; a POSIX shell everywhere else.
    """

    return "powershell" if os.name == "nt" else "posix"


def _powershell_word(word) -> str:
    word = str(word)
    # A word PowerShell could read as a number is quoted too: an
    # unquoted 0x10, 1kb or 1.10 reaches a native program as 16, 1024 or
    # 1.1.  "--" alone is the end-of-parameters token, and a dash word
    # holding a colon is a parameter that takes the next word as its
    # value.
    dash = word[:1] == "-"
    if (word and word != "--" and set(word) <= _POWERSHELL_BARE
            and not word[0].isdigit() and word[0] != "."
            and not (dash and (":" in word or word[1:2].isdigit()
                               or word[1:2] == "."))):
        return word
    for quote in _POWERSHELL_SINGLE_QUOTES:
        word = word.replace(quote, quote + quote)
    return "'" + word + "'"


def shell_word(word) -> str:
    """``word`` spelled so the reader's shell reads it back as one word.

    Every path inside a printed command goes through here.  A folder with a
    space, or a file a browser saved as ``case(1).toml``, otherwise makes a
    command that stops, or names another file, when it is pasted.  An ordinary
    path comes back as it is.
    """

    if host_shell() != "powershell":
        return shlex.quote(str(word))
    typed = _powershell_word(word)
    # cmd.exe knows no single quotes, and both Windows shells read double
    # ones.  A sign PowerShell expands inside them keeps the single quotes,
    # and so does a backslash that would take the closing quote with it.
    word = str(word)
    if typed != word and not set(word) & set('$`"\u201c\u201d\u201e') and not word.endswith("\\"):
        return '"' + word + '"'
    return typed


def shell_command(words, *, shell: str | None = None) -> str:
    """Display argv as one line for PowerShell on Windows and a POSIX shell elsewhere.

    ``shell`` names the other one explicitly (``"powershell"`` or
    ``"posix"``); omitted, it is :func:`host_shell`.  In PowerShell a
    quoted program is a string, not a command, so a line whose program
    needs quoting starts with the call operator ``&``.
    """

    shell = host_shell() if shell is None else shell
    if shell == "powershell":
        quoted = [_powershell_word(word) for word in words]
        prefix = "& " if quoted and quoted[0].startswith("'") else ""
        return prefix + " ".join(quoted)
    if shell != "posix":
        raise ValueError(f"no command-line spelling for shell {shell!r}")
    return shlex.join(map(str, words))


def forecast_command(args):
    """Use the existing schema-aware sim boundary; never ask users for hashes.

    The line draws pictures: ``--render-products`` with the same default
    set ``gpuwm go`` draws, so each output frame of every grid is drawn
    as it lands while the forecast runs.  Without it the printed line ran
    the forecast and drew nothing, although both runners draw frames as
    they land when asked.
    """
    from gpuwm import stage_cli

    root = Path(args.output_root)
    bundle = stage_cli.resolve_bundle(root)
    config = root / stage_cli.PREPARED_EXPERIMENT_CONFIG
    if not config.is_file():
        config = getattr(args, "experiment_config", None)
    if config is None or not Path(config).is_file():
        raise stage_cli.StageRefusal("The prepared experiment TOML is missing.")
    wps = root / stage_cli.PREPARED_WPS_NAMELIST
    if not wps.is_file():
        wps = getattr(args, "wps_namelist", None)
    outdir = root.with_name(root.name + "-forecast")
    stage_cli.sim_command(bundle, experiment_config=Path(config),
                          wps_namelist=wps, outdir=outdir,
                          render_products=DEFAULT_RENDER_PRODUCTS)
    words = ["gpuwm", "sim", str(root), "--experiment-config", str(config)]
    if bundle["layout"] == "single":
        words.extend(("--wps-namelist", str(wps)))
    words.extend(("--outdir", str(outdir),
                  "--render-products", DEFAULT_RENDER_PRODUCTS))
    return shell_command(words)


def preparation_only_handoff(root, missing):
    """What a finished preparation says where no forecast is installed."""

    return (f"prep: this installation prepares inputs only ({', '.join(missing)} "
            f"not installed), so it prints no forecast line.  The prepared tree "
            f"is {root}; `gpuwm sim` in a full gpuwm installation runs it.")


def run_preparation(args, launch):
    """Keep log failures distinct from preparer execution and argv retries."""
    try:
        return _run_preparation(args, launch)
    except (AdapterOutputError, BrokenPipeError) as error:
        try:
            print(f"prep: diagnostic output failed: {error}", file=sys.stderr)
        except (OSError, ValueError):
            pass  # A closed error pipe cannot carry its own refusal.
        return 74


def _run_preparation(args, launch):
    """Wrap only a validated, executing preparation; preserve its exit code."""
    from gpuwm import source_cli, stage_cli

    root = Path(args.output_root)
    terminal, errors = current_stream(sys.stdout), current_stream(sys.stderr)
    try:
        root.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix=root.name[:48] + "-prep-", suffix=".log",
                                           dir=root.parent)
    except OSError as error:
        print(f"prep: cannot write a log beside {root}: {error}. "
              "Choose a writable --output-root.", file=errors)
        return 73
    log_path = Path(name)
    explain = explain_enabled(args)
    tails = {"stdout": "", "stderr": ""}
    lock = threading.RLock()
    started = time.monotonic()
    finished = threading.Event()
    from gpuwm.prep_progress import PrepProgress, step_record
    from gpuwm.progress import PREP_EVENT_PARENT_ENV, relay_prep_record
    progress = PrepProgress()
    # A parent that reads step records off this program's output (a `gpuwm go`
    # stage, which runs `python -m gpuwm.source_cli` on the GFS chain) is told
    # each step line as it is written.  Kept to the log, the steps never left
    # this process, and the run page of a plain GFS run showed none of them.
    to_parent = os.environ.get(PREP_EVENT_PARENT_ENV) == "1"

    class Output(io.TextIOBase):
        def __init__(self, destination, channel, log):
            self.destination, self.channel, self.log = destination, channel, log
            self.pending = ""
            self.advisories = AdvisoryLines()

        def write(self, text):
            steps = []
            with lock:
                for chunk in text_chunks(text):
                    self.log.write(chunk)
                    tails[self.channel] = (tails[self.channel] + chunk)[-TAIL_SIZE:]
                    if explain:
                        self.destination.write(chunk)
                    self.pending += chunk
                    while "\n" in self.pending:
                        line, self.pending = self.pending.split("\n", 1)
                        record = step_record(line)
                        if record is not None:
                            steps.append(record)
                            if to_parent and not explain:
                                # Under --explain the line was passed on whole above.
                                print(line, file=errors, flush=True)
                        if explain:
                            continue
                        message = None if record is None else progress.event(record)
                        if message is not None:
                            print(f"prep: {message}", file=terminal, flush=True)
                        elif record is None:
                            said = self.advisories.shown(line)
                            if said is not None:
                                print(split(said)[0], file=errors, flush=True)
                    self.pending = self.pending[-TAIL_SIZE:]
            # The preparer is its own program, so its steps reached no
            # listener in this process: a run that hosts this preparation
            # (the staged route of `gpuwm run-plan`) hears each one here
            # and puts it on the run's stream.  Said outside the lock, so a
            # listener that writes cannot wait on this output.
            for record in steps:
                relay_prep_record(record)
            return len(text)

        def flush(self):
            with lock:
                if not self.log.closed:
                    self.log.flush()
                if not self.destination.closed:
                    self.destination.flush()

    def heartbeat():
        while not finished.wait(HEARTBEAT_SECONDS):
            print(f"prep: {progress.label} ({time.monotonic() - started:.0f} s total)",
                  file=terminal, flush=True)

    print(f"prep: preparing {root}\nDetails: {log_path}", file=terminal, flush=True)
    with DiagnosticLog(os.fdopen(descriptor, "w", encoding="utf-8", buffering=1)) as log:
        worker = threading.Thread(target=heartbeat, name="prep-progress", daemon=True)
        worker.start()
        try:
            output = Output(terminal, "stdout", log)
            error_output = Output(errors, "stderr", log)
            with redirect_output(output, error_output), \
                    source_cli.redirect_adapter_output(output, error_output):
                code = launch()
                if log.failure is not None:
                    code = 74
        finally:
            finished.set()
            worker.join()
        if code:
            diagnostic = tails["stderr"] or tails["stdout"]
            summary = failure_summary(diagnostic)
            if not explain and summary:
                print(summary, file=errors)
            print(f"prep: failed (exit {code}). Details: {log_path}", file=errors)
            return code
        print(f"prep: complete ({time.monotonic() - started:.1f} s).", file=terminal)
        # The standalone RW-WPS package carries no forecast runner, and
        # resolving the bundle imports both: every finished preparation
        # there ended in an ImportError after "prep: complete".
        missing = stage_cli.missing_forecast_runners()
        if missing:
            print(preparation_only_handoff(root, missing), file=terminal)
            return code
        try:
            command = forecast_command(args)
        except (stage_cli.StageRefusal, OSError, ValueError) as error:
            log.write(f"Forecast handoff: {error}\n")
            import textwrap
            reason = textwrap.shorten(" ".join(split(str(error))[0].split()), width=500)
            print(f"prep: cannot start the forecast: {reason}\nDetails: {log_path}",
                  file=errors)
        else:
            if not _HOSTED.get():
                print(f"Run the forecast:\n  {command}", file=terminal)
    return code
