"""ArWen+: fused fast paths for regional domains (``ARWEN_PLUS=1``, and the default of fast numerics).

EXPERIMENTAL, opt-in, off by default.  With the switch off no line of this family runs: every caller asks
:func:`on` first and takes its ordinary path, and no kernel source is composed differently.

WHAT IT TURNS ON.  ``ARWEN_PLUS=1`` (or ``--arwen-plus``) turns on the parts of :data:`PARTS` and, as
:func:`activate` does it at a forecast's door, ``GPUWM_FWD_SPEED_ALL=1`` (docs/regional-fast.md).  A part is
turned off by name with ``=0``; set to ``1`` without ``ARWEN_PLUS`` it does nothing.

WHAT IT RUNS ON.  Each domain of a run, nests included, takes the parts its own configuration allows
(:data:`PART_SUITE`): the dynamics' parts whatever its physics, a physics part where the domain runs that scheme.
What a domain does not take runs the ordinary kernel, and the run prints one line a domain saying which.  A run that
no part holds (:func:`unsupported`) is ordinary throughout; asked for by name it is refused before anything is
fetched or prepared.  A card's slab under ``[devices]`` and a tile under ``[tiles]`` step a window that carries a whole
step's halo, so the fused step runs in the window as it runs on a domain; no fused kernel reads further than the
ordinary ones it replaces.

THE ENGINE'S FIXES.  Most kernels here are composed from the engine's own kernel text at load, so a fix made
there is in them.  The ones written out by hand (the GSD 4.1 boundary layer, gpuwm.core.arwen_plus_mynn, and the
dynamics' fused sweeps) carry the corrections their ordinary twins have; tests/test_arwen_plus_gpu.py runs each beside
its ordinary twin on a card.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from itertools import count

from gpuwm.core import settled
from gpuwm.core.settled import by_configuration, card

ENV = "ARWEN_PLUS"
OPTION = "--arwen-plus"

#: The commands that take :data:`OPTION`.
COMMANDS = ("go", "run", "sim", "resume", "branch", "ensemble", "downscale")

#: The parts ``ARWEN_PLUS=1`` turns on; each is turned off by its own name set to 0.
PARTS = {
    "ARWEN_PLUS_ADVECTION": "momentum and theta advection in two launches a stage",
    "ARWEN_PLUS_MIXING": "horizontal Smagorinsky mixing and the sixth-order filter in one pass",
    "ARWEN_PLUS_RK3_SLOW": "the slow tendencies, the held tendencies and the small-step finish, fused",
    "ARWEN_PLUS_ACOUSTIC": "the acoustic step without register spills, and its mean mass fluxes",
    "ARWEN_PLUS_SCALARS": "moisture and the other scalars transported several to a launch",
    "ARWEN_PLUS_TEMPO": "TEMPO v3.2.5 in binary32 with dry columns skipped",
    "ARWEN_PLUS_MYNN": "the GSD 4.1 MYNN boundary layer in binary32 with fused launches",
    "ARWEN_PLUS_RADIATION": "the legacy RRTMG longwave's and HAILCAST's math library in binary32",
    "ARWEN_PLUS_LAND": "RUC's fused land step compiled for a lower register count",
}

#: Other experimental switches a run cannot have beside this one, and what would break.
CONFLICTS = {
    "GPUWM_RK3_GRAPH": "its replay reads the step length from a device buffer that the fused kernels do not read",
    "GPUWM_MYNN_W30": "its boundary layer is another transport solve, which the fused MYNN would replace",
    "GPUWM_MICRO_W30": "its TEMPO is another source, which the fused TEMPO would replace",
    "GPUWM_STORM_SCALE_FAST": "the fused steps hold no term for physics kept between steps",
    "GPUWM_MULTIRATE_PHYSICS": "the fused steps hold no term for physics kept between steps",
}

#: What a door writes in ``ARWEN_PLUS`` when the run takes it because nothing was set.
DEFAULT_WORD = "default"

#: The most scalars whose lateral tendency the packed transport holds; a domain with more keeps the ordinary route.
SCALAR_FRAMES = 16

_SETTLED: list[str] = []
_DOMAINS: list[str] = []
_MEMBERS: list[bool] = []
_SAID: set[str] = set()

# (inside an offline child scope, selected LES config). Cache only immutable
# RunConfig selectors. Proof modes and speed switches remain live checks.
class _ChildScope:
    """That pair, on every thread of the run.

    BREAKAGE PREVENTED: a ContextVar alone is empty on a new thread. The slabs
    of a nest over several cards step on threads of their own: they were told
    "no nest", took the kernels of a main domain and wrote other numbers than
    the whole nest (392 of 1,382 arrays after 40 steps). The other settings of
    the scope, its environment and its parts, hold for the whole process.

    A thread that carries a value of its own (the scope was opened on it, or
    it runs in a copied context, as the members of an ensemble do) keeps it.
    Any other thread takes the value of the scope opened last.
    """

    def __init__(self):
        self._own = ContextVar("arwen_plus_offline_child", default=None)    # (the pair, its scope)
        self._open = []         # [pair, key, the suite of its nests, that of the scope around it, how many settled] each

    def get(self):
        own = self._own.get()
        if own is not None:
            return own[0]
        scopes = self._open
        return scopes[-1][0] if scopes else (False, None)

    def _scope(self):
        """The scope this thread is in: its own, or the one opened last."""
        own = self._own.get()
        return own[1] if own is not None else self._open[-1] if self._open else None

    def set(self, value):
        """The configuration this scope settled on."""
        scope = self._scope()
        scope[0] = value
        self._own.set((value, scope))

    def suite(self):
        """What was settled for the nests of this scope: a :class:`_Suite`, None before the first one, and
        :data:`_SEVERAL` once two of them were settled differently."""
        scope = self._scope()
        return None if scope is None else scope[2] or scope[3]

    def settle(self, suite, before=None):
        """Keep ``suite`` for the nests of this scope.  ``before`` is what the same nest was settled on until now: the only
        nest of a scope may change its mind (:func:`gpuwm.downscale_pricing.price_child`) and stays the only one."""
        scope = self._scope()
        if scope is not None:
            suite.scope = scope[1]
            alone = before is not None and scope[2] is before and scope[4] == 1
            scope[4] += not alone
            scope[2] = suite if (scope[2] is None or alone
                                 or scope[2] is not _SEVERAL and scope[2].same(suite)) else _SEVERAL

    def holds(self, suite):
        """Whether ``suite`` was settled in a scope that is still open, or outside of any."""
        return suite.scope is None or any(scope[1] == suite.scope for scope in self._open)

    def enter(self):
        own = self._own.get()
        around = own and (own[1][2] or own[1][3])       # the run opens a scope of its own inside that of its command
        scope = [(True, None), (os.getpid(), next(_SCOPES)), None, around if isinstance(around, _Suite) else None, 0]
        token = self._own.set((scope[0], scope))
        self._open = [*self._open, scope]
        return scope, token

    def leave(self, entered):
        scope, token = entered
        self._open = [other for other in self._open if other is not scope]
        self._own.reset(token)


_SCOPES = count(1)
_OFFLINE_CHILD = _ChildScope()


class _Suite:
    """What :func:`settle_child` settled for one nest.  It goes with the configuration of the nest and of its windows and
    slabs (``RunConfig.settled_suite``), so two nests of one process each keep their own.

    BREAKAGE PREVENTED: the answer stood in the environment and in this module, for the whole process.  A nest without a
    default suite, settled second, took the fused steps away from the first."""

    __slots__ = ("word", "off", "parts", "les", "domains", "why", "scope", "ordered")

    def __init__(self, word, off=frozenset(), parts=None, les=False, domains=(), why=(), scope=None, ordered=False):
        self.word = word            # what ARWEN_PLUS says for this nest; None: nothing
        self.off = off              # the parts it runs without
        self.parts = parts          # its row of _CHILD_SETS under the aerosol-aware scheme
        self.les = les              # it takes the ordered moist stage of a large-eddy nest
        self.domains, self.why = domains, why       # lines for the report
        self.scope = scope
        self.ordered = ordered      # its joined transport keeps the words of the ordinary launches (ordinary_words)

    def but(self, **said):
        return _Suite(**{name: getattr(self, name) for name in self.__slots__} | said)

    def same(self, other):
        return all(getattr(self, name) == getattr(other, name) for name in ("word", "off", "parts", "les", "ordered"))

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


class NestNotSettled(RuntimeError):
    """Nests of one scope were settled differently, and a question does not say which of them it is about."""


_SEVERAL = object()
#: The suite of the nest that this thread settles, builds or steps (:func:`in_nest`).
_NEST = ContextVar("arwen_plus_nest", default=None)


def _held():
    """The suite that answers here, None where the answer is the one of the process, or :data:`_SEVERAL`."""
    return _NEST.get() or _OFFLINE_CHILD.suite()


settled.nest = _held


def _suite():
    """The suite that answers here, or None where the answer is the one of the process."""
    held = _held()
    if held is _SEVERAL:
        raise NestNotSettled(
            "nests of this scope run different parts of the fast steps, and this question does not say which nest it is "
            "about: settle each with arwen_plus.settle_child(cfg), and build it, step it and write it inside "
            "arwen_plus.in_nest(cfg)")
    return held


def _own_suite(cfg):
    suite = getattr(_run_of(cfg), "settled_suite", None)
    return suite if suite is not None and (suite is _NEST.get() or _OFFLINE_CHILD.holds(suite)) else None


@contextmanager
def in_nest(cfg):
    """Questions without a configuration (kernels, work planes, chunk widths) are about the nest of ``cfg`` in here.

    A step does this itself (:func:`of_its_nest`).  Whoever builds several nests in one process, or writes their files,
    does it around each.  Without a settled suite in ``cfg`` nothing changes."""
    suite = _own_suite(cfg)
    if suite is None or suite is _NEST.get():
        yield
        return
    token = _NEST.set(suite)
    try:
        with settled.outside_the_step():
            yield
    finally:
        _NEST.reset(token)


def these_parts(*parts) -> _Suite:
    """What :func:`with_parts` takes: these parts of :data:`PARTS` on, every other off.  Keep the one object for a run."""
    unknown = sorted(set(parts) - set(PARTS))
    if unknown:
        raise ValueError(f"no such part of ArWen+: {', '.join(unknown)}; the parts are {', '.join(PARTS)}")
    return _Suite("1", off=frozenset(PARTS) - frozenset(parts))


@contextmanager
def with_parts(suite):
    """Questions about the parts are answered by ``suite`` (:func:`these_parts`) in here, on this thread.

    For a host that runs ArWen's columns inside a model of its own (woof-nam, gpuwm-hex) and wants a part for one suite.
    BREAKAGE PREVENTED: such a host wrote ``ARWEN_PLUS=1`` into the environment, and every other suite, nest and member
    of the process ran other kernels from then on.  ``ARWEN_PLUS=0``, or a part set to 0, still turns it off."""
    token = _NEST.set(suite)
    try:
        with settled.outside_the_step():
            yield
    finally:
        _NEST.reset(token)


@contextmanager
def beside_others():
    """What is settled in here is this thread's own: for the preparations of an ensemble, which run side by side.

    THE BREAKAGE THIS PREVENTS (31 Dec 2026): each of 16 members decided about its own configuration in the environment of
    the process that prepared them all.  One of them ended with ``KeyError: 'ARWEN_PLUS'`` because another had just taken
    the word out, and the ensemble with it."""
    token = _NEST.set(_NEST.get() or _Suite(os.environ.get(ENV), _RUN_OFF, _CHILD_PARTS))
    try:
        yield
    finally:
        _NEST.reset(token)


def of_its_nest(step):
    """``step(state, cfg, ...)`` inside :func:`in_nest`."""
    @wraps(step)
    def stepped(state, cfg, *args, **kwargs):
        with in_nest(cfg):
            return step(state, cfg, *args, **kwargs)
    return stepped


def _of_its_nest(question):
    """``question(..., cfg)`` with the suite of the nest that ``cfg`` belongs to."""
    @wraps(question)
    def asked_for(*args, **kwargs):
        suite = _own_suite(kwargs["cfg"] if "cfg" in kwargs else args[-1])
        if suite is None or suite is _NEST.get():
            return question(*args, **kwargs)
        token = _NEST.set(suite)
        try:
            return question(*args, **kwargs)
        finally:
            _NEST.reset(token)
    return asked_for


def _hold(**said):
    """Keep what was settled: for the nest that is being settled (:func:`settle_child`), else for the process."""
    global _RUN_OFF
    nest = _NEST.get()
    if nest is not None:
        _NEST.set(nest.but(**{name: frozenset(value) if name == "off" else tuple(value) if name in ("domains", "why")
                              else value for name, value in said.items()}))
        return
    if "word" in said:
        os.environ.pop(ENV, None) if said["word"] is None else os.environ.__setitem__(ENV, said["word"])
    if "off" in said:
        _RUN_OFF = frozenset(said["off"])
    if "domains" in said:
        _DOMAINS[:] = said["domains"]
    if "why" in said:
        _SETTLED[:] = said["why"]


def _off():
    """The parts that are off here."""
    suite = _suite()
    return _RUN_OFF if suite is None else suite.off


def _child_parts():
    suite = _suite()
    return _CHILD_PARTS if suite is None else suite.parts


def _les_selected() -> bool:
    """The nest that asks takes the ordered moist stage."""
    suite = _suite()
    return _OFFLINE_CHILD.get()[1] is not None if suite is None else suite.les


def _raw(name: str, environ=None) -> str:
    """The word of a switch.  What a nest settled on stands in the place of ``ARWEN_PLUS``, unless that is set off."""
    raw = (os.environ if environ is None else environ).get(name, "").strip().lower()
    if name == ENV and environ is None and raw not in _FALSY and (suite := _suite()) is not None:
        return (suite.word or "").strip().lower()
    return raw


_TRUTHY = frozenset(("1", "true", "yes", "on"))
_FALSY = frozenset(("0", "false", "no", "off"))


def set_off() -> bool:
    """``ARWEN_PLUS`` is off: set so by name, or settled so for the one nest there is."""
    held = _held()
    return (os.environ.get(ENV, "").strip().lower() in _FALSY
            or isinstance(held, _Suite) and (held.word or "").strip().lower() in _FALSY)


def _word(name: str, environ=None) -> bool | None:
    # Two diff6 launchers consult the part word directly, without a config.
    # Keep those launches ordinary too when LES has disabled the mixing part.
    if (environ is None and name == "ARWEN_PLUS_MIXING"
            and _les_selected() and name in _off()):
        return False
    raw = _raw(name, environ)
    if not raw:
        return None
    if raw in _TRUTHY or (name == ENV and raw == DEFAULT_WORD):
        return True
    if raw in _FALSY:
        return False
    raise ValueError(f"{name} takes 1 or 0, got {raw!r}")


def asked(environ=None) -> bool:
    """``ARWEN_PLUS`` was set on by name (or by ``--arwen-plus``), not by a door's default."""
    return _raw(ENV, environ) in _TRUTHY


def default_reasons(exp) -> list[str]:
    """Why a run with nothing set does not take ArWen+; ``[]`` when it does."""
    said = [f"{name}=1 is set" for name in CONFLICTS if os.environ.get(name, "").strip().lower() in _TRUTHY]
    from gpuwm.ensemble.runtime_context import current_session
    if current_session() is not None and not _MEMBERS:
        said.append("members that share packed launches")
    return said + unsupported(exp)


def _hosts_members() -> bool:
    """This process runs an ensemble's members and :func:`settle_members` has decided for them all."""
    return bool(_MEMBERS)


def settle_members(experiments, *, packed) -> None:
    """One decision for every member a process hosts, before any is priced or started.

    Members run in threads of one process and the switch is the process's, so a member that decided for itself could
    turn the parts off in the middle of another's step.  ``packed`` members (gpuwm.ensemble.batch_moist_dycore) step
    in launches of their own and take none of these parts; it is a function where finding out reads every member's
    settings, called only when a decision needs it."""
    _MEMBERS.clear()
    _SETTLED.clear()
    from types import SimpleNamespace
    experiments = list(experiments)


    def reasons():
        if packed() if callable(packed) else packed:
            return ["members that share packed launches"]
        return list(dict.fromkeys(phrase for exp in experiments for phrase in unsupported(exp)))

    if asked():
        refuse_conflicts()
        said = reasons()
        if said:
            raise ValueError(f"{ENV}=1 does not run this ensemble: {'; '.join(said)}. The words in brackets are what "
                             f"it runs (docs/arwen-plus.md); unset {ENV} to run it as configured")
    elif _word(ENV) is False:
        return
    else:
        os.environ.pop(ENV, None)
        from gpuwm.core import regional_speed
        if not regional_speed.fast_defaults_active() or regional_speed._adjoint_attached():
            return
        said = reasons() + [f"{name}=1 is set" for name in CONFLICTS if os.environ.get(name, "").strip().lower() in _TRUTHY]
        if said:
            _SETTLED[:] = said
            _MEMBERS.append(False)
            say_not_used("; ".join(said))
            return
        os.environ[ENV] = DEFAULT_WORD
    _MEMBERS.append(True)
    _settle_parts(SimpleNamespace(domains=[dc for exp in experiments for dc in getattr(exp, "domains", ())]))


def hosts_members(function):
    """Decorates the call that hosts an ensemble: what :func:`settle_members` decided in it ends with it."""
    import functools

    @functools.wraps(function)
    def hosted(*args, **kwargs):
        global _RUN_OFF
        off = _RUN_OFF
        with environment_scope():
            try:
                return function(*args, **kwargs)
            finally:
                _MEMBERS.clear()
                _RUN_OFF = off
    return hosted


def settle_default(exp) -> None:
    """At a forecast's door, with ``ARWEN_PLUS`` unset: on where its kernels hold the configuration.

    Elsewhere the run takes the binary32 parts of docs/regional-fast.md, and one line says why; no run is refused
    for it.  The decision is the word ``default`` in ``ARWEN_PLUS``, so the processes this one starts inherit it,
    and each door decides again for its own configuration."""
    if _word(ENV) is False or asked():
        return
    if _hosts_members():
        if _MEMBERS[0]:
            say_domains(exp)
        return
    from gpuwm.ensemble.runtime_context import current_session
    if current_session() is not None:
        # An ensemble's outer door, before its members' inputs exist: settle_members decides for them and says it.
        return
    _hold(word=None)
    from gpuwm.core import regional_speed
    if not regional_speed.fast_defaults_active() or regional_speed._adjoint_attached():
        return
    said = default_reasons(exp)
    _hold(why=said)
    if not said:
        _hold(word=DEFAULT_WORD)
        _settle_parts(exp)
        say_domains(exp)
        return
    say_not_used("; ".join(said))


def say_not_used(why: str) -> None:
    if why in _SAID:
        return
    _SAID.add(why)
    import sys
    print(f"note: ArWen+ is not used by this run: {why}. It takes the other binary32 fast parts "
          "(docs/arwen-plus.md)", file=sys.stderr, flush=True)


@contextmanager
def priced_for(exp):
    """The memory estimate of ``exp`` counts the work planes the run will hold, without saying the decision."""
    if _hosts_members():
        yield
        return
    nest = _suite()
    if nest is not None:
        token = _NEST.set(nest)
        try:
            _price_for(exp)
            yield
        finally:
            _NEST.reset(token)
        return
    before, off = os.environ.get(ENV), _RUN_OFF
    _price_for(exp)
    try:
        yield
    finally:
        _hold(word=before, off=off)


def _price_for(exp):
    if _word(ENV) is not False and not asked():
        from gpuwm.core import regional_speed
        _hold(word=None)
        if regional_speed.fast_defaults_active() and not default_reasons(exp):
            _hold(word=DEFAULT_WORD)
    if requested():
        _settle_parts(exp)


def pricing_context() -> tuple:
    """The switches a price is taken under, to be compared with those of another one."""
    return os.environ.get(ENV), _RUN_OFF, _OFFLINE_CHILD.get(), _CHILD_PARTS


def default_record(environ=None) -> dict:
    """What a run's report says: ArWen+ on, or why not."""
    suite = _suite() if environ is None else None
    domains, why = (_DOMAINS, _SETTLED) if suite is None else (suite.domains, suite.why)
    if requested(environ):
        return {"on": True, "domains": list(domains)} if domains else {"on": True}
    return {"on": False, "why": list(why)} if why else {"on": False}


def _scope():
    """What an answer about a part rests on besides the switches and the configuration."""
    return (_OFFLINE_CHILD.get(), _CHILD_PARTS, _held()), (card(), _RUN_OFF)


def requested(environ=None) -> bool:
    """``ARWEN_PLUS`` is set on, by the environment or by what the nest settled on."""
    return _word(ENV, environ) is True


@_of_its_nest
@by_configuration(rests_on=_scope)
def on(part: str, cfg=None) -> bool:
    """Whether this launch takes ``part``'s fused path: on the domain ``cfg`` configures when it is given (every
    launch of the dynamics gives it), for the run's modules and shared work planes when it is not.

    False, with no word said, with the switch off, with the part set to 0, under strict numerics or WRF-exact,
    and while the regional adjoint's tape or seams are attached (the tape has no rules for these kernels).  A
    forecast asked to run strict with the switch on never gets here: its door refuses it
    (:func:`gpuwm.core.regional_speed.door`).
    """
    if not _raw(ENV):
        return False
    if not requested() or _word(part) is False or part in _off():
        return False
    if cfg is None and _les_selected() and not _les_fast():
        return False
    if cfg is not None and not holds(part, cfg):
        return False
    if (part == "ARWEN_PLUS_SCALARS" and cfg is not None and _les_selected()
            and not les_child(_run_of(cfg))):
        # A window of a large-eddy nest is asked with its own size. Where the
        # ordered stage does not take it, the general joined form would add
        # the terms in another order than the whole nest: ordinary launches.
        # The other parts have one form each, on or off for the whole run.
        return False
    from gpuwm.core import regional_speed
    return not (regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict"
                or regional_speed._adjoint_attached())


def activate() -> None:
    """At a forecast's door: ``ARWEN_PLUS=1`` brings ``GPUWM_FWD_SPEED_ALL=1`` with it unless that is set."""
    if asked() and not os.environ.get("GPUWM_FWD_SPEED_ALL", "").strip():
        os.environ["GPUWM_FWD_SPEED_ALL"] = "1"


def add_argument(parser) -> None:
    """Register :data:`OPTION` on a forecast command."""
    parser.add_argument(
        OPTION, action="store_true", dest="arwen_plus",
        help="EXPERIMENTAL: ArWen+, the fused fast paths, on every domain whose configuration they hold; a run "
             "they hold no part of is refused by name before anything is fetched "
             "(docs/arwen-plus.md). The same as ARWEN_PLUS=1")


def take_argument(args) -> None:
    if getattr(args, "arwen_plus", False):
        os.environ[ENV] = "1"


@contextmanager
def environment_scope():
    """Give back what one command's option or :func:`activate` set, so the next command in this process is its
    own."""
    names = (ENV, "GPUWM_FWD_SPEED_ALL")
    before = {name: os.environ.get(name) for name in names}
    from gpuwm.core.storm_start import notice_scope
    try:
        with notice_scope():
            yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def offline_child_scope():
    """Keep plan review, tile sizing and the child solver on the same settings."""
    from gpuwm.core import regional_speed
    global _CHILD_PARTS, _RUN_OFF
    saved = _RUN_OFF, list(_DOMAINS), list(_SETTLED), _CHILD_PARTS
    _CHILD_PARTS = None
    entered = _OFFLINE_CHILD.enter()
    with environment_scope():
        try:
            # The CLI has entered arwen_door_scope already. A library caller
            # that never entered it must keep its original arithmetic.
            if (asked() or regional_speed.strict_requested()
                    or os.environ.get(regional_speed.FAST_DEFAULTS_ENV, "").strip()):
                regional_speed.door()
            yield
        finally:
            _RUN_OFF = saved[0]
            _DOMAINS[:] = saved[1]
            _SETTLED[:] = saved[2]
            _CHILD_PARTS = saved[3]
            _OFFLINE_CHILD.leave(entered)


@_of_its_nest
@by_configuration(rests_on=_scope)
def les_child(cfg) -> bool:
    """The offline LES suite that can use the ordered moist stage.

    Match review and execution, including a copied RunConfig. Leave the
    general forecast, other closures, observers and proof modes alone.
    The packed stages move moisture and optionally TKE. TKE keeps its own limiter.
    """
    from gpuwm.core import les_fast
    if not les_fast.selected("ROUTES", cfg):
        return False
    scoped, selected = _OFFLINE_CHILD.get()
    if not scoped or getattr(cfg, "km_opt", None) not in (2, 3):
        return False
    if _word(ENV) is False or not _les_fast():
        return False
    return selected is cfg or _les_suite(cfg)


@_of_its_nest
@by_configuration(rests_on=_scope)
def les_inner(cfg) -> bool:
    """A moist-theta large-eddy nest inside a running forecast: its moisture and TKE take the ordered stage of
    :func:`les_child`. One with dry theta has the general packed stage already, which adds its terms in another
    order and is as quick (3 km parent, 333 m nest of 198 x 198: 29 ms a step against 31).

    It opens that stage and nothing else: the dry step of the nest and every part of its parent stay as the run
    settled them (:func:`moist_part`). The edge of moisture comes from the table the parent fills in each step, as
    in the general packed stage. TKE has no table in either kind of nest, only its flow boundary.
    """
    from gpuwm.core import les_fast
    if (not les_fast.inner_nest(cfg) or getattr(cfg, "use_theta_m", 0) != 1
            or not les_fast.selected("ROUTES", cfg)):
        return False
    if _word(ENV) is False or _word("ARWEN_PLUS_SCALARS") is False or not _les_fast():
        return False
    return _les_suite(cfg, inner=True)


def _les_suite(cfg, *, inner=False) -> bool:
    """The settings :func:`les_child` takes, without the scope and the switches of the run."""
    from gpuwm.config import RunConfig
    from gpuwm.core import les_fast
    if not isinstance(cfg, RunConfig):
        return False
    # Each adaptive step of a running nest passes its own dt to the ordered stage and its live clock
    # to the boundary table. The number of acoustic substeps does not enter either calculation.
    if cfg.use_adaptive_time_step:
        if not inner or cfg.km_opt != 2:
            return False
    elif cfg.time_step_sound != 4:
        return False
    return (cfg.diff_opt == 2 and cfg.mix_isotropic == 1 and not cfg.bl_pbl_physics
            and les_fast.forced_edges(cfg)
            and (cfg.use_theta_m == 1 or cfg.use_theta_m == 0 and les_fast._storm_nest(cfg))
            and cfg.moist and cfg.moist_cq
            and ((cfg.mp_physics == 18 and cfg.nssl_2moment_on == cfg.nssl_ccn_on
                  == cfg.nssl_density_on == cfg.nssl_hail_on == -1)
                 or les_fast._storm_nest(cfg))
            and not (cfg.nssl_3moment or cfg.chem_sets or cfg.tracer_opt or cfg.madwrf_opt)
            and cfg.rk_ord == 3 and cfg.h_sca_adv_order == cfg.h_mom_adv_order == 5
            and cfg.moist_adv_opt == cfg.scalar_adv_opt == cfg.momentum_adv_opt == cfg.tke_adv_opt == 1
            and les_fast.vertical_transport(cfg) and cfg.zadvect_implicit_variant == "wrf_471"
            and not (cfg.dfi_opt or cfg.obs_nudge_opt or cfg.tke_budget)
            # The stage takes the number of edge rows as an argument. The next line bounds it by the nest's own size.
            and cfg.spec_zone == 1 and cfg.relax_zone >= 1
            and min(cfg.nx, cfg.ny) > max(6, 2 * cfg.relax_zone)
            and 3 <= cfg.nz < 65535 and (cfg.nz + 1) * (cfg.ny + 1) * (cfg.nx + 1) < 2**30
            and not (cfg.mix_full_fields or cfg.hmix_k_diag or cfg.m_opt)
            and not (cfg.cu_physics or cfg.shcu_physics or cfg.bl_mynn_mixscalars or cfg.bl_mynn_tkeadvect)
            and cfg.sf_sfclay_physics == 5 and cfg.sf_surface_physics == 3 and cfg.num_soil_layers == 9
            and not cfg.sf_surface_mosaic and not cfg.sf_urban_physics
            and les_fast.rte_rrtmgp(cfg))


def les_roll_tke() -> bool:
    """Allow a qualified LES rolling driver to carry its TKE row."""
    return os.environ.get("GPUWM_LES_ROLL_TKE", "1") == "1"


def _les_fast() -> bool:
    from gpuwm.core import regional_speed as rs
    return (rs.fast_defaults_active() and rs._mode_now() == "fast"
            and not rs.wrf_exact_requested() and not rs._adjoint_attached()
            and all(rs.requested_by(key) is not None for key in (
                "GPUWM_DYCORE_FAST_ADVECTION", "GPUWM_DYCORE_FAST_SLOW",
                "GPUWM_DYCORE_FAST_ACOUSTIC")))


def _automatic_child(cfg) -> bool:
    """Check the child itself, including a resumed or tiled run, at both doors.

    A nest with moist theta takes the parts a main domain takes (:func:`moist_coordinates`); each part still answers
    for its own settings (:func:`holds`), and a suite outside :data:`_CHILD_SETS` keeps the words of its ordinary
    steps (:func:`ordinary_words`).  So does one with dry theta (:func:`dry_child`), to rounding.
    """
    if planned_child(cfg) or dry_child(cfg):
        return True
    # THE BREAKAGE: only Thompson (8) and NSSL (18) with the MYNN of WRF 4.6.1, RUC and RTE counted.  Every other
    # suite of a downscale nest ran each step on the ordinary kernels, though the same suite on a main domain did not.
    # Nudging to observations stays ordinary: no nest with it was compared.
    return moist_coordinates(cfg) and not cfg.obs_nudge_opt


def dry_child(cfg) -> bool:
    """A nest with dry theta below a boundary-layer scheme: the parts a main domain with its settings takes.

    THE BREAKAGE: with dry theta only the aerosol-aware row of :data:`_CHILD_SETS` counted.  A 1 km nest of a suite with
    TEMPO took the ordinary steps, 470 ms each where a main domain of its size and suite takes 330.
    A nest without a boundary-layer scheme answers in :func:`les_child`.
    """
    return (not getattr(cfg, "use_theta_m", 0) and bool(getattr(cfg, "bl_pbl_physics", 0))
            and bool(getattr(cfg, "specified", False)) and not getattr(cfg, "nested", False)
            and not getattr(cfg, "obs_nudge_opt", 0) and any(holds(part, cfg) for part in DYNAMICS))


def planned_child(cfg) -> bool:
    """A nest with a row in :data:`_CHILD_SETS`, or the ordered moist stage of a large-eddy nest.

    The storage plans of :mod:`gpuwm.core.child_memory` for Thompson (8) and NSSL (18) are measured with these.  The
    aerosol-aware scheme has a plan of its own, :mod:`gpuwm.core.aerosol_resident`; every other nest with the parts is
    priced by the general inventory."""
    if les_child(cfg):
        return True
    if not getattr(cfg, "use_theta_m", 0):
        return aerosol_row(cfg) and not cfg.use_adaptive_time_step
    # The general forecast gates also allow other orders, WENO, implicit
    # vertical transport and different physics. No storage plan is
    # measured with those, and none with diff_opt = 2.
    return (moist_coordinates(cfg) and cfg.diff_opt == 1
            and _child_set(cfg) is not None
            and cfg.moist and cfg.moist_adv_opt == cfg.scalar_adv_opt == 1
            and cfg.v_sca_adv_order == cfg.v_mom_adv_order == 3
            and not cfg.zadvect_implicit and not cfg.use_adaptive_time_step
            and not cfg.cu_physics and not cfg.shcu_physics and not cfg.obs_nudge_opt
            and cfg.ra_physics == 4 and cfg.ra_rrtmg_variant == "rte-rrtmgp"
            and cfg.ra_lw_physics in (-1, 4) and cfg.ra_sw_physics in (-1, 4))


def aerosol_row(cfg) -> bool:
    """The dry-theta nest of the HRRR recipes, on a fixed or a variable step: it keeps the parts of its own row."""
    return (getattr(cfg, "mp_physics", None) == 28 and not cfg.use_theta_m
            and cfg.specified and not cfg.nested and not cfg.dfi_opt and not cfg.chem_sets
            and cfg.moist and cfg.moist_cq and cfg.momentum_adv_opt == 1
            and cfg.moist_adv_opt == cfg.scalar_adv_opt == 1 and not cfg.obs_nudge_opt
            and not cfg.cu_physics and not cfg.shcu_physics
            and _child_set(cfg) is not None)


#: One downscale child of each kind that takes the fused steps, beside its row of :data:`_CHILD_SETS`.  Only the words
#: of :func:`child_line` come from here; :func:`_automatic_child` decides.
_CHILD_COMMON = {
    "specified": True, "nested": False, "dfi_opt": 0, "chem_sets": "", "moist": True, "moist_cq": True,
    "moist_adv_opt": 1, "scalar_adv_opt": 1, "momentum_adv_opt": 1, "use_adaptive_time_step": False,
    "obs_nudge_opt": 0, "cu_physics": 0, "shcu_physics": 0, "h_mom_adv_order": 5, "h_sca_adv_order": 5,
    "zadvect_implicit_variant": "wrf_471"}
_CHILD_MOIST = {
    **_CHILD_COMMON, "use_theta_m": 1, "v_mom_adv_order": 3, "v_sca_adv_order": 3, "zadvect_implicit": 0,
    "ra_physics": 4, "ra_rrtmg_variant": "rte-rrtmgp", "ra_lw_physics": 4, "ra_sw_physics": 4}


def _child_kinds(cfg) -> list[dict]:
    """The suites a nest with a boundary-layer scheme is compared with.  One without is a large-eddy nest, whose
    settings :mod:`gpuwm.core.les_gate` names in a line of its own."""
    if not getattr(cfg, "bl_pbl_physics", 0):
        return []
    dry, *moist = ({key: values[0] for key, values in schemes.items()} for _, schemes in _CHILD_SETS)
    kinds = [{**_CHILD_COMMON, **dry},
             *({**_CHILD_MOIST, "diff_opt": 1, "km_opt": 4, "damp_opt": 3, **row} for row in moist)]
    # Of two equal answers the one that leaves the nest its form of theta.
    return sorted(kinds, key=lambda kind: kind["use_theta_m"] != getattr(cfg, "use_theta_m", 0))


def child_settings(cfg) -> dict:
    """The fewest settings that keep a downscale child on the ordinary dynamics, each with a value that would not.

    Every answer is asked of the gate itself, so a gate that takes more names less here.  ``{}`` when no choice of
    these settings would do it, as on a compiler the LES parts are off for."""
    from copy import copy

    def takes(changes):
        run = copy(cfg)
        for key, value in changes.items():
            object.__setattr__(run, key, value)
        return _automatic_child(run)

    best: dict = {}
    if takes(best):
        return best
    for kind in _child_kinds(cfg):
        changes = {key: value for key, value in kind.items() if getattr(cfg, key) != value}
        if not takes(changes):
            continue
        for key in tuple(changes):
            fewer = {name: value for name, value in changes.items() if name != key}
            if takes(fewer):
                changes = fewer
        if not best or len(changes) < len(best):
            best = changes
    return best


def child_line(cfg) -> str:
    """The sentence of a downscale child that runs the ordinary steps: which of its settings do that."""
    said = [f"{key} = {getattr(cfg, key)}" for key in child_settings(cfg)]
    where = f"d{int(getattr(cfg, 'grid_id', 1) or 1):02d} ({float(cfg.dx) / 1000.0:g} km)"
    return (f"{where} runs the ordinary steps, not the fast ones, because of: "
            + ("; ".join(said) or "no fast form of them is checked for this nest")
            + ". The forecast is the same to rounding; only the step takes longer.")


def _say_child(line) -> None:
    """Print :func:`child_line` once for a child that could have taken the fused steps, and keep it for the report."""
    from gpuwm.core import regional_speed as rs
    if not rs.fast_defaults_active() or rs._mode_now() == "strict" or rs.wrf_exact_requested() or rs._adjoint_attached():
        return
    _hold(why=(*_suite().why, line))
    if line not in _SAID:
        _SAID.add(line)
        import sys
        print(f"note: {line} (docs/arwen-plus.md)", file=sys.stderr, flush=True)


def settle_child(cfg, *, ordinary: bool = False) -> None:
    """Settle on the actual adapted RunConfig of the whole nest, before either card decision.
    ``ordinary`` gives an opened nest its ordinary steps (:func:`opened_nest`).

    The answer is kept in ``cfg`` and goes with every window, slab and copy made of it from then on.  The environment
    and the other nests of the process keep what they had."""
    before = getattr(cfg, "settled_suite", None)
    object.__setattr__(cfg, "settled_suite", None)
    if _OFFLINE_CHILD.get()[1] is not None:
        _OFFLINE_CHILD.set((True, None))
    token = _NEST.set(_Suite(os.environ.get(ENV)))
    try:
        if ordinary:
            _hold(word="0", why=["the card has no room for the work array of the fast steps"])
        else:
            _settle_child(cfg)
        suite = _NEST.get()
    finally:
        _NEST.reset(token)
    if suite.les:
        _OFFLINE_CHILD.set((True, cfg))
    _OFFLINE_CHILD.settle(suite, before)
    object.__setattr__(cfg, "settled_suite", suite)
    settled.forget()


def opened_nest(cfg) -> bool:
    """Whether this nest has the parts only because its suite outside :data:`_CHILD_SETS` was opened.  Its words are the
    ordinary steps' words, with dry theta to rounding, so the run may take either
    (:func:`gpuwm.downscale_pricing.price_child`)."""
    suite = _own_suite(cfg)
    return suite is not None and suite.ordered


def say_no_room(cfg, missing: int | None) -> None:
    """Name the reason once for an opened nest that runs its ordinary steps: ``missing`` bytes of card memory."""
    line = (f"d{int(getattr(cfg, 'grid_id', 1) or 1):02d} runs the ordinary steps after all, not the fast ones: the free card "
            "memory has no room for their work array"
            + (f", {-(-missing // 2**20)} MiB are missing" if missing else "")
            + f". The forecast is the same{'' if getattr(cfg, 'use_theta_m', 0) else ' to rounding'}; only the step takes longer.")
    if line not in _SAID:
        _SAID.add(line)
        import sys
        print(f"note: {line} (docs/arwen-plus.md)", file=sys.stderr, flush=True)


def _settle_child(cfg) -> None:
    from types import SimpleNamespace
    automatic = not asked() and _word(ENV) is not False
    if automatic and not _automatic_child(cfg):
        # Unset still permits mapped UV, interior diff6, MYNN replay and
        # moist_part. Pin all of them off for this nest, even when the
        # parent exported its own implicit "default" decision.
        # A large-eddy nest is told by gpuwm.core.les_gate, in the same words.
        eddies = not cfg.bl_pbl_physics and cfg.km_opt in (2, 3)
        line = None if eddies else child_line(cfg)      # asks the gates, which read the switch
        _hold(word="0", why=["this downscale configuration requires an explicit ArWen+ request"])
        if line:
            _say_child(line)
        return
    if automatic and aerosol_row(cfg):
        # Preserve the row across the inventory's nested priced_for
        # call, the child launcher, and libraries built without cfg.
        _hold(parts=_child_set(cfg)[0])
    _hold(ordered=automatic and not planned_child(cfg))
    validate_experiment(SimpleNamespace(domains=(cfg,)))
    _hold(les=requested() and les_child(cfg))


@_of_its_nest
def settled_aerosol_child(cfg) -> bool:
    """Whether ``cfg`` is the child of a run with the default suite that :func:`settle_child` gave its row.

    Its joined kernels carry the ordinary order of terms (its row's words).  A forecast of its own with the same
    schemes has the same configuration and keeps the joined kernels of its own domain, which are quicker."""
    return _child_parts() is not None and getattr(cfg, "mp_physics", None) == 28


def refuse_command(command: str) -> None:
    """No forecast command is refused: an ensemble decides for its members together (:func:`settle_members`), and
    ``gpuwm branch`` is one trajectory.  Kept for its callers."""


def plan_words() -> list[str]:
    """The switch words a saved kernel plan is filed under; none with the switch off."""
    if not requested():
        return []
    return [f"{name}={value}" for name in (ENV, *PARTS)
            if (value := _raw(name) if name == ENV else os.environ.get(name, "").strip())]


def refuse_conflicts(environ=None) -> None:
    """Refuse a switch of :data:`CONFLICTS` set beside this one, by name."""
    if not asked(environ):
        return
    env = os.environ if environ is None else environ
    for name, why in CONFLICTS.items():
        if env.get(name, "").strip().lower() in _TRUTHY:
            raise ValueError(f"{ENV}=1 does not run with {name}=1: {why}; unset one of them")


#: What every part needs of a run: ``key: (accepted values, what reads it)``.  Another value on any domain keeps the
#: whole run on the ordinary kernels.
RUN_SUITE = {
    "chem_sets": (("",), "no chemistry or smoke"),
}

#: The parts that step the dynamics: they read no physics scheme.
DYNAMICS = ("ARWEN_PLUS_ADVECTION", "ARWEN_PLUS_MIXING", "ARWEN_PLUS_RK3_SLOW", "ARWEN_PLUS_ACOUSTIC",
            "ARWEN_PLUS_SCALARS")

_FIFTH = ((5,), "fifth-order horizontal advection")


class _Other:
    """Every value but the ones named."""

    def __init__(self, *values):
        self.values = values

    def __contains__(self, value):
        return value not in self.values


#: What each part holds, in the words of :data:`RUN_SUITE`.  A domain with another value runs that part's ordinary
#: kernels.
PART_SUITE = {
    "ARWEN_PLUS_ADVECTION": {"h_sca_adv_order": _FIFTH, "h_mom_adv_order": _FIFTH},
    "ARWEN_PLUS_MIXING": {
        "diff_opt": ((1, 2), "coordinate or full horizontal mixing"),
        "km_opt": ((4,), "two-dimensional Smagorinsky (4)"),
        "bl_pbl_physics": (_Other(0), "a boundary-layer scheme"),
        "damp_opt": ((0, 3), "no diffusive upper damping layer (damp_opt 0 or 3)")},
    "ARWEN_PLUS_RK3_SLOW": {"h_sca_adv_order": _FIFTH},
    "ARWEN_PLUS_ACOUSTIC": {},
    "ARWEN_PLUS_SCALARS": {
        "h_sca_adv_order": _FIFTH,
        "v_sca_adv_order": ((3, 5), "third- or fifth-order vertical advection"),
        "moist_adv_opt": ((1, 3, 4), "positive-definite or WENO moisture transport (1, 3, 4)"),
        "zadvect_implicit_variant": (("wrf_471",), "WRF 4.7.1's implicit vertical advection, where it is on"),
        "cu_physics": (_Other(16), "no cumulus scheme that reads the limited moisture tendency")},
    "ARWEN_PLUS_TEMPO": {
        "mp_physics": ((900,), "TEMPO (900)"),
        "tempo_version": (("v3.2.5",), "TEMPO v3.2.5"),
        "tempo_precision": (_Other("mixed"), "TEMPO in binary32")},
    "ARWEN_PLUS_MYNN": {
        "bl_pbl_physics": ((5,), "MYNN (5)"),
        "bl_mynn_version": (("gsd_41",), "the MYNN of the HRRR recipes, GSD 4.1"),
        "bl_mynn_mixscalars": ((0,), "MYNN mixes no number concentrations itself"),
        "bl_mynn_tkeadvect": ((False, 0), "MYNN turbulence energy is not advected")},
    "ARWEN_PLUS_RADIATION": {
        "ra_lw_physics": ((4,), "RRTMG (4)"),
        "ra_rrtmg_variant": (("rrtmg_legacy",), "the legacy RRTMG")},
    "ARWEN_PLUS_LAND": {"sf_surface_physics": ((3,), "RUC (3)")},
}

#: How the one line a domain gets names each part, and the physics a part belongs to.
_SHORT = {
    "ARWEN_PLUS_ADVECTION": "advection", "ARWEN_PLUS_MIXING": "mixing", "ARWEN_PLUS_RK3_SLOW": "slow tendencies",
    "ARWEN_PLUS_ACOUSTIC": "acoustic step", "ARWEN_PLUS_SCALARS": "scalar transport", "ARWEN_PLUS_TEMPO": "TEMPO", "ARWEN_PLUS_MYNN": "MYNN",
    "ARWEN_PLUS_RADIATION": "longwave", "ARWEN_PLUS_LAND": "RUC land",
}
_PHYSICS = (("mp_physics", "microphysics", ("ARWEN_PLUS_TEMPO",)),
            ("cu_physics", "cumulus", ()),
            ("bl_pbl_physics", "boundary layer", ("ARWEN_PLUS_MYNN",)),
            ("sf_surface_physics", "land", ("ARWEN_PLUS_LAND",)),
            ("ra_lw_physics", "longwave", ("ARWEN_PLUS_RADIATION",)))

#: Parts whose modules and work planes are the run's, not a domain's: one domain that runs the scheme in a form the
#: part does not hold turns the part off for every domain (:func:`_settle_parts`).
_RUN_WIDE = {"ARWEN_PLUS_MYNN": ("bl_pbl_physics", "bl_mynn_version")}
#: The parts that are off for the process's run.  Replaced, never changed in place: gpuwm.core.settled compares it.
#:
#: THE BREAKAGE THIS PREVENTS: with ``ARWEN_PLUS=1`` set by hand, two forecasts in one Python process, the first with a
#: domain that turns MYNN's part off. It was a set that changed in place, so the kernels kept for the first forecast
#: were launched in the second, with work rows of the other form.
_RUN_OFF: frozenset[str] = frozenset()
_CHILD_PARTS: frozenset[str] | None = None


def _run_of(domain):
    return getattr(domain, "run", domain)


def _value(run, key):
    """The value of ``key`` the run takes, None where it has none.

    THE BREAKAGE: a WRF namelist's RRTMG is imported as ``ra_physics = 4`` and leaves ``ra_lw_physics`` at -1, "not
    stated here", and the log of such a run named its longwave "ra_lw_physics = -1"."""
    if key == "ra_lw_physics" and getattr(run, key, None) == -1:
        from gpuwm.config import radiation_scheme_ids_from_settings
        return radiation_scheme_ids_from_settings(
            {name: getattr(run, name, None) for name in ("ra_physics", "ra_lw_physics", "ra_sw_physics")})[0]
    return getattr(run, key, None)


def _misses(rows, run) -> list[str]:
    """The values of ``run`` that ``rows`` do not accept, one phrase each."""
    said = []
    for key, (values, what) in rows.items():
        value = _value(run, key)
        if value is not None and value not in values:
            said.append(f"{key} = {value!r} (it takes {what})")
    return said


# Moist potential temperature is the transported thermal variable. Only
# admit parts whose launchers consume that representation directly. Parts
# without a domain argument also need a run-wide decision in _settle_parts.
_MOIST_PARTS = frozenset(("ARWEN_PLUS_ADVECTION", "ARWEN_PLUS_MIXING", "ARWEN_PLUS_RK3_SLOW",
                          "ARWEN_PLUS_ACOUSTIC", "ARWEN_PLUS_SCALARS", "ARWEN_PLUS_LAND"))

#: Each row names the required parts and the schemes of one offline child.
#: The dry-theta aerosol row keeps the ordinary momentum transport,
#: forcing and GSD MYNN. Those three alternatives change output words.
#: Another nest with dry theta takes a main domain's parts (:func:`dry_child`).
_CHILD_SETS = (
    (frozenset((
        "ARWEN_PLUS_ACOUSTIC",
        "ARWEN_PLUS_MIXING",
        "ARWEN_PLUS_SCALARS",
        "ARWEN_PLUS_LAND", "ARWEN_PLUS_RADIATION",
    )), {
        "mp_physics": (28,), "thompson_version": ("wrf_39_noaa",), "use_theta_m": (0,),
        "bl_pbl_physics": (5,), "bl_mynn_version": ("gsd_41",), "scalar_pblmix": (1,),
        "bl_mynn_mixscalars": (0,), "bl_mynn_tkeadvect": (False,),
        "mynn_sfclay_variant": ("gsl_wrf39",), "sf_sfclay_physics": (5,),
        "sf_surface_physics": (3,), "num_soil_layers": (9,), "sf_urban_physics": (0,),
        "sf_surface_mosaic": (0,), "mix_full_fields": (False,),
        "ra_physics": (0,), "ra_lw_physics": (4,), "ra_sw_physics": (4,),
        "ra_rrtmg_variant": ("rrtmg_legacy",),
        "h_mom_adv_order": (5,), "h_sca_adv_order": (5,),
        "v_mom_adv_order": (5,), "v_sca_adv_order": (5,),
        "zadvect_implicit": (1,), "zadvect_implicit_variant": ("wrf_471",),
        "diff_opt": (2,), "km_opt": (4,), "diff_6th_form": ("noaa_wrf39",), "damp_opt": (3,),
        "diff_6th_opt": (2,), "diff_6th_slopeopt": (1,)}),
    (_MOIST_PARTS, {
        "mp_physics": (8, 18), "bl_pbl_physics": (5,), "bl_mynn_version": ("wrf_461",),
        "sf_sfclay_physics": (5,), "sf_surface_physics": (3,)}),
    (frozenset(DYNAMICS), {
        "mp_physics": (18,), "bl_pbl_physics": (11,), "shinhong_version": ("wrf_481", "wrf_480"),
        "sf_sfclay_physics": (1,), "sf_surface_physics": (2,),
        "sf_surface_mosaic": (0, 1), "sf_urban_physics": (0,)}),
)


def _child_set(cfg):
    """The row of :data:`_CHILD_SETS` that ``cfg`` runs, or None."""
    for parts, schemes in _CHILD_SETS:
        if (all(getattr(cfg, key) in values for key, values in schemes.items())
                and all(holds(part, cfg) for part in parts)):
            return parts, schemes
    return None


def _own_edges(cfg) -> bool:
    """A domain forced at its edges by a file or by its parent, and by one of them only."""
    return bool(getattr(cfg, "specified", False)) != bool(getattr(cfg, "nested", False))


def full_mixing_main(cfg) -> bool:
    """Moist theta with the horizontal mixing in real space (diff_opt = 2), below a boundary-layer scheme.

    A main domain or a live nest.

    use_theta_m = 1 is WRF's default and many WRF namelists carry diff_opt = 2, so a forecast from such a namelist
    has this pair. Mixing reads theta_m as the state carries it. Every part takes the form that keeps the words of
    the ordinary steps: the stresses and fluxes of gpuwm.core.mixing_ordered and the ordered moisture stages; where
    one of them cannot run, that launch stays ordinary. A raised damping layer (damp_opt = 1) needs the vertical
    pair of coefficients, which these forms do not carry.
    """
    return (getattr(cfg, "use_theta_m", 0) == 1
            and getattr(cfg, "diff_opt", None) == 2 and getattr(cfg, "km_opt", None) == 4
            and getattr(cfg, "bl_pbl_physics", 0) != 0 and getattr(cfg, "damp_opt", 0) in (0, 3)
            and bool(getattr(cfg, "mp_physics", 0)) and _own_edges(cfg)
            and not getattr(cfg, "dfi_opt", 0) and not getattr(cfg, "chem_sets", ""))


def moist_coordinates(cfg) -> bool:
    """The mapped moist-theta transport suites, including the offline LES child.

    THE BREAKAGE: only a main domain counted.  A live nest with moist theta, WRF's default, ran every step on the
    ordinary kernels, and because of it so did its parent: the parts take a nest's edges as they do with dry theta.
    And only Thompson (8) and NSSL (18) counted.  Mixing and transport read theta_m as the state carries it, and a
    scheme hands its heating back in the same form whichever it is.
    """
    if getattr(cfg, "use_theta_m", 0) == 1 and les_child(cfg):
        return True
    if full_mixing_main(cfg):
        return True
    return (getattr(cfg, "use_theta_m", 0) == 1
            and getattr(cfg, "diff_opt", None) == 1 and getattr(cfg, "km_opt", None) == 4
            and bool(getattr(cfg, "mp_physics", 0)) and _own_edges(cfg)
            and not getattr(cfg, "dfi_opt", 0) and not getattr(cfg, "chem_sets", ""))


def ordinary_words(cfg) -> bool:
    """A moist-theta suite whose joined transport keeps the ordinary order of terms, or is not taken.

    A main domain with Thompson or NSSL microphysics and diff_opt = 1 has run the general text of
    :mod:`gpuwm.core.scalar_pack` since 3.1.2, and its forecasts keep those words.  Every other one, a live nest among
    them, ran the ordinary launches when it was let in, and its forecasts keep the words of these.  So does a downscale
    nest whose suite has no row in :data:`_CHILD_SETS`, with Thompson and NSSL as well (:func:`_settle_child`).
    """
    suite = _own_suite(cfg)
    return bool(getattr(cfg, "use_theta_m", 0)) and (
        getattr(cfg, "diff_opt", None) == 2 or bool(getattr(cfg, "nested", False))
        or getattr(cfg, "mp_physics", None) not in (8, 18) or suite is not None and suite.ordered)


@_of_its_nest
@by_configuration(rests_on=_scope)
def moist_part(part, cfg) -> bool:
    """Also cover the downscale child, which sets fast defaults without settling an experiment."""
    if part == "ARWEN_PLUS_SCALARS" and cfg is not None and les_inner(_run_of(cfg)):
        return True
    if cfg is not None and not getattr(cfg, "use_theta_m", 0):
        # The ordered moisture and TKE stage reads no thermal field, so a
        # large-eddy nest with dry theta takes it as well. The other parts
        # here assume moist theta: that nest keeps its ordinary launches.
        return part == "ARWEN_PLUS_SCALARS" and les_child(cfg) and on(part, cfg)
    if cfg is not None and _les_selected() and _OFFLINE_CHILD.get()[1] is cfg:
        # on -> holds -> moist_coordinates rechecks the current numerics.
        return part in _MOIST_PARTS and on(part, cfg)
    if not moist_coordinates(cfg) or part not in _MOIST_PARTS or not holds(part, cfg):
        return False
    if _word(ENV) is not None:
        return on(part, cfg)
    if _word(part) is False or part in _off():
        return False
    from gpuwm.core import regional_speed
    return (regional_speed.fast_defaults_active() and not regional_speed._adjoint_attached()
            and regional_speed._mode_now() != "strict" and not regional_speed.wrf_exact_requested()
            and not any(os.environ.get(name, "").strip().lower() in _TRUTHY for name in CONFLICTS))


@_of_its_nest
@by_configuration(rests_on=_scope)
def holds(part: str, cfg) -> bool:
    """Whether ``part`` has the terms of the domain ``cfg`` configures."""
    run = _run_of(cfg)
    if not _takes_parts(run):
        return False
    if getattr(run, "use_theta_m", 0):
        if part not in _MOIST_PARTS or not moist_coordinates(run):
            return False
    elif part == "ARWEN_PLUS_MIXING" and getattr(run, "diff_opt", 2) != 2:
        return False
    for key, (values, _what) in PART_SUITE[part].items():
        value = getattr(run, key, None)
        if value is not None and value not in values:
            return False
    return True


def _settle_parts(exp) -> None:
    """Turn off for the whole run the parts one of its domains runs in a form they do not hold."""
    off = set()
    if (row := _child_parts()) is not None:
        off.update(PARTS.keys() - row)
    if any(getattr(_run_of(dc), "use_theta_m", 0) for dc in getattr(exp, "domains", ())):
        off.update(part for part in PARTS if part not in DYNAMICS and part not in _MOIST_PARTS)
    if any(les_child(_run_of(dc)) for dc in getattr(exp, "domains", ())):
        # Neither the 2-D Smagorinsky kernels nor RUC's register change
        # is part of this transport path. Several launches omit cfg.
        off.update(("ARWEN_PLUS_MIXING", "ARWEN_PLUS_LAND"))
        if not asked() and not all(getattr(_run_of(dc), "use_theta_m", 0) for dc in exp.domains):
            # With dry theta the other general parts order their terms
            # differently from the steps this nest has always taken.
            off.update(PARTS.keys() - {"ARWEN_PLUS_SCALARS"})
    for part, scheme in _RUN_WIDE.items():
        rows = PART_SUITE[part]
        for dc in getattr(exp, "domains", ()):
            run = _run_of(dc)
            if all(getattr(run, key, None) in rows[key][0] for key in scheme) and not holds(part, run):
                off.add(part)
    _hold(off=off)


def _takes_parts(run) -> bool:
    """Whether a domain can take a part at all, whichever: :func:`_refusals` without the words, for every launch."""
    return ((getattr(run, "nested", False) or getattr(run, "specified", False)) and not getattr(run, "dfi_opt", 0)
            and not getattr(run, "chem_sets", ""))


def _refusals(run) -> list[str]:
    """Why the domain ``run`` configures takes no part, one phrase each; ``[]`` when it can take some."""
    said = []
    if not (getattr(run, "nested", False) or getattr(run, "specified", False)):
        said.append("boundaries other than specified or nested ones")
    if getattr(run, "dfi_opt", 0):
        said.append("dfi_opt (no digital-filter start)")
    said.extend(_moist_misses(run))
    said.extend(_misses(RUN_SUITE, run))
    return said


def _moist_misses(run) -> list[str]:
    """What keeps a domain with moist theta off the parts, in one phrase; ``[]`` with dry theta or when it takes them."""
    if not getattr(run, "use_theta_m", 0) or moist_coordinates(run):
        return []
    km, diff = getattr(run, "km_opt", None), getattr(run, "diff_opt", None)
    why = [f"{key} = {value} (it takes {what})" for key, value, held, what in (
        ("km_opt", km, (4,), "4"), ("diff_opt", diff, (1, 2), "1 or 2")) if value not in held]
    if not getattr(run, "mp_physics", 0):
        why.append("mp_physics = 0 (it takes a microphysics scheme)")
    if diff == 2 and not getattr(run, "bl_pbl_physics", 0):
        why.append("diff_opt = 2 without a boundary-layer scheme")
    if diff == 2 and getattr(run, "damp_opt", 0) not in (0, 3):
        why.append(f"damp_opt = {run.damp_opt} beside diff_opt = 2 (it takes 0 or 3)")
    return [f"use_theta_m = {run.use_theta_m} together with {' and '.join(why)}" if why else f"use_theta_m = {run.use_theta_m}"]


def unsupported(exp) -> list[str]:
    """Why no part of ArWen+ runs in ``exp``, one phrase each; ``[]`` when it runs.

    THE BREAKAGE: one domain without a part kept every other one on the ordinary kernels.  Each domain answers for
    itself (:func:`holds`) and its line names what it does not take and why (:func:`domain_line`); the run goes
    without only when none of its domains takes a part of the dynamics.
    """
    domains = tuple(getattr(exp, "domains", ()))
    if any(holds(part, dc) and _word(part) is not False for dc in domains for part in DYNAMICS):
        return []
    said = [phrase for dc in domains for phrase in _refusals(_run_of(dc))]
    if domains and not said:
        said.extend(phrase for part in DYNAMICS for phrase in _misses(PART_SUITE[part], _run_of(domains[0])))
    return list(dict.fromkeys(said))


def _les_labels(run):
    """Specialized stresses are separate from ARWEN_PLUS_MIXING (2-D)."""
    from gpuwm.core import les_fast
    if (getattr(run, "km_opt", None) not in (2, 3) or getattr(run, "bl_pbl_physics", None) != 0
            or not les_fast.is_nest(run) or not _les_fast()):
        return []

    report = les_fast.selection_report(run)
    parts = report["parts"]
    extras = report.get("eligible_storm_operators", ())
    labels = []
    stresses = {"MOMENTUM", "SCALAR_STRESS", "THERMAL"}.intersection(parts)
    if (stresses or "TKE_DIFFUSION" in extras) and les_fast.mixing_eligible(run):
        if "MOMENTUM" in parts:
            labels.append("momentum")
        if "SCALAR_STRESS" in parts:
            labels.append("scalar stress")
        if "TKE_DIFFUSION" in extras:
            labels.append("theta and TKE diffusion")
        elif "THERMAL" in parts:
            labels.append("theta diffusion")
    if "DIFF6_PACK" in parts:
        labels.append("packed diff6")
    return labels


#: The scalars a stage moves for each cloud scheme, water and moments together (gpuwm.core.moist.moist_species).
_SCHEME_SCALARS = {1: 3, 2: 6, 3: 3, 4: 5, 5: 4, 6: 6, 7: 7, 8: 8, 9: 13, 10: 10, 11: 9, 13: 5, 14: 8, 15: 5,
                   16: 9, 18: 16, 24: 7, 26: 10, 27: 10, 28: 11, 30: 154, 38: 13, 40: 11, 50: 8, 51: 9, 52: 13,
                   53: 10, 55: 16, 56: 28, 96: 4, 97: 6, 106: 6, 900: 13}


def _scalars(run) -> int:
    """How many scalars a stage moves: the cloud scheme's, and those a boundary layer, tracers and lightning add."""
    from gpuwm.core.passive_tracer_contract import active_tracers
    from gpuwm.core.physics_inventory import PBL_ADVECTED_SCALARS
    pbl = getattr(run, "bl_pbl_physics", 0)
    return (_SCHEME_SCALARS.get(getattr(run, "mp_physics", 0), 0) + len(PBL_ADVECTED_SCALARS.get(pbl, ()))
            + bool(pbl == 5 and getattr(run, "bl_mynn_tkeadvect", False)) + len(active_tracers(run))
            + 3 * bool(getattr(run, "dyn_lightning_option", 0)))


def mapped_moist_orders(run, vsca, vmom) -> bool:
    """Vertical orders the mapped advection can take even outside the joined Runge-Kutta stage.

    Third-order transport keeps its existing first stages on a WENO step. The fifth-order specialization
    has been compared only for non-WENO transport. The last stage of WENO always uses its own fluxes.
    """
    return ((vsca, vmom) == (3, 3)
            or (vsca in (3, 5) and vmom in (3, 5)
                and getattr(run, "momentum_adv_opt", 1) == 1
                and getattr(run, "moist_adv_opt", 1) not in (3, 4)
                and getattr(run, "scalar_adv_opt", 1) not in (3, 4)))


def _steps_back(part, run) -> list[str]:
    """Why a part the settings hold (:func:`holds`) leaves every launch to the ordinary kernels, one phrase each.

    The line once named a moist advection launch which every step skipped. The mapped launches now take
    fifth order even when the joined stage cannot run. tests/test_arwen_plus_line_gpu.py checks the line
    against the launches themselves.
    """
    moist = bool(getattr(run, "use_theta_m", 0))
    vsca, vmom = (int(getattr(run, name, 3) or 3) for name in ("v_sca_adv_order", "v_mom_adv_order"))
    if part == "ARWEN_PLUS_ADVECTION":
        return ([f"v_sca_adv_order = {vsca} and v_mom_adv_order = {vmom} with moist theta "
                 "(it takes 3, and 5 without WENO)"]
                if moist and not mapped_moist_orders(run, vsca, vmom) else [])
    if part == "ARWEN_PLUS_MIXING" and getattr(run, "diff_opt", 2) == 1:
        # Along coordinate surfaces only the sixth-order filter can be
        # fused. Keep the log in step with dycore._filter_mass, including
        # its slope limit. In real space the mixing itself can still fuse.
        reasons = []
        if getattr(run, "diff_6th_opt", 2) != 2:
            reasons.append(f"diff_6th_opt = {run.diff_6th_opt} with diff_opt = 1 (it takes 2)")
        if getattr(run, "diff_6th_form", None) == "noaa_wrf39":
            reasons.append("diff_6th_form = noaa_wrf39 with diff_opt = 1")
        for key in ("diff_6th_slopeopt", "obs_nudge_opt"):
            if value := getattr(run, key, 0):
                reasons.append(f"{key} = {value} with diff_opt = 1")
        return reasons
    if part != "ARWEN_PLUS_SCALARS":
        return []
    implicit = int(getattr(run, "zadvect_implicit", 0) or 0)
    options = tuple(int(getattr(run, name, 1)) for name in ("moist_adv_opt", "scalar_adv_opt"))
    said = []
    # the bins of a main domain need no row of the frame; a child's do, which its boundary table says at the start
    # (gpuwm.core.scalar_pack._find_species)
    spectral = getattr(run, "mp_physics", 0) == 30 and not getattr(run, "nested", False)
    if getattr(run, "mp_physics", 0) == 95:
        said.append("mp_physics = 95 (its condensate is one scalar with a limiter of its own)")
    elif not spectral and (count := _scalars(run)) > SCALAR_FRAMES:
        said.append(f"{count} scalars (it takes {SCALAR_FRAMES})")
    if spectral:
        if options != (1, 1):
            said.append(f"moist_adv_opt = {options[0]} and scalar_adv_opt = {options[1]} with mp_physics = 30 (it takes 1)")
        elif not (vsca == 3 and not implicit or vsca == vmom == 5):
            said.append(f"v_sca_adv_order = {vsca}, v_mom_adv_order = {vmom} and zadvect_implicit = {implicit} with "
                        "mp_physics = 30 (it takes 3 with 0, or 5 for both)")
    elif moist and ordinary_words(run):
        if options != (1, 1):
            said.append(f"moist_adv_opt = {options[0]} and scalar_adv_opt = {options[1]} with moist theta (it takes 1)")
        elif not (vsca == 3 and not implicit or vsca == vmom == 5 and implicit == 1):
            said.append(f"v_sca_adv_order = {vsca} and zadvect_implicit = {implicit} with moist theta (it takes 3 with 0, "
                        "or 5 with 1)")
    elif 2 in options:
        said.append("scalar_adv_opt = 2 (it takes 1, 3 or 4)")
    elif implicit and 3 in options:
        said.append(f"moist_adv_opt = {options[0]} and scalar_adv_opt = {options[1]} beside zadvect_implicit = {implicit} "
                    "(it takes 1 or 4)")
    return said


def _fused_longwave(run) -> bool:
    """The legacy RRTMG longwave runs its fused kernels (GPUWM_RRTMG_FAST) here.

    They take their math library in binary32 with the part and without it, so the part changes nothing beside them, and
    the longwave is not one of the ordinary kernels either: the line leaves it out."""
    from gpuwm.core import rrtmg_fast
    return (_value(run, "ra_lw_physics") == 4 and getattr(run, "ra_rrtmg_variant", None) == "rrtmg_legacy"
            and rrtmg_fast.enabled())


def _why_not(part, run) -> str:
    """Why a domain whose settings are held elsewhere does not take one part of the dynamics."""
    if said := _misses(PART_SUITE[part], run):
        return ", ".join(said)
    if _word(part) is False:
        return "turned off"
    if not holds(part, run):        # the settings alone are held, not together with dry theta
        return f"diff_opt = {getattr(run, 'diff_opt', None)} (with dry theta it takes 2)"
    if _child_parts() is not None and part not in _child_parts() or les_child(run):
        return "it orders its terms otherwise than this nest does"
    return "another domain runs it in another form"


@_of_its_nest
def domain_line(dc) -> str:
    """One domain's line: the parts it takes, and what runs the ordinary kernels and why."""
    run = _run_of(dc)
    fused_longwave = _fused_longwave(run)
    taken = [part for part in PARTS if _word(part) is not False and part not in _off() and holds(part, run)]
    back = {part: why for part in taken if (why := _steps_back(part, run))}
    taken = [part for part in taken if part not in back]
    mixing = _les_labels(run)
    from gpuwm.core import les_fast
    nssl = les_fast.nssl_label(run, checked=bool(mixing))
    whole = _refusals(run)
    other = [f"{_SHORT[part]} ({', '.join(back.get(part, [])) or _why_not(part, run)})"
             for part in DYNAMICS if part not in taken and not (mixing and part == "ARWEN_PLUS_MIXING")] if not whole else [
             f"every step of the dynamics ({'; '.join(whole)})"]
    for key, name, parts in _PHYSICS:
        if nssl and key == "mp_physics" or fused_longwave and key == "ra_lw_physics":
            continue
        value = _value(run, key)
        if value and not any(part in taken for part in parts):
            # The scheme's own part, when there is one: the values it does not hold, or the domain that holds it off.
            why = [phrase for part in parts if value in PART_SUITE[part][key][0]
                   for phrase in _misses(PART_SUITE[part], run)
                   or (["ordinary child selection"] if _child_parts() is not None and part not in _child_parts()
                       else ["not with moist theta"] if getattr(run, "use_theta_m", 0) and part not in _MOIST_PARTS
                       # holds() reads the setting as written: taking this spelling too moves last digits.
                       else [f"set by ra_physics = {run.ra_physics}; its part reads ra_lw_physics alone"]
                       if getattr(run, key) != value
                       else ["as the dynamics"] if whole
                       else ["another domain runs it in another form"] if part in _off() and not les_child(run) else ["turned off"])]
            other.append(f"{name} ({', '.join([f'{key} = {value}', *why])})")
    where = f"d{int(getattr(run, 'grid_id', 1) or 1):02d}, {float(getattr(run, 'dx', 0.0)) / 1000.0:g} km"
    labels = [_SHORT[part] for part in taken if not (fused_longwave and part == "ARWEN_PLUS_RADIATION")]
    if mixing:
        labels.append("LES mixing (" + ", ".join(mixing) + ")")
    if nssl:
        labels.append(nssl)
    words = ", ".join(labels) or "nothing"
    return f"ArWen+ on {where}: {words}" + (f"; ordinary kernels: {'; '.join(other)}" if other else "")


def say_domains(exp) -> None:
    """Write each domain's line into the run's log once in this process, and keep it for the run's report.

    The line is for the log: a terminal does not get it."""
    import sys
    lines = [domain_line(dc) for dc in getattr(exp, "domains", ())]
    _hold(domains=lines)
    if sys.stderr.isatty():
        return
    for line in lines:
        if line not in _SAID:
            _SAID.add(line)
            print(f"note: {line} (docs/arwen-plus.md)", file=sys.stderr, flush=True)


def tile_bytes_per_cell(cfg) -> float:
    """What the fused steps' work planes add to a tile buffer, per cell of its window (tilestream.autoplan).

    The packed frame of the lateral tendencies is not among them: it follows the window's sides (:func:`tile_band`)."""
    from math import prod
    cells = int(cfg.nx) * int(cfg.ny) * int(cfg.nz)
    planes = sum(prod(shape) for slot, shape in scratch_slots(cfg).items() if slot != "arwen_plus_scalar_frame")
    return 4.0 * planes / cells if cells else 0.0


def scalar_frame_rings(cfg) -> int:
    """How many rows deep the packed frame of the lateral tendencies is."""
    return min(max(int(cfg.spec_zone), int(cfg.relax_zone)), (min(int(cfg.ny), int(cfg.nx)) + 1) // 2)


def tile_band(cfg) -> tuple[int, int]:
    """The packed frame of a tile buffer: ``(its depth in rows, bytes of one of its columns)``; zeros without one."""
    if "arwen_plus_scalar_frame" not in scratch_slots(cfg):
        return 0, 0
    return scalar_frame_rings(cfg), 4 * SCALAR_FRAMES * int(cfg.nz)


@_of_its_nest
def scratch_slots(cfg) -> dict[str, tuple[int, ...]]:
    """The fused steps' work planes on one domain, for the memory estimate; ``{}`` with the switch off."""
    if not requested() and not (moist_part("ARWEN_PLUS_RK3_SLOW", cfg)
                                or moist_part("ARWEN_PLUS_SCALARS", cfg)):
        return {}
    nz, ny, nx = int(cfg.nz), int(cfg.ny), int(cfg.nx)
    mass, u, v, w = (nz, ny, nx), (nz, ny, nx + 1), (nz, ny + 1, nx), (nz + 1, ny, nx)
    slots = {}
    if ((on("ARWEN_PLUS_RK3_SLOW", cfg) or moist_part("ARWEN_PLUS_RK3_SLOW", cfg))
            and not les_child(cfg)  # ordered steps never call prefold_dry_fixed
            and not (moist_coordinates(cfg) and not getattr(cfg, "obs_nudge_opt", 0)
                     and getattr(cfg, "bl_pbl_physics", 0) != 0)):
        slots.update(arwen_plus_fix_ru=u, arwen_plus_fix_rv=v, arwen_plus_fix_rw=w, arwen_plus_fix_rth=mass)
    if (on("ARWEN_PLUS_SCALARS", cfg) or moist_part("ARWEN_PLUS_SCALARS", cfg)) and getattr(cfg, "moist", False):
        # gpuwm.core.scalar_pack: the lateral tendencies of a step in a packed frame, a row a forced scalar.
        rings = scalar_frame_rings(cfg)
        frame = sum(2 * max(nx - 2 * d, 0) + 2 * max(ny - 2 * d - 2, 0) for d in range(rings))
        slots["arwen_plus_scalar_frame"] = (SCALAR_FRAMES, nz, frame)
        if 3 in (cfg.moist_adv_opt, cfg.scalar_adv_opt):
            # WENO without a limiter has no face arrays of its own; its launches keep their results in these.
            from gpuwm.core.scalar_pack import _shape, work_slots
            slots.update({slot: _shape(slot, mass) for slot in work_slots({3})})
    if (on("ARWEN_PLUS_MIXING", cfg) and getattr(cfg, "diff_opt", 2) == 2
            and not full_mixing_main(cfg)):  # the ordered stresses need no planes of their own
        slots.update(arwen_plus_phiw=w, arwen_plus_rho3d=mass, arwen_plus_m0=mass, arwen_plus_m1=mass,
                     arwen_plus_m2=mass, arwen_plus_t12=(nz, ny + 1, nx + 1), arwen_plus_cx=u,
                     arwen_plus_zfx=u, arwen_plus_cy=v, arwen_plus_zfy=v)
    # MYNN mixes mp_physics = 28's own species in its columns; every other pair takes the one factored solve.
    if (on("ARWEN_PLUS_MYNN") and getattr(cfg, "scalar_pblmix", 0)
            and not (cfg.mp_physics == 28 and cfg.bl_pbl_physics == 5)):
        from gpuwm.config import scalar_pblmix_species
        names = tuple(scalar_pblmix_species(cfg))
        if names:
            slots.update({f"arwen_plus_pblmix_{name}": mass for name in (*names, "tria", "trib", "tric", "rhs")})
    return slots


#: Bytes of column and work storage the fused TEMPO holds for one column, per level (measured on the card at 50
#: levels, tests/test_arwen_plus_gpu.py).
TEMPO_COLUMN_BYTES_PER_LEVEL = 719


@_of_its_nest
def tempo_work_cap(room: int) -> int:
    """The widest work block of the fused TEMPO of ``hrrr_next`` for ``room`` bytes a process can have on its card."""
    return (11 << 29) if room >= (22 << 30) else (2 << 30) if room >= (13 << 30) else (1 << 30)


def tempo_work_bytes(cfg, *, room: int | None = None) -> int:
    """What the fused TEMPO borrows of the transient block for ``cfg``'s domain; 0 where it does not run.

    ``room``: the free memory of the card the check was asked about, which bounds the block of ``hrrr_next``."""
    if not on("ARWEN_PLUS_TEMPO", cfg):
        return 0
    from gpuwm.named_suite import quick_shared_kernels
    if room is not None and quick_shared_kernels(cfg):
        return min((int(cfg.ny) * int(cfg.nx) + 64) * (int(cfg.nz) + 2) * TEMPO_COLUMN_BYTES_PER_LEVEL, tempo_work_cap(int(room)))
    # The runtime takes at most its work block (gpuwm.core.arwen_plus_tempo._default_work_bytes: 5.5 GiB at most).
    return min((int(cfg.ny) * int(cfg.nx) + 64) * (int(cfg.nz) + 2) * TEMPO_COLUMN_BYTES_PER_LEVEL, 11 << 29)


def validate_experiment(exp) -> None:
    """The door's check with the configuration in hand.  With nothing set, ArWen+ is taken where it holds the
    configuration (:func:`settle_default`); asked for by name, what it does not hold is refused by name."""
    if not asked():
        settle_default(exp)
        return
    refuse_conflicts()
    from gpuwm.core import regional_speed
    if regional_speed._adjoint_attached():
        raise ValueError(f"{ENV}=1 has no adjoint: a run with the regional adjoint attached takes the ordinary "
                         f"kernels; unset {ENV}")
    if _hosts_members():
        say_domains(exp)
        return
    said = default_reasons(exp)
    if said:
        raise ValueError(f"{ENV}=1 does not run this forecast: {'; '.join(said)}. The words in brackets are what "
                         f"it runs (docs/arwen-plus.md); unset {ENV} to run it as configured")
    _settle_parts(exp)
    say_domains(exp)


# --- Names of 3.0.19, kept for programs that import them (tools/release/compare_public_surface.py) ---
SUITE = {
    "mp_physics": ((28, 900), "microphysics: Thompson aerosol-aware (28) or TEMPO (900)"),
    "bl_pbl_physics": ((5,), "boundary layer: MYNN (5)"),
    "bl_mynn_version": (("gsd_41",), "the MYNN of the HRRR recipes, GSD 4.1"),
    "sf_sfclay_physics": ((5,), "surface layer: MYNN (5)"),
    "sf_surface_physics": ((3,), "land: RUC (3)"),
    "cu_physics": ((0,), "no cumulus scheme"),
    "diff_opt": ((2,), "mixing on model surfaces, full form (2)"),
    "km_opt": ((4,), "two-dimensional Smagorinsky (4)"),
    "h_sca_adv_order": ((5,), "fifth-order horizontal advection"),
    "h_mom_adv_order": ((5,), "fifth-order horizontal advection"),
    "use_theta_m": ((0, False), "dry potential temperature"),
    "chem_sets": (("",), "no chemistry or smoke"),
    "bl_mynn_mixscalars": ((0,), "MYNN mixes no number concentrations itself"),
    "bl_mynn_tkeadvect": ((False, 0), "MYNN turbulence energy is not advected"),
}
