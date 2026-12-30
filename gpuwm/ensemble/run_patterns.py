"""The random patterns (SPPT, SKEBS, SPP) of one ordinary run.

An ensemble binds the patterns of its members itself (:mod:`gpuwm.ensemble.production`). A single run that asks for them is
one run: the same steps, the same files in the same places, with the patterns of :class:`StochasticModelProvider` attached to
its domains. What asks is the ``[ensemble.stochastic]`` table a WRF ``&stoch`` section became, named by :func:`patterns_of_the_namelist`,
or a ``spp_conv``, ``spp_pbl`` or ``spp_lsm`` switch of the run itself, with WRF's default sizes.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_NAMED = ContextVar("gpuwm_run_patterns", default=None)
SCHEMES = ("conv", "pbl", "lsm")
WORDS = {"conv": "Grell-Freitas (spp_conv)", "pbl": "MYNN (spp_pbl)", "lsm": "RUC (spp_lsm)"}


def _spp(run):
    return tuple(name for name in SCHEMES if getattr(run, "spp_" + name, 0))


class RunPatterns:
    """What :class:`gpuwm.ensemble.runtime_context.MemberOutputCapture` does for a member's patterns, for a run that is no member."""

    def __init__(self, provider, *, base_seed=0):
        from gpuwm.ensemble.seeds import variant_seed
        self.provider, self.seed = provider, variant_seed(base_seed, 0)

    def sentence(self, runs) -> str:
        on = [word for word, config in (("SPPT", self.provider.sppt), ("SKEBS", self.provider.skebs_psi)) if config is not None]
        on += [WORDS[name] for name in SCHEMES if any(name in _spp(run) for run in runs)]
        return (f"note: random patterns: {', '.join(on)}. The sizes are WRF's or the ones the configuration names; "
                "the same configuration draws the same patterns again.")

    def initialize(self, *, model=None, state=None, cfg=None, clock=None, say=True):
        runs = [node.cfg.run for node in model.walk_parent_first()] if model is not None else [cfg]
        if say:
            print(self.sentence(runs), flush=True)
        if model is not None:
            self.provider.bind_model(model=model, member_id=0, seed=self.seed, say=False)
        else:
            self.provider.bind_state(state=state, cfg=cfg, clock=clock, member_id=0, seed=self.seed, say=False)


def patterns_of(runs):
    """The patterns an ordinary run with these domain settings takes, ``None`` for a run without any."""
    named = _NAMED.get()
    if named is not None:
        return named
    if any(run is not None and _spp(run) for run in runs):
        from gpuwm.ensemble.stochastic_model import StochasticModelProvider
        return RunPatterns(StochasticModelProvider())
    return None


def _checkpoint_has_patterns(path) -> bool:
    from gpuwm.filesystem_paths import io_path
    from gpuwm.io.restart import read_restart_header
    return read_restart_header(Path(io_path(path))).get("ensemble_stochastic") is not None


@contextmanager
def patterns_of_the_namelist(request, config, *, restart=None):
    """Run what is inside with the patterns ``config`` names (the experiment an input directory's namelist became).

    THE BREAKAGE (3.1.2): ``run --met-em`` and ``run --wrfinput`` read the namelist and left this table where it was.
    ``sppt = 1`` and ``skebs = 1`` gave the forecast without them and said nothing. A run begun that way and carried on from
    its checkpoint goes on without them. An ensemble (``request``) owns the patterns of its members.
    """
    from gpuwm.ensemble.door import request_for_payload
    from gpuwm.filesystem_paths import io_path
    try:
        named = None if request is not None else request_for_payload(Path(io_path(config)).read_bytes())
    except FileNotFoundError:
        named = None    # the runner names the missing file itself
    own = None
    if named is not None and named.stochastic is not None:
        from gpuwm.ensemble.stochastic_model import StochasticModelProvider
        own = RunPatterns(StochasticModelProvider.from_mapping(named.stochastic), base_seed=named.base_seed)
        if restart is not None and not _checkpoint_has_patterns(restart):
            on = [f"{key} = 1" for key in ("sppt", "skebs", "spp") if named.stochastic.get(key)]
            print(f"note: this run began without {' and '.join(on)} of &stoch and goes on as it began; a new start takes "
                  f"{'it' if len(on) == 1 else 'them'}.", flush=True)
            own = None
    token = _NAMED.set(own)
    try:
        yield own
    finally:
        _NAMED.reset(token)
