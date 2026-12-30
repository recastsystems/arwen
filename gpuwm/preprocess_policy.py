"""Where a start is prepared, shared by sizing and command composition; no GPU imports."""
from __future__ import annotations

from collections.abc import Mapping


def resolve_preprocess_backend(requested: str | None = None) -> str:
    """The backend a preparation asks for: the one named, else ``auto``.

    THE BREAKAGE THIS PREVENTS (3.1.2): a GFS or met_em domain with ``[tiles]``
    was prepared on the processors and the same domain whole on the card, so 23
    of 228 fields of the first frame differed in their last digits and the two
    forecasts parted.  Nothing about the domain's layout is asked here: the
    door prices its preparation, and a card that does not take the whole build
    takes it in batches with the arrays in host memory, the same words
    (:func:`gpuwm.ingest.preprocess_backend.admit_preparation`).
    """
    if requested is None:
        return "auto"
    if not isinstance(requested, str) or requested not in {"cpu", "cuda", "auto"}:
        raise ValueError("preprocess backend must be cpu, cuda or auto")
    return requested


def tiles_in_host_memory(*, experiment=None, tables=None) -> bool:
    """Whether a domain's ``[tiles]`` keeps its state in host memory.

    What a memory estimate asks: such a run is planned for a card that need not
    hold the domain, so its preparation is priced in batches too.
    """
    if (experiment is None) == (tables is None):
        raise ValueError("provide an experiment or TOML tables, one of them")
    if experiment is not None:
        default = getattr(experiment, "tiles", None)
        return any(getattr(choice, "mode", "off") in ("auto", "on")
                   and getattr(choice, "store", "host") == "host"
                   for choice in (default if own is None else own for own in (
                       getattr(domain, "tiles", None) for domain in getattr(experiment, "domains", ()))))
    default = tables.get("tiles")
    for domain in tables.get("domain", ()):
        if not isinstance(domain, Mapping):
            continue
        choice = domain.get("tiles")
        choice = default if choice is None else choice
        # A table with no mode is "auto" (gpuwm.core.streaming.table_mode).
        if (isinstance(choice, Mapping) and choice.get("mode", "auto" if choice else "off") in ("auto", "on")
                and choice.get("store", "host") == "host"):
            return True
    return False
