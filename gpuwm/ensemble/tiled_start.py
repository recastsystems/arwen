"""Where a member that steps in tiles keeps the start its spread is written into.

A domain held whole on the card is changed in its state. One that steps in tiles lives in its carrier store (main memory
as a rule); the state beside it is a tile's template or a stale copy that no step reads.

THE BREAKAGE THIS PREVENTS (24 Dec 2026): the uniform-wind and surface-state recipes changed that state. A member too large
for its card stopped before its first step, or, where the template is as tall as the domain, ran unchanged under a receipt
that said "applied": an ensemble of one forecast.
"""
from __future__ import annotations

from types import SimpleNamespace


def carrier_store(state, *, model=None, domain_id=None, prepared_case=None):
    """``{key: array}`` of a domain that steps in tiles, or None for one held whole on the card."""
    stream = getattr(state, "_streamed_domain", None)
    if stream is not None:
        return stream.store
    if prepared_case is None:
        prepared_case = (getattr(model, "_prepared_by_grid_id", None) or {}).get(domain_id)
    return getattr(getattr(prepared_case, "streamed_store", None), "store", None)


def start_columns(state, store, *, model=None, domain_id=None, prepared_case=None):
    """The arrays of a tiled domain as :func:`gpuwm.ensemble.batch_perturbation.initialize_member_winds` reads them.

    What a step changes is in the store, the terrain-following base beside it, and the vertical coordinate, the same for
    every tile, in ``state``.
    """
    from gpuwm.da.hydrostatic import LOADING_MASSES
    from gpuwm.ensemble.batch_perturbation import COLUMNS, WRITTEN
    stream = getattr(state, "_streamed_domain", None)
    if stream is not None:
        base = getattr(stream, "_geography", None)
    else:
        if prepared_case is None:
            prepared_case = (getattr(model, "_prepared_by_grid_id", None) or {}).get(domain_id)
        base = getattr(prepared_case.streamed_store, "geography", None)
    held, rows = {}, tuple(store["state/p"].shape[-2:])
    for name in WRITTEN + COLUMNS + LOADING_MASSES + ("p_perturbation",):
        value = store.get("state/" + name)
        if value is None:
            value = (base or {}).get("setup/" + name)
        if value is None and name in COLUMNS:
            value = getattr(state, name)
            if value.ndim > 1 and tuple(value.shape[-2:]) != rows:
                raise ValueError(f"the start change of a tiled domain found only one tile of {name}")
        if value is not None:
            held[name] = value
    return SimpleNamespace(**held, tiled=True, p_top=state.p_top, use_theta_m=getattr(state, "use_theta_m", 0),
                           _holds_wrf_theta=getattr(state, "_holds_wrf_theta", False))


def surface_on_card(state, store, names, array_module):
    """``(state, write_back)``: the surface rows ``names`` of a tiled domain on the card, beside its land scheme's tables."""
    held = {name: store["fields/" + name] for name in names if "fields/" + name in store}
    fields = {name: array_module.array(value, order="C") for name, value in held.items()}
    owner = vars(state).get("_template_metadata", state)
    tables = {name: getattr(owner.physics, name, None) for name in ("ruc_params", "noah_params", "noahmp_params")}
    view = SimpleNamespace(physics=SimpleNamespace(fields=fields, **tables),
                           elapsed_seconds=getattr(state, "elapsed_seconds", 0.0),
                           domain_start_offset=getattr(state, "domain_start_offset", 0.0))

    def write_back(changed):
        for name in changed:
            value = fields[name]
            if hasattr(held[name], "__cuda_array_interface__"):
                held[name][...] = value
            else:
                held[name][...] = array_module.asnumpy(value)
    return view, write_back
