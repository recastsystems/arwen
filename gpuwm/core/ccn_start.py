"""Two rules of WRF's start-of-domain CCN fill that stand beside :func:`gpuwm.core.microphysics.ccn_start_fill`.

* A nest that moved keeps its parent's CCN on the new ground: WRF counts its steps on, so WDM's first-step fill
  (``module_mp_wdm6.F:219``, ``itimestep == 1``) does not run again.
* A namelist's own ``nssl_cccn`` gives its own word (``start_em.F:1754-1758``: ``ccn_conc = nssl_cccn/1.225``), where
  the fill writes the default's.

They stand here and not in ``microphysics.py`` because the generated Thompson adjoint names that file's bytes in its
own text, and the wheels hold compiled images of that text: a line there makes every one of them miss.
"""
from __future__ import annotations


def start(state, cfg):
    """Look at the CCN before ``microphysics_init``; returns the function that finishes its receipt."""
    from gpuwm.core.microphysics import _CCN_START_FILL
    name, rule = _CCN_START_FILL.get(int(cfg.mp_physics), (None, None))
    field = getattr(state, name, None) if name else None
    if field is None:
        return lambda receipt: receipt
    if rule == "always":
        if not getattr(state, "_ccn_from_parent", False):
            return lambda receipt: receipt
        parents = field.copy()

        def keep(receipt):
            field[...] = parents
            return {key: value for key, value in receipt.items() if key != "ccn_start_fill"}
        return keep

    def own_word(receipt):
        filled = receipt.get("ccn_start_fill")
        if not filled:
            return receipt
        from gpuwm.core.nssl2_contract import nssl2_background_ccn_per_kg
        word = nssl2_background_ccn_per_kg(cfg.nssl_cccn)
        if float(word) == filled["value"]:
            return receipt
        field[...] = word
        return {**receipt, "ccn_start_fill": {**filled, "value": float(word)}}
    return own_word
