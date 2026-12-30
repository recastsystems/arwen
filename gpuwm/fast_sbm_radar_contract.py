"""The radar rows of the fast spectral bin scheme: ``sbm_diagnostics = 1`` with ``mp_physics = 30``.

WRF v4.8.1 Registry/registry.polrad declares 54 fields, nine particle classes by six quantities, and Fast SBM fills
them when a history frame is due.  Names, descriptions and units below are the Registry's, spelling included.  The
scheme hands the operator drops, snow and hail only, so WRF writes the values of an empty cell in every cell of the other
five classes; :data:`EMPTY_ROWS` holds those 30 rows.
"""
import numpy as np

CLASSES = ("Drops", "Hail", "Freezing_D", "Graupel", "Plates", "Dendrites", "Snow", "Columns", "Total")
#: The classes the operator works out, in the order kernels/fast_sbm_radar.cuh writes them.
COMPUTED = ("Drops", "Snow", "Hail", "Total")
#: quantity -> (Registry description after the class, units, WRF's value where the class scatters nothing)
QUANTITIES = {
    "zh": ("Horizontal Refl.", "dBZ", -35.0),
    "zv": ("Vertical Refl.", "dBZ", -10.0),
    "zdr": ("Differential Refl.", "dBZ", -10.0),
    "ldr": ("Linear Differntial Refl.", "dB", -100.0),
    "kdp": ("KDP", "deg km^-1", 0.0),
    "crs": ("Cross-Correlation", "   ", 0.0),
}


def _words(cls, quantity):
    text, units, _ = QUANTITIES[quantity]
    text = f"{'F.Dx' if cls == 'Freezing_D' else cls} {text}"
    if cls == "Drops":
        return text, "dBz" if quantity == "ldr" else units
    return f"  {text}   " if quantity == "kdp" else text, units


#: history name -> (description, units), in the Registry's order
HISTORY = {f"{cls}_{quantity}": _words(cls, quantity) for cls in CLASSES for quantity in QUANTITIES}
#: (history name, scratch slot) of the 24 rows the operator works out, in its order
SLOTS = tuple((f"{cls}_{quantity}", f"sbmradar_{cls.lower()}_{quantity}") for cls in COMPUTED for quantity in QUANTITIES)
EMPTY = tuple(value for _, _, value in QUANTITIES.values())
#: history name -> the one value it holds
EMPTY_ROWS = {f"{cls}_{quantity}": value for cls in CLASSES if cls not in COMPUTED
              for quantity, (_, _, value) in QUANTITIES.items()}


def active(cfg):
    """Whether this domain works the radar rows out."""
    return int(getattr(cfg, "sbm_diagnostics", 0) or 0) == 1 and int(getattr(cfg, "mp_physics", 0) or 0) == 30


def scratch_shapes(cfg):
    """The slots of a domain with the switch on; none without it."""
    return {slot: (int(cfg.nz), int(cfg.ny), int(cfg.nx)) for _, slot in SLOTS} if active(cfg) else {}


def empty_rows(cfg, *, allocate=True):
    """The 30 rows that hold one value everywhere, their four values each stored once."""
    if not active(cfg):
        return {}
    shape = (int(cfg.nz), int(cfg.ny), int(cfg.nx))
    make = np.full if allocate else (lambda shape, value, dtype: np.broadcast_to(dtype(value), shape))
    held = {value: make(shape, value, np.float32) for value in set(EMPTY_ROWS.values())}
    return {name: held[value] for name, value in EMPTY_ROWS.items()}


def validate(cfg, refuse):
    value = cfg.sbm_diagnostics
    if type(value) is not int or value not in (0, 1):
        raise refuse(f"sbm_diagnostics must be the integer 0 or 1, got {value!r}")
    if value == 1 and cfg.mp_physics != 30:
        raise refuse("sbm_diagnostics = 1 writes the polarimetric radar fields of the fast spectral bin microphysics, "
                     f"mp_physics = 30, and this domain has mp_physics = {cfg.mp_physics}. WRF would write 54 fields "
                     "of zeros. Set sbm_diagnostics = 0, or mp_physics = 30")
