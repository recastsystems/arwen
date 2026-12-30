"""WRF 4.6.1 live non-prognostic nest feedback.

Registry.EM_COMMON's ``u`` rows select the operator. Only fields actually
carried on both domains participate. Physics fields use their native Registry
symbols; atmospheric prognostics and base state remain in nest.py. Every
runtime two-way feedback invokes this inventory, independently of the thermal
variable and numerics mode.
"""
from __future__ import annotations

# Public-domain WRF Registry.EM_COMMON, non-dyn_em ij/ilj/ikj copy u rows.
# NEST_POS/NEST_MASK use mark_domain, a geometry marker, not a field copy.
FEEDBACK_OPERATORS = {
    "lu_index": "pick",
    "q2": "avg",
    "t2": "avg",
    "th2": "avg",
    "psfc": "avg",
    "u10": "avg",
    "v10": "avg",
    "lpi": "avg",
    "qvold": "avg",
    "qnwfa2d": "avg",
    "qnifa2d": "avg",
    "qnbca2d": "avg",
    "qnocbb2d": "avg",
    "qnbcbb2d": "avg",
    "toposlpx": "avg",
    "toposlpy": "avg",
    "slope": "avg",
    "slp_azi": "avg",
    "shdmax": "pick",
    "shdmin": "pick",
    "shdavg": "pick",
    "irrigation": "avg",
    "irr_rand_field": "avg",
    "tslb": "pick",
    "smois": "pick",
    "sh2o": "pick",
    "smcrel": "pick",
    "xice": "pick",
    "icedepth": "pick",
    "xicem": "pick",
    "albsi": "pick",
    "snowsi": "pick",
    "ivgtyp": "ipick",
    "isltyp": "ipick",
    "vegfra": "pick",
    "acgrdflx": "avg",
    "acsnow": "pick",
    "acrunoff": "pick",
    "acsnom": "pick",
    "snow": "pick",
    "snowh": "pick",
    "canwat": "pick",
    "sstsk": "pick",
    "tsk_rural": "pick",
    "tr_urb2d": "pick",
    "tgr_urb2d": "pick",
    "tb_urb2d": "pick",
    "tg_urb2d": "pick",
    "tc_urb2d": "pick",
    "qc_urb2d": "pick",
    "uc_urb2d": "pick",
    "xxxr_urb2d": "pick",
    "xxxb_urb2d": "pick",
    "xxxg_urb2d": "pick",
    "xxxc_urb2d": "pick",
    "cmcr_urb2d": "pick",
    "drelr_urb2d": "pick",
    "drelb_urb2d": "pick",
    "drelg_urb2d": "pick",
    "flxhumr_urb2d": "pick",
    "flxhumb_urb2d": "pick",
    "flxhumg_urb2d": "pick",
    "tgrl_urb3d": "pick",
    "smr_urb3d": "pick",
    "trl_urb3d": "pick",
    "tbl_urb3d": "pick",
    "tgl_urb3d": "pick",
    "sh_urb2d": "pick",
    "lh_urb2d": "pick",
    "g_urb2d": "pick",
    "rn_urb2d": "pick",
    "ts_urb2d": "pick",
    "frc_urb2d": "pick",
    "utype_urb2d": "ipick",
    "imperv": "pick",
    "canfra": "pick",
    "u10e": "avg",
    "v10e": "avg",
    "ctopo": "avg",
    "ctopo2": "avg",
    "f_ice_phy": "avg",
    "f_rain_phy": "avg",
    "f_rimef_phy": "avg",
    "om_ml": "pick",
    "h_diabatic": "avg",
    "qv_diabatic": "avg",
    "qc_diabatic": "avg",
    "refl_10cm": "avg",
    # The lowest level of the last file's, where a storm tracker's look overwrites the volume between two files.
    "refl_of_last_file": "avg",
    "msft": "pick",
    "msfu": "pick",
    "msfv": "pick",
    "msftx": "pick",
    "msfty": "pick",
    "msfux": "pick",
    "msfuy": "pick",
    "msfvx": "pick",
    "msfvx_inv": "pick",
    "msfvy": "pick",
    "f": "pick",
    "e": "pick",
    "sina": "pick",
    "cosa": "pick",
    "ht": "avg",
    "tsk": "pick",
    "rainc": "avg",
    "rainsh": "avg",
    "rainnc": "avg",
    "i_rainc": "ipick",
    "i_rainnc": "ipick",
    "snownc": "avg",
    "graupelnc": "avg",
    "hailnc": "avg",
    "th_old": "avg",
    "qv_old": "avg",
    "vmi3d": "avg",
    "di3d": "avg",
    "rhopo3d": "avg",
    "phii3d": "avg",
    "vmi3d_2": "avg",
    "di3d_2": "avg",
    "rhopo3d_2": "avg",
    "phii3d_2": "avg",
    "vmi3d_3": "avg",
    "di3d_3": "avg",
    "rhopo3d_3": "avg",
    "phii3d_3": "avg",
    "itype": "avg",
    "itype_2": "avg",
    "itype_3": "avg",
    "acswupt": "avg",
    "acswuptc": "avg",
    "acswdnt": "avg",
    "acswdntc": "avg",
    "acswupb": "avg",
    "acswupbc": "avg",
    "acswdnb": "avg",
    "acswdnbc": "avg",
    "aclwupt": "avg",
    "aclwuptc": "avg",
    "aclwdnt": "avg",
    "aclwdntc": "avg",
    "aclwupb": "avg",
    "aclwupbc": "avg",
    "aclwdnb": "avg",
    "aclwdnbc": "avg",
    "i_acswupt": "ipick",
    "i_acswuptc": "ipick",
    "i_acswdnt": "ipick",
    "i_acswdntc": "ipick",
    "i_acswupb": "ipick",
    "i_acswupbc": "ipick",
    "i_acswdnb": "ipick",
    "i_acswdnbc": "ipick",
    "i_aclwupt": "ipick",
    "i_aclwuptc": "ipick",
    "i_aclwdnt": "ipick",
    "i_aclwdntc": "ipick",
    "i_aclwupb": "ipick",
    "i_aclwupbc": "ipick",
    "i_aclwdnb": "ipick",
    "i_aclwdnbc": "ipick",
    "swupt": "avg",
    "swuptc": "avg",
    "swuptcln": "avg",
    "swdnt": "avg",
    "swdntc": "avg",
    "swdntcln": "avg",
    "swupb": "avg",
    "swupbc": "avg",
    "swupbcln": "avg",
    "swdnb": "avg",
    "swdnbc": "avg",
    "swdnbcln": "avg",
    "lwupt": "avg",
    "lwuptc": "avg",
    "lwuptcln": "avg",
    "lwdnt": "avg",
    "lwdntc": "avg",
    "lwdntcln": "avg",
    "lwupb": "avg",
    "lwupbc": "avg",
    "lwupbcln": "avg",
    "lwdnb": "avg",
    "lwdnbc": "avg",
    "lwdnbcln": "avg",
    "clat": "pick",
    "tmn": "pick",
    "tyr": "pick",
    "tyra": "pick",
    "tdly": "pick",
    "xland": "pick",
    "achfx": "avg",
    "aclhf": "avg",
    "snowc": "pick",
    "prec_acc_c": "avg",
    "prec_acc_nc": "avg",
    "snow_acc_nc": "avg",
    "tml": "pick",
    "t0ml": "pick",
    "hml": "pick",
    "h0ml": "pick",
    "huml": "pick",
    "hvml": "pick",
    "tmoml": "pick",
}

#: The sea-ice model's own column (gpuwm/ocean/seaice), picked with the ``xice`` it belongs to.  THE BREAKAGE THIS
#: PREVENTS: the outer domain took the nest's ice fraction over its own ice volume.  Ice only the nest had was gone
#: again at the outer domain's next ice step; where only the outer domain had ice, its volume stayed on open water.
SEAICE_COLUMN = ("ice_volume", "ice_snow_mass", "ice_skin", "ice_thickness", "ice_snow_depth")
FEEDBACK_OPERATORS.update(dict.fromkeys(SEAICE_COLUMN, "pick"))


def _ice_without_a_model(ice, lake, skin, new_ice_thickness):
    """The column of a nest that started without ice and so runs no ice model, for an outer domain that runs one.

    Lake ice is not the sea-ice model's: its column stays empty, as in a domain that runs the model.
    """
    import numpy as np
    ice = ice * (lake < .5)
    thickness, none = np.float32(new_ice_thickness), ice * np.float32(0)
    return dict(ice_volume=ice * thickness, ice_thickness=(ice > 0) * thickness, ice_snow_mass=none,
                ice_snow_depth=none, ice_skin=np.minimum(skin, np.float32(273.15)))


def _scratch_of(state, slot, store=None):
    """One scratch slot of a resident state or of a streamed one's store (``store``, where the caller holds it)."""
    owner = getattr(state, "_streamed_domain", None)
    if owner is not None:
        return (owner.store if store is None else store).get(f"scratch/{slot}")
    return getattr(state, "_scratch", {}).get(slot)


def _carriers(state, store=None):
    """Registry symbol -> live array, without allocating device storage.  ``store``: as in :func:`_scratch_of`."""
    owner = getattr(state, "_streamed_domain", None)
    if owner is not None:
        store = owner.store if store is None else store
        fields = {key[7:]: value for key, value in store.items()
                  if key.startswith("fields/")}
        get_state = lambda name: store.get(f"state/{name}")
        get_scratch = lambda name: store.get(f"scratch/{name}")
        rainc = get_scratch("cu_rainc")
    else:
        physics = getattr(state, "physics", None)
        fields = dict(getattr(physics, "fields", {}))
        get_state = lambda name: getattr(state, name, None)
        get_scratch = lambda name: getattr(state, "_scratch", {}).get(name)
        rainc = getattr(physics, "rainc", None)
        urban = getattr(physics, "urban", None)
        if urban is not None:
            fields.update(getattr(urban, "fields", {}))
    if rainc is not None:
        fields["rainc"] = rainc
    # Registry's hdu radar field uses copy_fcn too. The history handoff
    # aliases this carrying scratch, so feedback must update it before the
    # parent frame consumes it (nest_feedbackup_interp.inc:2159).
    for name in ("refl_10cm", "refl_of_last_file"):
        refl = get_scratch(name)
        if refl is not None:
            fields[name] = refl
    for name in ("rainnc", "snownc", "graupelnc", "hailnc"):
        value = get_scratch("mp_" + name)
        if value is not None:
            fields[name] = value
    # The totals of the running prec_acc_dt window (Registry rhdu), kept
    # under their own names.
    for name in ("prec_acc_c", "prec_acc_nc", "snow_acc_nc"):
        value = get_scratch(name)
        if value is not None:
            fields[name] = value
    for native, attr in (
            ("h_diabatic", "h_diabatic"), ("qv_diabatic", "qv_diabatic"),
            ("qc_diabatic", "qc_diabatic"), ("qnwfa2d", "nwfa2d"),
            ("qnifa2d", "nifa2d"), ("f_ice_phy", "f_ice"),
            ("f_rain_phy", "f_rain"), ("f_rimef_phy", "f_rimef"),
            ("th_old", "th_old"), ("qv_old", "qv_old"),
            ("vmi3d", "vmi3d"), ("di3d", "di3d"),
            ("rhopo3d", "rhopo3d")):
        value = get_state(attr)
        if value is None:
            # Eta Ferrier (95) holds its fractions under the Registry's names.
            value = get_state(native)
        if value is not None:
            fields[native] = value
    return fields


class _BucketFeedback:
    """The bucketed totals of a two-way child fed back whole (``bucket_mm``, ``bucket_j``, default numerics).

    WRF averages the child's emptied amounts and takes the counter of its middle cell, so a parent cell over child
    cells emptied a different number of times is off by whole buckets. The mean is taken of the totals instead, and
    the parent keeps it as amount and counter. Strict numerics (and no buckets) leave WRF's exchange as it is.
    RAINC and RAINNC count in ``bucket_mm``, the sixteen radiation totals (ACSWDNB, ...) in ``bucket_j``.
    """

    def __init__(self, parent, node, reg, zone, parent_store=None, child_store=None):
        from gpuwm.core.bucket_totals import nest_size
        from gpuwm.core.misc_buckets import AMOUNTS

        def sizes(run):
            return {name: nest_size(run, "bucket_mm" if name in ("rainc", "rainnc") else "bucket_j")
                    for name in AMOUNTS}

        # WRF empties both kinds inside bucket_mm's hourly gate: without it there is nothing to put together.
        bucketed = nest_size(node.cfg.run) is not None
        self.child_sizes = sizes(node.cfg.run) if bucketed else {}
        self.parent_sizes = sizes(parent.cfg.run) if bucketed else {}
        self.parent, self.node, self.reg, self.zone = parent, node, reg, zone
        self.parent_store, self.child_store = parent_store, child_store

    def carry_counters(self, coarse, fine):
        """Without the whole totals the counters go up as WRF's own do, the child's middle cell (``copy_fcni``)."""
        if self.parent_sizes:
            return
        from gpuwm.core.misc_buckets import COUNTERS
        for fields, domain, store in ((coarse, self.parent, self.parent_store), (fine, self.node, self.child_store)):
            for name in COUNTERS:
                counts = _scratch_of(domain.state, name, store)
                if counts is not None:
                    fields[name] = counts

    def child_total(self, name, amount):
        if self.parent_sizes.get(name) is None:
            return amount
        from gpuwm.core.bucket_totals import whole
        return whole(amount, _scratch_of(self.node.state, "i_" + name, self.child_store), self.child_sizes.get(name))

    def split_parent(self, coarse, committed):
        from gpuwm.core.bucket_totals import split
        from gpuwm.core.nest_interp import feedback_parent_bounds
        for name, size in self.parent_sizes.items():
            if size is None or name not in committed:
                continue
            counts = _scratch_of(self.parent.state, "i_" + name, self.parent_store)
            if counts is not None:
                ilo, ihi, jlo, jhi = feedback_parent_bounds(self.reg, spec_zone=self.zone)
                window = (slice(jlo, jhi + 1), slice(ilo, ihi + 1))
                coarse[name][window], counts[window] = split(coarse[name][window], size)


def _in_the_nests_rainnc(name, node, coarse, fine):
    """Whether the parent's RAINC or RAINSH under this nest is in the nest's RAINNC, because the nest runs no such scheme.

    WRF's nest carries the two all the same, at zero, and averages them up beside its RAINNC.
    THE BREAKAGE THIS PREVENTS: under a 9 km parent with a cumulus scheme and a 3 km nest without one, d01 took the
    nest's RAINNC and kept its own RAINC, so its total counted the rain under the nest twice.
    A nest that starts later, or moves, takes the parent's totals into its RAINNC on its new ground
    (physics_continuation.parent_strip_accumulations). With nest-only totals (``nest_accumulation_archive``) it has no
    rain from before its start, and the parent keeps the total that holds it.
    """
    from gpuwm.core.physics_continuation import nest_only_totals
    return (name in ("rainc", "rainsh") and coarse.get(name) is not None and fine.get(name) is None
            and "rainnc" in fine and (int(node.clock.spec.start_ticks) == 0 or not nest_only_totals(node.cfg)))


def feedback_physics(coupler, node, *, skip_names=()):
    """Restrict each live surface, soil and carried-physics Registry field.

    Resident arrays use the certified native copy kernels. Canonical stores
    are read and written in bounded rectangles; masked copy is a single
    strided child pick, with WRF's different odd/even offsets.
    """
    import cupy as cp
    import numpy as np
    from gpuwm.core.nest_interp import (
        copy_fcn, copy_fcnm, copy_fcni, feedback_child_window,
        feedback_parent_bounds)
    from gpuwm.core.nest_operands import NestWindowSource, feedback_child, rectangle_windows

    parent = node.parent
    source, target = getattr(coupler, "_feedback_ends", None) or (feedback_child(node.state), NestWindowSource(parent.state))
    source, target = source.again(), target.again()
    coarse, fine = _carriers(parent.state, target.store), _carriers(node.state, source.store)

    def at_rest():
        """Whoever computes with arrays of ``coarse`` and ``fine`` in main memory calls this first: the last steps'
        fields and the copies of this feedback may still be on their way to them."""
        source.at_rest()
        target.at_rest()

    if "ice_volume" in coarse and "ice_volume" not in fine and "xice" in fine:
        at_rest()
        fine.update(_ice_without_a_model(fine["xice"], fine["lakemask"], fine["tsk"], parent.cfg.run.seaice_new_ice_thickness))
    reg = coupler.registrations["m"]
    zone = node.cfg.run.spec_zone
    bounded = (getattr(parent.state, "_streamed_domain", None) is not None
               or getattr(node.state, "_streamed_domain", None) is not None)
    operators = {"avg": copy_fcn, "pick": copy_fcnm, "ipick": copy_fcni}
    committed = []
    buckets = _BucketFeedback(parent, node, reg, zone, target.store, source.store)
    buckets.carry_counters(coarse, fine)
    from gpuwm.core.noahmp_nest import default_feedback_operators
    rows = getattr(coupler, "_feedback_rows", None)
    # What the loop gathers here is restricted below it, by direct copies, as many fields at once as fit.
    together = []
    for name, operator in {**default_feedback_operators(node), **FEEDBACK_OPERATORS}.items():
        if name in skip_names:
            continue
        c, n = coarse.get(name), fine.get(name)
        if _in_the_nests_rainnc(name, node, coarse, fine):
            at_rest()
            ilo, ihi, jlo, jhi = feedback_parent_bounds(reg, spec_zone=zone)
            for total in (c, _scratch_of(parent.state, "i_" + name, target.store)):
                if total is not None:
                    total[jlo:jhi + 1, ilo:ihi + 1] = 0
            committed.append(name)
            continue
        if c is None or n is None:
            continue
        if buckets.parent_sizes.get(name) is not None:
            at_rest()
        n = buckets.child_total(name, n)
        if (getattr(c, "ndim", 0) not in (2, 3)
                or getattr(n, "ndim", 0) != c.ndim):
            continue
        if c.shape[:-2] != n.shape[:-2]:
            # Different soil or snow grids cannot exchange layer words.
            raise ValueError(f"nest physics feedback {name}: parent and child "
                             "layer counts differ")
        if c.shape[-2:] != (reg.nyp, reg.nxp) or n.shape[-2:] != (reg.nyc, reg.nxc):
            raise ValueError(f"nest physics feedback {name}: carrier grid "
                             "does not match the domain")
        committed.append(name)
        if not bounded:
            operators[operator](c, n, reg, spec_zone=zone)
            continue
        together.append((operator == "avg", c, n, None))
    if rows is not None and together:
        from gpuwm.core.nest_rows import restrict
        together = restrict(rows, reg, together, spec_zone=zone, **coupler._feedback_rooms())
    for average, c, n, _ in together:
        ilo, ihi, jlo, jhi = feedback_parent_bounds(reg, spec_zone=zone)
        sy, sx = coupler._transaction_chunk_shape()
        chunks = (max(1, sy // reg.nrj), max(1, sx // reg.nri))
        for window in rectangle_windows(
                (slice(jlo, jhi + 1), slice(ilo, ihi + 1)), chunks):
            if average:
                donor = feedback_child_window(reg, window, spec_zone=zone)
                child = source.device_array(n, donor)
                result = cp.empty(c[(...,) + window].shape, dtype=c.dtype)
                copy_fcn(result, child, reg, spec_zone=zone,
                         parent_window=window, child_window=donor)
            else:
                y, x = window
                ox = 1 if reg.nri % 2 else reg.nri // 2 - 1
                oy = 1 if reg.nrj % 2 else reg.nrj // 2 - 1
                donor = (slice((y.start + 1 - reg.j_parent_start) * reg.nrj + oy,
                               (y.stop + 1 - reg.j_parent_start) * reg.nrj + oy,
                               reg.nrj),
                         slice((x.start + 1 - reg.i_parent_start) * reg.nri + ox,
                               (x.stop + 1 - reg.i_parent_start) * reg.nri + ox,
                               reg.nri))
                result = source.device_array(n, donor)
            dest = c[(...,) + window]
            if isinstance(dest, np.ndarray):
                dest[...] = cp.asnumpy(result)
                target.device_to_host_bytes += int(result.nbytes)
            else:
                dest[...] = result
    if any(size is not None for size in buckets.parent_sizes.values()):
        at_rest()                          # it reads what has just been written
    buckets.split_parent(coarse, committed)
    coupler.feedback_sync_bytes += (source.host_to_device_bytes
                                    + target.device_to_host_bytes)
    return tuple(committed)
