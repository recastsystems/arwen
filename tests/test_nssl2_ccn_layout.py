"""Resolved NSSL layouts and diagnostic CCN inventory."""
from types import SimpleNamespace

from gpuwm.core import nssl2_contract as contract


def test_hail_layout_and_ccn_inventory():
    assert not contract.two_moment_hail_density_config(SimpleNamespace(mp_physics=18))
    for flags in contract.PORTED_VARIANT_MODES:
        mode = contract.NSSL2Mode(*flags)
        assert contract.two_moment_hail_density(mode) == (flags in (
            (True, True, False, 2, 0), (True, True, True, 2, 0)))
    for flag in (0, -1, 1):
        cfg = SimpleNamespace(mp_physics=18, nssl_2moment_on=-1, nssl_hail_on=-1,
                              nssl_ccn_on=flag, nssl_density_on=-1, nssl_3moment=0)
        mode = contract.resolve_nssl2_mode_for_config(cfg)
        assert contract.two_moment_hail_density_config(cfg)
        assert mode.predicted_ccn == (flag != 0)
        assert len(mode.transported_fields) == (15 if flag == 0 else 16)
        assert contract.pinned_zero_fields(mode) == (("qnn",) if not flag else ())
        cfg.mp_physics = 8
        assert not contract.two_moment_hail_density_config(cfg)
