"""A tree started from met_em files settles ArWen+ like the other doors, before anything is priced."""
import os
from types import SimpleNamespace

import pytest

from gpuwm import prepared_domain_tree_forecast as tree
from gpuwm.core import arwen_plus


class _Reached(Exception):
    pass


def test_the_run_settles_arwen_plus_before_it_prices(monkeypatch, tmp_path):
    exp = SimpleNamespace(domains=())
    seen = []

    def settle(given):
        seen.append(given)
        raise _Reached

    monkeypatch.setattr(arwen_plus, "validate_experiment", settle)
    monkeypatch.setattr(tree, "_door_estimate", lambda *a, **k: pytest.fail("priced before ArWen+ was settled"))
    with pytest.raises(_Reached):
        tree.run_prepared_tree(SimpleNamespace(experiment=exp), output_directory=tmp_path / "out", io_mode="none")
    assert seen == [exp]


def test_a_switch_set_to_0_stays_off(monkeypatch):
    monkeypatch.setenv(arwen_plus.ENV, "0")
    arwen_plus.validate_experiment(SimpleNamespace(domains=()))
    assert os.environ[arwen_plus.ENV] == "0"
    assert not arwen_plus.requested()
