"""The packed PBL seam must retain each original member's health check."""
from types import SimpleNamespace

import pytest

from gpuwm.ensemble.packed_production_physics import _MemberDriver


def test_member_checks_its_own_rates_after_rendezvous():
    events = []
    rates = ({"du": object()}, {"du": object()})

    def exchange(member, ordinal, kind, binding, args, kwargs):
        events.append(("ready", member))
        return rates[member]

    owner = SimpleNamespace(_rendezvous=exchange)
    for member in (0, 1):
        proxy = _MemberDriver(owner, member)

        def check(result):
            assert result is rates[member]
            events.append(("checked", member))

        assert proxy._leaf("pbl", (), {"check_tendencies": check}) is rates[member]
    assert events == [("ready", 0), ("checked", 0), ("ready", 1), ("checked", 1)]


def test_member_propagates_invalid_tendency_before_coupling():
    owner = SimpleNamespace(_rendezvous=lambda *_: {"du": float("nan")})

    def reject(result):
        if result["du"] != result["du"]:
            raise FloatingPointError("MYNN invalid du")

    with pytest.raises(FloatingPointError, match="member 0: MYNN invalid du"):
        _MemberDriver(owner, 0)._leaf("pbl", (), {"check_tendencies": reject})


def test_bad_member_is_named_before_external_ledger_drain():
    from gpuwm.core import health_ledger
    owner = SimpleNamespace(_rendezvous=lambda *_: {"du": float("nan")})
    token = object()
    failure = FloatingPointError("MYNN PBL produced a non-finite du tendency")

    def validate(_):
        assert health_ledger.active() is None
        raise failure

    with health_ledger.deferring(token):
        with pytest.raises(FloatingPointError, match="member 2: MYNN PBL.*du") as raised:
            _MemberDriver(owner, 2)._leaf("pbl", (), {"check_tendencies": validate})
        assert raised.value.__cause__ is failure
        assert health_ledger.active() is token
