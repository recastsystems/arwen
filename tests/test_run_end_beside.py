"""The end of a prepared run beside its writers."""
from __future__ import annotations

import threading

import pytest

from gpuwm import prepared_single_domain_forecast as door


def test_a_job_beside_the_end_gives_its_value_or_its_error():
    gate = threading.Event()

    def job():
        gate.wait(10)
        return "read"
    beside = door._BesideTheEnd(job, "t")
    gate.set()
    assert beside.result() == "read"

    def changed():
        raise RuntimeError("prepared cache changed during execution")
    with pytest.raises(RuntimeError, match="changed during execution"):
        door._BesideTheEnd(changed, "t").result()
