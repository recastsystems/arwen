"""Strict numerics (GPUWM_WRF_EXACT=1): a member of an ensemble with nests has the words of its run alone.

THE BREAKAGE THIS PREVENTS: the packed nest edges gave each member other words than its own coupler does in strict numerics.
"""
import pytest

from conftest import requires_gpu
from gpuwm.wrf_exact import ENABLED
from test_ensemble_prepared_nested_batch_gpu import _member_models, _words

pytestmark = [pytest.mark.gpu, requires_gpu, pytest.mark.skipif(not ENABLED, reason="needs GPUWM_WRF_EXACT=1")]
# With the sea-level pressure of the severe set too, where the fixture makes it.
SETS = [{}, {"pressure": True}] if "pressure" in _member_models.__code__.co_varnames else [{}]


@pytest.mark.parametrize("members", [2, 4])
@pytest.mark.parametrize("smooth", [0, 2])
@pytest.mark.parametrize("fields", SETS)
def test_members_with_nests_equal_their_runs_alone(members, smooth, fields, capsys):
    import cupy as cp
    from gpuwm.core.model import execute_experiment
    from gpuwm.ensemble.prepared_nested_batch import (
        STRICT_MEMBERS, PreparedHybridNestedBatch, ResidentNestedEdgeFactory, capture_original_member_schedule)
    alone = _member_models(members, smooth, **fields)
    for model, options in alone:
        execute_experiment(model, **options)
    together = _member_models(members, smooth, **fields)
    bindings = [capture_original_member_schedule(member, model,
        operation_authority=lambda **unused: {"layout": "strict nests"}, execution_options=options)
        for member, (model, options) in enumerate(together)]
    wait = cp.cuda.get_current_stream().synchronize
    batch = PreparedHybridNestedBatch(bindings, ordinary_forecast_bytes=dict.fromkeys(range(members), 1 << 26),
        available_bytes=2 << 30, ordinary_memory_evidence="bounded physical fixture full ordinary reserve",
        pack_factory=ResidentNestedEdgeFactory(qualification_receipt={"scope": "strict nests"}),
        completion_wait=wait, array_module=cp)
    receipt = batch.execute()
    wait()
    assert [_words(cp, model) for model, _ in together] == [_words(cp, model) for model, _ in alone]
    assert receipt["operations"] and not any(row["packed"] for row in receipt["operations"])
    assert receipt["fallback_reasons"] == [STRICT_MEMBERS] and STRICT_MEMBERS in capsys.readouterr().out
