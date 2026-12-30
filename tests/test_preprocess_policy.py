"""The memory estimate and executable preparation policy describe one road."""
from dataclasses import asdict, replace
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

from gpuwm.core import preflight as pf, streaming as st
from gpuwm.preprocess_policy import resolve_preprocess_backend, tiles_in_host_memory
from test_prepared_tile_memory import experiment, profile
from tilestream.autoplan import GIB, Machine


@pytest.mark.parametrize("mode,store,held", [
    ("auto", "host", True), ("on", "host", True), ("off", "host", False), ("auto", "device", False)])
def test_raw_and_validated_tables_agree_on_what_stays_in_host_memory(mode, store, held):
    exp = experiment(874, 574, mode=mode, store=store)
    assert tiles_in_host_memory(experiment=exp) is held
    raw_tables = {"tiles": exp.tiles.to_mapping(), "domain": [{}]}
    assert tiles_in_host_memory(tables=raw_tables) is held
    if mode == "auto":
        # A limit written without a mode is the same table.
        raw_tables["tiles"] = {"max_redundancy": False, "store": store}
        assert tiles_in_host_memory(tables=raw_tables) is held


@pytest.mark.parametrize("backend", ["cpu", "cuda", "auto"])
def test_explicit_backend_is_preserved(backend):
    assert resolve_preprocess_backend(backend) == backend


def test_per_domain_replacement_semantics_match_the_streaming_owner():
    tables = {"tiles": {"mode": "auto", "store": "host"},
              "domain": [{"grid_id": 1, "tiles": {"mode": "off"}}]}
    assert not tiles_in_host_memory(tables=tables)
    tables["domain"].append({"grid_id": 2, "tiles": {"mode": "auto", "store": "device"}})
    assert not tiles_in_host_memory(tables=tables)
    tables["domain"].append({"grid_id": 3})
    assert tiles_in_host_memory(tables=tables)


def test_policy_import_needs_only_the_standard_library():
    root = Path(__file__).resolve().parents[1]
    code = ("import sys; sys.path.insert(0,sys.argv[1]); "
            "from gpuwm.preprocess_policy import resolve_preprocess_backend, tiles_in_host_memory; "
            "assert resolve_preprocess_backend() == 'auto'; "
            "assert tiles_in_host_memory(tables={'tiles':{'mode':'auto'},'domain':[{}]}); "
            "assert not any(name.split('.')[0] in ('numpy','cupy') for name in sys.modules)")
    done = subprocess.run([sys.executable, "-S", "-c", code, str(root)],
                          capture_output=True, text=True, env=dict(os.environ, GPUWM_NO_LOCAL_GPU="1"))
    assert done.returncode == 0, done.stdout + done.stderr


def test_actual_874_by_574_geometry_keeps_science_and_moves_only_ingest_off_gpu(monkeypatch):
    from gpuwm.ingest import preparation_workers
    # A wider pool must reserve its extra allocator and column scratch;
    # otherwise this geometry is underpriced on a machine with many CPUs.
    monkeypatch.setattr(preparation_workers, "effective_workers", lambda requested=None: 24)
    exp = experiment(874, 574)
    original = asdict(exp.root.run)
    machine = Machine(int(6.20 * GIB), 96 * GIB, device_profile=profile())
    cpu = pf.estimate_phases(exp, source="gfs", profile=profile(), machine=machine, preprocess_backend="cpu")
    cuda = replace(cpu, preprocess_backend="cuda", ingest=pf.estimate_ingest(
        exp, source="gfs", profile=profile(), forcing_interval_seconds=10800.0))
    cuda = replace(cuda, ingest_envelope_bytes=cuda.ingest.peak_envelope_bytes)
    assert cpu.preprocess_backend == cpu.ingest.preprocess_backend == "cpu"
    assert cpu.ingest_envelope_bytes == cpu.ingest.peak_envelope_bytes == 0
    assert cpu.ingest.context_bytes == cpu.ingest.device_overhead_bytes == 0
    # The itemized envelope beneath the Windows probe overhead: 11.55 GiB
    # under the retired 0.65-of-one-time transient (proof/node-reds-276),
    # 8.87 GiB with the setup itemized and measured (A65).  Either way
    # over this 6.2 GiB card, which is what moves the ingest off it.
    assert cuda.ingest_envelope_bytes - cuda.ingest.device_overhead_bytes > 8.8 * GIB
    assert cuda.ingest_envelope_bytes > machine.vram_bytes - pf.EXTERNAL_MARGIN_BYTES
    assert cpu.forecast_envelope_bytes == cuda.forecast_envelope_bytes
    assert cpu.forecast_envelope_bytes <= machine.vram_bytes - pf.EXTERNAL_MARGIN_BYTES
    assert cpu.peak_envelope_bytes == cpu.forecast_envelope_bytes
    assert cpu.ingest.items == cuda.ingest.items
    # Host RAM is priced with the host's own terms: the arrays held at once
    # plus calibrated multiples of the analysis they are built around,
    # never the CUDA pool's transient and allocator headroom.
    floor = cpu.ingest.host_preprocess_floor_bytes
    assert 0 < floor < cpu.ingest.host_preprocess_bytes
    analysis = cpu.ingest.category_bytes("analysis")
    assert cpu.ingest.tree_analysis_bytes == analysis > 0
    assert cpu.ingest.host_preprocess_bytes == floor + math.ceil(
        pf.CPU_PREPARATION_ANALYSIS_MULTIPLE * analysis
        + pf.CPU_PREPARATION_ANALYSIS_MULTIPLE_PER_INTERVAL
        * (cpu.ingest.n_forcing_times - 1) * analysis
        + 16 * preparation_workers.WORKER_SCRATCH_BYTES)
    wide_host_bytes = cpu.ingest.host_preprocess_bytes
    monkeypatch.setattr(preparation_workers, "effective_workers", lambda requested=None: 8)
    assert cpu.ingest.host_preprocess_bytes == (
        wide_host_bytes - 16 * preparation_workers.WORKER_SCRATCH_BYTES)
    # The original eight-worker calibration remains smaller here than the
    # old whole-device workspace. Extra host workers have their own price.
    # Both were set when a GFS start's edges carried water vapour alone.
    # Since 748ded8f62 they carry the five masses GFS publishes (qc, qr, qi,
    # qs, qg), priced on the host on top of the calibration (float64 series,
    # frames and tables) and not yet measured, so the comparison is held on
    # the vapour-only edges it was calibrated on.
    from gpuwm import boundary_fields
    carried = boundary_fields.source_boundary_species
    monkeypatch.setattr(
        boundary_fields, "source_boundary_species",
        lambda source: () if str(source).strip().lower() == "gfs" else carried(source))
    vapour = pf.estimate_phases(exp, source="gfs", profile=profile(), machine=machine,
                                preprocess_backend="cpu").ingest
    assert vapour.host_preprocess_bytes < (
        vapour.alloc_estimate_bytes + vapour.boundary_frame_bytes)
    monkeypatch.setattr(boundary_fields, "source_boundary_species", carried)
    assert cuda.ingest.host_preprocess_bytes == cuda.ingest.host_preprocess_floor_bytes == 0
    # Native GFS decoder retention has no measured row; unknown RAM cannot
    # become zero merely because its interpolation runs on the CPU.
    assert cpu.ingest.host_forcing_bytes is None
    assert cpu.ingest.host_peak_estimate_bytes is None
    assert asdict(exp.root.run) == original


def test_known_decoded_host_bytes_are_preserved_and_cpu_working_set_is_added():
    exp = experiment(80, 64)
    kwargs = dict(source="era5", source_grid_points=10000, decoded_valid_times=3,
                  source_fields_per_time=204, profile=profile())
    cpu = pf.estimate_ingest(exp, preprocess_backend="cpu", **kwargs)
    cuda = pf.estimate_ingest(exp, **kwargs)
    assert cpu.host_forcing_bytes == cuda.host_forcing_bytes == 8 * 10000 * 3 * 204 * 2
    assert cpu.host_peak_estimate_bytes == cpu.host_forcing_bytes + cpu.host_preprocess_bytes
    assert cuda.host_peak_estimate_bytes == cuda.host_forcing_bytes
    assert cpu.peak_envelope_bytes == 0 < cuda.peak_envelope_bytes


def test_explicit_auto_keeps_the_conservative_device_estimate():
    exp = experiment(80, 64, mode="off")
    auto = pf.estimate_phases(exp, source="gfs", preprocess_backend="auto")
    cuda = pf.estimate_phases(exp, source="gfs", preprocess_backend="cuda")
    assert auto.preprocess_backend == "auto"
    assert auto.ingest_envelope_bytes == cuda.ingest_envelope_bytes > 0


def test_bad_explicit_backend_cannot_zero_a_device_estimate():
    with pytest.raises(ValueError, match="backend"):
        pf.estimate_phases(experiment(), source="gfs", preprocess_backend="automatic")


@pytest.mark.parametrize("source", ["gfs", "era5"])
def test_a_tiled_preparation_is_priced_in_batches_on_the_card(source):
    """What the run does with a build the card does not take whole: at most 1 GiB in the pool, the arrays in host memory.
    Priced whole on the card, the preparation of every domain tiles are for was refused before the download."""
    from gpuwm.ingest.preparation_price import BATCH_POOL_BYTES
    machine = Machine(int(6.20 * GIB), 96 * GIB, device_profile=profile())
    price = lambda exp, **kw: pf.estimate_phases(exp, source=source, profile=profile(), machine=machine, **kw)
    tiled, asked = price(experiment(874, 574)), price(experiment(874, 574), preprocess_backend="cuda")
    host, whole = price(experiment(874, 574), preprocess_backend="cpu"), price(experiment(874, 574, mode="off"))
    assert tiled.preprocess_backend == "auto" and tiled.ingest.in_batches and asked.ingest.in_batches
    assert not host.ingest.in_batches and not whole.ingest.in_batches
    assert tiled.ingest_envelope_bytes == (
        BATCH_POOL_BYTES + tiled.ingest.context_bytes + tiled.ingest.device_overhead_bytes)
    assert tiled.peak_envelope_bytes == tiled.forecast_envelope_bytes < whole.ingest_envelope_bytes
    assert tiled.host_preparation_bytes == host.host_preparation_bytes > 0
    assert tiled.host_preparation_floor_bytes == host.host_preparation_floor_bytes > 0
    assert whole.host_preparation_bytes == 0
    assert "in batches on the card" in tiled.host_preparation_refusal(tiled.host_preparation_floor_bytes - 1)


def test_the_met_em_run_door_resolves_its_road_through_the_same_policy():
    """The admission and the run ask one function (no 'cuda' literal)."""
    import inspect

    from gpuwm import metem_forecast

    signature = inspect.signature(metem_forecast.prepare_metem_run)
    assert signature.parameters["preprocess_backend"].default is None
    source = inspect.getsource(metem_forecast.prepare_metem_run)
    assert "gpuwm.preprocess_policy" in source
