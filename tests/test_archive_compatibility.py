"""Old restart and prepared-domain keys on a fixed catalog, independent of execution."""
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
from types import SimpleNamespace


def _examples():
    from gpuwm.config import RunConfig
    from gpuwm.core.nest_lifecycle import DomainFollowConfig
    from gpuwm.core.storm_tracking import FollowConfig
    from gpuwm.core.streaming import StreamingOptions
    from gpuwm.experiment import DomainConfig, experiment_from_run_config

    run = RunConfig(nx=192, ny=160, nz=49, dx=900., dy=900., ztop=20000.,
                    dt=3., run_seconds=3600., output_interval_s=60., moist=True,
                    grid_id=1, specified=True, spec_bdy_width=5, spec_zone=1,
                    relax_zone=4, mp_physics=18, terrain_opt=1, map_proj=1,
                    # What the released digests below were made of; "wrf_481" and "edge" since 3.1.4.
                    mu_relax_version="wrf_480", nssl_snow_number="wrf_461")
    plain = experiment_from_run_config(run, datetime(2020, 1, 1))
    tiles = StreamingOptions(mode="on", store="host", tile_nx=96, tile_ny=80, nbuffers=1)
    tiled = replace(plain, tiles=tiles, domains=(replace(plain.root, tiles=tiles),))
    follow = DomainFollowConfig(
        tracker=FollowConfig(field="pressure", threshold=1., search_margin_cells=4,
                             min_shift_cells=1, max_shift_cells=4, cooldown_seconds=60.),
        cadence_seconds=60., max_move_parent_cells=4, min_overlap_fraction=0.25)
    child = DomainConfig(
        grid_id=2, parent_id=1, i_parent_start=20, j_parent_start=18,
        parent_grid_ratio=3, parent_time_step_ratio=3, history_interval_s=60.,
        start_time=plain.start_time, follow=follow,
        run=replace(run, nx=99, ny=90, grid_id=2, dx=300., dy=300., dt=1.,
                    nested=True, specified=False,
                    nest_accumulation_archive=True))    # the rain rule of the released digests; off since 3.1.4
    return dict(plain=plain, tiled=tiled, following=replace(plain, domains=(plain.root, child)))


def _digests(exp):
    from gpuwm.core.model import experiment_fingerprint_and_components
    from gpuwm.core.nest_relocation import mark_fingerprint_across_move
    from gpuwm.io.restart_continuation import accepts
    from gpuwm.prepared_single_domain_forecast import _single_checkpoint_identity
    from gpuwm.ingest.prepared_cache import _canonical, prepared_cache_identity
    from gpuwm.io.restart import _configuration_fingerprint, physics_setup_fingerprint

    # A restart reuses stored provenance, even if the executable that
    # could produce a new forcing archive has changed in the meantime.
    source = {"kind": "archive", "sha256": "1" * 64}
    catalog = SimpleNamespace(run_provenance=source)
    fingerprint, components = experiment_fingerprint_and_components(exp, catalog)
    result = {"experiment": fingerprint}
    unchanged = SimpleNamespace(_experiment_fingerprint_components=components)
    changed = SimpleNamespace(_experiment_fingerprint_components=dict(
        components, input_catalog={"kind": "archive", "sha256": "9" * 64}))
    for version in ("3.1.1", "3.1.2"):
        header = {"producer": {"version": version},
                  "experiment_fingerprint_components": components}
        assert accepts(header, unchanged, longer_run=False)
        assert not accepts(header, changed, longer_run=False)
    if len(exp.domains) > 1:
        from gpuwm.experiment import domain_config_document
        follow = domain_config_document(exp.domains[1])["follow"]
        assert follow["tracker"]["field"] == "pressure" and "moves" not in follow
        result["moved"] = mark_fingerprint_across_move(fingerprint, "6" * 64)
        assert result["moved"] != mark_fingerprint_across_move(fingerprint, "7" * 64)
    else:
        inputs = SimpleNamespace(
            source="gfs", experiment=exp, cache_reader=SimpleNamespace(content_sha256="8" * 64),
            file_sha256={"analysis": "9" * 64})
        single = _single_checkpoint_identity(inputs, {"source_sha256": "a" * 64})
        result["prepared_checkpoint"] = sha256(_canonical(single).encode()).hexdigest()
    for domain in exp.domains:
        prefix = f"d{domain.grid_id}"
        result[prefix + "_configuration"] = _configuration_fingerprint(domain.run)
        result[prefix + "_physics"] = physics_setup_fingerprint(None, domain.run)
        identity = prepared_cache_identity(
            bridge_manifest_sha256="2" * 64, source_manifest_sha256="3" * 64,
            static_cache_sha256="4" * 64, namelist_sha256="5" * 64,
            domain_config=domain, forcing_hours=(0, 1), source_identity=source)
        result[prefix + "_preparation"] = sha256(_canonical(identity).encode()).hexdigest()
    return result


# Checkpoint and preparation digests from the released configuration
# constructors, with a fixed catalog and unchanged archived authorities.
# Since 3.1.4 the configuration and physics digests of a nest leave its rain
# rule out: a resumed nest keeps the rule of its checkpoint, whose stored
# configuration is read into this spelling before the two are compared
# (gpuwm.io.restart). Its experiment and preparation keys are 3.1.2's.
_EXPECTED = {
    "fast": {
        "following": "904b2d4423a2765aca2e65cd90400d8a4b851ab80d6b060bb41e399a5440cf7d",
        "plain": "f6a70e092f244e06e6191bb14d1a41d824c9a51d25fb0205be0d4e94b79a5cd2",
        "tiled": "0429bbd3ec490958523a86f976cfebc1bf1b4e0bba7036ea6e53ee3403517db4",
    },
    "strict": {
        "following": "b2a5c611e435d91cea33bb7fcf61de37bc0969f3821f6ac35806ccf34f0e82ef",
        "plain": "fa1fbfca8e9b7051bbe2cda4afa9ed837f9b7a4a64f85eda251ddeb41d5105a3",
        "tiled": "175917ba16c59b89bc811a261446732f81682a6e68c43efa5fe22acdb6bbffc3",
    },
}


def test_restart_and_preparation_identities():
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys

    # Each process selects its arithmetic before importing the model.
    for mode in ("fast", "strict"):
        env = dict(os.environ, GPUWM_NUMERICS=mode, GPUWM_WRF_EXACT="0",
                   GPUWM_FAST_DEFAULTS="1", CUDA_VISIBLE_DEVICES="")
        proc = subprocess.run([sys.executable, "-B", "-I", str(Path(__file__).resolve())],
                              env=env, check=True, capture_output=True, text=True)
        assert json.loads(proc.stdout) == _EXPECTED[mode]


if __name__ == "__main__":
    import json
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    print(json.dumps({
        key: sha256(json.dumps(_digests(exp), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        for key, exp in _examples().items()
    }))
