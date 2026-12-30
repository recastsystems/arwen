"""CPU coverage for operator approvals, memory evidence and startup messages."""
import ast
from dataclasses import replace
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from gpuwm import nvrtc_pairing
from gpuwm.core import arwen_plus as ap, child_memory, child_price_terms
from gpuwm.core import kernel_frame_recordings, les_fast, les_mixing, mixing_ordered
from gpuwm.core import nssl2_contract, nssl2_fast, nssl2_storm, preflight, regional_speed
from gpuwm.core import shinhong_storm, storm_platform as policy, storm_start, streaming
from test_child_workspace import mapped, plan
from test_les_diagnostic_ccn import _storm
from test_nssl2_storm import _cfg as radar, ready  # noqa: F401
from test_storm_platform import _state

REFERENCE = ("120", "13.4.92")
OTHER = ("89", "13.2.86")
BUILDS = [("120", "12.9.86"), ("120", "13.2.86"),
          ("89", "13.4.92"), ("89", "12.9.86"), OTHER]


def _inline_pairs(text):
    if not re.search(r"""['"]\d{2,3}['"]""", text) or not re.search(r"""['"]\d+\.\d+\.\d+['"]""", text):
        return
    for node in ast.walk(ast.parse(text)):
        if (isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 2
                and all(isinstance(e, ast.Constant) and isinstance(e.value, str)
                        for e in node.elts)):
            sm, version = (e.value for e in node.elts)
            if sm.isdigit() and re.fullmatch(r"\d+\.\d+\.\d+", version):
                yield sm, version


def test_only_the_table_defines_storm_compiler_pairs():
    root = Path(policy.__file__).resolve().parents[1]
    # Distinct evidence for Noah-MP, and a verification data-file index.
    unrelated = {
        "core/noahmp_selected_frames.py": {("120", "12.9.86"), ("120", "13.0.88")},
        "verify/bigstep_momentum_oracle.py": {("89", "12.9.86")},
    }
    assert list(_inline_pairs('if platform == ("89", "13.2.86"): pass')) == [OTHER]
    offenders = []
    for source in root.rglob("*.py"):
        key = source.relative_to(root).as_posix()
        if key in {"core/storm_platform.py", "core/kernel_frame_recordings.py"}:
            continue
        for pair in _inline_pairs(source.read_text(encoding="utf-8-sig")):
            if pair not in unrelated.get(key, ()):
                offenders.append((key, pair))
    assert not offenders


@pytest.fixture
def device(ready, monkeypatch):
    for key in ("ARWEN_PLUS", "ARWEN_PLUS_MIXING", "GPUWM_LES_FAST",
                "GPUWM_STORM_SHINHONG", "GPUWM_NSSL2_DIAGNOSTIC_CCN"):
        monkeypatch.delenv(key, raising=False)
    for part in policy.ALL_PARTS:
        if part.startswith("LES_"):
            monkeypatch.delenv("GPUWM_" + part, raising=False)
    monkeypatch.setattr(nvrtc_pairing, "cupy_cuda_major", lambda: (13, None))
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    return ready


def _operator(part, monkeypatch):
    c = _storm()
    if part == "NSSL_STORM":
        cfg = radar()
        mode = nssl2_contract.resolve_nssl2_mode_for_config(cfg)
        return nssl2_storm.eligible(SimpleNamespace(), cfg, mode)
    if part == "SHINHONG":
        return shinhong_storm.eligible(49, 1, None, object())
    if part.startswith("ORDERED_"):
        return mixing_ordered.qualified(_state(), c)
    if part == "LES_MIXING":
        return les_mixing._eligible(c)
    if part == "LES_NSSL_80":
        return nssl2_fast.direct_fall(80) == 80
    return les_fast.selected(part[4:], c)


@pytest.mark.parametrize("pair", BUILDS + [REFERENCE])
def test_each_platform_on_and_off(device, monkeypatch, pair):
    device.compile_platform = pair
    with ap.offline_child_scope():
        monkeypatch.delitem(policy.AUDITED_PLATFORMS, pair, raising=False)
        assert not any(_operator(p, monkeypatch) for p in policy.ALL_PARTS)
        monkeypatch.setitem(policy.AUDITED_PLATFORMS, pair, policy.ALL_PARTS)
        for part in sorted(policy.ALL_PARTS):
            assert _operator(part, monkeypatch), part


@pytest.mark.parametrize("part", sorted(policy.ALL_PARTS))
def test_a_failure_is_local(device, monkeypatch, part):
    device.compile_platform = OTHER
    monkeypatch.setitem(policy.AUDITED_PLATFORMS, OTHER, policy.ALL_PARTS - {part})
    with ap.offline_child_scope():
        assert not _operator(part, monkeypatch)
        assert _operator("NSSL_STORM" if part == "SHINHONG" else "SHINHONG", monkeypatch)


def test_word_approvals_are_not_prices(device, monkeypatch):
    assert all(policy.checked(REFERENCE, p) for p in policy.ALL_PARTS)
    for pair in (("120", "13.3.33"), ("89", "13.2.51")):
        assert not any(policy.checked(pair, p) for p in policy.ALL_PARTS)
    device.compile_platform = OTHER
    monkeypatch.setitem(policy.AUDITED_PLATFORMS, OTHER, policy.ALL_PARTS)
    with ap.offline_child_scope():
        assert les_fast.selected("ROUTES", _storm())
    for term in ("legacy_shin", "child_views", "nssl_64", "child_pool", "les_pool",
                 "whole_nssl"):
        assert not child_price_terms.price_checked(OTHER, term)


def test_rtx_30_and_40_take_the_fast_parts_with_the_compilers_that_were_read(device, monkeypatch):
    """The boundary-layer sweep is not listed there, and the fallout of more than 64 levels on RTX 40 with 13.4.92 only.
    A build next to the two that were read keeps the ordinary steps."""
    # The storm radar has a test of its own (test_nssl2_storm.py): there the windows decide.
    parts = policy.ALL_PARTS - {"NSSL_STORM"}
    most = parts - {"SHINHONG", "LES_NSSL_80"}
    for sm, version, on in (("89", "13.4.92", parts - {"SHINHONG"}), ("89", "12.9.86", most), ("89", "13.3.33", set()),
                            ("86", "13.4.92", most), ("86", "12.9.86", most), ("86", "13.2.86", set())):
        device.compile_platform = (sm, version)
        with ap.offline_child_scope():
            assert {part for part in parts if _operator(part, monkeypatch)} == on
    alone = {pair for pair, row in policy.AUDITED_PLATFORMS.items() if policy.MARCH_ONLY in row}
    assert alone == {("86", "13.4.92"), ("86", "12.9.86")}


@pytest.mark.parametrize("recording", [None, "unrelated", "nssl2"])
def test_missing_frames_are_conservative(device, monkeypatch, recording):
    from test_child_workspace import DEVICE
    cfg = mapped(nx=700, ny=630)
    profile = replace(DEVICE, compile_platform=OTHER)
    device.compile_platform = OTHER
    monkeypatch.setattr(preflight, "envelope_platform", lambda *a, **k: "linux")
    monkeypatch.setitem(policy.AUDITED_PLATFORMS, OTHER, policy.AUDITED_PLATFORMS[REFERENCE])
    records = () if recording is None else (
        SimpleNamespace(platform_key=OTHER, platform_family="linux", frames={recording: 0},
                        strict_recording=None),)
    monkeypatch.setattr(kernel_frame_recordings, "KERNEL_LOCAL_FRAME_RECORDINGS", records)
    assert policy.audited_device(device, "LES_ROUTES")
    assert not child_price_terms.price_checked(OTHER, "whole_nssl")
    assert not child_price_terms.price_checked(OTHER, "les_pool")
    result = plan(cfg, profile=profile, free=24 * 2**30)
    e = result.estimate
    assert isinstance(e, child_memory.ChildWorkspaceEstimate)
    assert e.toolchain_margin > 0
    # Without a reading: an eighth more than the largest one of the radiation solvers, and the wider margin.
    stack = child_price_terms.paired_radiation_stack(profile, cfg.nz)
    assert 1.1 * 1424 < stack < 1.2 * 1424
    assert e.non_pool_device_bytes >= (
        profile.cuda_context_bytes + profile.reservation_bytes(stack) + e.toolchain_margin)
    assert result.pricing_error is None
    assert plan(cfg, profile=profile, free=e.peak_envelope_bytes + 512*2**20 - 1).mode == "streamed"


def test_notice_once_per_run_and_nested_review(device, monkeypatch, capsys):
    device.compile_platform = ("120", "13.2.86")
    monkeypatch.delitem(policy.AUDITED_PLATFORMS, device.compile_platform, raising=False)
    for _ in range(2):
        with ap.environment_scope():
            with ap.offline_child_scope():
                assert not les_fast.selected("ROUTES", _storm())
                assert not les_fast.selected("MOMENTUM", _storm())
            with streaming.tile_pool_scope():
                assert not shinhong_storm.eligible(49, 1, None, object())
        line, = capsys.readouterr().err.splitlines()
        assert all(word in line for word in ("RTX 50", "sm_120", "13.2.86", "fast parts are off"))
        assert "nvidia-cuda-nvrtc==13.4.92" in line


def _bound_state():
    hook = object()
    binding = SimpleNamespace(mode=nssl2_contract.DEFAULT_MODE, shapes=(0., 1.),
                              hooks=SimpleNamespace(nucond_qvexcess=hook, _ss_consumer=hook))
    return SimpleNamespace(physics=SimpleNamespace(nssl2_binding=binding))


def test_startup_before_stepping_unchecked_generation(device, monkeypatch, capsys):
    device.compile_platform = OTHER
    monkeypatch.setattr(policy, "AUDITED_PLATFORMS", {REFERENCE: policy.ALL_PARTS})
    with streaming.tile_pool_scope():
        state = _bound_state()
        streaming.make_stepper(state, radar(), decision=SimpleNamespace(stream=False))
        line, = capsys.readouterr().err.splitlines()
        assert "RTX 40" in line and "13.2.86" in line and "pip install" not in line
        assert not nssl2_storm.eligible(state, radar(), nssl2_contract.DEFAULT_MODE)
        assert capsys.readouterr().err == ""


@pytest.mark.parametrize("major", [12, 13, None])
def test_only_matching_wheel_and_operator_may_be_recommended(device, monkeypatch, capsys, major):
    device.compile_platform = OTHER
    monkeypatch.setattr(nvrtc_pairing, "cupy_cuda_major", lambda: (major, None))
    monkeypatch.setattr(policy, "AUDITED_PLATFORMS", {
        REFERENCE: policy.ALL_PARTS, ("89", "12.8.99"): {"LES_ROUTES"},
        ("89", "13.2.20"): {"NSSL_STORM"}, ("89", "12.9.77"): {"NSSL_STORM"}})
    with streaming.tile_pool_scope():
        storm_start.report_resident(_bound_state(), radar())
    line, = capsys.readouterr().err.splitlines()
    assert "13.4.92" not in line and "12.8.99" not in line
    if major == 12:
        assert "nvidia-cuda-nvrtc-cu12==12.9.77" in line and "13.2.20" not in line
    elif major == 13:
        assert "nvidia-cuda-nvrtc==13.2.20" in line and "12.9.77" not in line
    else:
        assert "pip install" not in line


def test_incompatible_wheel_has_no_bad_pin(device, monkeypatch, capsys):
    device.compile_platform = ("120", "12.9.86")
    monkeypatch.setattr(nvrtc_pairing, "cupy_cuda_major", lambda: (12, None))
    monkeypatch.setattr(policy, "AUDITED_PLATFORMS", {REFERENCE: policy.ALL_PARTS})
    with streaming.tile_pool_scope():
        storm_start.report_resident(_bound_state(), radar())
    line, = capsys.readouterr().err.splitlines()
    assert "CUDA 12" in line and "cupy-cuda13x" in line
    assert "pip install" not in line and REFERENCE[1] not in line


@pytest.mark.parametrize("name,value", [
    ("GPUWM_FAST_DEFAULTS", "0"), ("GPUWM_STORM_NSSL", "0"),
    ("ARWEN_PLUS", "0"), ("GPUWM_NUMERICS", "strict"), ("GPUWM_WRF_EXACT", "1")])
def test_off_or_ineligible_is_quiet(device, monkeypatch, capsys, name, value):
    device.compile_platform = OTHER
    monkeypatch.setenv(name, value)
    if name == "GPUWM_NUMERICS":
        from gpuwm import numerics
        monkeypatch.setattr(numerics, "_mode", value)
    if name == "GPUWM_WRF_EXACT":
        monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: True)
    with streaming.tile_pool_scope():
        storm_start.report_resident(_bound_state(), radar())
        storm_start.report_resident(_bound_state(), replace(radar(), nwp_diagnostics=0))
    assert not capsys.readouterr().err


@pytest.mark.parametrize("approved", [True, False])
@pytest.mark.parametrize("version,major", [("12.9.86", 12), ("13.2.86", 13), ("13.4.92", 13)])
def test_published_parts_and_mixing_message(device, monkeypatch, capsys, version, major, approved):
    """The three compilers run every storm part; one whose ordered mixing is not approved says so in one line."""
    from test_aerosol_child_price import aerosol
    from gpuwm.core import arwen_plus_mixing
    cfg = aerosol(diff_6th_form="noaa_wrf39", damp_opt=3)
    device.compile_platform = ("120", version)
    assert policy.STORM <= policy.AUDITED_PLATFORMS[device.compile_platform]
    if not approved:
        if version == REFERENCE[1]:
            pytest.skip("the line recommends this compiler itself")
        monkeypatch.setitem(policy.AUDITED_PLATFORMS, device.compile_platform,
                            policy.AUDITED_PLATFORMS[device.compile_platform] - {policy.MIXING})
    monkeypatch.setattr(nvrtc_pairing, "cupy_cuda_major", lambda: (major, None))
    with ap.offline_child_scope():
        for p in (policy.TRANSPORT, policy.DIFF6, policy.RADAR):
            assert _operator(p, monkeypatch)
        assert not capsys.readouterr().err
        ap.settle_child(cfg)
        assert arwen_plus_mixing._ordered_child(cfg)
        capsys.readouterr()
        s = _state()
        storm_start.report_resident(s, cfg)
        msg = capsys.readouterr().err
        assert mixing_ordered.qualified(s, cfg) is approved
        assert not capsys.readouterr().err
        if approved:
            assert not msg
        else:
            assert len(msg.splitlines()) == 1
            assert version in msg and "ordered mixing" in msg
            if major == 12:
                assert "CUDA 12" in msg and "cupy-cuda13x" in msg and "pip install" not in msg
            else:
                assert "pip install nvidia-cuda-nvrtc==13.4.92" in msg


@pytest.mark.parametrize("version", ["12.9.86", "13.2.86"])
def test_ordinary_mixing_plan_fits_only_at_the_ordinary_price(device, monkeypatch, version):
    from test_aerosol_child_price import aerosol, price, DEVICE

    cfg = aerosol(nx=300, ny=270, diff_6th_form="noaa_wrf39", damp_opt=3)
    key = ("120", version)
    device.compile_platform = key
    monkeypatch.setitem(policy.AUDITED_PLATFORMS, key, policy.AUDITED_PLATFORMS[key] - {policy.MIXING})
    profile = replace(DEVICE, compile_platform=key)
    monkeypatch.setattr(preflight, "envelope_platform", lambda *a, **k: "linux")
    selected = price(cfg, profile=profile)
    assert not mixing_ordered.qualified(_state(), cfg)
    assert selected.mode == "resident"
    # The ordinary path writes the same named staggered and scalar owners.
    # Check the price, not just the absence of a launch.
    items = {item.name for item in selected.estimate.domains[0].items}
    assert {"diff6_x", "diff6_y", "smag_rw", "smag_rth", "smag_rqv"} <= items
    with monkeypatch.context() as m:
        m.delitem(policy.AUDITED_PLATFORMS, key)
        ordinary = price(cfg, profile=profile)
    assert selected.peak_envelope_bytes == ordinary.peak_envelope_bytes
    assert selected.estimate.non_pool_device_bytes == ordinary.estimate.non_pool_device_bytes
    threshold = ordinary.peak_envelope_bytes + preflight.EXTERNAL_MARGIN_BYTES
    assert price(cfg, profile=profile, free=threshold).mode == "resident"
    assert price(cfg, profile=profile, free=threshold-1).mode == "streamed"


def test_unrecorded_full_pair_uses_full_census(device, monkeypatch):
    from test_child_workspace import DEVICE
    monkeypatch.setattr(preflight, "envelope_platform", lambda *a, **k: "linux")
    cfg = mapped()
    profile = replace(DEVICE, compile_platform=("89", "99.1.1"))
    ordinary = plan(cfg, profile=profile)
    monkeypatch.setitem(policy.AUDITED_PLATFORMS, profile.compile_platform, policy.ALL_PARTS)
    approved = plan(cfg, profile=profile)
    assert ordinary.peak_envelope_bytes == approved.peak_envelope_bytes
    assert ordinary.mode == approved.mode
    assert approved.estimate.toolchain_margin > 0


def test_new_approval_can_be_limited_to_just_transport(device, monkeypatch, capsys):
    device.compile_platform = OTHER
    monkeypatch.setitem(policy.AUDITED_PLATFORMS, OTHER, {policy.TRANSPORT})
    with ap.offline_child_scope():
        assert les_fast.selected("ROUTES", _storm())
        assert not capsys.readouterr().err
        assert not les_fast.selected("DIFF6_PACK", _storm())
        assert not les_fast.selected("MOMENTUM", _storm())
        assert not mixing_ordered.qualified(_state(), _storm())
        line, = capsys.readouterr().err.splitlines()
        assert "sixth-order" in line


def test_partial_approvals_do_not_authorize_expensive_les_shortcuts(device, monkeypatch):
    from test_les_child_memory import DEVICE, _estimate
    from gpuwm.core.les_child_memory import LesChildWorkspaceEstimate
    device.compile_platform = ("120", "13.2.86")
    profile = replace(DEVICE, compile_platform=device.compile_platform)
    monkeypatch.setattr(preflight, "envelope_platform", lambda *a, **k: "linux")
    cfg = _storm()
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert ap.les_child(cfg)
        assert not isinstance(_estimate(cfg, profile=profile), LesChildWorkspaceEstimate)


def test_legacy_pair_all_launches_and_price_flags(device, monkeypatch):
    assert device.compile_platform == REFERENCE
    with ap.offline_child_scope():
        for part in policy.ALL_PARTS:
            assert _operator(part, monkeypatch)
    for term in ("child_views", "nssl_64", "child_pool", "les_pool", "whole_nssl"):
        assert child_price_terms.price_checked(REFERENCE, term)


def test_les_opt_out_is_silent(device, monkeypatch, capsys):
    device.compile_platform = OTHER
    monkeypatch.setenv("GPUWM_LES_FAST", "0")
    with ap.offline_child_scope():
        assert les_fast.selection_report(_storm())["form"] == "ordinary"
    assert capsys.readouterr().err == ""


def test_vetoed_or_unbound_radar_does_not_probe(device, monkeypatch, capsys):
    def forbidden():
        pytest.fail("a different veto must return before reading the card")

    monkeypatch.setattr(preflight, "live_device_local_memory_profile", forbidden)
    with streaming.tile_pool_scope():
        storm_start.report_resident(SimpleNamespace(), radar())
        storm_start.report_resident(_bound_state(), replace(radar(), nwp_diagnostics=0))
        monkeypatch.setenv("GPUWM_STORM_NSSL", "0")
        storm_start.report_resident(_bound_state(), radar())
    assert not capsys.readouterr().err


def test_no_notice_leaks_after_an_exception(device, monkeypatch, capsys):
    device.compile_platform = OTHER
    monkeypatch.delitem(policy.AUDITED_PLATFORMS, OTHER, raising=False)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="forecast stopped"), streaming.tile_pool_scope():
            storm_start.report_resident(_bound_state(), radar())
            raise RuntimeError("forecast stopped")
        assert len(capsys.readouterr().err.splitlines()) == 1


def test_filter_only_does_not_warn_about_disabled_stresses(device, monkeypatch, capsys):
    device.compile_platform = ("120", "13.2.86")
    monkeypatch.setenv("GPUWM_LES_FAST", "0")
    monkeypatch.setenv("GPUWM_LES_DIFF6_PACK", "1")
    with ap.offline_child_scope():
        assert ap._les_labels(_storm()) == ["packed diff6"]
    assert capsys.readouterr().err == ""


def test_pool_is_not_a_shallow_stack_record(device, monkeypatch):
    from test_child_workspace import DEVICE
    from test_les_child_memory import _cfg, _estimate
    from gpuwm.core.les_child_memory import LesChildWorkspaceEstimate
    monkeypatch.setattr(preflight, "envelope_platform", lambda *a, **k: "linux")
    monkeypatch.setitem(policy.AUDITED_PLATFORMS, REFERENCE,
                        policy.AUDITED_PLATFORMS[REFERENCE] - {"nssl_64"})
    deep = {"nssl2": 15504, "nssl2_driver_support": 15504}
    taken = child_price_terms.launched_nssl(deep, (mapped(),), DEVICE)
    assert set(taken.values()) == {child_price_terms.UNREAD_NSSL_FRAME} != {child_price_terms.SHALLOW_NSSL_FRAME}
    for e in (plan(mapped()).estimate, _estimate(_cfg())):
        assert isinstance(e, child_memory.ChildWorkspaceEstimate)
    assert isinstance(e, LesChildWorkspaceEstimate)


def test_shallow_price_does_not_enable_unchecked_operators(device, monkeypatch):
    pair = ("89", "13.4.92")
    device.compile_platform = pair
    assert child_price_terms.price_checked(pair, "nssl_64")
    monkeypatch.setitem(policy.AUDITED_PLATFORMS, pair, {"nssl_64"})
    with ap.offline_child_scope():
        assert not any(_operator(p, monkeypatch) for p in policy.ALL_PARTS)
    monkeypatch.setattr(kernel_frame_recordings, "KERNEL_LOCAL_FRAME_RECORDINGS", ())
    assert not child_price_terms.price_checked(pair, "nssl_64")
