"""Output snapshots own severe fields across resets and late file publication."""
from datetime import datetime, timedelta
import sys
from threading import Event
from types import SimpleNamespace as NS

import netCDF4
import numpy as np
import pytest

from gpuwm.core import severe_diagnostics as severe
from gpuwm.core.uh_diag import reset_up_heli_max
from gpuwm.io.child_history import ChildHistory, HistoryFile
from gpuwm.io.child_store_frame import freeze_frame
from gpuwm.io.history_layout import live_state_history_fields, produced_history_shapes
from gpuwm.io.history_selection import HistorySelection
from gpuwm.io.wrf_output_schema import REGISTRY_VAR_META
from gpuwm.io.wrfout import severe_attrs
from test_restart import _cfg, _shim_state


def _frame(planes):
    return live_state_history_fields(NS(physics=None, _scratch=planes,
                                        existing_scratch=planes.get))


def _planes():
    return {slot: np.full((4, 6), i + .25, dtype='f')
            for i, slot in enumerate(severe.PERSISTENT)}


def _read(path, expected):
    with netCDF4.Dataset(path) as ds:
        for slot, (name, units, desc) in severe.HISTORY.items():
            field = ds[name]
            assert field.units == units
            assert field.description == desc
            assert field[0].tobytes() == expected[slot].tobytes(), slot
        assert not any(name.upper() in ds.variables for name in severe.FILTER_SLOTS)


#: Every switch beside severe diagnostics that writes rotation, wind, hail or lightning fields.
OTHERS = [{}, {'nwp_diagnostics': 1, 'uh_layers': 1}, {'gsd_diagnostics': 1},
          {'afwa_diag_opt': 1, 'afwa_severe_opt': 1},
          {'nwp_diagnostics': 1, 'uh_layers': 1, 'gsd_diagnostics': 1},
          {'moist': True, 'mp_physics': 18, 'lightning_option': 3, 'nwp_diagnostics': 1, 'uh_layers': 1}]


def _state(cfg, monkeypatch):
    state = _shim_state(cfg, monkeypatch)
    if cfg.lightning_option:
        from gpuwm.core.lightning import initialize_lightning
        initialize_lightning(state, cfg)
    return state


@pytest.mark.parametrize('opts', OTHERS)
def test_one_name_has_one_source_beside_every_other_switch(monkeypatch, opts):
    disabled, enabled = _cfg(**opts), _cfg(enable_severe_diagnostics=True, **opts)
    baseline, state = _state(disabled, monkeypatch), _state(enabled, monkeypatch)
    old, frame = live_state_history_fields(baseline), live_state_history_fields(state)
    assert not set(severe.PERSISTENT).intersection(baseline._scratch)
    # The other packages keep each name they had, from their own planes; severe adds fifteen new ones.
    assert not set(old) & severe.NAMES
    assert set(frame) - set(old) == severe.NAMES and set(old) <= set(frame)
    assert len(severe.NAMES) == len(severe.HISTORY) == 15
    for name in old:
        assert not any(frame[name] is state.existing_scratch(slot) for slot in severe.PERSISTENT), name
    old_shapes, shapes = produced_history_shapes(disabled), produced_history_shapes(enabled)
    assert set(shapes) - set(old_shapes) == severe.NAMES
    for slot, (name, units, description) in severe.HISTORY.items():
        assert frame[name] is state.existing_scratch(slot)
        assert shapes[name] == (enabled.ny, enabled.nx)
        assert REGISTRY_VAR_META[name] == (description, units)


def test_the_pressure_extremes_say_what_they_are_and_start_again_with_every_frame():
    for slot, name, word in zip(severe.PRESSURE_SLOTS, ('MSLP_MIN', 'MSLP_MAX'), ('Minimum', 'Maximum')):
        assert severe.HISTORY[slot][:2] == (name, 'Pa') and slot in severe.RESET_SLOTS
        text = REGISTRY_VAR_META[name][0]
        assert text.startswith(word + ' sea-level pressure since last history output')
        assert 'over high ground it swings with the surface temperature' in text and '0: no step counted yet' in text
    # The older rows stand where they stood; the new ones follow them.
    names = [name for name, _, _ in severe.HISTORY.values()]
    assert names[-3:] == ['HAIL_DIAM_MAX', 'MSLP_MIN', 'MSLP_MAX']
    rows = list(REGISTRY_VAR_META)
    assert [name for name in rows if name in severe.NAMES] == names


def test_no_other_package_declares_a_severe_name():
    from gpuwm.avgflx_contract import HISTORY as AVGFLX
    from gpuwm.core.hail import HISTORY as HAIL
    from gpuwm.core.output_diagnostics import HISTORY as OUTPUT
    from gpuwm.lightning_contract import FLASH_FIELDS
    others = [row[0] for table in (AVGFLX, HAIL) for row in table.values()]
    others += [row[0] for slot, row in OUTPUT.items() if slot not in severe.HISTORY]
    others += [name.upper() for name in (*FLASH_FIELDS, 'lpi')]
    assert not severe.NAMES.intersection(others)


def test_the_file_says_from_when_the_maxima_count():
    assert severe_attrs(_cfg()) == {}
    assert severe_attrs(_cfg(enable_severe_diagnostics=True)) == {severe.START_ATTRIBUTE: 15.0}
    assert severe_attrs(_cfg(enable_severe_diagnostics=True, severe_diagnostics_start_minutes=0))[severe.START_ATTRIBUTE] == 0
    from gpuwm.config import validate_run_config
    for wrong in (-1.0, float('nan'), float('inf'), True, '10'):
        with pytest.raises(ValueError, match='severe_diagnostics_start_minutes'):
            validate_run_config(_cfg(enable_severe_diagnostics=True, severe_diagnostics_start_minutes=wrong))


def test_severe_preset_preserves_native_selection_and_honors_explicit_drop():
    preset = HistorySelection(preset='severe')
    assert not preset.keeps('W_UP_MAX')
    frame = _frame(_planes())
    assert set(preset.select(frame)) == set(frame)
    between = HistorySelection(full_history_interval_s=3600, between_preset='severe',
                               between_history_add=('TSK',)).for_lead(300)
    assert set(between.select(frame)) == set(frame)
    assert between.keeps('TSK') and not between.keeps('QKE')
    # A file starts the interval's maxima again, so it holds them; W_UP_MAX was left out.
    assert between.keeps('W_UP_MAX')
    assert set(HistorySelection(preset='severe', history_drop=('MAX_GUST10',)).select(
        frame)) == set(frame) - {'MAX_GUST10'}


def _in_tiles(slots, **scratch):
    """A domain in tiles between two steps: its arrays in the store, the state it was laid out from beside it."""
    return NS(existing_scratch=scratch.get, _streamed_domain=NS(
        store={'scratch/' + slot: row for slot, row in slots.items()}, scalars={}))


def test_streamed_reset_changes_only_the_interval_rows():
    slots = _planes()
    saved = {name: row.copy() for name, row in slots.items()}
    reset_up_heli_max(_in_tiles(slots))
    for slot in severe.RESET_SLOTS:
        assert not slots[slot].view('u4').any()
    for slot in set(slots) - set(severe.RESET_SLOTS):
        assert saved[slot].tobytes() == slots[slot].tobytes()


@pytest.mark.parametrize('owner', ['frame', 'gsd_diagnostics'])
def test_the_updraft_helicity_window_in_tiles_ends_where_the_whole_domains_ends(owner):
    """THE BREAKAGE THIS PREVENTS (3.1.2): with gsd_diagnostics = 1 the maximum runs for reset_interval1, and a run in tiles
    set it to zero at every frame, so frames every 15 minutes showed the last quarter hour where a whole run showed the hour."""
    import inspect
    from gpuwm import runtime
    window = np.full((3, 4), 7, np.float32)
    reset_up_heli_max(_in_tiles({'up_heli_max': window}, **({} if owner == 'frame' else {'gsd_step_count': np.zeros(1)})))
    assert (window == (0 if owner == 'frame' else 7)).all()
    # The loop asks for the reset in one place alone: a second one knew nothing of the window's owner.
    assert 'scratch/up_heli_max' not in inspect.getsource(runtime)


@pytest.mark.parametrize('route', ['resident-copy', 'host-frame', 'checkpoint-copy',
                                   'checkpoint-borrow'])
def test_child_writer_sees_the_pre_reset_generation(tmp_path, monkeypatch, route):
    from gpuwm import offline_child_run as run
    from gpuwm.io import child_history, wrfout
    from tilestream import output

    monkeypatch.setenv('GPUWM_ASYNC_HOST_HISTORY',
                       '0' if route == 'checkpoint-borrow' else '1')
    cfg = _cfg(dt=1.2, enable_severe_diagnostics=True)
    valid = datetime(2011, 5, 24, 21, 45)
    path = tmp_path / 'child'
    planes = _planes()
    template = NS(physics=None, _scratch=planes, existing_scratch=planes.get,
                  mup=np.empty((4, 6), 'f'))
    store = {'scratch/' + name: value for name, value in planes.items()}
    setup = NS(output_statics=lambda *args: {}, thb=np.zeros(5, 'f'),
               pb=np.zeros(5, 'f'), phb=np.zeros(6, 'f'))
    stepper = NS(template=template, _run=None, store=store,
                 output_setup=lambda: setup, _live_solar_split=lambda: None)
    monkeypatch.setattr(wrfout, '_device_state_frame',
                        lambda state, **kwargs: live_state_history_fields(state))
    monkeypatch.setattr(output.physinv, 'carrier_manifest', lambda state: store)
    selection = HistorySelection(preset='severe')
    frozen = freeze_frame(stepper, cfg, None, np.empty(65536, 'u1'), selection)
    if route == 'checkpoint-borrow':
        assert frozen is None
    else:
        assert frozen is not None
    expected = {k: v.copy() for k, v in planes.items()}
    zero = np.zeros((4, 6), 'f')
    initial = NS(valid_time=valid, fields={'XLAT': zero, 'XLONG': zero})
    template.msft = template.f = template.e = template.sina = template.cosa = zero
    template.msfu = np.zeros((4, 7), 'f')
    template.msfv = np.zeros((5, 6), 'f')
    placement = NS(i_parent_start=1, j_parent_start=1, parent_grid_ratio=3)
    entered, proceed = Event(), Event()
    original = child_history.write_file

    def delayed(*args, **kwargs):
        entered.set()
        if route != 'checkpoint-borrow':
            assert proceed.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(child_history, 'write_file', delayed)
    # Leave the real offline child assembly, selection and history queue in place.
    monkeypatch.setitem(sys.modules, 'cupy', NS(asnumpy=np.asarray))
    notices = []

    def output(queue, fields, order=None):
        run._write_frame(path, template, cfg, initial, valid + timedelta(seconds=60),
                         {}, placement, history=queue,
                         landed=lambda: notices.append(path.exists()),
                         store_checkpoint=route.startswith('checkpoint'),
                         store_frame=fields, store_order=order, history_selection=selection,
                         statics={},
                         snapshot_clock=(60., 50))

    with ChildHistory() as queue:
        if route == 'host-frame':
            def publish():
                entered.set()
                assert proceed.wait(5)
                output(None, frozen(), frozen.produced)
            queue.submit_frozen(publish, lambda: None)
        else:
            output(queue, None if route == 'resident-copy' else _frame(planes))
        try:
            assert entered.wait(5)
            reset_up_heli_max(template)
            for slot, value in planes.items():
                if slot in severe.RESET_SLOTS:
                    assert not value.view('u4').any()
                else:
                    assert value.tobytes() == expected[slot].tobytes()
                value.fill(-500)
        finally:
            proceed.set()
    assert notices == [True]
    _read(path, expected)
    with netCDF4.Dataset(path) as ds:
        assert int(ds['ITIMESTEP'][0]) == 50
        assert float(ds['XTIME'][0]) == 1.


def test_store_plan_reads_the_complete_domain_instead_of_the_setup_row(monkeypatch):
    from gpuwm.io import wrfout
    from tilestream import output

    cfg = _cfg(enable_severe_diagnostics=True)
    template = _shim_state(_cfg(ny=1, enable_severe_diagnostics=True), monkeypatch)
    # The resident writer uses this common mapping for all history diagnostics.
    monkeypatch.setattr(wrfout, '_device_state_frame',
                        lambda state, **_: live_state_history_fields(state))
    planes = _planes()
    store = {'scratch/' + name: value for name, value in planes.items()}
    plan = output.store_frame_plan(template, store, cfg, extra_available=store.keys())
    live = _frame(planes)
    for slot, (name, _, _) in severe.HISTORY.items():
        assert plan.source[name] == output.SOURCE_CARRIER
        assert plan.origin[name] == 'scratch/' + slot
        assert plan.shape[name] == (4, 6)
        assert planes[slot] is live[name]
    assert not set(plan.origin.values()) & {'scratch/' + k for k in severe.FILTER_SLOTS}


def test_ranked_reset_preserves_the_borrowed_host_rows(monkeypatch):
    from test_ranked_history_windows import _ranked_pair

    frame = {'scratch/' + slot: np.full((3, 7), i + 1, dtype='f')
             for i, slot in enumerate(severe.PERSISTENT)}
    expected = {key: value.copy() for key, value in frame.items()}
    state, run = _ranked_pair(monkeypatch, frame)
    reset_up_heli_max(state)
    for key, prior in expected.items():
        assert prior.tobytes() == frame[key].tobytes()
        actual = np.concatenate([tile[key] for tile in run.tiles], axis=1)
        if key[8:] in severe.RESET_SLOTS:
            assert not actual.view('u4').any()
        else:
            assert actual.tobytes() == prior.tobytes()
