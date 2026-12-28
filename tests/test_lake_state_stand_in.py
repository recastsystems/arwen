"""When GLSEA's one server is down, the Great Lakes start from NOAA's lake models, not from the forcing.

Breakage it prevents: on 23 Dec 2026 apps.glerl.noaa.gov did not answer, no other server carries GLSEA, and every lake of
a Great Lakes run kept the forcing's own temperature.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import gpuwm.ingest.lake_state as obs

START = datetime(2026, 12, 22, 21, tzinfo=timezone.utc)
LAT, LON = np.array([42.2, 43.6, 44.5, 47.5]), np.array([-81.0, -77.9, -87.0, -87.5])   # Erie, Ontario, Michigan, Superior
WATER = dict(leofs=4., loofs=5., lmhofs=6., lsofs=3.)


def model_file(path, basin, when, *, curved=False, depth=(0., 5.)):
    """A lake model's regular-grid file: two-dimensional coordinates, depth levels, fill on land."""
    from gpuwm.io.classic_product import ClassicProduct
    tile = next(t for t in obs.source_rows()['nos-great-lakes']['tiles'] if t['dataset'] == basin)
    lat = np.arange(round(tile['south']*10), round(tile['north']*10)+2)/10
    lon = np.arange(round(tile['west']*10)-1, round(tile['east']*10)+2)/10
    grid = list(np.meshgrid(lat, lon, indexing='ij'))
    if curved:
        grid[0] = grid[0]+.01*np.arange(lon.size)
    temp = np.full((1, len(depth), lat.size, lon.size), WATER[basin], np.float32)
    temp[0, 1] += 10.                                      # the deeper level is another temperature
    if basin == 'lmhofs':                                  # its grid reaches over Erie, its water does not
        temp[:, :, (grid[0] < 42.95) & (grid[1] > -83.5)] = np.nan
    with ClassicProduct(path) as ds:
        for name, size in (('time', 1), ('Depth', len(depth)), ('ny', lat.size), ('nx', lon.size)):
            ds.createDimension(name, size)
        v = ds.createVariable('time', 'f8', ('time',)); v.units = 'seconds since 1970-01-01T00:00:00Z'
        v[:] = np.array([when.timestamp()])
        v = ds.createVariable('Depth', 'f8', ('Depth',)); v.units = 'm'; v[:] = np.array(depth)
        for name, data, units in (('Latitude', grid[0], 'degrees_north'), ('Longitude', grid[1], 'degrees_east')):
            v = ds.createVariable(name, 'f8', ('ny', 'nx')); v.units = units; v[:] = data
        v = ds.createVariable('temp', 'f4', ('time', 'Depth', 'ny', 'nx')); v.units = 'Celsius'; v[:] = temp


@pytest.fixture
def servers(monkeypatch, tmp_path):
    """GLSEA down; the lake models serve every cycle but those in ``missing``."""
    class Net:
        asked, missing, glsea = [], set(), 'unreachable'
    def fetch(url, path, when, attempts, *, html_404_is_missing=False, tries=None):
        Net.asked.append(url)
        if 'glerl' in url:
            attempts.append(dict(time=when, outcome='URLError: no route')); return Net.glsea
        basin, stamp = url.split('/')[3], datetime.strptime(when, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)
        if (basin, stamp.hour) in Net.missing:
            attempts.append(dict(time=when, outcome='HTTP 404')); return 'missing'
        model_file(path, basin, stamp); attempts.append(dict(time=when, outcome='fetched')); return 'fetched'
    Net.asked, Net.missing = [], set()
    monkeypatch.setattr(obs, '_fetch_with_retries', fetch)
    return Net


def test_the_lakes_start_from_the_models_and_the_run_says_so(servers, tmp_path):
    values, receipt = obs.load_state('auto', START, LAT, LON, cache=tmp_path)
    np.testing.assert_allclose(values['water_temperature']-273.15, [4., 5., 6., 3.], atol=1e-4)   # the top level
    assert 'ice_fraction' not in values                    # the models' files carry none: the forcing's stays
    assert sorted(u.rsplit('/', 1)[1] for u in servers.asked if 'glerl' not in u) == [
        f'{b}.t18z.20261222.regulargrid.n006.nc' for b in ('leofs', 'lmhofs', 'loofs', 'lsofs')]
    assert receipt['source'] == 'nos-great-lakes' and receipt['stands_in_for']['source'] == 'glsea'
    line = obs.describe(receipt)
    assert line.startswith('WARNING lake state: nos-great-lakes water_temperature from the analysis of 2026-12-22T18:00Z')
    assert 'in place of glsea, which gave no water temperature' in line


def test_only_the_lakes_of_the_domain_are_downloaded_and_a_late_cycle_gives_the_one_before(servers, tmp_path):
    servers.missing = {('loofs', 18)}
    values, receipt = obs.load_state('auto', START, LAT[1:2], LON[1:2], cache=tmp_path)
    assert [u.rsplit('/', 1)[1][:10] for u in servers.asked if 'glerl' not in u] == ['loofs.t18z', 'loofs.t12z']
    assert receipt['records'][0]['age_hours'] == 9.0 and values['water_temperature'][0] == pytest.approx(278.15)


def test_glsea_is_used_alone_when_it_answers(servers, monkeypatch, tmp_path):
    monkeypatch.setattr(obs, 'decode_field', lambda p, row, field, when, lat, lon: (
        np.full(lat.shape, 280.), dict(field=field['name'], valid_time='2026-12-22T12:00:00+00:00', age_hours=9., covered_targets=lat.size)))
    servers.glsea = 'fetched'
    values, receipt = obs.load_state('auto', START, LAT, LON, cache=tmp_path)
    assert receipt['source'] == 'glsea' and 'stands_in_for' not in receipt and receipt['status'] == 'bound'
    assert all('glerl' in u for u in servers.asked)


def test_a_source_asked_for_by_name_is_not_replaced(servers, tmp_path):
    with pytest.raises(ValueError, match='explicit lake-state source incomplete'):
        obs.load_state('glsea', START, LAT, LON, cache=tmp_path)
    values, receipt = obs.load_state('nos-great-lakes', START, LAT, LON, cache=tmp_path)
    assert receipt['status'] == 'bound' and 'stands_in_for' not in receipt


def test_the_models_down_too_leaves_the_forcing_and_names_both(servers, tmp_path):
    servers.missing = {(b, h) for b in WATER for h in (0, 6, 12, 18)}
    values, receipt = obs.load_state('auto', START, LAT, LON, cache=tmp_path)
    assert not values and receipt['status'] == 'forcing_fallback'
    line = obs.describe(receipt)
    assert 'glsea gave nothing usable' in line and 'nos-great-lakes, which stands in for it: leofs' in line


def test_a_curved_grid_and_a_missing_level_are_refused(servers, tmp_path):
    row = obs.tile_rows(obs.source_rows()['nos-great-lakes'])[3]
    for name, kind, said in (('curved', dict(curved=True), 'not on a regular'), ('deep', dict(depth=(1., 5.)), 'no single level at 0')):
        model_file(tmp_path/f'{name}.nc', 'leofs', START, **kind)
        with pytest.raises(ValueError, match=said):
            obs.decode_field(tmp_path/f'{name}.nc', row, row['field'][0], START, LAT[:1], LON[:1])


def test_six_hourly_stamps_and_every_other_row_as_before():
    rows = obs.source_rows()
    stamps = obs.analysis_stamps(rows['nos-great-lakes'], START)
    assert stamps[0].hour == 18 and stamps[1] == stamps[0]-timedelta(hours=6) and START-stamps[-1] <= timedelta(hours=48)
    assert [s.isoformat()[:13] for s in obs.analysis_stamps(rows['glsea'], START)] == ['2026-12-22T12', '2026-12-21T12']
    assert obs.tile_rows(rows['glsea']) == [rows['glsea']]
