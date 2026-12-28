"""GLSEA from the site's own daily copy when its one public server does not answer.

Breakage it prevents: on 23 Dec 2026 apps.glerl.noaa.gov was down for hours, no other server carries GLSEA, and every
Great Lakes run kept the forcing's lake temperature although the day before's analysis had been served once.
"""
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError

import numpy as np
import pytest

import gpuwm.ingest.lake_state as obs

START = datetime(2026, 12, 23, 21, tzinfo=timezone.utc)
LAT, LON = np.array([42.2, 47.5]), np.array([-81.0, -87.5])


def analysis(path, variable, day, value):
    from gpuwm.io.classic_product import ClassicProduct
    lat, lon = np.arange(41., 49., .5), np.arange(-90., -78., .5)
    with ClassicProduct(path) as ds:
        for name, size in (('time', 1), ('latitude', lat.size), ('longitude', lon.size)):
            ds.createDimension(name, size)
        v = ds.createVariable('time', 'f8', ('time',)); v.units = 'seconds since 1970-01-01T00:00:00Z'
        v[:] = np.array([datetime(2026, 12, day, 12, tzinfo=timezone.utc).timestamp()])
        for name, axis, units in (('latitude', lat, 'degrees_north'), ('longitude', lon, 'degrees_east')):
            v = ds.createVariable(name, 'f8', (name,)); v.units = units; v[:] = axis
        v = ds.createVariable(variable, 'f4', ('time', 'latitude', 'longitude'))
        v.units = 'degree_C' if variable == 'sst' else 'percent'; v[:] = np.full((1, lat.size, lon.size), value, np.float32)


@pytest.fixture
def site(monkeypatch, tmp_path):
    """The public server (its ``days``, or down) and a folder of copies, through the module's own urlopen."""
    folder = tmp_path/'copy'; folder.mkdir(); real = obs.urlopen
    class Site:
        days, down, asked = {}, False, []
        @staticmethod
        def copy(*days):
            for day in days:
                analysis(folder/f'GLSEA_ACSPO_GCS-202612{day}.nc', 'sst', day, float(day))
                analysis(folder/f'GL_Ice_Concentration_GCS-202612{day}.nc', 'ice_concentration', day, 0.)
    def urlopen(request, timeout=None):
        url = request if isinstance(request, str) else request.full_url
        if url.startswith('file:'):
            return real(request, timeout=timeout)
        if 'noaa-nos-ofs' in url:   # the lake models that stand in when neither the server nor a copy answers
            raise URLError(ConnectionRefusedError('refused'))
        day, variable = int(url.split('(2026-12-')[1][:2]), 'sst' if 'GLSEA_ACSPO' in url else 'ice_concentration'
        Site.asked.append((variable, day))
        if Site.down:
            raise URLError(TimeoutError('timed out'))
        if day not in Site.days:
            raise HTTPError(url, 404, 'Not Found', {}, None)
        served = tmp_path/f'served-{variable}-{day}.nc'; analysis(served, variable, day, Site.days[day])
        return real(served.as_uri())
    Site.asked = []
    monkeypatch.setattr(obs, 'urlopen', urlopen)
    monkeypatch.setattr(obs, 'FETCH_RETRY_DELAYS', (0., 0., 0.))
    monkeypatch.setenv(obs.COPY_ROOT_ENV, folder.as_uri())
    return Site


def load(tmp_path, start=START):
    cache = tmp_path/'cache'
    values, receipt = obs.load_state('auto', start, LAT, LON, cache=cache)
    return (None if 'water_temperature' not in values else round(float(values['water_temperature'][0]-273.15), 3)), obs.describe(receipt), receipt


def test_the_server_is_read_first_and_the_run_says_so(site, tmp_path):
    site.days = {22: 7.}; site.copy(21, 22)
    water, line, receipt = load(tmp_path)
    assert water == 7. and receipt['source'] == 'glsea' and 'read from its public server' in line and 'copy' not in line.replace('the copy has no 2026-12-23T12:00Z', '')
    assert sorted(site.asked) == [('ice_concentration', 22), ('ice_concentration', 23), ('sst', 22), ('sst', 23)]


def test_a_silent_server_gives_the_newest_copy_after_two_tries(site, tmp_path):
    site.down = True; site.copy(20, 21, 22)
    water, line, receipt = load(tmp_path)
    assert water == 22. and receipt['status'] == 'bound'
    assert "from the analysis of 2026-12-22T12:00Z (33 h before the start), read from this site's own daily copy" in line
    assert 'the newer 2026-12-23T12:00Z: URLError: timed out' in line and 'the copy has no 2026-12-23T12:00Z' in line
    assert sorted(site.asked) == [('ice_concentration', 23)]*2 + [('sst', 23)]*2     # never asked again for the days before


def test_a_copy_up_to_72_hours_old_is_used_and_an_older_one_is_not(site, tmp_path):
    site.down = True; site.copy(21)
    assert load(tmp_path)[0] == 21.                                                  # 57 h
    assert load(tmp_path, START.replace(day=24, hour=13))[0] is None                 # 73 h
    assert load(tmp_path, START.replace(day=24, hour=12))[0] == 21.                  # 72 h


def test_the_server_keeps_its_own_limit_of_48_hours(site, tmp_path):
    site.days = {21: 5.}
    assert load(tmp_path)[0] is None and max(day for _, day in site.asked) == 23 and min(day for _, day in site.asked) == 22


def test_without_the_setting_nothing_changes(site, monkeypatch, tmp_path):
    site.down = True; site.copy(22); monkeypatch.delenv(obs.COPY_ROOT_ENV)
    water, line, _ = load(tmp_path)
    assert water is None and len(site.asked) == 8 and 'did not answer after 4 tries on fresh connections at each of its 1 address(es)' in line
    site.down, site.days = False, {22: 7.}
    water, line, receipt = load(tmp_path)
    assert water == 7. and 'read from' not in line and all('read_from' not in r for r in receipt['records'])


def test_every_member_of_an_ensemble_reads_the_same_copy(site, tmp_path):
    site.down = True; site.copy(21)
    with obs.one_analysis_for(tmp_path/'run'):
        first = load(tmp_path)
        site.down, site.days = False, {22: 7.}; site.copy(22)                        # back, and a newer copy, before member 2
        (tmp_path/'cache').rename(tmp_path/'old')                                    # member 2 on another machine
        second = load(tmp_path)
    assert first[0] == second[0] == 21. and "own daily copy" in second[1]
