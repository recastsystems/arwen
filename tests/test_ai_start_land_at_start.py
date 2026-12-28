"""An AI-model start at a later lead takes its land from the GFS valid then.

THE BREAKAGE THIS PREVENTS.  AIGFS and AIGEFS publish no soil, no skin
temperature and no 2 m humidity; the land state is borrowed from GFS.  The
fetch took GFS f000 and the composition carried that analysis to every lead
whatever lead the run started at, so a run started at f012 of a 00Z cycle
(noon over the Americas) began with the ground and 2 m humidity of midnight.
The donor's lead now counts from the request's start and the composition
binds the one record of the cycle valid at the run's start.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from gpuwm import fetch_routes
from gpuwm.mapped_composition import load_composition
from gpuwm.source_authorities import packaged_authorities

CYCLE = datetime(2026, 12, 21, 0)


@pytest.mark.parametrize("source, member", [("aigfs", None), ("aigefs", "mem003")])
@pytest.mark.parametrize("start", [0, 12, 18])
def test_the_gfs_donor_is_the_lead_the_run_starts_at(source, member, start):
    plan = fetch_routes.resolve_request(source, cycle=CYCLE, hours=12, start_hour=start,
                                        member=member)
    assert plan.leads[0] == start
    (donor,) = plan.donors
    assert donor.source == "gfs"
    assert donor.cycle == CYCLE
    assert donor.leads == (start,)


@pytest.mark.parametrize("profile", ["aigfs-gdas-hybrid-grib2-v1", "aigefs-member-hybrid-grib2-v1"])
def test_the_composition_binds_the_record_valid_at_the_start(profile):
    authority = packaged_authorities(profile)
    contract = load_composition(authority["composition"], authority["mapping"])
    binding = contract["field_sources"]["physical_analysis_surface"]
    assert binding["time_alignment"] == "source_cycle_window_start_broadcast"
    assert {"skin_temperature", "soil_temperature", "specific_humidity_2m"} <= set(binding["fields"])
