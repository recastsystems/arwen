"""Exercise sign changes and the full subnormal interval on each LES stress."""
from unittest.mock import patch

import pytest

from les_tiny import fill_tiny


def compare(shape, steep, coefficients):
    import test_les_scalar_stress_gpu as scalar
    import test_les_momentum_gpu as wind
    import test_les_thermal_gpu as thermal
    from gpuwm.core import les_mixing

    fixture = scalar.fixture

    def tiny(*args, **kwargs):
        common, kh, khv, fields = fixture(*args, **kwargs)
        # Keep the metrics nonzero. Cross the subnormal range both on
        # transported values at normal diffusivity and on the coefficients.
        if coefficients:
            inputs = [kh, khv, *fields[3:]]
        else:
            inputs = [*common[:3], common[6], *fields[:3]]
        for n, item in enumerate(inputs):
            fill_tiny(item, n)
        return common, kh, khv, fields

    with patch.object(scalar, "fixture", tiny):
        for spatial in (False, True):
            assert thermal._compare(shape, steep, False, spatial) == 0
        assert wind._compare(shape, steep, False) == 0
        launch = les_mixing._launch
        for options in (dict(compact=False), dict(compact=True), dict(brick=True)):
            def call(*args, **kwargs):
                return launch(*args, **options, **kwargs)
            with patch.object(les_mixing, "_launch", call):
                scalar._compare(shape, steep, False)


@pytest.mark.gpu
def test_les_subnormal_fields():
    import os
    from pathlib import Path
    import subprocess
    import sys
    from gpuwm.core.preflight import read_compile_platform

    if read_compile_platform() != ("120", "13.4.92"):
        pytest.skip("the requested stress operators are compiler-specific")
    env = dict(os.environ, GPUWM_NUMERICS="fast", GPUWM_WRF_EXACT="0", GPUWM_FAST_DEFAULTS="1")
    subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env, check=True)


if __name__ == "__main__":
    from test_les_scalar_stress_gpu import _GRIDS
    for grid, terrain, _ in _GRIDS:
        for coeff in (False, True):
            compare(grid, terrain, coeff)
