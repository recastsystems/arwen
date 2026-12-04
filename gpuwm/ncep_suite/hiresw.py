"""NCEP suite products: not in this release (gpuwm 3.0.11).

The doors that wrote NOAA-shaped HiresW ARW, HREF and SREF files need three
programs (rw_ncep_products, rw_href, rw_rrfs_upp) that this release does not
build or ship, so the door stops with that sentence instead of failing to
find them.
"""
from __future__ import annotations

import sys

REFUSAL = 'The NCEP suite products (HiresW ARW product files, HREF and SREF) are not in gpuwm 3.0.11: the programs that write them (rw_ncep_products, rw_href and the field-set writer rw_rrfs_upp) are not built or shipped with this release. They are planned for a later release.'


def main(argv=None) -> int:
    print(f"gpuwm.ncep_suite: {REFUSAL}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
