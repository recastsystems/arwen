"""The RUC land surface of NOAA-GSL/RUCLSM 8c9f1a8 on the GPU (``ruc_version = "ruc_8c9f1a8"``).

``kernels/ruc_8c9f1a8.cu`` in 32 bits, compiled for the card at hand and recorded in the kernel manifest.  Land, sea ice
and open water run from one call; the vegetation, soil and general tables are those of :func:`gpuwm.core.ruc.load_ruc_parameters`.
The work arena holds 623 words a land cell and 190 a sea-ice cell, one for each card, stream and thread.  Every snow, soil
and surface field of a restart is kept; the temperature of open water is not written.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import threading
import numpy as np

RUC_PIN = "8c9f1a8bb2cfb5fb8d115440fced566361fe0f20"
TABLE_WORDS = 955
ICE_ARENA_WORDS = 256
DIAGS_ARENA_WORDS = 64

#: What the scheme's unit is compiled with; its source stands alone, without the shared preamble.
KERNEL_OPTIONS = ("--std=c++17", "--fmad=true", "--ftz=false", "--prec-div=true", "--prec-sqrt=true",
                  "-DMPAS_FTZ_FALLBACK_ENABLED=0", "-DHEX_NUMERICS_FAST=1")


def land_arena_words(nsl: int, nlcat: int, nscat: int) -> int:
    """Dimension-aware scratch-arena row count for ``oracle_land_ruc_land``.

    Verified peaks from NOAA-GSL/RUCLSM ``8c9f1a8`` (with pinned 19-category soil table):
      - MODIS (nsl=6, nlcat=21, nscat=19): peak 581 words/cell -> allocates 640
      - MODIS (nsl=9, nlcat=21, nscat=19): peak 626 words/cell -> allocates 696
      - USGS  (nsl=6, nlcat=28, nscat=19): peak 609 words/cell -> allocates 640
      - USGS  (nsl=9, nlcat=28, nscat=19): peak 654 words/cell -> allocates 724 (718 for nscat=16)
    """
    return max(640, 290 + 28 * int(nsl) + 4 * int(nlcat) + 2 * int(nscat) + 32)


TABLE_LAYOUT = {'lucats': {'offset': 0, 'words': 1, 'type': 'int', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'bare': {'offset': 1, 'words': 1, 'type': 'int', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'natural': {'offset': 2, 'words': 1, 'type': 'int', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'crop': {'offset': 3, 'words': 1, 'type': 'int', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'urban': {'offset': 4, 'words': 1, 'type': 'int', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'lutype': {'offset': 5, 'words': 1, 'type': 'int', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': True}, 'ifortbl': {'offset': 6, 'words': 50, 'type': 'int', 'dim': ['1:nlus'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'snuptbl': {'offset': 56, 'words': 50, 'type': 'float', 'dim': ['1:nlus'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'rstbl': {'offset': 106, 'words': 50, 'type': 'float', 'dim': ['1:nlus'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'rgltbl': {'offset': 156, 'words': 50, 'type': 'float', 'dim': ['1:nlus'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'hstbl': {'offset': 206, 'words': 50, 'type': 'float', 'dim': ['1:nlus'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'laitbl': {'offset': 256, 'words': 50, 'type': 'float', 'dim': ['1:nlus'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'albtbl': {'offset': 306, 'words': 50, 'type': 'float', 'dim': ['1:nlus'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'z0tbl': {'offset': 356, 'words': 50, 'type': 'float', 'dim': ['1:nlus'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'lemitbl': {'offset': 406, 'words': 50, 'type': 'float', 'dim': ['1:nlus'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'pctbl': {'offset': 456, 'words': 50, 'type': 'float', 'dim': ['1:nlus'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'shdtbl': {'offset': 506, 'words': 50, 'type': 'float', 'dim': ['1:nlus'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'maxalb': {'offset': 556, 'words': 50, 'type': 'float', 'dim': ['1:nlus'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'topt_data': {'offset': 606, 'words': 1, 'type': 'float', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'cmcmax_data': {'offset': 607, 'words': 1, 'type': 'float', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'cfactr_data': {'offset': 608, 'words': 1, 'type': 'float', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'rsmax_data': {'offset': 609, 'words': 1, 'type': 'float', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'slcats': {'offset': 610, 'words': 1, 'type': 'int', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'sltype': {'offset': 611, 'words': 1, 'type': 'int', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': True}, 'bb': {'offset': 612, 'words': 30, 'type': 'float', 'dim': ['1:nsltype'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'drysmc': {'offset': 642, 'words': 30, 'type': 'float', 'dim': ['1:nsltype'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'hc': {'offset': 672, 'words': 30, 'type': 'float', 'dim': ['1:nsltype'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'maxsmc': {'offset': 702, 'words': 30, 'type': 'float', 'dim': ['1:nsltype'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'refsmc': {'offset': 732, 'words': 30, 'type': 'float', 'dim': ['1:nsltype'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'satpsi': {'offset': 762, 'words': 30, 'type': 'float', 'dim': ['1:nsltype'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'satdk': {'offset': 792, 'words': 30, 'type': 'float', 'dim': ['1:nsltype'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'satdw': {'offset': 822, 'words': 30, 'type': 'float', 'dim': ['1:nsltype'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'wltsmc': {'offset': 852, 'words': 30, 'type': 'float', 'dim': ['1:nsltype'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'qtz': {'offset': 882, 'words': 30, 'type': 'float', 'dim': ['1:nsltype'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'slpcats': {'offset': 912, 'words': 1, 'type': 'int', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'slope_data': {'offset': 913, 'words': 30, 'type': 'float', 'dim': ['1:nslope'], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'sbeta_data': {'offset': 943, 'words': 1, 'type': 'float', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'fxexp_data': {'offset': 944, 'words': 1, 'type': 'float', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'csoil_data': {'offset': 945, 'words': 1, 'type': 'float', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'salp_data': {'offset': 946, 'words': 1, 'type': 'float', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'refdk_data': {'offset': 947, 'words': 1, 'type': 'float', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'refkdt_data': {'offset': 948, 'words': 1, 'type': 'float', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'frzk_data': {'offset': 949, 'words': 1, 'type': 'float', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'zbot_data': {'offset': 950, 'words': 1, 'type': 'float', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'smlow_data': {'offset': 951, 'words': 1, 'type': 'float', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'smhigh_data': {'offset': 952, 'words': 1, 'type': 'float', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'czil_data': {'offset': 953, 'words': 1, 'type': 'float', 'dim': [], 'intent': None, 'optional': False, 'init': None, 'parameter': False, 'logical': False, 'character': False}, 'targetcell': {'offset': 954, 'words': 1, 'type': 'int', 'dim': [], 'intent': None, 'optional': False, 'init': '0', 'parameter': False, 'logical': False, 'character': False}}

ARGUMENTS = {'land_ruc_land': [('spp_lsm', 'int', (), False), ('pattern_spp_lsm', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), True), ('field_sf', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), True), ('dt', 'float', (), False), ('ktau', 'int', (), False), ('nsl', 'int', (), False), ('restart', 'int', (), False), ('cycling', 'int', (), False), ('lakemodel', 'int', (), False), ('lakemask', 'float', ('ims:ime', 'jms:jme'), False), ('graupelncv', 'float', ('ims:ime', 'jms:jme'), True), ('snowncv', 'float', ('ims:ime', 'jms:jme'), True), ('rainncv', 'float', ('ims:ime', 'jms:jme'), True), ('zs', 'float', ('1:nsl',), False), ('rainbl', 'float', ('ims:ime', 'jms:jme'), False), ('snow', 'float', ('ims:ime', 'jms:jme'), False), ('snowh', 'float', ('ims:ime', 'jms:jme'), False), ('snowc', 'float', ('ims:ime', 'jms:jme'), False), ('frzfrac', 'float', ('ims:ime', 'jms:jme'), False), ('frpcpn', 'int', (), False), ('rhosnf', 'float', ('ims:ime', 'jms:jme'), False), ('precipfr', 'float', ('ims:ime', 'jms:jme'), False), ('z3d', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('p8w', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('t3d', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('qv3d', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('qc3d', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('rho3d', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('glw', 'float', ('ims:ime', 'jms:jme'), False), ('gsw', 'float', ('ims:ime', 'jms:jme'), False), ('emiss', 'float', ('ims:ime', 'jms:jme'), False), ('chklowq', 'float', ('ims:ime', 'jms:jme'), False), ('chs', 'float', ('ims:ime', 'jms:jme'), False), ('flqc', 'float', ('ims:ime', 'jms:jme'), False), ('flhc', 'float', ('ims:ime', 'jms:jme'), False), ('mavail', 'float', ('ims:ime', 'jms:jme'), False), ('canwat', 'float', ('ims:ime', 'jms:jme'), False), ('vegfra', 'float', ('ims:ime', 'jms:jme'), False), ('alb', 'float', ('ims:ime', 'jms:jme'), False), ('znt', 'float', ('ims:ime', 'jms:jme'), False), ('z0', 'float', ('ims:ime', 'jms:jme'), False), ('snoalb', 'float', ('ims:ime', 'jms:jme'), False), ('albbck', 'float', ('ims:ime', 'jms:jme'), False), ('lai', 'float', ('ims:ime', 'jms:jme'), False), ('mminlu', 'int', (), False), ('landusef', 'float', ('ims:ime', '1:nlcat', 'jms:jme'), False), ('nlcat', 'int', (), False), ('mosaic_lu', 'int', (), False), ('mosaic_soil', 'int', (), False), ('soilctop', 'float', ('ims:ime', '1:nscat', 'jms:jme'), False), ('nscat', 'int', (), False), ('qsfc', 'float', ('ims:ime', 'jms:jme'), False), ('qsg', 'float', ('ims:ime', 'jms:jme'), False), ('qvg', 'float', ('ims:ime', 'jms:jme'), False), ('qcg', 'float', ('ims:ime', 'jms:jme'), False), ('dew', 'float', ('ims:ime', 'jms:jme'), False), ('soilt1', 'float', ('ims:ime', 'jms:jme'), False), ('tsnav', 'float', ('ims:ime', 'jms:jme'), False), ('tbot', 'float', ('ims:ime', 'jms:jme'), False), ('ivgtyp', 'int', ('ims:ime', 'jms:jme'), False), ('isltyp', 'int', ('ims:ime', 'jms:jme'), False), ('xland', 'float', ('ims:ime', 'jms:jme'), False), ('iswater', 'int', (), False), ('isice', 'int', (), False), ('xice', 'float', ('ims:ime', 'jms:jme'), False), ('xice_threshold', 'float', (), False), ('cp', 'float', (), False), ('rovcp', 'float', (), False), ('g0', 'float', (), False), ('lv', 'float', (), False), ('stbolt', 'float', (), False), ('soilmois', 'float', ('ims:ime', '1:nsl', 'jms:jme'), False), ('sh2o', 'float', ('ims:ime', '1:nsl', 'jms:jme'), False), ('smavail', 'float', ('ims:ime', 'jms:jme'), False), ('smmax', 'float', ('ims:ime', 'jms:jme'), False), ('tso', 'float', ('ims:ime', '1:nsl', 'jms:jme'), False), ('soilt', 'float', ('ims:ime', 'jms:jme'), False), ('hfx', 'float', ('ims:ime', 'jms:jme'), False), ('qfx', 'float', ('ims:ime', 'jms:jme'), False), ('lh', 'float', ('ims:ime', 'jms:jme'), False), ('sfcrunoff', 'float', ('ims:ime', 'jms:jme'), False), ('udrunoff', 'float', ('ims:ime', 'jms:jme'), False), ('acrunoff', 'float', ('ims:ime', 'jms:jme'), False), ('sfcexc', 'float', ('ims:ime', 'jms:jme'), False), ('sfcevp', 'float', ('ims:ime', 'jms:jme'), False), ('grdflx', 'float', ('ims:ime', 'jms:jme'), False), ('snowfallac', 'float', ('ims:ime', 'jms:jme'), False), ('acsnow', 'float', ('ims:ime', 'jms:jme'), False), ('snom', 'float', ('ims:ime', 'jms:jme'), False), ('smfr3d', 'float', ('ims:ime', '1:nsl', 'jms:jme'), False), ('keepfr3dflag', 'float', ('ims:ime', '1:nsl', 'jms:jme'), False), ('myjpbl', 'int', (), False), ('shdmin', 'float', ('ims:ime', 'jms:jme'), False), ('shdmax', 'float', ('ims:ime', 'jms:jme'), False), ('rdlai2d', 'int', (), False), ('globalcells', 'int', ('ims:ime',), False), ('ids', 'int', (), False), ('ide', 'int', (), False), ('jds', 'int', (), False), ('jde', 'int', (), False), ('kds', 'int', (), False), ('kde', 'int', (), False), ('ims', 'int', (), False), ('ime', 'int', (), False), ('jms', 'int', (), False), ('jme', 'int', (), False), ('kms', 'int', (), False), ('kme', 'int', (), False), ('its', 'int', (), False), ('ite', 'int', (), False), ('jts', 'int', (), False), ('jte', 'int', (), False), ('kts', 'int', (), False), ('kte', 'int', (), False)], 'ice_ruc_ice': [('spp_lsm', 'int', (), False), ('pattern_spp_lsm', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), True), ('field_sf', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), True), ('dt', 'float', (), False), ('ktau', 'int', (), False), ('nsl', 'int', (), False), ('restart', 'int', (), False), ('cycling', 'int', (), False), ('graupelncv', 'float', ('ims:ime', 'jms:jme'), True), ('snowncv', 'float', ('ims:ime', 'jms:jme'), True), ('rainncv', 'float', ('ims:ime', 'jms:jme'), True), ('zs', 'float', ('1:nsl',), False), ('rainbl', 'float', ('ims:ime', 'jms:jme'), False), ('frzfrac', 'float', ('ims:ime', 'jms:jme'), False), ('frpcpn', 'int', (), False), ('rhosnf', 'float', ('ims:ime', 'jms:jme'), False), ('precipfr', 'float', ('ims:ime', 'jms:jme'), False), ('z3d', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('p8w', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('t3d', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('qv3d', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('qc3d', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('rho3d', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('glw', 'float', ('ims:ime', 'jms:jme'), False), ('gsw', 'float', ('ims:ime', 'jms:jme'), False), ('emiss', 'float', ('ims:ime', 'jms:jme'), False), ('chklowq', 'float', ('ims:ime', 'jms:jme'), False), ('chs', 'float', ('ims:ime', 'jms:jme'), False), ('flqc', 'float', ('ims:ime', 'jms:jme'), False), ('flhc', 'float', ('ims:ime', 'jms:jme'), False), ('alb', 'float', ('ims:ime', 'jms:jme'), False), ('znt', 'float', ('ims:ime', 'jms:jme'), False), ('z0', 'float', ('ims:ime', 'jms:jme'), False), ('snoalb', 'float', ('ims:ime', 'jms:jme'), False), ('albbck', 'float', ('ims:ime', 'jms:jme'), False), ('mminlu', 'int', (), False), ('tbot', 'float', ('ims:ime', 'jms:jme'), False), ('ivgtyp', 'int', ('ims:ime', 'jms:jme'), False), ('isltyp', 'int', ('ims:ime', 'jms:jme'), False), ('xland', 'float', ('ims:ime', 'jms:jme'), False), ('myjpbl', 'int', (), False), ('iswater', 'int', (), False), ('isice', 'int', (), False), ('xice', 'float', ('ims:ime', 'jms:jme'), False), ('xice_threshold', 'float', (), False), ('cp', 'float', (), False), ('rovcp', 'float', (), False), ('g0', 'float', (), False), ('lv', 'float', (), False), ('stbolt', 'float', (), False), ('tso', 'float', ('ims:ime', '1:nsl', 'jms:jme'), False), ('soilt', 'float', ('ims:ime', 'jms:jme'), False), ('soilt1', 'float', ('ims:ime', 'jms:jme'), False), ('tsnav', 'float', ('ims:ime', 'jms:jme'), False), ('snow', 'float', ('ims:ime', 'jms:jme'), False), ('snowh', 'float', ('ims:ime', 'jms:jme'), False), ('snowc', 'float', ('ims:ime', 'jms:jme'), False), ('qsfc', 'float', ('ims:ime', 'jms:jme'), False), ('qsg', 'float', ('ims:ime', 'jms:jme'), False), ('qvg', 'float', ('ims:ime', 'jms:jme'), False), ('qcg', 'float', ('ims:ime', 'jms:jme'), False), ('hfx', 'float', ('ims:ime', 'jms:jme'), False), ('qfx', 'float', ('ims:ime', 'jms:jme'), False), ('lh', 'float', ('ims:ime', 'jms:jme'), False), ('dew', 'float', ('ims:ime', 'jms:jme'), False), ('sfcrunoff', 'float', ('ims:ime', 'jms:jme'), False), ('acrunoff', 'float', ('ims:ime', 'jms:jme'), False), ('sfcevp', 'float', ('ims:ime', 'jms:jme'), False), ('grdflx', 'float', ('ims:ime', 'jms:jme'), False), ('snowfallac', 'float', ('ims:ime', 'jms:jme'), False), ('acsnow', 'float', ('ims:ime', 'jms:jme'), False), ('snom', 'float', ('ims:ime', 'jms:jme'), False), ('globalcells', 'int', ('ims:ime',), False), ('ids', 'int', (), False), ('ide', 'int', (), False), ('jds', 'int', (), False), ('jde', 'int', (), False), ('kds', 'int', (), False), ('kde', 'int', (), False), ('ims', 'int', (), False), ('ime', 'int', (), False), ('jms', 'int', (), False), ('jme', 'int', (), False), ('kms', 'int', (), False), ('kme', 'int', (), False), ('its', 'int', (), False), ('ite', 'int', (), False), ('jts', 'int', (), False), ('jte', 'int', (), False), ('kts', 'int', (), False), ('kte', 'int', (), False)], 'diags_sfcdiags_ruclsm': [('hfx', 'float', ('ims:ime', 'jms:jme'), False), ('qfx', 'float', ('ims:ime', 'jms:jme'), False), ('tsk', 'float', ('ims:ime', 'jms:jme'), False), ('qsfc', 'float', ('ims:ime', 'jms:jme'), False), ('cqs', 'float', ('ims:ime', 'jms:jme'), False), ('cqs2', 'float', ('ims:ime', 'jms:jme'), False), ('chs', 'float', ('ims:ime', 'jms:jme'), False), ('chs2', 'float', ('ims:ime', 'jms:jme'), False), ('t2', 'float', ('ims:ime', 'jms:jme'), False), ('th2', 'float', ('ims:ime', 'jms:jme'), False), ('q2', 'float', ('ims:ime', 'jms:jme'), False), ('t3d', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('qv3d', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('dz', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('rho3d', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('p3d', 'float', ('ims:ime', 'kms:kme', 'jms:jme'), False), ('psfc2d', 'float', ('ims:ime', 'jms:jme'), False), ('cp', 'float', (), False), ('r_d', 'float', (), False), ('rovcp', 'float', (), False), ('globalcells', 'int', ('ims:ime',), False), ('ids', 'int', (), False), ('ide', 'int', (), False), ('jds', 'int', (), False), ('jde', 'int', (), False), ('kds', 'int', (), False), ('kde', 'int', (), False), ('ims', 'int', (), False), ('ime', 'int', (), False), ('jms', 'int', (), False), ('jme', 'int', (), False), ('kms', 'int', (), False), ('kme', 'int', (), False), ('its', 'int', (), False), ('ite', 'int', (), False), ('jts', 'int', (), False), ('jte', 'int', (), False), ('kts', 'int', (), False), ('kte', 'int', (), False)], 'init_rucinit': [('restart', 'int', (), False), ('cycling', 'int', (), False), ('ncells', 'int', (), False), ('nsoillevels', 'int', (), False), ('ivgtyp', 'int', ('ncells',), False), ('isltyp', 'int', ('ncells',), False), ('tslb', 'float', ('nsoillevels', 'ncells'), False), ('smois', 'float', ('nsoillevels', 'ncells'), False), ('xice', 'float', ('ncells',), False), ('smfr3d', 'float', ('nsoillevels', 'ncells'), False), ('sh2o', 'float', ('nsoillevels', 'ncells'), False), ('mavail', 'float', ('ncells',), False), ('znt', 'float', ('ncells',), False), ('snow', 'float', ('ncells',), False), ('snowh', 'float', ('ncells',), False)]}

_MOD_LOCK = threading.Lock()
_MOD_CACHE: dict[int, object] = {}
_TBL_CACHE: dict[tuple[int, str, bytes], object] = {}


def _kernel_path() -> Path:
    return Path(__file__).resolve().parent / "kernels" / "ruc_8c9f1a8.cu"


def _get_module(device_id: int):
    cached = _MOD_CACHE.get(device_id)
    if cached is not None:
        return cached
    with _MOD_LOCK:
        cached = _MOD_CACHE.get(device_id)
        if cached is not None:
            return cached
        import cupy as cp
        from gpuwm import nvrtc_ptx_cache as compiler
        from gpuwm.certify.kernel_manifest import record_module
        from gpuwm.kernel_compile_notice import observe_module_compile

        kp = _kernel_path()
        if not kp.is_file():
            raise RuntimeError(f"RUC 8c9f1a8: built-in kernel source missing at {kp!r}")
        source = kp.read_text(encoding="utf-8")
        # Subnormal numbers are kept for the drainage of the soil; division and square root round exactly.
        options = KERNEL_OPTIONS
        key = "gpuwm.core.kernels:ruc_8c9f1a8"
        with cp.cuda.Device(device_id), observe_module_compile(key):
            binary, _ = compiler.compile_using_nvrtc(
                source, options, None, "ruc_8c9f1a8.cu"
            )
            mod = cp.cuda.function.Module()
            mod.load(binary.encode() if isinstance(binary, str) else binary)
            mod.get_function("ruc_tbq_init")((1,), (1,), ())
            cp.cuda.runtime.deviceSynchronize()
        record_module(key, source=source, options=options, module=None)
        _MOD_CACHE[device_id] = mod
        return mod


def pack_ruc_tables_host(bundle, dataset_identifier: str) -> np.ndarray:
    """The 955 words of the vegetation, soil and general tables as ``ruc_8c9f1a8.cu`` reads them."""
    veg = bundle.vegetation_for(dataset_identifier)
    soil = bundle.soil
    gen = bundle.general

    words = np.zeros(TABLE_WORDS, dtype=np.uint32)

    def put_int(name: str, vals):
        spec = TABLE_LAYOUT[name]
        arr = np.zeros(spec["words"], dtype=np.int32)
        src = np.asarray(vals, dtype=np.int32).ravel()
        arr[:min(arr.size, src.size)] = src[:min(arr.size, src.size)]
        words[spec["offset"]:spec["offset"] + spec["words"]] = arr.view(np.uint32)

    def put_flt(name: str, vals):
        spec = TABLE_LAYOUT[name]
        arr = np.zeros(spec["words"], dtype=np.float32)
        src = np.asarray(vals, dtype=np.float32).ravel()
        arr[:min(arr.size, src.size)] = src[:min(arr.size, src.size)]
        words[spec["offset"]:spec["offset"] + spec["words"]] = arr.view(np.uint32)

    rows = veg.rows
    put_int("lucats", [len(rows)])
    put_int("bare", [int(veg.scalars["BARE"])])
    put_int("natural", [int(veg.scalars["NATURAL"])])
    put_int("crop", [int(veg.scalars["CROP"])])
    put_int("urban", [int(veg.scalars["URBAN"])])
    put_int("lutype", [4 if dataset_identifier.upper() == "USGS" else 5])
    put_int("ifortbl", [r.ifor for r in rows])
    put_flt("snuptbl", [r.snup for r in rows])
    put_flt("rstbl", [r.rs for r in rows])
    put_flt("rgltbl", [r.rgl for r in rows])
    put_flt("hstbl", [r.hs for r in rows])
    put_flt("laitbl", [r.lai for r in rows])
    put_flt("albtbl", [r.albedo for r in rows])
    put_flt("z0tbl", [r.z0 for r in rows])
    put_flt("lemitbl", [r.lemi for r in rows])
    put_flt("pctbl", [r.pc for r in rows])
    put_flt("shdtbl", [r.shdfac for r in rows])
    put_flt("maxalb", [r.maxalb for r in rows])
    put_flt("topt_data", [float(veg.scalars["TOPT_DATA"])])
    put_flt("cmcmax_data", [float(veg.scalars["CMCMAX_DATA"])])
    put_flt("cfactr_data", [float(veg.scalars["CFACTR_DATA"])])
    put_flt("rsmax_data", [float(veg.scalars["RSMAX_DATA"])])

    put_int("slcats", [len(soil.rows)])
    put_int("sltype", [6])
    for tname, col in (
        ("bb", "BB"), ("drysmc", "DRYSMC"), ("hc", "F11_OR_HC"),
        ("maxsmc", "MAXSMC"), ("refsmc", "REFSMC"), ("satpsi", "SATPSI"),
        ("satdk", "SATDK"), ("satdw", "SATDW"), ("wltsmc", "WLTSMC"), ("qtz", "QTZ"),
    ):
        put_flt(tname, soil.column(col))

    put_int("slpcats", [len(gen.slopes)])
    put_flt("slope_data", list(gen.slopes))
    gv = gen.values
    for tname, gkey in (
        ("sbeta_data", "SBETA_DATA"), ("fxexp_data", "FXEXP_DATA"),
        ("csoil_data", "CSOIL_DATA"), ("salp_data", "SALP_DATA"),
        ("refdk_data", "REFDK_DATA"), ("refkdt_data", "REFKDT_DATA"),
        ("frzk_data", "FRZK_DATA"), ("zbot_data", "ZBOT_DATA"),
        ("smlow_data", "SMLOW_DATA"), ("smhigh_data", "SMHIGH_DATA"),
        ("czil_data", "CZIL_DATA"),
    ):
        put_flt(tname, [float(gv[gkey])])
    put_int("targetcell", [-1])
    return words.view(np.float32)


#: (card, id of the bundle, land use) -> (bundle, content key, host words): the bundle is kept, so its id() cannot come
#: back for another one.
_TBL_WORDS: dict[tuple[int, int, str], tuple[object, tuple, object]] = {}


def _get_tables_gpu(device_id: int, bundle, dataset_identifier: str):
    """The tables on the card, by their content; another stream waits until they are up."""
    import cupy as cp
    from gpuwm.core.device_cache import cached_ready
    asked = (int(device_id), id(bundle), str(dataset_identifier))
    known = _TBL_WORDS.get(asked)
    if known is None:
        host = pack_ruc_tables_host(bundle, dataset_identifier)
        key = (int(device_id), str(dataset_identifier), hashlib.sha256(host.tobytes()).digest())
        known = _TBL_WORDS[asked] = (bundle, key, host)
    return cached_ready(cp, _TBL_CACHE, known[1], lambda: cp.asarray(known[2], dtype=cp.float32))


#: (card, stream, columns, soil layers) -> the constant and clock columns the kernels take.  By stream: the clock is written
#: at every step, and two slabs of one card step on streams of their own.
_STATIC_CACHE: dict[tuple[int, int, int, int], dict] = {}


def arena_bytes(soil_layers: int, columns: int) -> int:
    """The arena of a domain of ``columns`` columns, with the category tables of MODIFIED_IGBP_MODIS and STATSGO."""
    return 4 * land_arena_words(int(soil_layers), 21, 19) * int(columns)


def _launch_entry(
    entry: str,
    arguments: dict,
    tables,
    *,
    present: dict | None = None,
    rows: int = 686,
    zero_rows: tuple[int, ...] = (),
    capture_rows: tuple[int, ...] = (),
    errors: dict,
    state=None,
):
    import cupy as cp
    from gpuwm.core.transient_block import lent
    layout = ARGUMENTS[entry]
    n = int(arguments[layout[0][0]].shape[-1])
    if n == 0:
        return {}
    dev_id = int(tables.device.id)
    ptrs_list = []
    keepalive = []
    for name, ftype, _dim, _opt in layout:
        a = arguments[name]
        expected = cp.float32 if ftype == "float" else cp.int32
        if not isinstance(a, cp.ndarray) or a.dtype != expected or not a.flags.c_contiguous or a.shape[-1] != n:
            raise ValueError(
                f"RUC 8c9f1a8 {entry}: {name} must be contiguous {expected} with trailing n={n}, got {type(a).__name__} {getattr(a, 'dtype', None)} {getattr(a, 'shape', None)}"
            )
        ptrs_list.append(int(a.data.ptr))
    for name, _ftype, _dim, opt in layout:
        if opt:
            flag = cp.full(n, np.int32((present or {}).get(name, True)), dtype=cp.int32)
            ptrs_list.append(int(flag.data.ptr))
            keepalive.append(flag)

    if int(rows) * n > 2147483647:
        raise ValueError(f"RUC 8c9f1a8: arena size ({rows} x {n}) exceeds int32 index range; chunk domain")
    err = cp.zeros(1, dtype=cp.int32)
    tstop = cp.zeros(2, dtype=cp.int32)
    # The columns' work, given back after the call.
    with lent(state, "ruc_8c9f1a8", 4 * int(rows) * n) as (array, _):
        ws = array((int(rows), n), np.float32)
        return _launch(entry, dev_id, tables, ws, err, tstop, n, ptrs_list, keepalive, zero_rows, capture_rows, errors)


def _launch(entry, dev_id, tables, ws, err, tstop, n, ptrs_list, keepalive, zero_rows, capture_rows, errors):
    import cupy as cp
    for rz in zero_rows:
        ws[int(rz), :].fill(np.float32(0.0))
    if entry == "land_ruc_land":
        # Column by column, with no stop of the whole launch at a lake cell:
        # tstop = [n, 0] guarantees every land column solves identically whether tiled or whole-domain.
        tstop[0] = np.int32(n)
        tstop[1] = np.int32(0)
        ptrs_list.append(int(tstop.data.ptr))
    if entry in ("land_ruc_land", "ice_ruc_ice"):
        ptrs_list.append(0)  # native_entry (optional ilnb override)
        ptrs_list.append(0)  # entry_calls trace

    ptrs = cp.asarray(ptrs_list, dtype=cp.uint64)
    mod = _get_module(dev_id)
    is_hip = bool(getattr(cp.cuda.runtime, "is_hip", False))
    kargs = (
        (ptrs, tables, ws, err, np.int32(n), np.int32(0), np.int32(n))
        if (is_hip and entry in ("land_ruc_land", "ice_ruc_ice"))
        else (ptrs, tables, ws, err, np.int32(n))
    )
    mod.get_function("oracle_" + entry)(((n + 63) // 64,), (64,), kargs)
    errors[entry] = err.copy().reshape(-1)[:1]
    captured = {int(rc): ws[int(rc), :].copy() for rc in capture_rows}
    del keepalive
    return captured


def ruc_8c9f1a8_step(
    fields: dict,
    atmosphere: dict,
    *,
    params,
    precipitation,
    dt: float,
    itimestep: int,
    mosaic_lu: int = 0,
    mosaic_soil: int = 0,
    lakemodel: int = 0,
    spp_lsm: int = 0,
    alb_sol: int = 0,
    pattern_spp_lsm=None,
    field_sf=None,
    after_land=None,
    state=None,
) -> dict[str, int]:
    """One step of the land surface: land, sea ice and the 2 m diagnosis.

    Changes ``fields`` in place.  ``ruc_infiltr``, ``ruc_smelt``, ``ruc_runoff1`` and ``ruc_runoff2`` leave in m/s as the
    scheme forms them.  Lake cells and the temperature of open water are not written.
    """
    import cupy as cp
    from gpuwm.core.landuse import WATER_ALBEDO
    from gpuwm.core.ruc import ruc_ice_category
    from gpuwm.core.ruc_runtime import (
        _ruc_fractional_deblend,
        _ruc_fractional_reblend,
        _ruc_seaice_albedo_override,
    )

    if int(itimestep) < 1:
        raise ValueError("RUC 8c9f1a8: ktau/itimestep is one-based and must be >= 1")
    if (
        isinstance(spp_lsm, (bool, np.bool_, np.timedelta64, np.datetime64))
        or not isinstance(spp_lsm, (int, np.integer))
        or int(spp_lsm) != 0
    ):
        raise ValueError(
            f"RUC 8c9f1a8: spp_lsm={spp_lsm!r} must be integer 0 (stochastic LSM is not implemented in ruc_8c9f1a8); refusing silent no-op"
        )
    if (
        isinstance(alb_sol, (bool, np.bool_, np.timedelta64, np.datetime64))
        or not isinstance(alb_sol, (int, np.integer))
        or int(alb_sol) not in (0, 1)
    ):
        raise ValueError(f"RUC 8c9f1a8: alb_sol={alb_sol!r} must be 0 or 1")
    if int(alb_sol) == 1:
        if "albsol" not in fields or "albbcksol" not in fields:
            raise ValueError("RUC 8c9f1a8: alb_sol=1 requires albsol and albbcksol fields")
        fields = dict(fields, albedo=fields["albsol"], albbck=fields["albbcksol"])
    shape_2d = fields["tsk"].shape
    nc = int(fields["tsk"].size)
    nsl = int(params.num_soil_layers)
    dev_id = int(fields["tsk"].device.id)
    tables = _get_tables_gpu(dev_id, params.bundle, params.dataset_identifier)

    # Sea-ice albedo override + fractional sea-ice deblend matching ruc_runtime.py
    xice_2d = cp.ascontiguousarray(fields["xice"], dtype=cp.float32)
    albbck_2d, ice_mask = _ruc_seaice_albedo_override(
        cp.ascontiguousarray(fields["albbck"], dtype=cp.float32),
        xice_2d, params.seaice_albedo_default, arrays=cp, xice_threshold=params.xice_threshold,
    )
    ice_component = ice_mask & (xice_2d <= np.float32(1.0)) & (int(params.fractional_seaice) == 1)
    albedo_2d = _ruc_fractional_deblend(
        cp.ascontiguousarray(fields["albedo"], dtype=cp.float32),
        WATER_ALBEDO, xice_2d, ice_component, arrays=cp,
    )
    emiss_2d = _ruc_fractional_deblend(
        cp.ascontiguousarray(fields["emiss"], dtype=cp.float32),
        0.98, xice_2d, ice_component, arrays=cp,
    )
    tsk_2d = cp.where(
        ice_component, fields["tsk_save"], fields["tsk"]
    ).astype(cp.float32) if "tsk_save" in fields else cp.ascontiguousarray(fields["tsk"], dtype=cp.float32)

    def f1(arr):
        return cp.ascontiguousarray(arr, dtype=cp.float32).reshape(nc)

    def i1(arr):
        return cp.ascontiguousarray(arr, dtype=cp.int32).reshape(nc)

    def f2_soil(arr):
        return cp.ascontiguousarray(arr, dtype=cp.float32).reshape(nsl, nc)

    def sc_f(val):
        return cp.full(nc, np.float32(val), dtype=cp.float32)

    def sc_i(val):
        return cp.full(nc, np.int32(val), dtype=cp.int32)

    # 1-level atmospheric slices in (1, nc) shape for (ims:ime, kms:kme, jms:jme) with kme=1
    z3d = f1(atmosphere["dz"][0]).reshape(1, nc)
    # RUC 8c9f1a8 is the RRFS-MPAS form: MPAS hands it the pressure at the ground (pres2_hyd_p, level 1), not the first
    # layer's middle, which is WRF's binding for its own RUC (ruc_runtime).
    p8w = f1(atmosphere["p_interface"][0]).reshape(1, nc)
    t3d = f1(atmosphere["temperature"][0]).reshape(1, nc)
    qv3d = f1(atmosphere["qv"][0]).reshape(1, nc)
    qc3d = f1(atmosphere["qc"][0]).reshape(1, nc)
    rho3d = f1(atmosphere["rho"][0]).reshape(1, nc)

    iswater = int(params.iswater) if getattr(params, "iswater", None) is not None else (
        16 if params.vegetation.name == "USGS-RUC" else 17
    )
    isice = int(params.isice) if getattr(params, "isice", None) is not None else int(
        ruc_ice_category(params.vegetation)
    )
    mminlu_code = {"USGS": 1, "MODIS": 2, "MODIFIED_IGBP_MODIS_NOAH": 3}.get(
        str(params.dataset_identifier).upper(), 3
    )
    zs_arr = cp.broadcast_to(cp.asarray(params.zs, dtype=cp.float32)[:, None], (nsl, nc)).copy()
    nlcat = int(len(params.vegetation.rows))
    nscat = int(len(params.bundle.soil.rows))

    def _pad_mosaic(arr_in, max_cats: int, name: str):
        if arr_in is None:
            return cp.zeros((max_cats, nc), dtype=cp.float32)
        src = cp.ascontiguousarray(arr_in, dtype=cp.float32)
        if src.ndim == 3 and src.shape[1:] == shape_2d:
            n_have = int(src.shape[0])
            if n_have == max_cats:
                return src.reshape(max_cats, nc)
            if 0 < n_have < max_cats:
                out = cp.zeros((max_cats, nc), dtype=cp.float32)
                out[:n_have, :] = src.reshape(n_have, nc)
                return out
        elif src.ndim == 2 and src.shape[1] == nc:
            n_have = int(src.shape[0])
            if n_have == max_cats:
                return src
            if 0 < n_have < max_cats:
                out = cp.zeros((max_cats, nc), dtype=cp.float32)
                out[:n_have, :] = src
                return out
        raise ValueError(f"RUC 8c9f1a8: invalid {name} shape {src.shape} for max_cats={max_cats}, grid={shape_2d}")

    landusef = _pad_mosaic(fields.get("landusef"), nlcat, "landusef")
    soilctop = _pad_mosaic(fields.get("soilctop"), nscat, "soilctop")

    rainncv = f1(precipitation.rain_nonconvective) if precipitation is not None and precipitation.rain_nonconvective is not None else cp.zeros(nc, dtype=cp.float32)
    snowncv = f1(precipitation.snow_nonconvective) if precipitation is not None and precipitation.snow_nonconvective is not None else cp.zeros(nc, dtype=cp.float32)
    graupelncv = f1(precipitation.graupel_nonconvective) if precipitation is not None and precipitation.graupel_nonconvective is not None else cp.zeros(nc, dtype=cp.float32)
    spp_pat = cp.zeros((nsl, nc), dtype=cp.float32)
    fld_sf = cp.zeros((nsl, nc), dtype=cp.float32)

    rainbl_1d = f1(fields["rainbl"])

    # Mutable copies of state arrays (written back cleanly after land + ice + sfcdiags)
    st_f = {
        k: f1(fields[k]).copy()
        for k in (
            "snow", "snowh", "snowc", "flqc", "flhc", "mavail", "canwat", "znt", "z0",
            "snoalb", "lai", "qsfc", "qsg", "qvg", "qcg", "dew", "soilt1", "tsnav",
            "smstav", "smstot", "hfx", "qfx", "lh", "sfcrunoff", "udrunoff", "acrunoff",
            "sfcexc", "sfcevp", "grdflx", "snowfallac", "acsnow", "acsnom",
            "rhosnf", "precipfr", "chklowq",
        )
    }
    st_f["emiss"] = f1(emiss_2d).copy()
    st_f["albedo"] = f1(albedo_2d).copy()
    st_f["tsk"] = f1(tsk_2d).copy()
    st_3d = {
        "smois": f2_soil(fields["smois"]).copy(),
        "sh2o": f2_soil(fields["sh2o"]).copy(),
        "tslb": f2_soil(fields["tslb"]).copy(),
        "smfr3d": f2_soil(fields["smfr3d"]).copy(),
        "keepfr3dflag": f2_soil(fields["keepfr3dflag"]).copy(),
    }

    # Column-local lake handling: pass lakemodel=0 & zero lakemask to oracle_land_ruc_land so
    # a lake cell never stops the land cells beside it; lake cells stay untouched.
    if int(lakemodel):
        lake_mask_2d = fields["lakemask"] == np.float32(1.0)
        has_lakes = True
    else:
        lake_mask_2d = None
        has_lakes = False

    errors: dict = {}
    sc_key = (dev_id, int(cp.cuda.get_current_stream().ptr), nc, nsl)
    sc_hit = _STATIC_CACHE.get(sc_key)
    if sc_hit is None:
        gcells = cp.arange(1, nc + 1, dtype=cp.int32)
        one_i = cp.ones(nc, dtype=cp.int32)
        zero_i = cp.zeros(nc, dtype=cp.int32)
        zero_f = cp.zeros(nc, dtype=cp.float32)
        sc_hit = {
            "one_i": one_i, "zero_i": zero_i, "zero_f": zero_f,
            "common_dims": dict(
                ids=one_i, ide=one_i, jds=one_i, jde=one_i, kds=one_i, kde=one_i,
                ims=one_i, ime=one_i, jms=one_i, jme=one_i, kms=one_i, kme=one_i,
                its=one_i, ite=one_i, jts=one_i, jte=one_i, kts=one_i, kte=one_i,
                globalcells=gcells,
            ),
            "consts": dict(
                cp=cp.full(nc, np.float32(1004.5), dtype=cp.float32),
                rovcp=cp.full(nc, np.float32(287.0 / 1004.5), dtype=cp.float32),
                g0=cp.full(nc, np.float32(9.81), dtype=cp.float32),
                lv=cp.full(nc, np.float32(2500000.0), dtype=cp.float32),
                stbolt=cp.full(nc, np.float32(5.67051e-8), dtype=cp.float32),
            ),
            "r_d": cp.full(nc, np.float32(287.0), dtype=cp.float32),
            "dt_buf": cp.empty(nc, dtype=cp.float32), "dt_val": None,
            "ktau_buf": cp.empty(nc, dtype=cp.int32),
            "scalars_i": {}, "scalars_f": {},
        }
        _STATIC_CACHE[sc_key] = sc_hit
    common_dims = sc_hit["common_dims"]
    consts = sc_hit["consts"]
    def sc_i(val):
        iv = int(val)
        if iv == 0: return sc_hit["zero_i"]
        if iv == 1: return sc_hit["one_i"]
        b = sc_hit["scalars_i"].get(iv)
        if b is None:
            b = cp.full(nc, np.int32(iv), dtype=cp.int32)
            if len(sc_hit["scalars_i"]) < 32:
                sc_hit["scalars_i"][iv] = b
        return b
    def sc_f(val):
        fv = float(val)
        if fv == 0.0: return sc_hit["zero_f"]
        b = sc_hit["scalars_f"].get(fv)
        if b is None:
            b = cp.full(nc, np.float32(fv), dtype=cp.float32)
            if len(sc_hit["scalars_f"]) < 16:
                sc_hit["scalars_f"][fv] = b
        return b
    if sc_hit["dt_val"] != float(dt):
        sc_hit["dt_buf"].fill(np.float32(dt))
        sc_hit["dt_val"] = float(dt)
    sc_hit["ktau_buf"].fill(np.int32(itimestep))

    land_rows = land_arena_words(nsl, nlcat, nscat)
    land_args = {
        "spp_lsm": sc_i(0), "pattern_spp_lsm": spp_pat, "field_sf": fld_sf,
        "dt": sc_hit["dt_buf"], "ktau": sc_hit["ktau_buf"], "nsl": sc_i(nsl),
        "restart": sc_i(1 if int(itimestep) > 1 else 0), "cycling": sc_i(0),
        "lakemodel": sc_i(0), "lakemask": cp.zeros(nc, dtype=cp.float32),
        "graupelncv": graupelncv, "snowncv": snowncv, "rainncv": rainncv,
        "zs": zs_arr, "rainbl": rainbl_1d,
        "snow": st_f["snow"], "snowh": st_f["snowh"], "snowc": st_f["snowc"],
        "frzfrac": f1(fields["sr"]), "frpcpn": sc_i(1),
        "rhosnf": st_f["rhosnf"], "precipfr": st_f["precipfr"],
        "z3d": z3d, "p8w": p8w, "t3d": t3d, "qv3d": qv3d, "qc3d": qc3d, "rho3d": rho3d,
        "glw": f1(fields["glw"]), "gsw": f1(fields["gsw"]),
        "emiss": st_f["emiss"], "chklowq": st_f["chklowq"],
        "chs": f1(fields["chs"]), "flqc": st_f["flqc"], "flhc": st_f["flhc"],
        "mavail": st_f["mavail"], "canwat": st_f["canwat"],
        "vegfra": f1(fields["vegfra"]), "alb": st_f["albedo"],
        "znt": st_f["znt"], "z0": st_f["z0"],
        "snoalb": st_f["snoalb"], "albbck": f1(albbck_2d), "lai": st_f["lai"],
        "mminlu": sc_i(mminlu_code), "landusef": landusef, "nlcat": sc_i(nlcat),
        "mosaic_lu": sc_i(mosaic_lu), "mosaic_soil": sc_i(mosaic_soil),
        "soilctop": soilctop, "nscat": sc_i(nscat),
        "qsfc": st_f["qsfc"], "qsg": st_f["qsg"], "qvg": st_f["qvg"], "qcg": st_f["qcg"],
        "dew": st_f["dew"], "soilt1": st_f["soilt1"], "tsnav": st_f["tsnav"],
        "tbot": f1(fields["tmn"]), "ivgtyp": i1(fields["ivgtyp"]), "isltyp": i1(fields["isltyp"]),
        "xland": f1(fields["xland"]), "iswater": sc_i(iswater), "isice": sc_i(isice),
        "xice": f1(xice_2d), "xice_threshold": sc_f(params.xice_threshold),
        "soilmois": st_3d["smois"], "sh2o": st_3d["sh2o"],
        "smavail": st_f["smstav"], "smmax": st_f["smstot"],
        "tso": st_3d["tslb"], "soilt": st_f["tsk"],
        "hfx": st_f["hfx"], "qfx": st_f["qfx"], "lh": st_f["lh"],
        "sfcrunoff": st_f["sfcrunoff"], "udrunoff": st_f["udrunoff"], "acrunoff": st_f["acrunoff"],
        "sfcexc": st_f["sfcexc"], "sfcevp": st_f["sfcevp"], "grdflx": st_f["grdflx"],
        "snowfallac": st_f["snowfallac"], "acsnow": st_f["acsnow"], "snom": st_f["acsnom"],
        "smfr3d": st_3d["smfr3d"], "keepfr3dflag": st_3d["keepfr3dflag"],
        "myjpbl": sc_i(0), "shdmin": f1(fields["shdmin"]), "shdmax": f1(fields["shdmax"]),
        "rdlai2d": sc_i(1 if params.rdlai2d else 0),
        **consts, **common_dims,
    }
    # Exact native arena rows in land_ruc_land (ruc_8c9f1a8.cu:263-286):
    #   field_sf_loc=[0..nsl-1], pc=nsl+0, runoff1=nsl+1, runoff2=nsl+2, smelt=nsl+6, infiltr=nsl+19 (all m/s, signed)
    _hydro_rows = (nsl + 1, nsl + 2, nsl + 6, nsl + 19)
    _hydro_cap = _launch_entry(
        "land_ruc_land", land_args, tables,
        present={
            "pattern_spp_lsm": False,
            "field_sf": False,
            "graupelncv": True, "snowncv": True, "rainncv": True,
        },
        rows=land_rows,
        zero_rows=_hydro_rows,
        capture_rows=_hydro_rows, errors=errors, state=state)

    # The land flux goes here, on the land step's own arrays: the sea ice, the part-ice blend and the 2 m diagnosis below
    # then read its fluxes.  BREAKAGE PREVENTED: it ran after all of them, so t2, th2 and q2 were formed from the fluxes
    # before it, and it saw the blended albedo and skin of part-ice cells.
    if after_land is not None:
        after_land({
            **{k: st_f[k] for k in ("hfx", "qfx", "lh", "grdflx", "tsk", "snow", "snowh", "snowc", "lai")},
            "albedo": st_f["albedo"], "albsol": st_f["albedo"],
            "smois": st_3d["smois"], "sh2o": st_3d["sh2o"], "tslb": st_3d["tslb"],
        })

    # Sea-ice columns.  Asked anew every step: ice comes and goes with the lower boundary, a moving nest or an ice model.
    _has_ice, _has_ice_comp = (bool(x) for x in cp.asnumpy(cp.stack([cp.any(ice_mask), cp.any(ice_component)])))
    if _has_ice:
        ice_args = {
            k: land_args[k] for k, _, _, _ in ARGUMENTS["ice_ruc_ice"]
        }
        _launch_entry(
            "ice_ruc_ice", ice_args, tables,
            present={
                "pattern_spp_lsm": False,
                "field_sf": False,
                "graupelncv": True, "snowncv": True, "rainncv": True,
            },
            rows=ICE_ARENA_WORDS, errors=errors, state=state)

    # The part-ice blend, as gpuwm/core/ruc_runtime.py forms it.
    albedo_out = st_f["albedo"].reshape(shape_2d)
    emiss_out = st_f["emiss"].reshape(shape_2d)
    tsk_out = st_f["tsk"].reshape(shape_2d)
    cpm_out = cp.ascontiguousarray(fields["cpm"], dtype=cp.float32)
    cqs2_out = cp.ascontiguousarray(fields["cqs2"], dtype=cp.float32)
    chs2_out = cp.ascontiguousarray(fields["chs2"], dtype=cp.float32)
    chs_out = cp.ascontiguousarray(fields["chs"], dtype=cp.float32)
    qgh_out = cp.ascontiguousarray(fields["qgh"], dtype=cp.float32) if "qgh" in fields else None
    # What MYNN-SFC calls cqs: flqc without the MAVAIL and the density it carries, before the land step changed MAVAIL
    rho_sfc = cp.ascontiguousarray(atmosphere["rho"][0], dtype=cp.float32)
    cqs_in = (cp.ascontiguousarray(fields["flqc"], dtype=cp.float32)
              / cp.maximum(cp.ascontiguousarray(fields["mavail"], dtype=cp.float32) * rho_sfc, np.float32(1e-12))
              ).astype(cp.float32)
    tsk_save_out = None
    if _has_ice_comp:
        albedo_out = _ruc_fractional_reblend(albedo_out, WATER_ALBEDO, xice_2d, ice_component, arrays=cp)
        emiss_out = _ruc_fractional_reblend(emiss_out, 0.98, xice_2d, ice_component, arrays=cp)
        for nm in ("flhc", "flqc", "qsfc", "hfx", "qfx", "lh"):
            if f"{nm}_sea" in fields:
                st_f[nm] = _ruc_fractional_reblend(
                    st_f[nm].reshape(shape_2d), fields[f"{nm}_sea"], xice_2d, ice_component, arrays=cp
                ).reshape(nc)
        if "cpm_sea" in fields:
            cpm_out = _ruc_fractional_reblend(cpm_out, fields["cpm_sea"], xice_2d, ice_component, arrays=cp)
        if "cqs2_sea" in fields:
            cqs2_out = _ruc_fractional_reblend(cqs2_out, fields["cqs2_sea"], xice_2d, ice_component, arrays=cp)
        if "chs2_sea" in fields:
            chs2_out = _ruc_fractional_reblend(chs2_out, fields["chs2_sea"], xice_2d, ice_component, arrays=cp)
        if "flqc_sea" in fields:               # open water: MAVAIL is 1
            cqs_in = _ruc_fractional_reblend(
                cqs_in, (fields["flqc_sea"] / rho_sfc).astype(cp.float32), xice_2d, ice_component, arrays=cp)
        if "chs_sea" in fields:
            chs_out = _ruc_fractional_reblend(chs_out, fields["chs_sea"], xice_2d, ice_component, arrays=cp)
        if qgh_out is not None and "qgh_sea" in fields:
            qgh_out = _ruc_fractional_reblend(qgh_out, fields["qgh_sea"], xice_2d, ice_component, arrays=cp)
        if "tsk_save" in fields:
            tsk_save_out = cp.where(ice_component, tsk_out, fields["tsk_save"]).astype(cp.float32)
        if "tsk_sea" in fields:
            tsk_out = _ruc_fractional_reblend(tsk_out, fields["tsk_sea"], xice_2d, ice_component, arrays=cp)

    # The surface layer's own chs and cqs, blended over part ice, as RRFS-MPAS hands them to the 2 m diagnosis.
    # BREAKAGE PREVENTED: they were rebuilt from the MAVAIL after the land step, which on part ice moved the 2 m dew point
    # by up to 2 K.
    cqs1, chs1 = cqs_in.reshape(nc), chs_out.reshape(nc).copy()

    # The 2 m diagnosis of 8c9f1a8 with the blended cqs2 and chs2.
    t2_out = f1(fields["t2"]).copy()
    th2_out = f1(fields["th2"]).copy()
    q2_out = f1(fields["q2"]).copy()
    diags_args = {
        "hfx": st_f["hfx"], "qfx": st_f["qfx"],
        "tsk": tsk_out.reshape(nc), "qsfc": st_f["qsfc"],
        "cqs": cqs1, "cqs2": cqs2_out.reshape(nc),
        "chs": chs1, "chs2": chs2_out.reshape(nc),
        "t2": t2_out, "th2": th2_out, "q2": q2_out,
        "t3d": t3d, "qv3d": qv3d, "dz": z3d, "rho3d": rho3d, "p3d": p8w,
        "psfc2d": f1(fields["psfc"]),
        "cp": consts["cp"], "r_d": sc_hit["r_d"], "rovcp": consts["rovcp"],
        **common_dims,
    }
    _launch_entry("diags_sfcdiags_ruclsm", diags_args, tables, rows=DIAGS_ARENA_WORDS, errors=errors, state=state)

    # Every changed field in place; not sst, not the skin temperature of open water, not lake cells.
    water_mask = (fields["xland"] >= np.float32(1.5)) & (~lake_mask_2d) if has_lakes else (fields["xland"] >= np.float32(1.5))
    open_water = water_mask & (~ice_mask)
    keep_tsk = (open_water | lake_mask_2d) if has_lakes else open_water
    fields["tsk"][...] = cp.where(keep_tsk, fields["tsk"], tsk_out).astype(cp.float32)
    if tsk_save_out is not None:
        fields["tsk_save"][...] = cp.where(lake_mask_2d, fields["tsk_save"], tsk_save_out).astype(cp.float32) if has_lakes else tsk_save_out
    fields["albedo"][...] = cp.where(lake_mask_2d, fields["albedo"], albedo_out).astype(cp.float32) if has_lakes else albedo_out
    fields["emiss"][...] = cp.where(lake_mask_2d, fields["emiss"], emiss_out).astype(cp.float32) if has_lakes else emiss_out
    fields["albbck"][...] = cp.where(lake_mask_2d, fields["albbck"], albbck_2d).astype(cp.float32) if has_lakes else albbck_2d
    fields["cpm"][...] = cp.where(lake_mask_2d, fields["cpm"], cpm_out).astype(cp.float32) if has_lakes else cpm_out
    fields["cqs2"][...] = cp.where(lake_mask_2d, fields["cqs2"], cqs2_out).astype(cp.float32) if has_lakes else cqs2_out
    fields["chs2"][...] = cp.where(lake_mask_2d, fields["chs2"], chs2_out).astype(cp.float32) if has_lakes else chs2_out
    fields["chs"][...] = cp.where(lake_mask_2d, fields["chs"], chs1.reshape(shape_2d)).astype(cp.float32) if has_lakes else chs1.reshape(shape_2d)
    if qgh_out is not None:
        fields["qgh"][...] = cp.where(lake_mask_2d, fields["qgh"], qgh_out).astype(cp.float32) if has_lakes else qgh_out
    fields["t2"][...] = cp.where(lake_mask_2d, fields["t2"], t2_out.reshape(shape_2d)).astype(cp.float32) if has_lakes else t2_out.reshape(shape_2d)
    fields["th2"][...] = cp.where(lake_mask_2d, fields["th2"], th2_out.reshape(shape_2d)).astype(cp.float32) if has_lakes else th2_out.reshape(shape_2d)
    fields["q2"][...] = cp.where(lake_mask_2d, fields["q2"], q2_out.reshape(shape_2d)).astype(cp.float32) if has_lakes else q2_out.reshape(shape_2d)
    for k in (
        "snow", "snowh", "snowc", "flqc", "flhc", "mavail", "canwat", "znt", "z0",
        "snoalb", "lai", "qsfc", "qsg", "qvg", "qcg", "dew", "soilt1", "tsnav",
        "smstav", "smstot", "hfx", "qfx", "lh", "sfcrunoff", "udrunoff", "acrunoff",
        "sfcexc", "sfcevp", "grdflx", "snowfallac", "acsnow", "acsnom",
        "rhosnf", "precipfr", "chklowq",
    ):
        upd = st_f[k].reshape(shape_2d)
        fields[k][...] = cp.where(lake_mask_2d, fields[k], upd).astype(cp.float32) if has_lakes else upd
    for k, arr in st_3d.items():
        upd3 = arr.reshape((nsl, *shape_2d))
        fields[k][...] = cp.where(lake_mask_2d[None, :, :], fields[k], upd3).astype(cp.float32) if has_lakes else upd3

    # The scheme's own hydrological diagnostics (m/s, signed).
    for dname, row_idx in (
        ("ruc_runoff1", nsl + 1),
        ("ruc_runoff2", nsl + 2),
        ("ruc_smelt", nsl + 6),
        ("ruc_infiltr", nsl + 19),
    ):
        if dname in fields and fields[dname] is not None:
            native_2d = _hydro_cap[row_idx].reshape(shape_2d)
            fields[dname][...] = cp.where(lake_mask_2d, fields[dname], native_2d).astype(cp.float32) if has_lakes else native_2d

    seaice_mask = ((~water_mask & ~lake_mask_2d) if has_lakes else (~water_mask)) & ice_mask
    land_m = (~water_mask & ~seaice_mask & ~lake_mask_2d) if has_lakes else (~water_mask & ~seaice_mask)
    read = cp.asnumpy(cp.concatenate([
        cp.stack([
            cp.count_nonzero(land_m),
            cp.count_nonzero(water_mask),
            cp.count_nonzero(lake_mask_2d) if has_lakes else cp.zeros((), dtype=cp.int64),
            cp.count_nonzero(seaice_mask),
        ]).astype(cp.int64),
        *(e.astype(cp.int64) for e in errors.values()),
    ]))
    for entry, code in zip(errors, read[4:]):
        if int(code) != 0:
            raise RuntimeError(f"RUC 8c9f1a8 {entry} kernel reported fatal error={int(code)}")
    return dict(zip(("land", "water", "lake", "sea_ice"), map(int, read[:4])))
