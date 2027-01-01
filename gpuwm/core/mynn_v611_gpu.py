"""MYNN-EDMF v6.1.1 on the GPU (``bl_mynn_version = "mynn_v611"``).

A translation of NCAR/MYNN-EDMF v6.1.1 (2b2da61b, Apache License 2.0) in 32 bits, ``kernels/mynn_v611.cu``, compiled for
the card at hand and recorded in the kernel manifest.  It takes dry mixing ratios: the scheme's own driver goes to
specific contents and back.  The interface pressure is formed from surface pressure, density and thickness where the
caller has none.
"""
from __future__ import annotations

from math import prod
from pathlib import Path
from typing import Mapping
import threading

import numpy as np

ARGUMENTS = {'ids': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'ide': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'jds': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'jde': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'kds': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'kde': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'ims': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'ime': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'jms': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'jme': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'kms': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'kme': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'its': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'ite': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'jts': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'jte': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'kts': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'kte': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'f_qc': {'kind': 'bool', 'dimensions': [], 'intent': 'in', 'optional': False}, 'f_qi': {'kind': 'bool', 'dimensions': [], 'intent': 'in', 'optional': False}, 'f_qs': {'kind': 'bool', 'dimensions': [], 'intent': 'in', 'optional': False}, 'f_qoz': {'kind': 'bool', 'dimensions': [], 'intent': 'in', 'optional': False}, 'f_qnc': {'kind': 'bool', 'dimensions': [], 'intent': 'in', 'optional': False}, 'f_qni': {'kind': 'bool', 'dimensions': [], 'intent': 'in', 'optional': False}, 'f_qnifa': {'kind': 'bool', 'dimensions': [], 'intent': 'in', 'optional': False}, 'f_qnwfa': {'kind': 'bool', 'dimensions': [], 'intent': 'in', 'optional': False}, 'f_qnbca': {'kind': 'bool', 'dimensions': [], 'intent': 'in', 'optional': False}, 'initflag': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'restart': {'kind': 'bool', 'dimensions': [], 'intent': 'in', 'optional': False}, 'cycling': {'kind': 'bool', 'dimensions': [], 'intent': 'in', 'optional': False}, 'delt': {'kind': 'float', 'dimensions': [], 'intent': 'in', 'optional': False}, 'dx': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'in', 'optional': False}, 'xland': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'in', 'optional': False}, 'ps': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'in', 'optional': False}, 'ts': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'in', 'optional': False}, 'qsfc': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'in', 'optional': False}, 'ust': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'in', 'optional': False}, 'ch': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'in', 'optional': False}, 'hfx': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'in', 'optional': False}, 'qfx': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'in', 'optional': False}, 'wspd': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'in', 'optional': False}, 'znt': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'in', 'optional': False}, 'uoce': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'in', 'optional': False}, 'voce': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'in', 'optional': False}, 'dz': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': False}, 'u': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': False}, 'v': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': False}, 'w': {'kind': 'float', 'dimensions': ['ims:', 'kms:', 'jms:'], 'intent': 'in', 'optional': False}, 'th': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': False}, 'tk': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': False}, 'p': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': False}, 'exner': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': False}, 'rho': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': False}, 'qv': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': True}, 'qc': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': True}, 'qi': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': True}, 'qs': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': True}, 'sqv': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': True}, 'sqc': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': True}, 'sqi': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': True}, 'sqs': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': True}, 'qnc': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': True}, 'qni': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': True}, 'qnifa': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': True}, 'qnwfa': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': True}, 'qnbca': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': True}, 'qoz': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': True}, 'rthraten': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': False}, 'pint': {'kind': 'float', 'dimensions': ['ims:', 'kms:', 'jms:'], 'intent': 'in', 'optional': False}, 'cldfra_bl': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'qc_bl': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'qi_bl': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'qke': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'qke_adv': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'tsq': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'qsq': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'cov': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'el_pbl': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'rublten': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'rvblten': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'rthblten': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'rqvblten': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'rqcblten': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'rqiblten': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'rqsblten': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'rqncblten': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'rqniblten': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'rqnifablten': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'rqnwfablten': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'rqnbcablten': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'rqozblten': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'pblh': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'kpbl': {'kind': 'int', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'maxwidth': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'out', 'optional': False}, 'maxmf': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'out', 'optional': False}, 'ztop_plume': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'out', 'optional': False}, 'excess_h': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'out', 'optional': False}, 'excess_q': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'out', 'optional': False}, 'maxwidth_dd': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'out', 'optional': False}, 'maxmf_dd': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'out', 'optional': False}, 'maxtkeprod': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'out', 'optional': False}, 'cldtop_cooling': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'out', 'optional': False}, 'ent_eff': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'out', 'optional': False}, 'lwp': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'iwp': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'swp': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'wspd10': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'out', 'optional': True}, 'wspd80': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'out', 'optional': True}, 'wspd160': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'out', 'optional': True}, 'cldceil': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'maxcldfra': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'out', 'optional': True}, 'maxcldfra_pbl': {'kind': 'float', 'dimensions': ['ims:ime', 'jms:jme'], 'intent': 'out', 'optional': True}, 'edmf_a': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'edmf_w': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'edmf_qt': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'edmf_thl': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'edmf_ent': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'edmf_qc': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'sub_thl': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'sub_sqv': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'det_thl': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'det_sqv': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': True}, 'exch_h': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'out', 'optional': False}, 'exch_m': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'out', 'optional': False}, 'dqke': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'out', 'optional': True}, 'qwt': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'out', 'optional': True}, 'qshear': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'out', 'optional': True}, 'qbuoy': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'out', 'optional': True}, 'qdiss': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'out', 'optional': True}, 'sh3d': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'sm3d': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'inout', 'optional': False}, 'spp_pbl': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'pattern_spp': {'kind': 'float', 'dimensions': ['ims:ime', 'kms:kme', 'jms:jme'], 'intent': 'in', 'optional': True}, 'bl_mynn_tkeadvect': {'kind': 'bool', 'dimensions': [], 'intent': 'in', 'optional': False}, 'tke_budget': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'bl_mynn_cloudpdf': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'bl_mynn_mixlength': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'bl_mynn_closure': {'kind': 'float', 'dimensions': [], 'intent': 'in', 'optional': False}, 'bl_mynn_edmf': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'bl_mynn_edmf_mom': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'bl_mynn_edmf_tke': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'bl_mynn_mixscalars': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'bl_mynn_mixaerosols': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'bl_mynn_mixnumcon': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'bl_mynn_cloudmix': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'bl_mynn_mixqt': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'bl_mynn_edmf_dd': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'bl_mynn_ess': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'bl_mynn_diags2d': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'bl_mynn_diags3d': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': False}, 'mix_chem': {'kind': 'bool', 'dimensions': [], 'intent': 'in', 'optional': True}, 'nchem': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': True}, 'ndvel': {'kind': 'int', 'dimensions': [], 'intent': 'in', 'optional': True}, 'enh_mix': {'kind': 'bool', 'dimensions': [], 'intent': 'in', 'optional': True}, 'chem3d': {'kind': 'float', 'dimensions': ['ims:', 'kms:', 'jms:', ':'], 'intent': 'inout', 'optional': True}, 'settle3d': {'kind': 'float', 'dimensions': ['ims:', 'kms:', 'jms:', ':'], 'intent': 'inout', 'optional': True}, 'vd3d': {'kind': 'float', 'dimensions': ['ims:', 'jms:', ':'], 'intent': 'in', 'optional': True}, 'frp_mean': {'kind': 'float', 'dimensions': ['ims:', 'jms:'], 'intent': 'in', 'optional': True}, 'emis_ant_no': {'kind': 'float', 'dimensions': ['ims:', 'jms:'], 'intent': 'in', 'optional': True}, 'errmsg': {'kind': 'char', 'dimensions': [], 'intent': 'out', 'optional': False}, 'errflg': {'kind': 'int', 'dimensions': [], 'intent': 'out', 'optional': False}}

WORKSPACE_FRAMES = {'mynnedmf_diags2d': {'arrays': [{'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}], 'calls': ['cloud_ceiling', 'cloud_water_path', 'wspd_at_hgts']}, 'cloud_water_path': {'arrays': [], 'calls': []}, 'wspd_at_hgts': {'arrays': [], 'calls': ['interpolate_wind']}, 'cloud_ceiling': {'arrays': [], 'calls': []}, 'interpolate_wind': {'arrays': [], 'calls': []}, 'mynnedmf': {'arrays': [{'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte+1', 'nchem']}, {'kind': 'float', 'dimensions': ['kts:kte+1', 'nscalars']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}], 'calls': ['ddmp_mf', 'dmp_mf', 'get_pblh', 'mym_condensation', 'mym_initialize', 'mym_predict', 'mym_turbulence', 'mynn_mix_chem', 'mynn_mix_scalars', 'mynn_tendencies', 'phih', 'phim', 'retrieve_exchange_coeffs', 'scale_aware', 'topdown_cloudrad']}, 'mym_initialize': {'arrays': [{'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}], 'calls': ['mym_length', 'mym_level2']}, 'mym_level2': {'arrays': [{'kind': 'float', 'dimensions': ['kts:kte']}], 'calls': ['qsat_blend', 'xl_blend']}, 'mym_length': {'arrays': [{'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}], 'calls': ['boulac_length']}, 'boulac_length': {'arrays': [{'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}], 'calls': []}, 'mym_turbulence': {'arrays': [{'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}], 'calls': ['mym_length', 'mym_level2']}, 'mym_predict': {'arrays': [{'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}], 'calls': ['tridiag2']}, 'mym_condensation': {'arrays': [{'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}], 'calls': ['esat_blend', 'qsat_blend', 'xl_blend']}, 'mynn_tendencies': {'arrays': [{'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}], 'calls': ['moisture_check', 'qsat_blend', 'tridiag2']}, 'moisture_check': {'arrays': [], 'calls': []}, 'mynn_mix_chem': {'arrays': [{'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}], 'calls': ['tridiag3']}, 'mynn_mix_scalars': {'arrays': [{'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}], 'calls': ['tridiag3']}, 'retrieve_exchange_coeffs': {'arrays': [], 'calls': []}, 'tridiag2': {'arrays': [{'kind': 'float', 'dimensions': ['kte']}, {'kind': 'float', 'dimensions': ['kte']}], 'calls': []}, 'tridiag3': {'arrays': [], 'calls': []}, 'get_pblh': {'arrays': [], 'calls': []}, 'dmp_mf': {'arrays': [{'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte', '1:nup']}, {'kind': 'float', 'dimensions': ['nchem']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup', 'nchem']}, {'kind': 'float', 'dimensions': ['kts:kte', 'nchem']}, {'kind': 'float', 'dimensions': ['nscalars']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:nup', 'nscalars']}, {'kind': 'int', 'dimensions': ['1:nup']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}], 'calls': ['condensation_edmf', 'esat_blend', 'qsat_blend', 'xl_blend']}, 'condensation_edmf': {'arrays': [], 'calls': ['qsat_blend']}, 'condensation_ddmf': {'arrays': [], 'calls': ['qsat_blend']}, 'ddmp_mf': {'arrays': [{'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'int', 'dimensions': ['1:ndd']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:ndd']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:ndd']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:ndd']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:ndd']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:ndd']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:ndd']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:ndd']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:ndd']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:ndd']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:ndd']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:ndd']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:ndd']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:ndd']}, {'kind': 'float', 'dimensions': ['kts:kte+1', '1:ndd']}, {'kind': 'float', 'dimensions': ['kts:kte']}], 'calls': ['condensation_ddmf', 'qsat_blend']}, 'scale_aware': {'arrays': [], 'calls': []}, 'esat_blend': {'arrays': [], 'calls': []}, 'qsat_blend': {'arrays': [], 'calls': []}, 'xl_blend': {'arrays': [], 'calls': []}, 'phim': {'arrays': [], 'calls': []}, 'phih': {'arrays': [], 'calls': []}, 'topdown_cloudrad': {'arrays': [{'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}], 'calls': []}, 'mynnedmf_driver': {'arrays': [{'kind': 'float', 'dimensions': ['ndvel1']}, {'kind': 'float', 'dimensions': ['kts:kte', 'nchem1']}, {'kind': 'float', 'dimensions': ['kts:kte', 'nchem1']}, {'kind': 'float', 'dimensions': ['kts:kte', 'nscalars']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte+1']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}, {'kind': 'float', 'dimensions': ['kts:kte']}], 'calls': ['mynnedmf', 'mynnedmf_diags2d', 'mynnedmf_post_run', 'mynnedmf_qv_to_sqv', 'mynnedmf_sqv_to_qv']}, 'mynnedmf_qv_to_sqv': {'arrays': [], 'calls': []}, 'mynnedmf_sqv_to_qv': {'arrays': [{'kind': 'float', 'dimensions': ['kte']}], 'calls': []}, 'mynnedmf_post_run': {'arrays': [{'kind': 'float', 'dimensions': ['1:kte']}, {'kind': 'float', 'dimensions': ['1:kte']}, {'kind': 'float', 'dimensions': ['1:kte']}, {'kind': 'float', 'dimensions': ['1:kte']}], 'calls': []}}

EDMF_2D_NEW = (
    "excess_h", "excess_q", "maxmf_dd", "maxwidth_dd", "maxtkeprod",
    "cldtop_cooling", "ent_eff",
)
EDMF_2D = ("maxwidth", "maxmf", "ztop_plume", *EDMF_2D_NEW)

#: The work block on a card where no other scheme of the run holds a larger one.
_LEAST_BLOCK_BYTES = 128 * 1024 * 1024
_COMPILE_LOCK = threading.RLock()
_KERNELS: dict[int, tuple[object, object]] = {}

#: What the scheme's unit is compiled with; its source stands alone, without the shared preamble.
KERNEL_OPTIONS = ("--std=c++17", "--fmad=true", "--ftz=true", "--prec-div=false", "--prec-sqrt=false")


def _kernel_path() -> Path:
    return Path(__file__).resolve().parent / "kernels" / "mynn_v611.cu"


ASSUMED_UPPER = {"ims": "ime", "kms": "kme", "jms": "jme"}


def assumed_extents(metadata: Mapping) -> list[int]:
    out = []
    for d, dim in enumerate(metadata["dimensions"]):
        edges = dim.split(":")
        if len(edges) == 2 and not edges[1] and edges[0] not in ASSUMED_UPPER:
            out.append(d)
    return out


def argument_shape(metadata: Mapping, arguments: Mapping, value=None) -> tuple[int, ...]:
    def _eval(expr: str) -> int:
        return sum(int(x) if x.isdecimal() else int(arguments[x]) for x in expr.split("+"))

    sizes = []
    for d, dim in enumerate(metadata["dimensions"]):
        edges = dim.split(":")
        if len(edges) == 2 and not edges[1]:
            if edges[0] in ASSUMED_UPPER:
                edges = [edges[0], ASSUMED_UPPER[edges[0]]]
            else:
                if value is None:
                    raise ValueError("MYNN v6.1.1: assumed-shape extent requires actual array")
                sizes.append(int(value.shape[d]))
                continue
        lo = _eval(edges[0]) if len(edges) == 2 else 1
        hi = _eval(edges[-1])
        sizes.append(max(0, hi - lo + 1))
    return tuple(sizes)


def workspace_bytes(arguments: Mapping) -> int:
    nchem = int(arguments.get("nchem") or 0)
    ndvel = int(arguments.get("ndvel") or 0)
    bounds = {k: int(arguments[k]) for k in ("kts", "kte", "kme")}
    bounds.update(
        nchem=max(nchem, 1), ndvel=max(ndvel, 1),
        nchem1=max(nchem, 1), ndvel1=max(ndvel, 1),
        n=max(bounds["kte"], bounds["kme"]), nup=8, ndd=5, nscalars=1,
    )

    def val(text: str) -> int:
        return sum(int(x) if x.isdecimal() else bounds[x] for x in text.split("+"))

    def frame_bytes(arrays) -> int:
        total = 0
        for var in arrays:
            extents = []
            for dim in var["dimensions"]:
                edges = dim.split(":")
                lo = val(edges[0]) if len(edges) == 2 else 1
                extents.append(max(0, val(edges[-1]) - lo + 1))
            size = {"float": 4, "int": 4, "double": 8, "bool": 1}[var["kind"]]
            total += (size * prod(extents) + 7) & ~7
        return total

    peaks: dict[str, int] = {}
    visiting: set[str] = set()

    def peak(name: str) -> int:
        if name in visiting:
            raise ValueError("Recursive MYNN v6.1.1 arena call graph: " + name)
        if name not in peaks:
            visiting.add(name)
            frame = WORKSPACE_FRAMES[name]
            peaks[name] = frame_bytes(frame["arrays"]) + max(
                (peak(child) for child in frame["calls"]), default=0
            )
            visiting.remove(name)
        return peaks[name]

    total = peak("mynnedmf_driver")
    # What the block saves by reading columns in place and by sharing the downdraft arrays that are zero:
    nz_k = max(0, bounds["kte"] - bounds["kts"] + 1)
    row_b = (4 * nz_k + 7) & ~7
    row_p1_b = (4 * (nz_k + 1) + 7) & ~7
    saved = 29 * row_b + row_p1_b  # 29 (kts:kte) and 1 (kts:kte+1, w1) columns read in place by mynnedmf_driver
    if int(arguments.get("bl_mynn_edmf_dd", 0)) == 0:
        saved += 12 * row_p1_b  # 12 shared sd_aw* downdraft arrays in mynnedmf
    return max(4096, total - saved)


def _get_kernel(device_id: int):
    cached = _KERNELS.get(device_id)
    if cached is not None:
        return cached
    with _COMPILE_LOCK:
        cached = _KERNELS.get(device_id)
        if cached is not None:
            return cached
        import cupy as cp
        from gpuwm import nvrtc_ptx_cache as compiler
        from gpuwm.certify.kernel_manifest import record_module
        from gpuwm.kernel_compile_notice import observe_module_compile

        kpath = _kernel_path()
        if not kpath.is_file():
            raise RuntimeError(f"MYNN-EDMF v6.1.1 kernel source missing: {kpath!r}")
        source = kpath.read_text(encoding="utf-8")
        options = KERNEL_OPTIONS
        key = "gpuwm.core.kernels:mynn_v611"
        with cp.cuda.Device(device_id), observe_module_compile(key):
            binary, _ = compiler.compile_using_nvrtc(
                source, options, None, "mynn_v611.cu"
            )
            mod = cp.cuda.function.Module()
            mod.load(binary.encode() if isinstance(binary, str) else binary)
            fn = mod.get_function("rrfs_mynnedmf_run_l1")
        record_module(key, source=source, options=options, module=None)
        cached = (mod, fn)
        _KERNELS[device_id] = cached
        return cached



#: Columns of a work item, and the work items a processor of the card keeps in flight: more of them are no faster.
_TILE, _TILES_A_PROCESSOR = 32, 8


def _work_block(state, columns: int, stride: int):
    """The work of one call, given back after it (gpuwm.core.transient_block.lent): ``columns`` in as few launches as its room allows."""
    import cupy as cp
    from gpuwm.core.transient_block import lent
    tiles = -(-columns // _TILE)
    processors = int(cp.cuda.runtime.deviceGetAttribute(cp.cuda.runtime.cudaDevAttrMultiProcessorCount, cp.cuda.runtime.getDevice()))
    most = min(tiles, _TILES_A_PROCESSOR * max(1, processors)) * _TILE * stride
    return lent(state, "mynn_v611", min(most, least_arena_bytes(0, columns, stride=stride)), most)


def _launch_all(kernel, block, columns: int, stride: int, errors, actuals) -> None:
    array, size = block
    held = min(-(-columns // _TILE), size // (_TILE * stride)) * _TILE
    work = array((held * stride,), np.uint8)
    for offset in range(0, columns, held):
        count = min(held, columns - offset)
        kernel((-(-count // _TILE),), (_TILE,),
               (np.int32(offset), np.int32(count), work, np.uint64(stride), errors, *actuals))


def least_arena_bytes(nz: int, columns: int, *, stride: int | None = None) -> int:
    """The least work block a domain of ``columns`` columns asks for."""
    if stride is None:
        stride = workspace_bytes({"kts": 1, "kte": int(nz), "kme": int(nz) + 1})
    tiles = min(-(-int(columns) // _TILE), max(1, _LEAST_BLOCK_BYTES // (_TILE * stride)))
    return tiles * _TILE * stride


def _compute_hydrostatic_pint_nz_nc(ps, rho, dz, out):
    """The hydrostatic interface pressure (nz+1, ncol)."""
    import cupy as cp
    out[0, :] = ps
    dp = rho * cp.float32(9.81) * dz
    cp.cumsum(dp, axis=0, out=out[1:, :])
    cp.subtract(ps[None, :], out[1:, :], out=out[1:, :])
    cp.maximum(out[1:, :], cp.float32(0.01), out=out[1:, :])
    return out


def driver_direct_nz_nc(
    *,
    source: Mapping,
    out_state: Mapping,
    flat_tendencies: Mapping,
    flat_columns: Mapping,
    fields: Mapping,
    atmosphere: Mapping,
    w_full,
    qn_source: Mapping,
    qn_out: Mapping,
    dx,
    delt: float,
    initflag: int,
    mp_physics: int,
    options: Mapping,
    rthraten_override=None,
    state=None,
) -> None:
    """MYNN-EDMF v6.1.1 on arrays shaped (nz, ncol), read and written in place."""
    import cupy as cp

    dz = source["dz"]
    nz, n = int(dz.shape[0]), int(dz.shape[1])
    nzp = nz + 1
    dev_id = int(dz.device.id)

    zero2 = cp.zeros(n, dtype=cp.float32)
    zero3 = None

    def nothing():
        """One layer field of zeros for every input the run does not have."""
        nonlocal zero3
        if zero3 is None:
            zero3 = cp.zeros((nz, n), dtype=cp.float32)
        return zero3

    def c3(a):
        return a if (a.flags.c_contiguous and a.dtype == cp.float32) else cp.ascontiguousarray(a, dtype=cp.float32)

    def c2(a, dtype=cp.float32):
        return a if (a.flags.c_contiguous and a.dtype == dtype) else cp.ascontiguousarray(a, dtype=dtype)

    if np.ndim(dx) == 0:
        dx_arr = cp.full(n, cp.float32(float(dx)), dtype=cp.float32)
    else:
        dx_arr = c2(dx.reshape(n))

    if w_full.shape[0] >= nzp:
        w_arr = c3(w_full[:nzp].reshape(nzp, n))
    else:
        w_arr = cp.zeros((nzp, n), dtype=cp.float32)
        w_arr[:nz, :] = source["w"]

    if "p_interface" in atmosphere and atmosphere["p_interface"].shape[0] >= nzp:
        pint_arr = c3(atmosphere["p_interface"][:nzp].reshape(nzp, n))
    else:
        pint_arr = _compute_hydrostatic_pint_nz_nc(
            flat_columns["ps"], source["rho"], source["dz"], cp.empty((nzp, n), dtype=cp.float32)
        )

    rth_src = rthraten_override if rthraten_override is not None else fields.get("rthraten")
    rth_arr = c3(rth_src.reshape(nz, n)) if rth_src is not None else nothing()

    flag_qc = bool(options.get("flag_qc", True))
    flag_qi = bool(options.get("flag_qi", True))
    from gpuwm.core.mynn_pbl_runtime import mynn_flag_qs
    flag_qs = bool(mynn_flag_qs(mp_physics))
    flag_qnc = bool(options.get("flag_qnc", False) and "qnc" in qn_source)
    flag_qni = bool(options.get("flag_qni", False) and "qni" in qn_source)
    flag_qnwfa = bool(options.get("flag_qnwfa", False) and "qnwfa" in qn_source)
    flag_qnifa = bool(options.get("flag_qnifa", False) and "qnifa" in qn_source)
    flag_qnbca = bool(options.get("flag_qnbca", False) and "qnbca" in qn_source)
    flag_ozone = bool(options.get("flag_ozone", False))

    bl_mynn_mixscalars = int(options.get("bl_mynn_mixscalars", 0))
    eff_mixaero = int(options.get("bl_mynn_mixaerosols", 0))
    eff_mixnum = int(options.get("bl_mynn_mixnumcon", 0))
    if bl_mynn_mixscalars == 1:
        if "qnwfa" in qn_source or "qnifa" in qn_source:
            eff_mixaero = 1
        if "qnc" in qn_source or "qni" in qn_source:
            eff_mixnum = 1

    inouts_3d = {}
    writebacks = []
    for k_arg, k_state in (
        ("cldfra_bl", "cldfra_bl"), ("qc_bl", "qc_bl"), ("qi_bl", "qi_bl"),
        ("qke", "qke"), ("tsq", "tsq"), ("qsq", "qsq"), ("cov", "cov"),
        ("el_pbl", "el"), ("sh3d", "sh"), ("sm3d", "sm"),
        ("exch_h", "exch_h"), ("exch_m", "exch_m"),
    ):
        orig = out_state[k_state]
        arr = c3(orig)
        if arr is not orig:
            writebacks.append((orig, arr))
        inouts_3d[k_arg] = arr

    if options.get("bl_mynn_tkeadvect", False) and "qke_adv" in fields:
        qke_adv_orig = fields["qke_adv"].reshape(nz, n)
        qke_adv_arr = c3(qke_adv_orig)
        if qke_adv_arr is not qke_adv_orig:
            writebacks.append((qke_adv_orig, qke_adv_arr))
    else:
        qke_adv_arr = inouts_3d["qke"].copy()

    tens_3d = {}
    for k_arg, k_ten in (
        ("rublten", "du"), ("rvblten", "dv"), ("rthblten", "dtheta"),
        ("rqvblten", "dqv"), ("rqcblten", "dqc"), ("rqiblten", "dqi"), ("rqsblten", "dqs"),
    ):
        orig = flat_tendencies.get(k_ten)
        if orig is None:
            arr = cp.empty((nz, n), dtype=cp.float32)
            arr.fill(0)
        else:
            arr = c3(orig)
            arr.fill(0)
            if arr is not orig:
                writebacks.append((orig, arr))
        tens_3d[k_arg] = arr

    qn_in = {}
    qn_tens = {}
    from gpuwm.core.mynn_pbl_runtime import MYNN_MIXSCALARS_QN
    for qn_k, _, out_k in MYNN_MIXSCALARS_QN:
        ten_k = f"r{qn_k}blten"
        if qn_k in qn_source:
            qn_in[qn_k] = c3(qn_source[qn_k])
            if out_k in qn_out:
                orig_q = qn_out[out_k].reshape(nz, n)
                arr_q = c3(orig_q)
                arr_q.fill(0)
                if arr_q is not orig_q:
                    writebacks.append((orig_q, arr_q))
                qn_tens[ten_k] = arr_q

    pblh_orig = fields["pblh"].reshape(n)
    pblh_arr = c2(pblh_orig)
    if pblh_arr is not pblh_orig:
        writebacks.append((pblh_orig, pblh_arr))
    kpbl_orig = fields["kpbl"].reshape(n)
    kpbl_arr = c2(kpbl_orig, dtype=cp.int32)
    if kpbl_arr is not kpbl_orig:
        writebacks.append((kpbl_orig, kpbl_arr))

    edmf_out = {}
    for name in EDMF_2D:
        if name in fields:
            orig_e = fields[name].reshape(n)
            arr_e = c2(orig_e)
            if arr_e is not orig_e:
                writebacks.append((orig_e, arr_e))
            edmf_out[name] = arr_e
        else:
            edmf_out[name] = cp.empty(n, dtype=cp.float32)
    if "ktop_plume" in fields:
        fields["ktop_plume"].fill(0)

    vals = {
        "ids": 1, "ide": n, "jds": 1, "jde": 1, "kds": 1, "kde": nzp,
        "ims": 1, "ime": n, "jms": 1, "jme": 1, "kms": 1, "kme": nzp,
        "its": 1, "ite": n, "jts": 1, "jte": 1, "kts": 1, "kte": nz,
        "f_qc": int(flag_qc), "f_qi": int(flag_qi), "f_qs": int(flag_qs),
        "f_qoz": int(flag_ozone),
        "f_qnc": int(flag_qnc), "f_qni": int(flag_qni),
        "f_qnifa": int(flag_qnifa), "f_qnwfa": int(flag_qnwfa), "f_qnbca": int(flag_qnbca),
        "initflag": int(initflag),
        "restart": int(bool(options.get("restart", False))),
        "cycling": int(bool(options.get("cycling", False))),
        "delt": np.float32(delt),
        "spp_pbl": int(options.get("spp_pbl", 0)),
        "bl_mynn_tkeadvect": int(bool(options.get("bl_mynn_tkeadvect", False))),
        "tke_budget": 0,
        "bl_mynn_cloudpdf": int(options.get("bl_mynn_cloudpdf", 2)),
        "bl_mynn_mixlength": int(options.get("bl_mynn_mixlength", 1)),
        "bl_mynn_closure": np.float32(options.get("closure", 2.6)),
        "bl_mynn_edmf": int(options.get("bl_mynn_edmf", 1)),
        "bl_mynn_edmf_mom": int(options.get("bl_mynn_edmf_mom", 1)),
        "bl_mynn_edmf_tke": int(options.get("bl_mynn_edmf_tke", 0)),
        "bl_mynn_mixscalars": bl_mynn_mixscalars,
        "bl_mynn_mixaerosols": eff_mixaero,
        "bl_mynn_mixnumcon": eff_mixnum,
        "bl_mynn_cloudmix": int(options.get("bl_mynn_cloudmix", 1)),
        "bl_mynn_mixqt": int(options.get("bl_mynn_mixqt", 0)),
        "bl_mynn_edmf_dd": 0, "bl_mynn_ess": 0,
        "bl_mynn_diags2d": 0, "bl_mynn_diags3d": 0,
        "mix_chem": 0, "nchem": 1, "ndvel": 1, "enh_mix": 0,
        "dx": dx_arr,
        "xland": c2(flat_columns["xland"]),
        "ps": c2(flat_columns["ps"]),
        "ts": c2(flat_columns["ts"]),
        "qsfc": c2(fields["qsfc"].reshape(n)) if "qsfc" in fields else c2(source["qv"][0]),
        "ust": c2(flat_columns["ust"]),
        "ch": c2(fields["ch"].reshape(n)) if "ch" in fields else cp.full(n, cp.float32(1.0e-3), dtype=cp.float32),
        "hfx": c2(flat_columns["hfx"]),
        "qfx": c2(flat_columns["qfx"]),
        "wspd": c2(flat_columns["wspd"]),
        "znt": c2(fields["znt"].reshape(n)) if "znt" in fields else cp.full(n, cp.float32(0.01), dtype=cp.float32),
        "uoce": zero2, "voce": zero2,
        "pblh": pblh_arr, "kpbl": kpbl_arr,
        **edmf_out,
        "dz": c3(source["dz"]), "u": c3(source["u"]), "v": c3(source["v"]),
        "w": w_arr, "th": c3(source["th"]), "tk": c3(source["tk"]),
        "p": c3(source["p"]), "exner": c3(source["exner"]), "rho": c3(source["rho"]),
        "rthraten": rth_arr, "pint": pint_arr,
        "qv": c3(source["qv"]), "qc": c3(source["qc"]), "qi": c3(source["qi"]),
        "qs": c3(source["qs"]) if (flag_qs and "qs" in source) else nothing(),
        "qke_adv": qke_adv_arr,
        **inouts_3d, **tens_3d, **qn_in, **qn_tens,
    }

    actuals = []
    for name, meta in ARGUMENTS.items():
        if name in ("errflg", "errmsg"):
            continue
        val = vals.get(name)
        if meta["dimensions"]:
            passed = assumed_extents(meta)
            if val is None:
                actuals.append(np.uint64(0))
                actuals.extend(np.int32(0) for _ in passed)
            else:
                actuals.append(val)
                actuals.extend(np.int32(0) for _ in passed)
        else:
            actuals.append(
                np.float32(0 if val is None else val) if meta["kind"] == "float"
                else np.int32(0 if val is None else val)
            )
            if meta["optional"]:
                actuals.append(np.int32(val is not None))

    stride = workspace_bytes(vals)
    _, kernel = _get_kernel(dev_id)
    with _work_block(state, n, stride) as block:
        _launch_all(kernel, block, n, stride, cp.empty(n, dtype=cp.int32), actuals)
    for orig, arr in writebacks:
        orig[...] = arr


def run_native_arguments(arguments: Mapping) -> dict:
    """MYNN-EDMF v6.1.1 on arrays shaped (n, nz, 1) in Fortran order."""
    import cupy as cp

    values = dict(arguments)
    actuals = []
    copies = []
    for name, meta in ARGUMENTS.items():
        if name in ("errflg", "errmsg"):
            continue
        value = values.get(name)
        if meta["dimensions"]:
            dtype = np.float32 if meta["kind"] == "float" else np.int32
            passed = assumed_extents(meta)
            if value is None:
                if meta["intent"] == "out" and not meta["optional"]:
                    value = cp.empty(argument_shape(meta, values), dtype=dtype, order="F")
                    values[name] = value
                elif meta["optional"]:
                    actuals.append(np.uint64(0))
                    actuals.extend(np.int32(0) for _ in passed)
                    continue
                else:
                    raise ValueError(f"MYNN v6.1.1: missing required array argument {name!r}")
            shape = argument_shape(meta, values, value)
            if not isinstance(value, cp.ndarray) or value.dtype != dtype or value.shape != shape:
                raise ValueError(f"MYNN v6.1.1: {name} requires {np.dtype(dtype)} shape {shape}, got {getattr(value, 'shape', None)}")
            packed = cp.asfortranarray(value)
            actuals.append(packed)
            actuals.extend(np.int32(shape[d]) for d in passed)
            if packed is not value and meta["intent"] in ("out", "inout"):
                copies.append((value, packed))
        else:
            if value is None and not meta["optional"]:
                raise ValueError(f"MYNN v6.1.1: missing required scalar argument {name!r}")
            actuals.append(
                np.float32(0 if value is None else value) if meta["kind"] == "float"
                else np.int32(0 if value is None else value)
            )
            if meta["optional"]:
                actuals.append(np.int32(value is not None))

    ncols = (int(values["ite"]) - int(values["its"]) + 1) * (int(values["jte"]) - int(values["jts"]) + 1)
    stride = workspace_bytes(values)
    dev_id = int(cp.cuda.runtime.getDevice())
    _, kernel = _get_kernel(dev_id)

    errors = cp.empty(ncols, dtype=cp.int32)
    with _work_block(None, ncols, stride) as block:
        _launch_all(kernel, block, ncols, stride, errors, actuals)

    for orig, packed in copies:
        orig[...] = packed
    return {
        **{n: values[n] for n, m in ARGUMENTS.items()
            if m["intent"] in ("out", "inout") and m["dimensions"] and values.get(n) is not None},
        "errflg": errors,
    }


def _compute_hydrostatic_pint(ps, rho, dz):
    import cupy as cp
    n, nz = dz.shape
    pint = cp.empty((n, nz + 1), dtype=cp.float32, order="F")
    pint[:, 0] = ps
    dp = rho * cp.float32(9.81) * dz
    # Cumulative hydrostatic pressure drop from surface ps (matches MPAS pres2_hyd_p)
    cp.cumsum(dp, axis=1, out=pint[:, 1:])
    cp.subtract(ps[:, None], pint[:, 1:], out=pint[:, 1:])
    cp.maximum(pint[:, 1:], cp.float32(0.01), out=pint[:, 1:])
    return pint


def driver(
    values: Mapping,
    *,
    initflag: int,
    delt: float,
    scratch=None,
    closure: float = 2.6,
    restart: bool = False,
    cycling: bool = False,
    bl_mynn_cloudpdf: int = 2,
    bl_mynn_mixlength: int = 1,
    bl_mynn_edmf: int = 1,
    bl_mynn_edmf_mom: int = 1,
    bl_mynn_edmf_tke: int = 0,
    bl_mynn_mixscalars: int = 0,
    bl_mynn_mixaerosols: int = 0,
    bl_mynn_mixnumcon: int = 0,
    bl_mynn_cloudmix: int = 1,
    bl_mynn_mixqt: int = 0,
    bl_mynn_output: int = 0,
    bl_mynn_tkeadvect: bool = False,
    tke_budget: int = 0,
    spp_pbl: int = 0,
    flag_qc: bool = True,
    flag_qi: bool = True,
    flag_qs: bool = False,
    flag_qnc: bool = False,
    flag_qni: bool = False,
    flag_qnwfa: bool = False,
    flag_qnifa: bool = False,
    flag_qnbca: bool = False,
    flag_ozone: bool = False,
    **extra,
) -> dict:
    """Adapter from ArWen's ``mynn_pbl_runtime`` chunk dict ``(n, nz)`` to NCAR MYNN-EDMF v6.1.1."""
    import cupy as cp

    dz2 = values["dz"]
    n, nz = int(dz2.shape[0]), int(dz2.shape[1])
    nzp = nz + 1  # kme = nz + 1 and kte = nz, so pint(i, kte+1, j) is inside the array.

    def to3(a, copy: bool = False):
        arr = cp.asarray(a, dtype=cp.float32)
        if arr.shape == (n, nzp):
            out3 = cp.asfortranarray(arr)
            if copy:
                out3 = out3.copy(order="F")
            return out3.reshape((n, nzp, 1), order="F")
        out3 = cp.zeros((n, nzp, 1), dtype=cp.float32, order="F")
        out3[:, :nz, 0] = arr
        return out3

    def to2(a, dtype=cp.float32, copy: bool = False):
        arr = cp.asfortranarray(cp.asarray(a, dtype=dtype))
        if copy:
            arr = arr.copy(order="F")
        return arr.reshape((n, 1), order="F")

    def z3():
        return cp.zeros((n, nzp, 1), dtype=cp.float32, order="F")

    def z2(dtype=cp.float32):
        return cp.zeros((n, 1), dtype=dtype, order="F")

    pint_in = values.get("pint")
    if pint_in is None:
        pint_in = _compute_hydrostatic_pint(values["ps"], values["rho"], dz2)
    pint3 = cp.asfortranarray(cp.asarray(pint_in, dtype=cp.float32)).reshape((n, nzp, 1), order="F")

    qsfc_in = values.get("qsfc")
    if qsfc_in is None:
        qsfc_in = values["qv"][:, 0]
    ch_in = values.get("ch")
    if ch_in is None:
        ch_in = cp.full((n,), cp.float32(1.0e-3), dtype=cp.float32)
    znt_in = values.get("znt")
    if znt_in is None:
        znt_in = cp.full((n,), cp.float32(0.01), dtype=cp.float32)
    rthraten_in = values.get("rthraten", values.get("rthraten1"))

    eff_mixaero = int(bl_mynn_mixaerosols)
    eff_mixnum = int(bl_mynn_mixnumcon)
    if int(bl_mynn_mixscalars) == 1:
        if "qnwfa" in values or "qnifa" in values:
            eff_mixaero = 1
        if "qnc" in values or "qni" in values:
            eff_mixnum = 1

    args = {
        "ids": 1, "ide": n, "jds": 1, "jde": 1, "kds": 1, "kde": nzp,
        "ims": 1, "ime": n, "jms": 1, "jme": 1, "kms": 1, "kme": nzp,
        "its": 1, "ite": n, "jts": 1, "jte": 1, "kts": 1, "kte": nz,
        "f_qc": int(bool(flag_qc)), "f_qi": int(bool(flag_qi)), "f_qs": int(bool(flag_qs)),
        "f_qoz": int(bool(flag_ozone)),
        "f_qnc": int(bool(flag_qnc and "qnc" in values)),
        "f_qni": int(bool(flag_qni and "qni" in values)),
        "f_qnifa": int(bool(flag_qnifa and "qnifa" in values)),
        "f_qnwfa": int(bool(flag_qnwfa and "qnwfa" in values)),
        "f_qnbca": int(bool(flag_qnbca and "qnbca" in values)),
        "initflag": int(initflag),
        "restart": int(bool(restart)),
        "cycling": int(bool(cycling)),
        "delt": np.float32(delt),
        "spp_pbl": int(spp_pbl),
        "bl_mynn_tkeadvect": int(bool(bl_mynn_tkeadvect)),
        "tke_budget": int(tke_budget),
        "bl_mynn_cloudpdf": int(bl_mynn_cloudpdf),
        "bl_mynn_mixlength": int(bl_mynn_mixlength),
        "bl_mynn_closure": np.float32(closure),
        "bl_mynn_edmf": int(bl_mynn_edmf),
        "bl_mynn_edmf_mom": int(bl_mynn_edmf_mom),
        "bl_mynn_edmf_tke": int(bl_mynn_edmf_tke),
        "bl_mynn_mixscalars": int(bl_mynn_mixscalars),
        "bl_mynn_mixaerosols": eff_mixaero,
        "bl_mynn_mixnumcon": eff_mixnum,
        "bl_mynn_cloudmix": int(bl_mynn_cloudmix),
        "bl_mynn_mixqt": int(bl_mynn_mixqt),
        "bl_mynn_edmf_dd": 0,
        "bl_mynn_ess": 0,
        "bl_mynn_diags2d": 0,
        "bl_mynn_diags3d": 0,
        "mix_chem": 0,
        "nchem": 1,
        "ndvel": 1,
        "enh_mix": 0,
        # 2D inputs/inouts
        "dx": to2(values["dx"]),
        "xland": to2(values["xland"]),
        "ps": to2(values["ps"]),
        "ts": to2(values["ts"]),
        "qsfc": to2(qsfc_in),
        "ust": to2(values["ust"]),
        "ch": to2(ch_in),
        "hfx": to2(values["hfx"]),
        "qfx": to2(values["qfx"]),
        "wspd": to2(values["wspd"]),
        "znt": to2(znt_in),
        "uoce": to2(values["uoce"]),
        "voce": to2(values["voce"]),
        "pblh": to2(values["pblh"], copy=True),
        "kpbl": to2(values["kpbl"], dtype=cp.int32, copy=True),
        "maxwidth": z2(), "maxmf": z2(), "ztop_plume": z2(),
        "excess_h": z2(), "excess_q": z2(),
        "maxwidth_dd": z2(), "maxmf_dd": z2(), "maxtkeprod": z2(),
        "cldtop_cooling": z2(), "ent_eff": z2(),
        # 3D inputs/inouts
        "dz": to3(values["dz"]),
        "u": to3(values["u"]),
        "v": to3(values["v"]),
        "w": to3(values["w"]),
        "th": to3(values["th"]),
        "tk": to3(values["tk"]),
        "p": to3(values["p"]),
        "exner": to3(values["exner"]),
        "rho": to3(values["rho"]),
        "rthraten": to3(rthraten_in) if rthraten_in is not None else z3(),
        "pint": pint3,
        # Dry mixing ratios; the scheme's driver goes to specific contents and back.
        "qv": to3(values["qv"]),
        "qc": to3(values["qc"]),
        "qi": to3(values["qi"]),
        "qs": to3(values["qs"]) if flag_qs and "qs" in values else z3(),
        "cldfra_bl": to3(values["cldfra_bl"], copy=True),
        "qc_bl": to3(values["qc_bl"], copy=True),
        "qi_bl": to3(values["qi_bl"], copy=True),
        "qke": to3(values["qke"], copy=True),
        "qke_adv": to3(values.get("qke_adv", values["qke"]), copy=True),
        "tsq": to3(values["tsq"], copy=True),
        "qsq": to3(values["qsq"], copy=True),
        "cov": to3(values["cov"], copy=True),
        "el_pbl": to3(values["el"], copy=True),
        "sh3d": to3(values["sh"], copy=True),
        "sm3d": to3(values["sm"], copy=True),
        "exch_h": z3(), "exch_m": z3(),
        "rublten": z3(), "rvblten": z3(), "rthblten": z3(),
        "rqvblten": z3(), "rqcblten": z3(), "rqiblten": z3(),
        "rqsblten": z3(),
    }

    if int(tke_budget) != 0:
        for bname in ("dqke", "qwt", "qshear", "qbuoy", "qdiss"):
            args[bname] = z3()

    if spp_pbl and "rstoch" in values:
        args["pattern_spp"] = to3(values["rstoch"])

    for qn_key, ten_key in (
        ("qnc", "rqncblten"), ("qni", "rqniblten"),
        ("qnwfa", "rqnwfablten"), ("qnifa", "rqnifablten"), ("qnbca", "rqnbcablten"),
    ):
        if qn_key in values:
            args[qn_key] = to3(values[qn_key])
            args[ten_key] = z3()

    res = run_native_arguments(args)

    def un3(k: str):
        return res[k][:, :nz, 0]

    def un2(k: str):
        return res[k][:, 0]

    out = {
        "qke": un3("qke"),
        "qke_adv": un3("qke_adv"),
        "el": un3("el_pbl"),
        "sh": un3("sh3d"),
        "sm": un3("sm3d"),
        "tsq": un3("tsq"),
        "qsq": un3("qsq"),
        "cov": un3("cov"),
        "qc_bl": un3("qc_bl"),
        "qi_bl": un3("qi_bl"),
        "cldfra_bl": un3("cldfra_bl"),
        "exch_h": un3("exch_h"),
        "exch_m": un3("exch_m"),
        "sqv": values["sqv"],
        "rublten": un3("rublten"),
        "rvblten": un3("rvblten"),
        "rthblten": un3("rthblten"),
        "rqvblten": un3("rqvblten"),
        "rqcblten": un3("rqcblten"),
        "rqiblten": un3("rqiblten"),
        "rqsblten": un3("rqsblten"),
        "pblh": un2("pblh"),
        "kpbl": un2("kpbl"),
        "rmol": values["rmol"],
        "ktop_plume": cp.zeros(n, dtype=cp.int32),
    }
    for k in EDMF_2D:
        out[k] = un2(k)
    for ten_key in ("rqncblten", "rqniblten", "rqnwfablten", "rqnifablten", "rqnbcablten"):
        out[ten_key] = un3(ten_key) if ten_key in res else cp.zeros((n, nz), dtype=cp.float32, order="F")
    if int(tke_budget) != 0:
        for bname in ("dqke", "qwt", "qshear", "qbuoy", "qdiss"):
            if bname in res:
                out[bname] = un3(bname)
    return out


BUDGET = ("dqke", "qwt", "qshear", "qbuoy", "qdiss")


def diagnostic_shapes(cfg) -> dict[str, tuple[int, ...]]:
    """Allocate carried diagnostic/budget fields for MYNN-EDMF v6.1.1 in ArWen."""
    if int(getattr(cfg, "bl_pbl_physics", 0)) != 5:
        return {}
    result: dict[str, tuple[int, ...]] = {}
    if getattr(cfg, "tke_budget", 0):
        nz = int(cfg.nz)
        ny = int(cfg.ny)
        nx = int(cfg.nx)
        for name in BUDGET:
            result[name] = (nz + (name != "dqke"), ny, nx)
    return result
