"""SMS-3DTKE columns that reach what WRF 4.8.1 changed, through WRF's own two routines.

usage: columns.py MODULE_DIFFUSION_EM_F CAPTURES BUILD_DIR OUT_DIR

nonlocal_flux and free_atmos_length are taken from module_diffusion_em.F as they stand, with the three partition functions,
and compiled with the strict referee's flags beside a driver.  The columns are the kept captures' (30 minutes into the
3 km case): convecting and not, on five grid spacings, with last step's momentum terms in store; and layers of constant
theta, where the BouLac length takes its linear branch.  OUT_DIR gets what replay.py reads.
"""
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

FLAGS = "-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize -ffree-form -ffree-line-length-none -w".split()
HEAD = """module module_model_constants
  real, parameter :: r_d = 287., cp = 7.*r_d/2., g = 9.81
end module
module columns_config
  integer, parameter :: p_qv = 1
  type grid_config_rec_type
    logical :: open_xs=.false., open_xe=.false., open_ys=.false., open_ye=.false.
    logical :: specified=.false., nested=.false., periodic_x=.false.
    integer :: isfflx=1
    real :: tke_heat_flux=0.
  end type
end module
module wrf_routines
  use module_model_constants
  use columns_config
contains
"""
DRIVER = """
end module
program columns
  use wrf_routines
  implicit none
  type(grid_config_rec_type) :: c
  integer :: ni, nk, nj, which
  real :: dx, ep1, ep2, karman
  real, allocatable :: a(:,:,:), b(:,:,:), d(:,:,:), e(:,:,:), f(:,:,:), m(:,:,:,:), out(:,:,:), s(:,:,:)
  integer, allocatable :: kpbl(:,:)
  read(*,*) which
  open(11, file='in.bin', access='stream', form='unformatted')
  open(12, file='out.bin', access='stream', form='unformatted', status='replace')
  read(11) ni, nk, nj, dx, ep1, ep2, karman
  allocate(a(ni,nk,nj), b(ni,nk,nj), d(ni,nk,nj), e(ni,nk,nj), f(ni,nk,nj), m(ni,nk,nj,1), out(ni,nk,nj), s(ni,nj,12), kpbl(ni,nj))
  out = 0.
  if (which == 1) then
    read(11) a, b, d, e, f, m, s
    kpbl = 0
    call nonlocal_flux(c, out, s(:,:,1), s(:,:,2), s(:,:,3), kpbl, dx, dx, 1., s(:,:,4), s(:,:,5), s(:,:,6), s(:,:,7), &
      ep1, ep2, karman, b, d, a, e, m, 1, s(:,:,10), s(:,:,11), f, s(:,:,8), s(:,:,9), s(:,:,12), &
      -100, 1000, -100, 1000, 1, nk, 1, ni, 1, nj, 1, nk, 1, ni, 1, nj, 1, nk)
    write(12) out, s(:,:,1), s(:,:,2), s(:,:,3), kpbl
  else
    read(11) a, b, d, e
    m = 0.
    s = 0.
    call free_atmos_length(c, dx, dx, a, b, d, e, out, s(:,:,1), s(:,:,2), m, 1, &
      -100, 1000, -100, 1000, 1, nk, 1, ni, 1, nj, 1, nk, 1, ni, 1, nj, 1, nk)
    write(12) out
  end if
end program
subroutine wrf_error_fatal(text)
  character(*) :: text
  error stop "wrf_error_fatal"
end subroutine
"""


def build(source, folder):
    text = Path(source).read_text()
    parts = []
    for kind, name in (("subroutine", "nonlocal_flux"), ("subroutine", "free_atmos_length"),
                       ("function", "pthnl"), ("function", "pthl"), ("function", "pu")):
        close = rf"end subroutine\s+{name}\b" if kind == "subroutine" else r"end function\b"
        parts.append(re.search(rf"(?ims)^\s*{kind}\s+{name}\s*\(.*?^\s*{close}", text).group())
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "columns.f90").write_text(HEAD + "\n".join(parts) + DRIVER)
    subprocess.run(["gfortran", *FLAGS, "columns.f90", "-o", "columns"], cwd=folder, check=True)


def run(folder, which, head, arrays):
    wrf = lambda a: np.ascontiguousarray(a.transpose(1, 0, 2) if a.ndim == 3 else a, "<f4").tobytes()
    nk, nj, ni = arrays[0].shape
    (folder / "in.bin").write_bytes(np.array([ni, nk, nj], "<i4").tobytes() + np.array(head, "<f4").tobytes()
                                    + b"".join(wrf(a) for a in arrays))
    subprocess.run(["./columns"], cwd=folder, input=f"{which}\n", text=True, check=True)
    raw = np.fromfile(folder / "out.bin", "<f4")
    size = nk * nj * ni
    volume = np.ascontiguousarray(raw[:size].reshape(nj, nk, ni).transpose(1, 0, 2))
    return volume, raw[size:].reshape(-1, nj, ni)


def flags(shape, dx):
    nk, nj, ni = shape
    zero = {k: np.int32(0) for k in ("periodic_x", "periodic_y", "open_xs", "open_xe", "open_ys", "open_ye", "specified", "nested")}
    box = dict(ids=-100, ide=1000, jds=-100, jde=1000, kds=1, kde=nk, ims=1, ime=ni, jms=1, jme=nj, kms=1, kme=nk,
               its=1, ite=ni, jts=1, jte=nj, kts=1, kte=nk, p_qv=1, isfflx=1)
    return zero | {k: np.int32(v) for k, v in box.items()} | dict(dx=np.float32(dx), dy=np.float32(dx), tke_heat_flux=np.float32(0))


def save(out, routine, number, given, result):
    tag = f"s{number:05d}"
    np.savez_compressed(out / f"{routine}_in_{tag}.npz", **given)
    np.savez_compressed(out / f"{routine}_out_{tag}.npz", **result)


def main():
    source, captures, folder, out = (Path(p) for p in sys.argv[1:])
    build(source, folder)
    out.mkdir(parents=True, exist_ok=True)
    f4 = np.float32
    with np.load(captures / "nonlocal_flux_in_s00100_i0001_j0051_theta1.npz") as file:
        real = {k: file[k] for k in file.files}
    column = np.arange(real["hfx"].size).reshape(real["hfx"].shape)
    for number, dx in enumerate((3000, 1000, 500, 250, 90), 1):
        given = {k: real[k].copy() for k in ("th_phy", "u_phy", "v_phy", "rho", "rdzw", "hpbl", "ust", "qfx", "u10", "v10",
                                             "msftx", "msfty", "wspd", "nlflux", "kpbl", "ep1", "ep2", "karman")}
        given["moist_01"] = real["moist_02"].copy()
        cools = column % 4 == 3
        given["hfx"] = np.where(cools, f4(-30), f4(15) + f4(5) * column.astype(f4)).astype(f4)
        given["br"] = np.where(cools | (column % 7 == 5), f4(0.1), f4(-0.4)).astype(f4)
        given["gamu"], given["gamv"] = np.full_like(given["hfx"], 0.3), np.full_like(given["hfx"], -0.2)
        given["kpbl"][...] = 0
        given["nlflux"][...] = 0
        volume, planes = run(folder, 1, (dx, given["ep1"], given["ep2"], given["karman"]), [given[k] for k in (
            "th_phy", "u_phy", "v_phy", "rho", "rdzw", "moist_01", "gamu", "gamv", "hpbl", "ust", "hfx", "qfx", "br", "u10", "v10",
            "msftx", "msfty", "wspd")])
        save(out, "nonlocal_flux", number, given | flags(given["rho"].shape, dx),
             dict(nlflux=volume, gamu=planes[0], gamv=planes[1], hpbl=planes[2], kpbl=planes[3].view("<i4")))
    with np.load(captures / "free_atmos_length_in_s00100_i0001_j0051_theta1.npz") as file:
        real = {k: file[k] for k in file.files}
    level = np.arange(real["theta"].shape[0])[:, None, None]
    for number, thick in enumerate((3, 5, 9), 1):
        given = {k: real[k].copy() for k in ("rdzw", "rdz", "elmin")}
        given["theta"] = (f4(295) + (level // thick).astype(f4) * (f4(0.02) * (1 + column % 9).astype(f4))).astype(f4)
        given["tke"] = (f4(0.002) * f4(1.08) ** ((level * 7 + column) % 81).astype(f4)).astype(f4)
        given["moist_01"] = np.zeros_like(given["tke"])
        volume, _ = run(folder, 2, (3000, 0, 0, 0), [given[k] for k in ("rdzw", "rdz", "tke", "theta")])
        save(out, "free_atmos_length", number, given | flags(given["tke"].shape, 3000), dict(elmin=volume))


if __name__ == "__main__":
    main()
