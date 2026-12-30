! WRF's own radar rows for given columns: one FAST_SBM call with diagflag set and sbm_diagnostics = 1.
!
!   run_radar <in> <out>
!
! Run where ./SBM_input_33 and ./scattering_tables_2layer_high_quad_1dT_1%fw_110 exist.  Both files are streams of the
! build's machine words (int32, real32).  <in>: ncol, nz, itimestep; dt, dx, dy; xland(ncol); then, each (ncol, nz) with
! the column first, dz8w, rho, p, pii, th, th_old, qv, qv_old, u, v, w (ncol, nz+1); bins (ncol, nz, 142).
! <out>: th, qi, qs (ncol, nz), bins (ncol, nz, 142), sbmradar (ncol, nz, 54), as FAST_SBM leaves them.
program run_radar
  use module_mp_fast_sbm, only: fast_sbm, fast_hucminit
  implicit none
  integer, parameter :: nchem = 143, nradar = 55
  integer(4) :: ncol, nz, step
  real(4) :: head(3)
  character(len=512) :: path
  real :: dt, dx, dy
  real, allocatable, dimension(:,:,:) :: w, u, v, th_old, qv_old, qv, qc, qr, qi, qs, qg, qnc, qnr, qni, qns, qng, &
       qna, dz8w, rho, p, pii, th
  real, allocatable :: chem(:,:,:,:), radar(:,:,:,:)
  real, allocatable, dimension(:,:) :: xland, xlat, xlong, rainnc, rainncv, snownc, snowncv, graupelnc, graupelncv, sr
  integer, allocatable :: ivgtyp(:,:)
  integer :: unit, n, k, c

  call get_command_argument(1, path)
  open(newunit=unit, file=trim(path), access='stream', form='unformatted', status='old', action='read')
  read(unit) ncol, nz, step, head
  dt = head(1); dx = head(2); dy = head(3)
  allocate(xland(0:ncol+1, 0:2), xlat(0:ncol+1, 0:2), xlong(0:ncol+1, 0:2), ivgtyp(0:ncol+1, 0:2))
  allocate(rainnc(0:ncol+1, 0:2), rainncv(0:ncol+1, 0:2), snownc(0:ncol+1, 0:2), snowncv(0:ncol+1, 0:2), &
           graupelnc(0:ncol+1, 0:2), graupelncv(0:ncol+1, 0:2), sr(0:ncol+1, 0:2))
  xland = 1.; xlat = 0.; xlong = 0.; ivgtyp = 1
  rainnc = 0.; rainncv = 0.; snownc = 0.; snowncv = 0.; graupelnc = 0.; graupelncv = 0.; sr = 0.
  read(unit) xland(1:ncol, 1)
  call field(dz8w, 1.); call field(rho, 1.); call field(p, 1.e5); call field(pii, 1.); call field(th, 300.)
  call field(th_old, 300.); call field(qv, 0.); call field(qv_old, 0.); call field(u, 0.); call field(v, 0.)
  allocate(w(0:ncol+1, nz+1, 0:2)); w = 0.
  read(unit) ((w(c, k, 1), c = 1, ncol), k = 1, nz+1)
  allocate(chem(0:ncol+1, nz+1, 0:2, nchem), radar(0:ncol+1, nz+1, 0:2, nradar))
  chem = 0.; radar = 0.
  read(unit) (((chem(c, k, 1, n), c = 1, ncol), k = 1, nz), n = 2, nchem)
  close(unit)
  allocate(qc, qr, qi, qs, qg, qnc, qnr, qni, qns, qng, qna, mold=qv)
  qc = 0.; qr = 0.; qi = 0.; qs = 0.; qg = 0.; qnc = 0.; qnr = 0.; qni = 0.; qns = 0.; qng = 0.; qna = 0.

  call fast_hucminit(dt)
  call fast_sbm(w, u, v, th_old, chem, nchem, step, dt, dx, dy, dz8w, rho, p, pii, th, xland, 1, ivgtyp, xlat, xlong, &
                qv, qc, qr, qi, qs, qg, qv_old, qnc, qnr, qni, qns, qng, qna, &
                1, ncol+1, 1, 2, 1, nz+1, 0, ncol+1, 0, 2, 1, nz+1, 1, ncol, 1, 1, 1, nz, &
                diagflag=.true., sbmradar=radar, num_sbmradar=nradar, sbm_diagnostics=1, &
                RAINNC=rainnc, RAINNCV=rainncv, SNOWNC=snownc, SNOWNCV=snowncv, &
                GRAUPELNC=graupelnc, GRAUPELNCV=graupelncv, SR=sr)

  call get_command_argument(2, path)
  open(newunit=unit, file=trim(path), access='stream', form='unformatted', status='replace', action='write')
  write(unit) ((th(c, k, 1), c = 1, ncol), k = 1, nz), ((qi(c, k, 1), c = 1, ncol), k = 1, nz), ((qs(c, k, 1), c = 1, ncol), k = 1, nz)
  write(unit) (((chem(c, k, 1, n), c = 1, ncol), k = 1, nz), n = 2, nchem)
  write(unit) (((radar(c, k, 1, n), c = 1, ncol), k = 1, nz), n = 2, nradar)
  close(unit)

contains
  subroutine field(a, fill)
    real, allocatable, intent(out) :: a(:,:,:)
    real, intent(in) :: fill
    allocate(a(0:ncol+1, nz+1, 0:2))
    a = fill
    read(unit) ((a(c, k, 1), c = 1, ncol), k = 1, nz)
  end subroutine field
end program run_radar
