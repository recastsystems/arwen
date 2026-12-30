! WRF's own lines (over.inc: module_ra_rrtmg_sw.F, the aerosol of aer_opt and the chemistry's over it) on nine made-up columns.
program run_over
  implicit none
  integer, parameter :: nbndsw = 14, kts = 1, kte = 12, nc = 9, j = 1
  real, save :: wavemin(nbndsw)
  data wavemin /3.077,2.500,2.150,1.942,1.626,1.299,1.242,0.778,0.625,0.442,0.345,0.263,0.200,3.846/
  real, save :: wavemax(nbndsw)
  data wavemax /3.846,3.077,2.500,2.150,1.942,1.626,1.299,1.242,0.778,0.625,0.442,0.345,0.263,12.195/
  real :: wavemid(nbndsw), ang, slope
  real, parameter :: thresh = 1.e-9
  character(len=200) :: msg
  real, dimension(nc, kte, 1) :: tauaer300, tauaer400, tauaer600, tauaer999, waer300, waer400, waer600, waer999, &
                                 gaer300, gaer400, gaer600, gaer999
  real, pointer, dimension(:, :, :, :) :: tauaer3d_sw, ssaaer3d_sw, asyaer3d_sw
  real, dimension(nc, 0:kte+1, nbndsw) :: tauaer, ssaaer, asmaer
  real, dimension(nc, kte+1, nbndsw) :: t, s, a
  integer :: i, k, nb, ncol, aer_ra_feedback
  real :: x, d
  logical :: has
  allocate (tauaer3d_sw(nc, kte, 1, nbndsw), ssaaer3d_sw(nc, kte, 1, nbndsw), asyaer3d_sw(nc, kte, 1, nbndsw))
  do i = 1, nc
    do k = 1, kte
      x = real(k - 1) / real(kte - 1)
      do nb = 1, nbndsw
        d = 0.05 * (1. - 0.8 * x) * (0.5 + wavemid0(nb)) * (1. + 0.1 * i)
        if (i == 7) d = d * 60.
        if (i == 8) d = 0.
        tauaer3d_sw(i, k, 1, nb) = d
        ssaaer3d_sw(i, k, 1, nb) = 0.80 + 0.01 * nb + 0.002 * k
        asyaer3d_sw(i, k, 1, nb) = 0.55 + 0.012 * nb + 0.003 * k
      end do
      select case (i)
      case (1, 8); has = .false.
      case (2); has = .true.
      case (3, 7); has = k <= 5
      case (4); has = k >= 4 .and. k <= 8
      case (5); has = mod(k, 2) == 0
      case (6); has = k <= 8
      case default; has = .true.
      end select
      d = merge(0.03 * (1.2 - x) * (1. + 0.07 * i), 1.e-20, has)
      if (i == 6 .and. has) d = d * 40.
      tauaer300(i, k, 1) = d * 1.6
      tauaer400(i, k, 1) = d * 1.3
      tauaer600(i, k, 1) = d
      tauaer999(i, k, 1) = d * (0.45 + 0.02 * k)
      waer300(i, k, 1) = 0.86 + 0.004 * k;  waer400(i, k, 1) = 0.88 + 0.005 * k
      waer600(i, k, 1) = 0.90 + 0.006 * k;  waer999(i, k, 1) = 0.91 + 0.004 * k
      gaer300(i, k, 1) = 0.70 - 0.002 * k;  gaer400(i, k, 1) = 0.68 - 0.004 * k
      gaer600(i, k, 1) = 0.62 - 0.006 * k;  gaer999(i, k, 1) = 0.55 - 0.004 * k
      if (i == 9) then           ! at, just above and on one side of the threshold
        tauaer300(i, k, 1) = merge(thresh, merge(nearest(thresh, 1.), 1.e-3, k <= 6), k <= 3)
        tauaer999(i, k, 1) = merge(nearest(thresh, 1.), merge(1.e-3, 1.e-20, k <= 9), k <= 6)
      end if
    end do
  end do
  aer_ra_feedback = 1
  ncol = 1
  do i = 1, nc
    tauaer = 0.; ssaaer = 0.; asmaer = 0.
#include "over.inc"
    t(i, :, :) = tauaer(1, 1:, :); s(i, :, :) = ssaaer(1, 1:, :); a(i, :, :) = asmaer(1, 1:, :)
  end do
  open (10, file="reference.bin", access="stream", form="unformatted", status="replace")
  write (10) tauaer300, tauaer400, tauaer600, tauaer999, waer300, waer400, waer600, waer999, &
             gaer300, gaer400, gaer600, gaer999, tauaer3d_sw, ssaaer3d_sw, asyaer3d_sw, t, s, a
  close (10)
  do i = 1, nc
    print '(i3, 3f12.6)', i, sum(tauaer3d_sw(i, :, 1, 10)), sum(tauaer600(i, :, 1)), sum(t(i, :, 10))
  end do
contains
  real function wavemid0(n)
    integer, intent(in) :: n
    wavemid0 = 1. / (1. + 0.5 * (wavemin(n) + wavemax(n)))
  end function wavemid0
end program run_over
subroutine wrf_message(text)
  character(len=*), intent(in) :: text
end subroutine wrf_message
subroutine wrf_error_fatal(text)
  character(len=*), intent(in) :: text
  print *, trim(text)
  stop 1
end subroutine wrf_error_fatal
