! Drive WRF's UDM (mp_physics = 27) over a batch of columns; every number written was returned by UDM.
!
! usage: run_udm COLUMNS.bin OUT.bin
! COLUMNS.bin is columns.py's: ncol, nz, nsteps, then dt and ccn, then volumes (nz, ncol) and surfaces (ncol).
program run_udm
  use module_mp_udm
  implicit none
  integer, parameter :: nvol = 15
  integer :: hdr(3), ncol, nz, nsteps, istep, f, uin, uout
  real :: dt, ccn
  real, allocatable :: v(:,:,:,:), refl(:,:,:), re(:,:,:,:), s(:,:,:), xland(:,:), xice(:,:)
  character(len=1024) :: pin, pout
  real, parameter :: g = 9.81, r_d = 287., cp = 7.*r_d/2., r_v = 461.6, cpv = 4.*r_v, cliq = 4190., cice = 2106.
  real, parameter :: ep_1 = r_v/r_d - 1., ep_2 = r_d/r_v

  call get_command_argument(1, pin)
  call get_command_argument(2, pout)
  open(newunit=uin, file=trim(pin), access='stream', form='unformatted', status='old', action='read')
  read(uin) hdr
  ncol = hdr(1); nz = hdr(2); nsteps = hdr(3)
  read(uin) dt, ccn
  allocate(v(ncol,nz,1,nvol), refl(ncol,nz,1), re(ncol,nz,1,3), s(ncol,1,9), xland(ncol,1), xice(ncol,1))
  do f = 1, nvol
    read(uin) v(:,:,1,f)
  end do
  read(uin) xland, xice
  close(uin)
  s = 0.; re = 0.; refl = -999.
  call udminit(1.28, 1000., 100., cliq, cpv, ccn, .false.)
  call udm_funct_shape_setup
  call udm_funct_svp_setup
  call udm_funct_lb2017_setup
  open(newunit=uout, file=trim(pout), access='stream', form='unformatted', status='replace', action='write')
  do istep = 1, nsteps
    call udm(v(:,:,:,1), v(:,:,:,2), v(:,:,:,3), v(:,:,:,4), v(:,:,:,5), v(:,:,:,6), v(:,:,:,7), v(:,:,:,8), &
             v(:,:,:,9), v(:,:,:,10), v(:,:,:,11), v(:,:,:,12), v(:,:,:,13), v(:,:,:,14), v(:,:,:,15),       &
             dt, g, cp, cpv, ccn, r_d, r_v, 273.15, ep_1, ep_2, 1.e-15, 2.85e6, 2.5e6, 3.50e5, 1.28, 1000.,   &
             cliq, cice, 610.78, xland, xice, s(:,:,1), s(:,:,2), s(:,:,3), s(:,:,4), s(:,:,7), s(:,:,8),     &
             s(:,:,9), refl, .true., 1, s(:,:,5), s(:,:,6), istep, 0, 0, 0, re(:,:,:,1), re(:,:,:,2),         &
             re(:,:,:,3), 1,ncol+1, 1,2, 1,nz+1, 1,ncol, 1,1, 1,nz, 1,ncol, 1,1, 1,nz)
    do f = 1, 11
      write(uout) v(:,:,1,f)
    end do
    write(uout) refl, s
  end do
  close(uout)
end program run_udm

subroutine wrf_debug(level, text)
  implicit none
  integer, intent(in) :: level
  character(len=*), intent(in) :: text
  if (level < 0) print *, text
end subroutine wrf_debug
