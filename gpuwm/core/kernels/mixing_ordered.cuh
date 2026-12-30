// The repeated scalar pair of smag2d.cu, for specified axes. Each block
// owns (sx-1)*(sy-1)*(sz-2) results. The extra lanes form the east and
// north faces and the two vertical neighbors, including on a partial tile.
// Named FMAs match the narrow ordinary flux and divergence images on sm_120.
struct OrderedRows {
    const real* src[32];
    real* dst[32];
};

struct MassField {
    const real *p, *thb;
    int plane, thermal, base3d;
    __device__ __forceinline__ real get(int k, int c) const {
        int at = k*plane+c;
        real v = p[at];
        return thermal ? __fadd_rn(v, __fsub_rn(thb[base3d ? at : k], 300.f)) : v;
    }
};

// Twice the interface average. The lower and upper extrapolations must
// include both columns in WRF order before applying the factor of 1/2.
__device__ __forceinline__
real scalar_pair(const WrfSmagGrid& q, const MassField& f, int level, int c, int left) {
    if (level == 0) {
        real a = __fmaf_rn(q.cf1, f.get(0,c), __fmul_rn(q.cf2, f.get(1,c)));
        a = __fmaf_rn(q.cf3, f.get(2,c), a);
        a = __fmaf_rn(q.cf1, f.get(0,left), a);
        a = __fmaf_rn(q.cf2, f.get(1,left), a);
        return __fmaf_rn(q.cf3, f.get(2,left), a);
    }
    if (level == q.nz) {
        int k = level-1;
        real a = f.get(k,c), b = f.get(k,left);
        real da = __fdiv_rn((a-f.get(k-1,c))*0.5f*q.dnw[k], q.dn[k]);
        real db = __fdiv_rn((b-f.get(k-1,left))*0.5f*q.dnw[k], q.dn[k]);
        return ((a+da)+b)+db;
    }
    real high = f.get(level,left)+f.get(level,c);
    real low = f.get(level-1,left)+f.get(level-1,c);
    return __fmaf_rn(q.fnm[level], high, __fmul_rn(q.fnp[level], low));
}

__device__ __forceinline__
real scalar_flux_avg(const WrfSmagGrid& q, const real *faces, int level, int t, int delta, int tile) {
    if (level == 0 || level == q.nz) return 0.f;
    real high = faces[t+delta]+faces[t];
    real low = faces[t+delta-tile]+faces[t-tile];
    return 0.5f * __fmaf_rn(q.fnp[level], low, __fmul_rn(q.fnm[level], high));
}

extern "C" __global__ __launch_bounds__(512)
void mix_scalars(WRF_SMAG_GRID_ARGS, const real* kh, const real* thb,
                 OrderedRows fields, int count, int base3d,
                 int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y) {
    WRF_SMAG_MAKE_GRID;
    int sx=blockDim.x, sy=blockDim.y, sz=blockDim.z;
    int x=threadIdx.x, y=threadIdx.y, z=threadIdx.z;
    int oi=blockIdx.x*(sx-1)+x, oj=blockIdx.y*(sy-1)+y, ok=blockIdx.z*(sz-2)+z-1;
    int i=min(max(oi,1),nx-1), j=min(max(oj,1),ny-1), k=min(max(ok,0),nz-1);
    int xy=nx*ny, col=j*nx+i, idx=k*xy+col;
    int tile=sx*sy, t=z*tile+y*sx+x;
    bool output=x<sx-1 && y<sy-1 && z>0 && z<sz-1 && oi<nx && oj<ny && ok<nz;
    bool rim=oi==0 || oj==0 || oi==nx-1 || oj==ny-1;

    // All fields see the same K, density and terrain. wrf_rdzw is an
    // inverse, but taking both reciprocals is visible in the final word.
    real rho=wrf_rho(q,k,j,i);
    real cx=-msfu[j*(nx+1)+i]*((0.5f*(kh[idx-1]+kh[idx]))*0.5f*(wrf_rho(q,k,j,i-1)+rho));
    real cy=-msfv[col]*((0.5f*(kh[idx-nx]+kh[idx]))*0.5f*(wrf_rho(q,k,j-1,i)+rho));
    real zx=wrf_zx(q,k,j,i), ax=wrf_zx(q,k+1,j,i);
    real zy=wrf_zy(q,k,j,i), ay=wrf_zy(q,k+1,j,i);
    real hx=0.5f*(zx+ax), hy=0.5f*(zy+ay);
    real rz=wrf_rdzw(q,k,j,i);
    real rx=2.f/(1.f/rz + 1.f/wrf_rdzw(q,k,j,i-1));
    real ry=2.f/(1.f/rz + 1.f/wrf_rdzw(q,k,j-1,i));
    real m=msft[col];
    real mx=m*(0.25f*(zx+wrf_zx(q,k,j,i+1)+ax+wrf_zx(q,k+1,j,i+1)));
    real my=m*(0.25f*(zy+wrf_zy(q,k,j+1,i)+ay+wrf_zy(q,k+1,j+1,i)));
    real scale=__fdiv_rn(G, dnw[k]*rz);
    __shared__ real fx[512],fy[512];
    for(int n=0;n<count;n++) {
        MassField f{fields.src[n],thb,xy,n==0,base3d};
        real a=f.get(k,col);
        real dxw=__fmaf_rn(0.5f,scalar_pair(q,f,k+1,col,col-1),
                           __fmul_rn(-0.5f,scalar_pair(q,f,k,col,col-1)));
        real dyw=__fmaf_rn(0.5f,scalar_pair(q,f,k+1,col,col-nx),
                           __fmul_rn(-0.5f,scalar_pair(q,f,k,col,col-nx)));
        fx[t]=cx*__fmaf_rn(-rx,hx*dxw,__fmul_rn(rdx,a-f.get(k,col-1)));
        fy[t]=cy*__fmaf_rn(-ry,hy*dyw,__fmul_rn(rdy,a-f.get(k,col-nx)));
        __syncthreads();
        if(output) {
            real result=0.f;
            if(!rim) {
                real div=__fmaf_rn(m*rdy,fy[t+sx]-fy[t],__fmul_rn(m*rdx,fx[t+1]-fx[t]));
                real vx=mx*(scalar_flux_avg(q,fx,k+1,t+tile,1,tile)-scalar_flux_avg(q,fx,k,t,1,tile));
                real vy=my*(scalar_flux_avg(q,fy,k+1,t+tile,sx,tile)-scalar_flux_avg(q,fy,k,t,sx,tile));
                real d=__fmaf_rn(-rz,vx,div)-__fmul_rn(rz,vy);
                result=__fmaf_rn(scale,d,0.f);
            }
            fields.dst[n][ok*xy+oj*nx+oi]=result;
        }
        __syncthreads();
    }
}
