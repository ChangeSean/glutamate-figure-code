// Product-specific exact first-order parameter backward of data+diffusion loss.
// Tape slots: p,Dp, five derivatives ofp, five derivatives ofDp.
typedef SCALAR real;

extern "C" __global__ void make_tape(
 const real* w,const real* b,const real* a,const real* ell,const real* draw,
 const real* xs,const real* ys,const real* ts,const real* pt,real* tape,
 int R,int NX,int NY,int NT,int NP) {
 int index=blockIdx.x*blockDim.x+threadIdx.x;
 int rows=NX+NY+NT+NP;if(index>=rows*R)return;
 int row=index/R,j=index%R,axis,order;real raw;
 if(row<NX){axis=0;order=2;raw=xs[row];}
 else if(row<NX+NY){axis=1;order=2;raw=ys[row-NX];}
 else if(row<NX+NY+NT){axis=2;order=0;raw=ts[row-NX-NY];}
 else{axis=2;order=1;raw=pt[row-NX-NY-NT];}
 real scale=axis<2?real(4):real(1),s=axis<2?(raw-real(.5))*scale:raw;
 int k=j*3+axis;real ww=w[k],aa=a[k],bb=ell[k],dd=draw[k];
 real absolute=dd<0?-dd:dd,d=absolute<real(.05)?real(.05):absolute;
 real sign=absolute>=real(.05)?(dd<0?real(-1):real(1)):real(0);
 real z=s*ww+b[k],z2=z*z,d2=d*d,Q=z2+d2,Q2=Q*Q,Q3=Q2*Q,Q4=Q3*Q;
 real N0=aa*z+bb,N1=aa*d2-aa*z2-real(2)*bb*z;
 real N2=aa*z*z2-real(3)*aa*d2*z+real(3)*bb*z2-bb*d2;
 real p=N0/Q,p1=N1/Q2,p2=real(2)*N2/Q3;
 real p3=-real(6)*(aa*d2*d2-real(6)*aa*d2*z2-real(4)*bb*d2*z+aa*z2*z2+real(4)*bb*z*z2)/Q4;
 real pa=z/Q,pb=real(1)/Q,pd=-real(2)*d*N0/Q2;
 real p1a=(d2-z2)/Q2,p1b=-real(2)*z/Q2;
 real p1d=real(2)*aa*d/Q2-real(4)*d*N1/Q3;
 real p2a=real(2)*(z*z2-real(3)*d2*z)/Q3;
 real p2b=real(2)*(real(3)*z2-d2)/Q3;
 real p2d=(-real(12)*aa*d*z-real(4)*bb*d)/Q3-real(12)*d*N2/Q4;
 real dval=0,dw=0,db=0,da=0,dl=0,ddd=0;
 if(order==2){real f=ww*ww*scale*scale;dval=p2*f;dw=s*p3*f+real(2)*ww*scale*scale*p2;db=p3*f;da=p2a*f;dl=p2b*f;ddd=p2d*f*sign;}
 if(order==1){dval=p1*ww;dw=s*p2*ww+p1;db=p2*ww;da=p1a*ww;dl=p1b*ww;ddd=p1d*ww*sign;}
 real out[12]={p,dval,s*p1,p1,pa,pb,pd*sign,dw,db,da,dl,ddd};
 for(int slot=0;slot<12;slot++)tape[(row*12+slot)*R+j]=out[slot];
}

__device__ real at(const real* tape,int row,int slot,int j,int R){return tape[(row*12+slot)*R+j];}

extern "C" __global__ void point_values(
 const real* tape,const real* beta,const real* bias,
 const long long* pixels,const long long* frames,const long long* pde,
 const long long* xmap,const long long* ymap,const real* target,
 real* data_sq,real* pde_sq,real* data_g,real* pde_g,
 int R,int NX,int NY,int NT,int ND,int NP,int N,int target_st,int target_sn,real diffusion) {
 int point=blockIdx.x,tid=threadIdx.x;bool isdata=point<ND;
 int k=isdata?point:point-ND;long long pixel=isdata?pixels[k]:pde[k];
 int rx=(int)xmap[pixel],ry=NX+(int)ymap[pixel];
 int rt=NX+NY+(isdata?(int)frames[k]:NT+k);real value=0;
 for(int j=tid;j<R;j+=blockDim.x){
  real x=at(tape,rx,0,j,R),y=at(tape,ry,0,j,R),t=at(tape,rt,0,j,R);
  if(isdata)value+=beta[j]*x*y*t;
  else{real xd=at(tape,rx,1,j,R),yd=at(tape,ry,1,j,R),td=at(tape,rt,1,j,R);value+=beta[j]*(x*y*td-diffusion*(xd*y+x*yd)*t);}
 }
 __shared__ real shared[256];shared[tid]=value;__syncthreads();
 for(int stride=128;stride>0;stride>>=1){if(tid<stride)shared[tid]+=shared[tid+stride];__syncthreads();}
 if(tid==0){
  real r=shared[0];
  if(isdata){r+=bias[0];r-=target[frames[k]*target_st+pixel*target_sn];data_sq[k]=r*r;data_g[k]=real(2)*r/real(ND);}
  else{pde_sq[k]=r*r;pde_g[k]=real(2)*r/real(NP);}
 }
}

extern "C" __global__ void parameter_partials(
 const real* tape,const real* beta,const real* data_g,const real* pde_g,
 const real* gd,const real* gp,const long long* pixels,const long long* frames,const long long* pde,
 const long long* xmap,const long long* ymap,real* partial,real* biaspartial,
 int R,int NX,int NY,int NT,int ND,int NP,real diffusion) {
 int tx=threadIdx.x,ty=threadIdx.y,j=blockIdx.x*32+tx,tile=blockIdx.y;
 int lo=tile*128,hi=lo+128;if(hi>ND+NP)hi=ND+NP;
 real accum[16];for(int i=0;i<16;i++)accum[i]=0;real bias=0;
 if(j<R){
  for(int point=lo+ty;point<hi;point+=4){
   bool isdata=point<ND;int k=isdata?point:point-ND;
   long long pixel=isdata?pixels[k]:pde[k];int rx=(int)xmap[pixel],ry=NX+(int)ymap[pixel],rt=NX+NY+(isdata?(int)frames[k]:NT+k);
   real x=at(tape,rx,0,j,R),y=at(tape,ry,0,j,R),t=at(tape,rt,0,j,R);
   real gx,gxd=0,gy,gyd=0,gt,gtd=0,gb;
   real coeff=isdata?data_g[k]*gd[0]:pde_g[k]*gp[0],weight=coeff*beta[j];
   if(isdata){gx=weight*y*t;gy=weight*x*t;gt=weight*x*y;gb=coeff*x*y*t;if(j==0)bias+=coeff;}
   else{
    real xd=at(tape,rx,1,j,R),yd=at(tape,ry,1,j,R),td=at(tape,rt,1,j,R);
    gx=weight*(y*td-diffusion*yd*t);gxd=-weight*diffusion*y*t;
    gy=weight*(x*td-diffusion*xd*t);gyd=-weight*diffusion*x*t;
    gt=-weight*diffusion*(xd*y+x*yd);gtd=weight*x*y;
    gb=coeff*(x*y*td-diffusion*(xd*y+x*yd)*t);
   }
   for(int p=0;p<5;p++){
    accum[3*p]+=gx*at(tape,rx,2+p,j,R)+gxd*at(tape,rx,7+p,j,R);
    accum[3*p+1]+=gy*at(tape,ry,2+p,j,R)+gyd*at(tape,ry,7+p,j,R);
    accum[3*p+2]+=gt*at(tape,rt,2+p,j,R)+gtd*at(tape,rt,7+p,j,R);
   }
   accum[15]+=gb;
  }
 }
 __shared__ real shared[16*4*32];__shared__ real sbias[4];
 for(int p=0;p<16;p++)shared[(p*4+ty)*32+tx]=accum[p];
 if(tx==0)sbias[ty]=bias;__syncthreads();
 if(ty==0&&j<R){for(int p=0;p<16;p++){real s=0;for(int a=0;a<4;a++)s+=shared[(p*4+a)*32+tx];partial[(tile*16+p)*R+j]=s;}}
 if(blockIdx.x==0&&tx==0&&ty==0){real s=0;for(int a=0;a<4;a++)s+=sbias[a];biaspartial[tile]=s;}
}

extern "C" __global__ void reduce_parameters(
 const real* partial,const real* biaspartial,
 real* gw,real* gb,real* ga,real* gl,real* gd,real* gbet,real* gbet0,
 int R,int tiles) {
 int index=blockIdx.x*blockDim.x+threadIdx.x;if(index>=16*R+1)return;
 if(index==16*R){real s=0;for(int tile=0;tile<tiles;tile++)s+=biaspartial[tile];gbet0[0]=s;return;}
 int group,local,j,component;
 if(index<15*R){group=index/(3*R);local=index%(3*R);j=local/3;component=group*3+local%3;}
 else{group=5;local=index-15*R;j=local;component=15;}
 real s=0;for(int tile=0;tile<tiles;tile++)s+=partial[(tile*16+component)*R+j];
 if(group==0)gw[local]=s;if(group==1)gb[local]=s;if(group==2)ga[local]=s;
 if(group==3)gl[local]=s;if(group==4)gd[local]=s;if(group==5)gbet[local]=s;
}
