#include <algorithm>
#include <cmath>
using I=int;
constexpr int n=819;
extern "C" void xform(int forward,const double* Q, const I* lut, double* X, double* Y){
 // Q for each pair of codes is 25x36 real matrix. X[25][n][n], Y[36][n][n].
 #pragma omp parallel for schedule(dynamic)
 for(int a=0;a<36;a++)for(int b=0;b<=a;b++){
   const double* u=Q+(a*36+b)*25*36;
   const int i0=lut[a],i1=lut[a+1],j0=lut[b],j1=lut[b+1];
   double *f=forward?Y:X,*g=forward?X:Y;
   int m=forward?36:25, h=forward?25:36;
   for(int i=i0;i<i1;i++)for(int k=0;k<m;k++){
      double sums[32]={};
      for(int l=0;l<h;l++){
        double w=forward?u[l*36+k]:u[k*36+l];
        if(w==0)continue;
        double *z=g+(l*n+i)*n+j0;
        #pragma omp simd
        for(int j=0;j<j1-j0;j++)sums[j]+=w*z[j];
      }
      double *z=f+(k*n+i)*n+j0;
      std::copy_n(sums,j1-j0,z);
   }
 }
}
