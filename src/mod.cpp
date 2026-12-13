// All matrix operations here use integers. Prime p < 2^26.
// A dot product has at most 819 terms, each below 2^52 in modulus.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
using I=int32_t; using L=int64_t;
constexpr int D=819, N=195;
static inline I red(L x,I p){I y=x%p;return y<0?y+p:y;}

// Integer matrix product. p=0 is reserved for a Gram factor with entries of magnitude below 2^22.
template<class T> static void product(int m,int n,int h,const I* a,const I* b,T* c,I p){
    for(int y=0;y<n;y+=64){
        int width=std::min(n-y,64);
        std::vector<I> panel(64*h);
        for(int k=0;k<h;k++)std::copy_n(b+k*n+y,width,panel.data()+64*k);
        for(int i=0;i<m;i++){
            L acc[64]={};
            for(int k=0;k<h;k++){
                L f=a[i*h+k];const I* x=panel.data()+64*k;
                #pragma omp simd
                for(int j=0;j<64;j++)acc[j]+=f*x[j];
            }
            for(int j=0;j<width;j++)c[i*n+y+j]=p?red(acc[j],p):acc[j];
        }
    }
}
extern "C" void gram(int n,int h,const I* a,const I* b,L* c){
    product(n,n,h,a,b,c,0);
}
// Project one coordinate by (I+lambda^{-1}C+lambda C^*)(I+lambda^{-3}C^3).
// The second factor has already been absorbed into the input 'a'.
extern "C" void axis(int p,const I* a,const I* cols,const I* phase,const I* weights,const I* tags,I* out){
    #pragma omp parallel for schedule(static)
    for(int i=0;i<D;i++){
        L sum[5][D]={};
        for(int r=0;r<125;r++){
            const I *x=a+cols[i*125+r]*D;
            L *y=sum[phase[i*125+r]];
            #pragma omp simd
            for(int j=0;j<D;j++)y[j]+=x[j];
        }
        for(int j=0;j<D;j++){
            L z=25LL*a[i*D+j];
            for(int r=0;r<5;r++)z+=(sum[r][j]%p)*weights[5*tags[j]+r];
            out[i*D+j]=red(z,p);
        }
    }
}
// Produce one evaluation of all 25 matrices of the transposed witness.
// K[component sector][character of left][character of right][signed total].
extern "C" void contract(int p,const I* F,const I* code,const L* gramdata,const I* K,
                         const I* inc,const I* size,const I* roots,I* out){
    std::vector<I> Y(D*D*36);
    #pragma omp parallel for schedule(static)
    for(int i=0;i<D*D*36;i++)Y[i]=red(gramdata[i],p);
    #pragma omp parallel for schedule(dynamic)
    for(int q=0;q<25;q++){
        std::vector<I> kernel(36*36*36);
        for(int i=0;i<36;i++)for(int j=0;j<36;j++){
            const I* a=K+((q/5*6+i/6)*6+j/6)*6;
            const I* b=K+((q%5*6+i%6)*6+j%6)*6;
            for(int k=0;k<36;k++)kernel[(i*36+j)*36+k]=L(a[k/6])*b[k%6]%p;
        }
        std::vector<I> H(D*D);
        for(int i=0;i<D;i++)for(int j=0;j<D;j++){
            const I* f=&kernel[(code[i]*36+code[j])*36];
            const I* g=&Y[(i*D+j)*36];L y=0;
            #pragma omp simd reduction(+:y)
            for(int k=0;k<36;k++)y+=L(f[k])*g[k];
            H[i*D+j]=y%p;
        }
        // F is real in the cyclotomic field. The incidence phases are conjugated on the left.
        std::vector<I> Z(D*N), Zstar(N*D), B(D*N);
        const I *dest=inc+q*2*D,*ph=dest+D;
        int n=q?190:195;
        for(int i=0;i<D;i++)if(dest[i]<n){
            L u=L(size[i])*roots[ph[i]]%p,v=L(size[i])*roots[(5-ph[i])%5]%p;
            for(int j=0;j<D;j++){
                Z[j*N+dest[i]]=(Z[j*N+dest[i]]+u*F[i*D+j])%p;
                Zstar[dest[i]*D+j]=(Zstar[dest[i]*D+j]+v*F[i*D+j])%p;
            }
        }
        product(D,N,D,H.data(),Z.data(),B.data(),p);
        product(N,N,D,Zstar.data(),B.data(),out+q*N*N,p);
    }
}
// Product over the integer group ring of fifth roots. Supplied R,M obey
// 125 and 120*sum(abs(N)) row bounds, and n<=195.
extern "C" void cyc(int n,const L* R,const L* M,L* out){
    int d=n*n;
    std::vector<L> T(5*d,0);
    for(int a=0;a<5;a++)for(int b=0;b<5;b++)for(int i=0;i<n;i++)
        for(int k=0;k<n;k++){
            L m=M[a*d+i*n+k];
            if(!m)continue;
            L* z=T.data()+(a+b)%5*d+i*n;
            const L* r=R+b*d+k*n;
            #pragma omp simd
            for(int j=0;j<n;j++)z[j]+=m*r[j];
        }
    for(int a=0;a<5;a++)for(int b=0;b<5;b++)for(int i=0;i<n;i++)
        for(int k=0;k<n;k++){
            L r=R[a*d+k*n+i];
            if(!r)continue;
            L* z=out+(b+5-a)%5*d+i*n;
            const L* t=T.data()+b*d+k*n;
            #pragma omp simd
            for(int j=0;j<n;j++)z[j]+=r*t[j];
        }
}
// Evaluate the Gram L(z)L(z^{-1})^T for each of the 25 blocks.
extern "C" void last(int p,const L* L0,const L* L1,int z,int invz,I* out){
    #pragma omp parallel for schedule(static)
    for(int t=0;t<25;t++){
        const int base=t*N*N;
        std::vector<I> a(N*N),b(N*N);
        for(int i=0;i<N;i++)for(int j=0;j<N;j++){
            L x=red(L0[base+i*N+j],p),y=red(L1[base+i*N+j],p);
            a[i*N+j]=(x+y*z)%p;
            b[j*N+i]=(x+y*invz)%p;
        }
        product(N,N,N,a.data(),b.data(),out+base,p);
    }
}
