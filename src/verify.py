"""Exact cyclotomic comparison for the six-branch quantum channel.
Only integers are used by the certificate checker."""
import ctypes as ct
import os, time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','6')
from geometry import *
TARGET=2704999  # 10^4 * (541/2 - 10^(-4))

native=ct.CDLL(str(Path("mod.so").resolve()))
def call(f,*args):
    f.restype=None
    for a in args:
        if isinstance(a,np.ndarray):
            assert a.flags.c_contiguous and a.dtype in (np.dtype('int32'),np.dtype('int64'))
        else: assert isinstance(a,int)
    f(*(a.ctypes.data_as(ct.c_void_p) if isinstance(a,np.ndarray) else a for a in args))
def ints(a):
    return np.ascontiguousarray(a,dtype=np.int32)
def primes():
    # Thirty-two primes, each above 2^25.5, with all 30th roots of unity.
    p=(2**26//30)*30+1
    for _ in range(32):
        while any(p%k==0 for k in range(2,isqrt(p)+1)):p-=30
        assert 3*2**24<p<2**26
        for i in range(2,p):
            a=pow(i,(p-1)//30,p)
            if all(pow(a,30//k,p)!=1 for k in (2,3,5)):break
        assert pow(a,30,p)==1 and all(pow(a,30//k,p)!=1 for k in (2,3,5))
        yield p,pow(a,6,p),pow(a,5,p)
        p-=30
def inp():
    with np.load('witness.npz',allow_pickle=False) as w:
        A,U,code=w['A'],w['U'],w['codes']
        assert A.shape==(N_ORBITS,N_ORBITS) and U.shape==(5,5) and code.shape==(N_ORBITS,)
        assert A.dtype==U.dtype==np.int64 and code.dtype==np.int32
        assert 0<=code.min() and code.max()<36
        for mat in (A,U):assert -(2**32)<=mat.min() and mat.max()<=2**32
        # Store group Gramians using zero rows for missing characters.
        H=np.zeros((N_ORBITS,N_ORBITS,36),np.int64)
        for k in range(36):
            q=np.flatnonzero((code//6!=k//6)&(code%6!=k%6))
            G=w['G%d'%k]
            n,r=G.shape
            assert n==len(q) and r<=819 and G.dtype==np.int32
            assert abs(G.astype(np.int64)).max() < 2**22
            h=np.empty((n,n),np.int64)
            call(native.gram,n,r,ints(G),ints(G.T),h)
            H[q[:,None],q[None,:],k]=h
    return A,U,code,H,(axis(0),axis(1)),incidence()
def evalroot(p,z,v,data):
    """Evaluate D V_alpha modulo p at omega -> z and eta -> v for all 25 blocks."""
    A,U,code,H,axes,inc=data
    roots=ints([pow(z,i,p) for i in range(5)])
    e=[pow(v,i,p) for i in range(6)]
    s=(1+2*int(roots[1])+2*int(roots[4]))%p
    assert s*s%p==5 and (v*v-v+1)%p==0
    F=A
    for i,tag in enumerate([code//6,code%6]):
        perm,cols,phase=axes[i]
        # C^3=-parity on the four-site relative spaces.
        M=(F-(1-2*(tag%2))*F[perm])%p
        W=ints([[s*(e[-k]*int(roots[t])+e[k]*int(roots[-t]))%p
                       for t in range(5)] for k in range(6)])
        F=np.empty((N_ORBITS,N_ORBITS),dtype=np.int32)
        call(native.axis,p,ints(M),cols,phase,W,ints(tag),F)
    # Five auxiliary eigenvectors of C_2. The denominator is 30*2^32.
    R=np.zeros((5,6),np.int64)
    for j in range(1,6):
        h=(U[:,j-1]+(-1)**(j+1)*U[(-np.arange(5))%5,j-1])%p
        for i in range(5):
            q=[2*(i*i+i*t+t*t)%5 for t in range(5)]
            R[i,j]=(5*int(h[i])-s*sum((e[-j]*int(roots[u])+e[j]*int(roots[-u]))*int(b)
                              for u,b in zip(q,h)))%p
    # At total k, the auxiliary character is k minus the four-copy character.
    K=np.empty((5,6,6,6),dtype=np.int32)
    r=np.arange(5)
    for i,(w,l) in enumerate(labels):
        # J_{w,-l} implements the reversed indices in the formula for H_alpha.
        J=R.T @ ((roots[(-l*(r-w))%5,None]*R[(2*w-r)%5])%p)%p
        a,b,k=np.indices((6,6,6))
        K[i]=J[(k-a)%6,(k-b)%6]
    out=np.empty((25,195,195),np.int32)
    call(native.contract,p,F,code,H,K,inc,ints(mult),roots,out)
    return out
DF=(6*25)**2*2**32
DU=6*5*2**32
DENOM=5*2**40*DF**2*DU**4  # D in Appendix C.1
def moment(k,coef):
    w,l=sectors[k]
    n=len(full(w,l)[2])
    assert len(coef)==6 and all(type(b)==int for b in coef)
    assert sum(map(abs,coef))*120*125**2*n<2**63
    T=np.zeros((5,n,n),dtype=object)
    for g,h in flags:
        a,b,B=rot(w,l,g,h)
        C=perms(a,b,coef)
        A=np.zeros_like(C)
        call(native.cyc,n,B,C,A)
        T+=A
    return T+T[(-np.arange(5))%5].transpose(0,2,1)

# In geometry.cycles order: p2, p3, p4, p2^2, p5, p2*p3.
COEF=(1014,-1712,1067,742,330,-1064)
def terms():
    # Scale M by 1500 to clear the six flags, Hermitian part and 125.
    M=np.zeros((5,25,195,195),np.int64)
    L0=np.zeros((25,195,195),np.int64)
    L1=np.zeros_like(L0)
    T_alpha=np.zeros_like(L0)
    with np.load('square.npz',allow_pickle=False) as file:
        for k in range(25):
            wt=full(*sectors[k])[-1]
            n=len(wt)
            G=moment(k,COEF)
            assert 1 <= wt.min() and wt.max() <= 120
            if k==0:  # Independent normalization in Appendix A.3
                assert wt[0]==1 and tuple(G[:,0,0])==(265836,0,0,0,0)
            assert np.max(abs(G))<2**46
            M[:,k,:n,:n]=G
            B=file['L%d'%k]
            assert B.shape==(2,n,n) and B.dtype==np.int64
            assert B.min()>=-2**50 and B.max()<=2**50
            L0[k,:n,:n],L1[k,:n,:n]=B
            T_alpha[k,:n,:n]=np.diag(wt)
    return M,L0,L1,T_alpha
assert all(DENOM%h==0 for h in (1500,10000,2**80))
def residue(p,z,v,data,mat):
    """Sum Tr((D R_alpha)^2) over the representatives at one embedding."""
    M_coeff,L0,L1,T_alpha=mat
    DV=evalroot(p,z,v,data)
    scaled_square=np.empty_like(DV)  # 2^80 L_alpha L_alpha^*
    call(native.last,p,L0,L1,z,pow(z,-1,p),scaled_square)
    M1500=0
    for a in M_coeff[::-1]:
        M1500=(M1500*z+a)%p
    # D R_alpha = D [(541/2 - 10^(-4)) T_alpha - M_alpha - 132 V_alpha - L_alpha L_alpha^*].
    DR=T_alpha*((TARGET*(DENOM//10000))%p)-M1500*((DENOM//1500)%p)
    DR=(DR-132*DV.astype(np.int64)-scaled_square.astype(np.int64)*((DENOM//2**80)%p))%p
    # Summing all products directly may overflow, so reduce each row first.
    return int((((DR*DR.swapaxes(1,2)).sum(2))%p).sum())%p

# Weighted trace in the real subfield of Q(zeta_30).
def weighted(p,z,v,data,mat):
    value=0
    for k in range(1,5):
        u=pow(z,k,p)
        x=(u*pow(v,-1,p)+v*pow(u,-1,p))%p
        weight=pow(x*(x+1)*(x+2),16,p)
        value+=weight*residue(p,u,v,data,mat)
    return value%p

def check():
    from elementary import compare
    start=time.monotonic()
    data=inp()
    mat=terms()
    print('Reconstructed the moment operators and integer Gram factors.',flush=True)
    rows=[]
    for n,(p,z,v) in enumerate(primes(),1):
        r=weighted(p,z,v,data,mat)
        rows.append((p,r))
        print('  %2d/32    p = %8d    weighted trace mod p = %8d    (%d s)'%
              (n,p,r,time.monotonic()-start),flush=True)
    compare(rows)
    return rows

if __name__=='__main__':
    check()
