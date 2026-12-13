"""Find candidate Gram factors from the channel, starting from zero.

No witness or coefficient file is read. Floating point is used only to select
integers. The separate verify.py checks the two output arrays from scratch.
Run from the directory containing the compiled fast.so and mod.so.
"""
import os,time,ctypes as ct
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ.setdefault('OMP_NUM_THREADS','6')
import numpy as np

from concurrent.futures import ThreadPoolExecutor
pool=ThreadPoolExecutor(max_workers=int(os.environ['OMP_NUM_THREADS']))

def par(f,N=25):
    return list(pool.map(f,range(N)))
import geometry as g
import verify as exact
z=np.exp(2j*np.pi/5)
eta=np.exp(1j*np.pi/3)

def basis():
    # Diagonalize Re(C_x)+Im(C_x)+16*(Re(C_y)+Im(C_y)).
    # The 36 joint characters have distinct eigenvalues for this combination.
    op=[]
    for i in [0,1]:
        _,col,pt=g.axis(i)
        C=np.zeros((819,819),complex)
        np.add.at(C,(np.arange(819)[:,None],col),z**pt)
        C*=np.sqrt(g.mult[:,None]/g.mult[None,:]/125)
        op.append(C.real+C.imag)
    sig=(eta**np.arange(6)).real+(eta**np.arange(6)).imag
    vals=(sig[:,None]+16*sig).flatten()
    d,u=np.linalg.eigh(op[0]+16*op[1])
    tag=np.argmin(abs(d[:,None]-vals),axis=1)
    assert np.max(abs(d-vals[tag]))<1e-8 and len(set(tag))==36
    perm=np.argsort(tag)
    F=u[:,perm]/np.sqrt(g.mult[:,None]); tag=tag[perm]
    a,b=np.indices((5,5))
    c=z**(2*(a*a+a*b+b*b)%5)/np.sqrt(5)
    d,u=np.linalg.eigh(-c.real-c.imag)
    j=np.argmin(abs(d[:,None]-sig),axis=1)
    assert set(j)==set(range(1,6))
    U=np.column_stack([np.zeros(5),u[:,np.argsort(j)]])
    return F,tag,U

def setup(F,code,U,As):
    # Build the two real coordinate systems for the search. m is the orbit size
    # for each of the 25 sectors. Q stores the single-site Bell contractions,
    # tensored in pairs. Sq undoes the change of basis before Cholesky.
    global lut,Q,Z,m,X,Y,H,I,Sq,act
    lut=np.ascontiguousarray(np.cumsum([0]+list(np.bincount(code))),np.int32)
    assert len(lut)==37 and np.max(np.diff(lut))<=32
    Z=[];m=[];Sq=[];H=[];I=[]

    q=[]
    for i,(w,l) in enumerate(g.labels):
        r=np.arange(5)
        # In the real search basis the Dp phases in K and b account for
        # the reversed indices in Appendix B.2. The exact verifier works
        # in the original basis and implements the reversal with -l.
        J=U.T@((z**(l*(r-w)))[:,None]*U[(2*w-r)%5])
        aa=(np.arange(6)-np.arange(6)[:,None])%6
        Dp=1j**((np.arange(6)+1)%2*(l!=0))
        K=J[aa[:,None,:],aa[None,:,:]]*Dp.conj()[:,None,None]*Dp[None,:,None]
        assert abs(K.imag).max()<1e-8
        q.append(K.real)
    Q=np.array(q)
    Q=np.einsum('iabk,jcdl->acbdijkl',Q,Q).reshape(36,36,25,36)
    for k,(w,l) in enumerate(g.sectors):
        mult=(6 if k//5 else 1)*(6 if k%5 else 1)
        m.append(mult)
        c,h,reps,wt=g.full(w,l)
        n=len(reps);E=(c[:,None]==np.arange(n))*z**h[:,None]
        Dp=(1j**(((code//6+1)%2)*(l[0]!=0)+((code%6+1)%2)*(l[1]!=0)))
        b=(F.T@(g.mult[:,None]*E)/wt**.5)*Dp[:,None]
        # conjugation acts by a signed permutation on the columns
        C=b.T@b
        P=np.zeros((n,n),complex)
        for i in range(n):
            j=np.argmax(abs(C[i]))
            if j<i:continue
            if i==j:P[i,i]=np.exp(-.5j*np.angle(C[i,j]))
            else:
                u=np.exp(-1j*np.angle(C[i,j]))
                P[i,i]=1/np.sqrt(2);P[j,i]=u/np.sqrt(2)
                P[i,j]=1j/np.sqrt(2);P[j,j]=-1j*u/np.sqrt(2)
        assert np.max(abs((b@P).imag))<1e-7
        Z.append(np.ascontiguousarray((b@P).real))
        a=P.conj().T@As[k]@P
        assert np.max(abs(a.imag))<1e-7
        Sq.append(P)
        H.append(np.ascontiguousarray(a.real))
        I.append(np.eye(n))
    m=np.array(m)
    Q=np.ascontiguousarray(Q*m[None,None,:,None]**.5/5)
    act=[np.where((code//6!=k//6)&(code%6!=k%6))[0] for k in range(36)]
    X=np.zeros((25,819,819))
    Y=np.zeros((36,819,819))
native=ct.CDLL('./fast.so')
native.xform.restype=None

def xform(k):
    native.xform(k,*(ct.c_void_p(x.ctypes.data) for x in (Q,lut,X,Y)))

def adj(t):
    # The block kernel needs only the lower triangle, as does eigh.
    def f(i):X[i]=Z[i]@t[i]@Z[i].T
    par(f)
    xform(1)
    return [Y[k][np.ix_(ix,ix)] for k,ix in enumerate(act)]

def lift(t):
    for k,ix in enumerate(act):Y[k][np.ix_(ix,ix)]=t[k]
    xform(0)
    def f(i):
        x=X[i]
        y=np.tril(x)+np.tril(x,-1).T
        return Z[i].T@y@Z[i]
    return par(f)

def positive(t):
    # The Hermitian matrix is specified by its lower triangle.
    d,u=np.linalg.eigh(t,UPLO="L")
    q=d>0
    V=u[:,q]*np.sqrt(d[q])
    return V@V.T

def pos(M):
    return list(pool.map(positive,M))

def maxev(M):
    return max(par(lambda i:np.linalg.eigvalsh(M[i])[-1]/m[i]**.5))

def add(x,y,a=1.):
    return [t+a*u for t,u in zip(x,y)]

def scale(x,a):return [t*a for t in x]

def dr(lam=270.49,n=170,alpha=1.83,beta=7):
    # Relaxed Douglas-Rachford in the weighted product space. The variable
    # r is X + L(Y) - B. Each iteration uses just one L and one adjoint.
    B=[(lam*a-h)*mm**.5 for a,h,mm in zip(I,H,m)]
    x=scale(B,0); y=[np.zeros((len(a),)*2) for a in act]
    r=scale(B,-1)
    start=time.time()
    for i in range(n):
        u=scale(r,2/(1+beta))
        s=adj(u)
        p=pos(add(x,u,-1))
        q=pos(add(y,s,-beta))
        h=add(lift(q),B,-1)
        x=[(1-alpha)*a+alpha*(b+.5*c) for a,b,c in zip(x,p,u)]
        y=[(1-alpha)*a+alpha*(b+(.5*beta)*c) for a,b,c in zip(y,q,s)]
        r=add(r,add(p,h),alpha)
        if i<5 or i%10==9:
            val=maxev(h)+lam
            print("Step",i+1,"estimated upper bound",val,"seconds",round(time.time()-start,2),flush=True)

    return q

def operators():
    matrices=[]
    for i in range(25):
        wt=g.full(*g.sectors[i])[-1]**.5
        a=sum(z**j*u.astype(float) for j,u in enumerate(exact.moment(i,exact.COEF)))
        matrices.append(a/(1500*wt[:,None]*wt[None,:]))
    return matrices


def project(F,code,U):
    # Apply the exact character projectors in floating point for choosing the factors.
    # The verifier independently applies these projectors in modular arithmetic.
    for k in [0,1]:
        tags=code//6 if k==0 else code%6
        ref,src,ph=g.axis(k)
        C=np.zeros((819,819),complex)
        np.add.at(C,(np.arange(819)[:,None],src),z**ph)
        C/=np.sqrt(125.)
        M=F-F[ref]*((-1.)**tags)
        F=(M+2*((C@M)*eta**(-tags)).real)/6
    i,j=np.indices((5,5))
    C=z**(2*(i*i+i*j+j*j)%5)/np.sqrt(5.)
    tags=np.arange(6)
    M=U-U[(-np.arange(5))%5]*((-1.)**tags)
    U=(M-2*((C@M)*eta**(-tags)).real)/6
    return F,U


def export(F,code,U,As,grams):
    # Quantize the candidate, then choose slack factors for the quantized version.
    A=np.rint(2**32*F).astype(np.int64)
    B=np.rint(2**32*U).astype(np.int64)
    arr={'A':A,'codes':code.astype(np.int32),'U':B[:,1:]}
    f,u=project(A/2**32,code,B/2**32)
    setup(f,code,u,As)
    terms=[]
    for k,y in enumerate(grams):
        d,w=np.linalg.eigh(y)
        V=w[:,d>1.e-9]*np.sqrt(d[d>1.e-9]/132)
        G=np.rint(2**20*V).astype(np.int32)
        assert np.max(abs(G))<2**22
        arr['G%d'%k]=G
        v=G/2**20
        terms.append(132*(v@v.T))
    np.savez('witness.npz',**arr)
    mats=lift(terms)
    arr={}
    worst=-1
    for i,(a,mat) in enumerate(zip(As,mats)):
        total=a+Sq[i]@mat@Sq[i].conj().T/np.sqrt(m[i])
        worst=max(worst,np.linalg.eigvalsh(total)[-1])
        w=np.sqrt(g.full(*g.sectors[i])[-1])
        pos=(exact.TARGET/10000*np.eye(len(w))-total)*w[:,None]*w[None,:]
        L=np.linalg.cholesky((pos+pos.conj().T)*.5)
        h=np.rint(L.imag*2**40/z.imag).astype(np.int64)
        j=np.rint(L.real*2**40-z.real*h).astype(np.int64)
        arr['L%d'%i]=np.array([j,h])
    print("Estimated largest eigenvalue after rounding",worst,flush=True)
    np.savez('square.npz',**arr)
if __name__=='__main__':
    print("Building character bases and moment operators from the channel.",flush=True)
    F,code,U=basis()
    As=operators()
    setup(F,code,U,As)
    sol=dr()
    export(F,code,U,As,sol)
