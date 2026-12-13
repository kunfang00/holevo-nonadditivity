"""Small position orbits and integer phase tables. No numerical linear algebra."""
from math import isqrt
from functools import lru_cache
import numpy as np

if not __debug__:
    raise ValueError("Assertions required")
V = np.indices((5,5), dtype=np.int32).reshape(2,-1).T
labels = [(0,0),(1,0),(0,2),(0,1),(2,0)]
sectors = [((a,b),(i,j)) for a,i in labels for b,j in labels]
# The involution (a,b) -> (g,h)=(a/b,1/b) permutes the six flags.
flags = [(int(g),int(h)) for g,h in V if (g*g-2*h*h)%5==2]
# The 125 centered quadruples in H_0.
H0 = np.indices((5,5,5), dtype=np.int32).reshape(3,-1).T
H0 = np.column_stack([H0,-H0.sum(1)%5]).astype(np.int32)
X,Y = np.repeat(H0,125,axis=0),np.tile(H0,(125,1))
# An ordered array of four sites is sorted using the packed position 5*x+y.
key = np.sort(5*X+Y,axis=1) @ np.array([25**3,625,25,1])
_,rep,idx,mult = np.unique(key,return_index=True,return_inverse=True,return_counts=True)
N_ORBITS=len(rep)
assert N_ORBITS==819
idx=idx.ravel().astype(np.int32)
def enc(x):
    return x[...,:3]@np.array([25,5,1],dtype=np.int32)
def num(x,y):
    return 125*enc(x)+enc(y)
def axis(k):
    x,y=(X[rep],Y[rep])[::1-2*k]
    u,v=enc(x),enc(y)
    def f(w):
        return 125*w+v if k==0 else 125*v+w
    parity=idx[f(enc(-x%5))]
    cols=idx[f(np.arange(125)[:,None])].T
    phase=((x*x).sum(1)[:,None]+x@H0.T+(H0*H0).sum(1)[None,:])%5
    return [np.ascontiguousarray(a,np.int32) for a in (parity,cols,phase)]

@lru_cache(None)
def full(w,l):
    """Choose the least orbit reachable by changing the distinguished site.
    The four earlier sites have center zero and the last is -w."""
    a=np.column_stack((X[rep],np.full(N_ORBITS,-w[0]%5,dtype=np.int32)))
    b=np.column_stack((Y[rep],np.full(N_ORBITS,-w[1]%5,dtype=np.int32)))
    i=[];c=[]
    for j in range(5):
        # New center equals w + the new last site.
        u=(a[:,j]+w[0])%5
        v=(b[:,j]+w[1])%5
        x=(np.delete(a,j,1)-u[:,None])%5
        y=(np.delete(b,j,1)-v[:,None])%5
        i.append(idx[num(x,y)])
        c.append((l[0]*u+l[1]*v)%5)
    i,c=np.array(i),np.array(c)
    low=i.min(0)
    p=c[i.argmin(0),np.arange(N_ORBITS)]
    bad=np.unique(low[((i==low)&(c!=p)).any(0)])
    live=~np.isin(low,bad)
    reps=np.unique(low[live]); n=len(reps)
    target=np.where(live,np.searchsorted(reps,low),n)
    assert n==(195 if w==l==(0,0) else 190)
    # All five ways of changing the distinguished site obey the same phase law.
    assert np.all(target[i]==target)
    assert np.all(((p-c-p[i])%5==0)|~live)
    assert np.all((target[reps]==np.arange(n))&(p[reps]==0))
    size=np.bincount(target[idx],minlength=n+1)[:n]
    return target.astype(np.int32),p.astype(np.int32),reps,size

def incidence():
    # <orbit_o | sector_j> in the unnormalized coordinate functions, by row.
    return np.array([[*full(w,l)[:2]] for w,l in sectors],dtype=np.int32)

cycles = ((1,0,2,3,4),(1,2,0,3,4),(1,2,3,0,4),
          (1,0,3,2,4),(1,2,3,4,0),(1,0,3,4,2))
def rot(w,l,g,h):
    """Return the new sector and the five coefficients of B^t in powers of omega."""
    a,b=w; i,j=l
    wp=(a,(3*g*b+h*j)%5)
    lp=(i,(h*b+g*j)%5)
    c,ph,reps,size=full(w,l)
    _,_,newreps,_=full(wp,lp)
    n=len(reps);assert n==len(newreps)
    # Evaluate at each live orbit representative after the rotation.
    z=rep[newreps]
    src=idx[enc(X[z])[:,None]*125+np.arange(125)[None,:]]
    e=((3*g*(H0*H0).sum(1)[None,:]-2*Y[z]@H0.T+g*(Y[z]**2).sum(1)[:,None])
       *pow(2*h,-1,5))%5
    # -e = a*(k.k + 2*y.y) + b*k.y in F_5. ph comes from the source column.
    code=(np.arange(n)[:,None]*n+c[src])*5+(ph[src]-e)%5
    bins=np.bincount(code[c[src]<n],minlength=n*n*5)
    return wp,lp,np.ascontiguousarray(bins.reshape(n,n,5).transpose(2,0,1),np.int64)
@lru_cache(4)
def mapping(w):
    # The permutation of retained positions adds the same displacement to both sites.
    t=np.column_stack(((2*X-Y)%5,np.full(len(X),(w[1]-2*w[0])%5,dtype=np.int32)))
    ret=[]
    for order in cycles:
        delta=t[:,order]-t
        b=delta[:,4]
        m=delta[:,:4]-b[:,None]
        row=num((X+m)%5,(Y+m)%5)
        assert len(np.unique(row))==len(X)
        ret.append((idx[row],b))
    return ret
def perms(w,l,Nvec):
    c,p,reps,_=full(w,l)
    n=len(reps)
    out=np.zeros(n*n*5,np.int64)
    for val,(u,b) in zip(Nvec,mapping(w)):
        k=((l[0]+l[1])*b+p[u]-p[idx])%5
        codes=((c[idx]*n+c[u])*5+k)[(c[u]<n)&(c[idx]<n)]
        out+=val*np.bincount(codes,minlength=n*n*5)
    return np.ascontiguousarray(out.reshape(n,n,5).transpose(2,0,1),np.int64)
