"""Elementary rational checks. Only the Python standard library is used."""
from fractions import Fraction as Q
from itertools import product
from math import comb,isqrt

if not __debug__:
    raise ValueError("Run Python without -O.")

def compare(rows):
    # Ordinary CRT. The reconstructed integer lies in [0,2^806).
    value,modulus = 0,1
    assert len(rows)==32
    for p,r in rows:
        assert 3*2**24 < p < 2**26 and p%30==1 and 0<=r<p
        assert all(p%i for i in range(2,isqrt(p)+1))
        value+=modulus*((r-value)*pow(modulus,-1,p)%p)
        modulus*=p
    assert modulus>2**816 and 0<=value<2**806
    D=5*2**40*(150**2*2**32)**2*(30*2**32)**4
    print('  floor(weighted trace / D^2) =',value//D**2)
    assert value < 2**30*D**2
    assert 10**10 < 2**34
    print('  PASS   Weighted trace < 2^30 D^2.')

def branches():
    flags=[(a,b) for a,b in product(range(5),repeat=2) if (a*a-2*b*b)%5==2]
    assert len(flags)==6 and all(b for a,b in flags)
    for (a,b),(A,B) in product(flags,repeat=2):
        h=(A-a,b+B,2*(b-B),-a-A)
        assert any(x%5 for x in h) and (h[0]*h[3]-h[1]*h[2])%5==0
        def phase(p,r,e,f):
            def q(s,t,y,j): return s*(y*y+2*j*j)+t*y*j
            return q(a,b,2*r+f,p+e)+q(A,B,p-2*e,r+f)
        for p,r,e,f in product(range(5),repeat=4):
            cross=phase(p,r,e,f)-phase(p,r,0,0)-phase(0,0,e,f)
            assert (cross-p*(h[0]*e+h[1]*f)-r*(h[2]*e+h[3]*f))%5==0
    print('  PASS   All 36 conditional spectra from the mixed terms over F_5.')

def upper(y):
    """An upper bound on ln(y) for 0 < y <= 2."""
    assert isinstance(y, Q) and 0 < y <= 2
    z = (y-1)/(y+1)
    return 2*sum(z**(2*k+1)/(2*k+1) for k in range(6)) + z**12/16

def convolve(p, q):
    r = [0]*(len(p)+len(q)-1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            r[i+j] += a*b
    return r

def value(p, t):
    return sum(a*t**i for i, a in enumerate(p))

def derivative(p):
    return [i*p[i] for i in range(1, len(p))]

def polynomial(n, a):
    """Return P(t) using the binomial expansion of a x_+(t)^j + b x_-(t)^j."""
    b = n-a

    def moment(j):
        return [Q(comb(j, k), n**j)*(a*Q(b, a)**k + b*(-1)**k)
                for k in range(j+1)]

    p, q, r, s = [moment(j) for j in range(2, 6)]
    out = [0]*6
    for scale, terms in [(1014, p), (-1712, q), (1067, r), (742, convolve(p, p)),
                         (330, s), (-1064, convolve(p, q))]:
        for i, c in enumerate(terms):
            out[i] += scale*c
    return out

def check_segment(n, a, signs):
    b = n-a
    p = polynomial(n, a)
    v = derivative(p)
    assert v[0] == 0
    d = convolve([a, b-a, -b], derivative(v))
    d[0] -= 132*b
    assert len(d) == 6 and value(d, 1) == -132*b
    # (1+z)^5 D(z/(1+z)) = sum_i d[i] z^i (1+z)^(5-i)
    co = [sum(d[i]*comb(5-i, j-i) for i in range(j+1)) for j in range(6)]
    assert all(co)
    assert ''.join('+' if c > 0 else '-' for c in co) == signs
    print(f"  PASS   ({n},{a})  {signs}", end="")
    if signs.count("+-") + signs.count("-+") == 1:
        print()
        return

    ell = Q(1, 5)
    c = Q(4223, 10000) if (n, a) == (3, 1) else Q(1, 3)
    assert ell < c < 1 and value(d, ell) < 0 < value(d, c)
    def xp(t): return (a+b*t)/Q(a*n)
    def xm(t): return (1-t)/Q(n)

    def tangent_lower(t):
        lin = value(p, c) + (t-c)*value(v, c) - Q(571, 2)
        return lin - 132*(a*xp(t)*upper(2*xp(c)) + b*xm(t)*upper(2*xm(c)))

    bound = min(tangent_lower(ell), tangent_lower(Q(1)))
    floor = bound*10**6 // 1
    # Reproduce the entire last column of Table 2, including the rounding.
    expected = {(3, 1): 1050, (3, 2): 312964, (4, 1): 4205, (5, 1): 788593}
    assert floor == expected[n, a] and floor > 1000
    print(f"  min tangent >= {floor}/10^6")

def check_endpoints():
    for j in range(1, 6):
        p = Q(1014, j) - Q(970, j**2) + Q(3, j**3) + Q(330, j**4)
        f = p - Q(571, 2) - 132*upper(Q(2, j))
        assert f == 0 if j == 2 else f >= Q(1662, 10**6)
    print("  PASS   Uniform endpoints. Equality only at rank two.")

def check():
    branches()
    rows = {2: ["+++++-"], 3: ["--++--", "--+++-"],
            4: ["+--+--", "+++++-", "+++++-"],
            5: ["+--+--", "++++--", "+++++-", "++++--"]}
    for n in range(2, 6):
        assert len(rows[n]) == n-1
        for a, signs in enumerate(rows[n], 1):
            check_segment(n, a, signs)
    check_endpoints()
    gap = (Q(5, 22) - upper(Q(5, 4)))/upper(Q(2))
    assert gap == Q(7183799712119, 1205913878216433) > Q("0.00595714")
    print("  PASS   Gap bound in bits, conditional on the moment bound.")

if __name__=='__main__':
    check()
