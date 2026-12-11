"""Exact checks for the affine example in Section 4, using integer vectors
and permutations. Prints heights from the theorem, checking the hypotheses
of the small orbit argument rather than detecting Hopf images numerically.
"""
from math import factorial, prod

def times(g, h):
    a,p = g
    b,q = h
    c = list(a)
    for i,j in enumerate(p):
        c[j] += b[i]
    return tuple(c), tuple(p[j] for j in q)

def parts(n, cap):
    if n == 0:
        yield ()
    for j in range(min(cap,n),0,-1):
        for r in parts(n-j,j):
            yield (j,)+r

def check(n):
    one = (0,)*n,tuple(range(n))
    u = (1,)+(0,)*(n-1),tuple(range(1,n))+(0,)
    refl = []
    for k in range(n):
        t = list(range(n))
        j = (k+1)%n
        t[k],t[j] = t[j],t[k]
        a = [0]*n
        if j == 0:
            a[0],a[n-1] = 1,-1
        g = tuple(a),tuple(t)
        assert times(g,g) == one
        # The formal diagonal trace of the monomial representation.
        fixed = [a[i] for i in range(n) if t[i]==i]
        assert fixed == [0]*(n-2)
        refl.append(g)
    power = one
    for k in range(n):
        power = times(u,power)
        assert times(u,refl[k]) == times(refl[(k+1)%n],u)
    assert power == ((1,)*n,one[1])
    small = [m for m in parts(n,n-1) if factorial(n)//prod(factorial(i) for i in m)<2*n-2]
    assert small == [(n-1,1)]
    print(f"n={n}: rotation, traces and orbit bound verified. Heights 1, {n-1}, {factorial(n)//2}")

if __name__ == "__main__":
    for n in range(3,21):
        check(n)

