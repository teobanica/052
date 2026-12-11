"""Exact arithmetic checks for rational flat points. Uses the Python standard library.
For N >= 5, rational_point(N) returns (two lines, remaining permutations).
Labels 0,1 stand for a,b. Each line projector has denominator 2.
The matrix at i,j is its indicated 2x2 corner, with the diagonals of the
remaining permutation characters appended. For N=4 use pauli() instead.
"""
from collections import deque
from itertools import product

def match(edges):
    n = len(edges)
    owner = [-1]*n
    def assign(i, used):
        for j in sorted(edges[i]):
            if j in used:
                continue
            used.add(j)
            if owner[j] == -1 or assign(owner[j], used):
                owner[j] = i
                return True
        return False
    for i in range(n):
        assert assign(i, set())
    p = [owner.index(i) for i in range(n)]
    for i,j in enumerate(p):
        edges[i].remove(j)
    return p

def rational_point(n):
    assert n >= 5
    x = list(range(2,n))
    s = [0,1]+x[1:]+x[:1]
    t = [1,0]+s[2:]
    g = [n-1,2,0,1]+list(range(3,n-1))
    assert sorted(g) == list(range(n))
    free = [set(range(n))-{i,t[i]} for i in range(n)]
    for i,j in enumerate(g):
        free[i].remove(j)
    chars = [g]+[match(free) for _ in range(n-3)]
    assert all(len(e)==0 for e in free)
    # The two labels in each row correspond to rank-one projections
    # on the following orthogonal integer vectors of equal norm.
    lines = [{i:(1,1), t[i]:(1,-1)} if i < 2 else
             {i:(1,0), t[i]:(0,1)} for i in range(n)]
    for i in range(n):
        assert sorted([*lines[i]]+[p[i] for p in chars]) == list(range(n))
        assert all(sorted(p)==list(range(n)) for p in chars)
        for u,v in [list(lines[i].values()), [d[i] for d in lines if i in d]]:
            assert u[0]*v[0]+u[1]*v[1] == 0
            assert u[0]**2+u[1]**2 in (1,2)
    # Orbit of the transposition (0,1) under g and s, checked as a graph.
    seen = {(0,1)}
    q = deque(seen)
    while q:
        i,j = q.popleft()
        for p in (g,s):
            e = tuple(sorted((p[i],p[j])))
            if e not in seen:
                seen.add(e)
                q.append(e)
    reached = {0}
    for _ in range(n):
        for i,j in seen:
            if i in reached or j in reached:
                reached.update([i,j])
    assert len(reached) == n
    return lines,chars

def mul(a,b):
    w,x,y,z = a
    r,s,t,u = b
    return (w*r-x*s-y*t-z*u,w*s+x*r+y*u-z*t,
            w*t+y*r+z*s-x*u,w*u+z*r+x*t-y*s)

def pauli():
    """Numerators for the 16 four-dimensional line projectors, denominator 30."""
    basis = [tuple(int(i==j) for i in range(4)) for j in range(4)]
    x = (1,2,3,4)
    grid = [[mul(mul(a,x),b) for b in basis] for a in basis]  # star changes only sign
    for row in grid+list(zip(*grid)):
        for i,j in product(range(4), repeat=2):
            assert sum(a*b for a,b in zip(row[i],row[j])) == 30*(i==j)
    return [[[[a*b for b in v] for a in v] for v in row] for row in grid]

if __name__ == '__main__':
    pauli()
    print("N=4: 16 Pauli lines, row and column Gram matrices 30 I")
    for n in range(5,51):
        _,chars = rational_point(n)
        if n <= 8:
            print(f"N={n}: character permutations (zero based) {chars}")
    print("N=5..50: all ranks, orthogonality, completions and generation graphs verified")

