"""Tangent vectors at the Klein points, and the twisted rotation algebra.

For g in S_N and x : {1..N} -> C constant on the cycles of g, with x = 0 on the fixed points,
d = X(1 - P_g) is the matrix of a derivation of C(S_N^+) between the counit and the character
of g, and its action on (C^N)^{(x)p} is
    D = sum_t 1^{(x)(t-1)} (x) d (x) P_g^{(x)(p-t)}.
Here (P_g)_{ij} = delta_{j,g(i)}. We check:
  1. the leg flip formula s_t J s_t - J = Q^{(x)(t-1)} (x) Omega (x) 1 for the string operator J;
  2. for N = 4 and the 3 double transpositions g_1, g_2, g_3, with x = +-1/2 on their cycles:
     {D_i, D_j} = D_k, P_i D_i = D_i P_i, P_j D_i = -D_i P_j, and X_i = D_i P_{i+1}
     satisfy [X_1, X_2] = X_3, [X_2, X_3] = X_1, [X_3, X_1] = X_2;
  3. the Casimir D_1^2 + D_2^2 + D_3^2 has eigenvalues k(k+1), with multiplicities
     (2k+1) m_k(p), where m_k(p) is the multiplicity of r_k in u^{(x)p};
  4. the eigenvalues of D_3 are distributed as the coefficients of (z + 2 + 1/z)^p, and the
     common kernel of D_1, D_2, D_3 has dimension Catalan(p);
  5. for N = 5, the sum over the 4-point subsets of these Casimirs is not a scalar on r_2;
  6. for N = 6, 7 and tau_1 = (ab)(cd)c, tau_2 = (ac)(bd)c^{-1}, with c a permutation of the
     remaining points without fixed points: {D_1, D_2} = D_3, the tangent vector at (ad)(bc).
"""
import numpy as np
from math import comb


def perm(N, cycles):
    g = list(range(N))
    for c in cycles:
        for k in range(len(c)):
            g[c[k]] = c[(k + 1) % len(c)]
    return g


def tangent(N, p, g, x):
    d = np.zeros((N, N))
    P = np.zeros((N, N))
    for i in range(N):
        P[i, g[i]] = 1
        if g[i] != i:
            d[i, i] += x[i]
            d[i, g[i]] -= x[i]
    D = np.zeros((N ** p, N ** p))
    for t in range(p):
        mats = [np.eye(N)] * t + [d] + [P] * (p - t - 1)
        M = mats[0]
        for A in mats[1:]:
            M = np.kron(M, A)
        D += M
    PP = P
    for _ in range(p - 1):
        PP = np.kron(PP, P)
    return D, PP


def kron(*mats):
    M = mats[0]
    for A in mats[1:]:
        M = np.kron(M, A)
    return M


def flip(N, p, t):
    """the permutation of the legs t, t+1 (0-based) on (C^N)^{(x)p}"""
    I = np.eye(N ** p)
    idx = np.array(np.unravel_index(np.arange(N ** p), [N] * p))
    idx[[t, t + 1]] = idx[[t + 1, t]]
    return I[np.ravel_multi_index(idx, [N] * p)]


def multiplicities(p):
    """m_k(p), from r_k (x) (r_0 + r_1) = r_{k-1} + 2 r_k + r_{k+1} for k >= 1, and r_0 (x) u = r_0 + r_1"""
    m = [1]
    for _ in range(p):
        m = m + [0]
        m = [m[0] + m[1]] + [2 * m[k] + m[k - 1] + (m[k + 1] if k + 1 < len(m) else 0) for k in range(1, len(m))]
    return m


def check_leg_flip(N, p):
    g = perm(N, [(0, 1), (2, 3)] + ([(4, 5)] if N >= 6 else []))
    Q = np.zeros((N, N))
    for j in range(N):
        Q[g[j], j] = 1
    f = np.zeros(N)
    f[0], f[1] = 1, -1
    ff = np.outer(f, f)
    J = sum(kron(*([Q] * t + [ff] + [np.eye(N)] * (p - t - 1))) for t in range(p))
    Om = np.kron(np.eye(N) - Q, ff) - np.kron(ff, np.eye(N) - Q)
    ok = True
    for t in range(p - 1):
        S = flip(N, p, t)
        rhs = kron(*([Q] * t + [Om] + [np.eye(N)] * (p - t - 2)))
        ok &= np.allclose(S @ J @ S - J, rhs)
    return ok


def klein(p):
    N = 4
    pairings = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
    Ds, Ps = [], []
    for P1, P2 in pairings:
        x = np.zeros(N)
        x[list(P1)] = .5
        x[list(P2)] = -.5
        D, P = tangent(N, p, perm(N, [P1, P2]), x)
        Ds.append(D)
        Ps.append(P)
    rel = all(np.allclose(Ds[i] @ Ds[j] + Ds[j] @ Ds[i], Ds[3 - i - j]) for i, j in [(0, 1), (1, 2), (2, 0)])
    rel &= all(np.allclose(Ps[i] @ Ds[i], Ds[i] @ Ps[i]) for i in range(3))
    rel &= all(np.allclose(Ps[j] @ Ds[i], -Ds[i] @ Ps[j]) for i in range(3) for j in range(3) if i != j)
    X = [Ds[i] @ Ps[(i + 1) % 3] for i in range(3)]
    lie = all(np.allclose(X[i] @ X[(i + 1) % 3] - X[(i + 1) % 3] @ X[i], X[(i + 2) % 3]) for i in range(3))
    lie &= all(np.allclose(X[i].T, -X[i]) for i in range(3))
    C = sum(D @ D for D in Ds)
    ev = np.round(np.linalg.eigvalsh(C), 8)
    m = multiplicities(p)
    expected = sorted(sum([[k * (k + 1)] * ((2 * k + 1) * m[k]) for k in range(len(m))], []))
    cas = np.allclose(np.sort(ev), expected)
    w = np.round(np.linalg.eigvalsh(Ds[2])).astype(int)
    poly = np.array([1])
    for _ in range(p):
        poly = np.convolve(poly, [1, 2, 1])
    weights = all((w == k).sum() == poly[k + p] for k in range(-p, p + 1))
    ker = int((np.abs(ev) < 1e-8).sum())
    return rel, lie, cas, weights, ker, comb(2 * p, p) // (p + 1)


def total_casimir(N, p):
    import itertools
    C = 0
    for A in itertools.combinations(range(N), 4):
        a, b, c, d = A
        for P1, P2 in [((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))]:
            x = np.zeros(N)
            x[list(P1)] = .5
            x[list(P2)] = -.5
            D, _ = tangent(N, p, perm(N, [P1, P2]), x)
            C = C + D @ D
    ev = np.round(np.linalg.eigvalsh(C), 6) + 0.0
    vals, cnt = np.unique(ev, return_counts=True)
    return dict(zip([float(v) for v in vals], [int(c) for c in cnt]))


def reduction(N, p):
    a, b, c, d = 0, 1, 2, 3
    rest = list(range(4, N))
    g1 = perm(N, [(a, b), (c, d), tuple(rest)])
    g2 = perm(N, [(a, c), (b, d), tuple(reversed(rest))])
    g3 = perm(N, [(a, d), (b, c)])
    xs = []
    for P1, P2 in [((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))]:
        x = np.zeros(N)
        x[list(P1)] = .5
        x[list(P2)] = -.5
        xs.append(x)
    D1, P1 = tangent(N, p, g1, xs[0])
    D2, P2 = tangent(N, p, g2, xs[1])
    D3, P3 = tangent(N, p, g3, xs[2])
    return (np.allclose(P1 @ P2, P3) and np.allclose(P1 @ D2 @ P1.T, -D2)
            and np.allclose(P2 @ D1 @ P2.T, -D1) and np.allclose(D1 @ D2 + D2 @ D1, D3))


if __name__ == "__main__":
    for N, p in [(4, 3), (5, 3), (6, 3)]:
        print(f"leg flip formula, N={N}, p={p}: {check_leg_flip(N, p)}")
    for p in range(1, 6):
        rel, lie, cas, weights, ker, cat = klein(p)
        print(f"N=4, p={p}: relations {rel}, so_3 relations {lie}, Casimir k(k+1) {cas}, "
              f"weights {weights}, common kernel {ker} = Catalan {cat}: {ker == cat}")
    print(f"N=5, p=2, sum of the Casimirs over the 4-point subsets, eigenvalue: multiplicity {total_casimir(5, 2)}")
    for N, p in [(6, 2), (6, 3), (7, 2), (7, 3)]:
        print(f"anticommutator gives the tangent vector at (ad)(bc), N={N}, p={p}: {reduction(N, p)}")
