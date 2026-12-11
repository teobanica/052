"""Universal models of finite quantum permutation groups (Section 5).

A finite G in S_N^+ enters only through its irreducible representations rho_alpha:
their dimensions d_alpha and their rank matrices E^alpha_ij = rank rho_alpha(u_ij).
The G-balanced representations of dimension K are the sums of a_alpha copies of
rho_alpha with sum_alpha a_alpha E^alpha = K (h(u_ij))_ij.  Each such vector a gives
one component of the model space, the unitary orbit U_K / prod_alpha U_{a_alpha},
of real dimension K^2 - sum_alpha a_alpha^2.

For each example the program computes the rank of the map a -> sum a_alpha E^alpha,
the allowed vectors at the first heights, the component dimensions, a homogeneity
verdict, and whether the uniform average over the components is the regular one.
"""
from fractions import Fraction
from itertools import permutations
import numpy as np


def perm_matrix(s):
    n = len(s)
    P = np.zeros((n, n), dtype=int)
    for i in range(n):
        P[i, s[i]] = 1
    return P


def classical(group, n):
    """Irreducibles of C(G) for a classical G in S_n: the evaluations, of dimension 1."""
    return [(1, perm_matrix(s)) for s in group]


def haar_vector(E_list, dims):
    total = sum(d * d for d in dims)
    return sum(Fraction(d) * E.astype(object) for d, E in zip(dims, E_list)) / total


def solutions(E_list, target):
    """All a >= 0 with sum a_alpha E^alpha = target (integer matrices), by search."""
    n = len(E_list)
    flat = [E.flatten() for E in E_list]
    t = target.flatten()
    out = []

    def rec(i, rem, a):
        if i == n:
            if not rem.any():
                out.append(tuple(a))
            return
        f = flat[i]
        supp = f > 0
        cap = int(min(rem[supp] // f[supp])) if supp.any() else 0
        for x in range(cap, -1, -1):
            r = rem - x * f
            # every remaining positive entry must still be coverable
            if i + 1 < n:
                cover = np.zeros_like(r)
                for g in flat[i + 1:]:
                    cover = cover + g
                if np.any((r > 0) & (cover == 0)):
                    continue
            a.append(x)
            rec(i + 1, r, a)
            a.pop()

    rec(0, t.copy(), [])
    return out


def analyze(name, irreps, heights, d):
    dims = [x[0] for x in irreps]
    E_list = [x[1] for x in irreps]
    order = sum(x * x for x in dims)
    M = np.array([E.flatten() for E in E_list]).T
    rank = np.linalg.matrix_rank(M.astype(float))
    print(f"{name}: |G| = {order}, {len(dims)} irreducibles, rank of E = {rank}"
          + (" (injective)" if rank == len(dims) else " (not injective)"))
    b = haar_vector(E_list, dims)
    for m in heights:
        K = m * d
        target = (b * K)
        if any(x.denominator != 1 for x in target.flatten()):
            print(f"  m={m}, K={K}: not admissible")
            continue
        target = np.array([[int(x) for x in row] for row in target])
        sols = solutions(E_list, target)
        if not sols:
            print(f"  m={m}, K={K}: no points")
            continue
        dimset = sorted({K * K - sum(x * x for x in a) for a in sols})
        pairs = {tuple(sorted((dims[i], a[i]) for i in range(len(a)) if a[i] > 0)) for a in sols}
        if len(pairs) == 1:
            verdict = "homogeneous"
        elif len(dimset) > 1:
            verdict = "not homogeneous (dimensions differ)"
        elif all(set(dims) == {1} for _ in [0]) and len({tuple(sorted(x for x in a if x)) for a in sols}) > 1:
            verdict = "not homogeneous (multiplicities differ)"
        else:
            verdict = "undecided by these tests"
        avg = [Fraction(sum(a[i] for a in sols), len(sols)) for i in range(len(dims))]
        stat = all(avg[i] == Fraction(K * dims[i], order) for i in range(len(dims)))
        print(f"  m={m}, K={K}: {len(sols)} components, dimensions {dimset}, {verdict}"
              + (", uniform average regular" if stat else ""))


def s3_dual(blocks):
    """Dual of S_3, orbit blocks given by generators of cyclic subgroups."""
    # irreducibles of S_3: trivial, sign, standard; eigenvalue multiplicities
    # of an element of order 2 or 3 in each of them
    eig = {2: {"triv": [1, 0], "sign": [0, 1], "std": [1, 1]},
           3: {"triv": [1, 0, 0], "sign": [1, 0, 0], "std": [0, 1, 1]}}
    dims = {"triv": 1, "sign": 1, "std": 2}
    N = sum(blocks)
    irreps = []
    for name in ["triv", "sign", "std"]:
        E = np.zeros((N, N), dtype=int)
        off = 0
        for n in blocks:
            mult = eig[n][name]
            for x in range(n):
                for y in range(n):
                    E[off + x, off + y] = mult[(y - x) % n]
            off += n
        irreps.append((dims[name], E))
    return irreps


def even(p):
    return sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p))) % 2 == 0


if __name__ == "__main__":
    S3 = list(permutations(range(3)))
    analyze("S_3 on 3 points", classical(S3, 3), range(1, 7), 3)
    S4 = list(permutations(range(4)))
    analyze("S_4 on 4 points", classical(S4, 4), range(1, 3), 4)
    edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    A4 = [p for p in S4 if even(p)]
    A4e = [tuple(edges.index(tuple(sorted((p[a], p[b])))) for (a, b) in edges) for p in A4]
    analyze("A_4 on 6 edges", classical(A4e, 6), range(1, 5), 6)
    Z3 = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    analyze("Z_3 on 3 points", classical(Z3, 3), range(1, 5), 3)
    analyze("dual of S_3, blocks <(12)>,<(123)>", s3_dual([2, 3]), range(1, 5), 6)
    analyze("dual of S_3, blocks <(12)>,<(23)>", s3_dual([2, 2]), range(1, 7), 2)
