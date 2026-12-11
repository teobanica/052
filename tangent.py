"""Infinitesimal test at a classical point of the universal flat model of S_N^+.

At the Latin square point x0_ij = e_{L(i,j)}, L(i,j) = i+j mod N, first-order deformations
x_ij(t) = e_{L(i,j)} + t y_ij satisfy the linearized row and column orthonormality equations
    Y_ij(L(i,k)) + conj(Y_ik(L(i,j))) = 0,   Y_ij(L(k,j)) + conj(Y_kj(L(i,j))) = 0,
with Y_ij(L(i,j)) = 0 (norm and phase). For such y, the first derivative of the model
    D(y) = d/dt pi_{x(t)}(u^{(x)p}) at t = 0
is a sum over the legs, the derived leg carrying dP = y e* + e y* and the others the classical P0.
If v is fixed by all points of a curve through x0, then D(y)(v (x) eta) = 0 for all eta.
We compute the joint kernel of all D(y), for y in the tangent space, inside the span of the
partition vectors (the S_N-fixed vectors), and compare with Catalan(p).
"""
import numpy as np
from partitions import set_partitions, partition_vector, noncrossing


SQUARES = {
    5: [[0, 1, 2, 3, 4], [1, 0, 3, 4, 2], [2, 3, 4, 0, 1], [3, 4, 1, 2, 0], [4, 2, 0, 1, 3]],
}


def square_with_subsquare(N):
    """first Latin square in lexicographic backtracking with the 2x2 subsquare [[0,1],[1,0]] in the corner."""
    L = [[None] * N for _ in range(N)]
    L[0][0], L[0][1], L[1][0], L[1][1] = 0, 1, 1, 0
    cells = [(i, j) for i in range(N) for j in range(N) if L[i][j] is None]

    def ok(i, j, c):
        return all(L[i][k] != c for k in range(N)) and all(L[k][j] != c for k in range(N))

    def rec(t):
        if t == len(cells):
            return True
        i, j = cells[t]
        for c in range(N):
            if ok(i, j, c):
                L[i][j] = c
                if rec(t + 1):
                    return True
                L[i][j] = None
        return False
    rec(0)
    return L


SQUARES[7] = square_with_subsquare(7)


def latin(N, cyclic=False):
    """a Latin square; for odd N the cyclic square has no 2x2 subsquares, so we use one that has."""
    if cyclic or N not in SQUARES:
        return [[(i + j) % N for j in range(N)] for i in range(N)]
    return SQUARES[N]


def intercalates(L):
    N = len(L)
    return sum(1 for a in range(N) for b in range(a + 1, N) for c in range(N) for d in range(c + 1, N)
               if L[a][c] == L[b][d] and L[a][d] == L[b][c])


def trivial_directions(L, var, n):
    """y_ij = H e_L(i,j) - <H e, e> e for H antihermitian: conjugation of the whole model."""
    N = len(L)
    out = []
    for a in range(N):
        for b in range(N):
            for H in ([np.outer(np.eye(N)[a], np.eye(N)[b]) - np.outer(np.eye(N)[b], np.eye(N)[a])] if a < b else []) + \
                     ([1j * (np.outer(np.eye(N)[a], np.eye(N)[b]) + np.outer(np.eye(N)[b], np.eye(N)[a]))] if a <= b else []):
                w = np.zeros(2 * n)
                for (i, j, c), k in var.items():
                    z = H[c, L[i][j]]
                    w[2 * k], w[2 * k + 1] = z.real, z.imag
                out.append(w)
    return np.array(out)


def tangent_basis(N, cyclic=False):
    L = latin(N, cyclic)
    var = {}
    for i in range(N):
        for j in range(N):
            for c in range(N):
                if c != L[i][j]:
                    var[(i, j, c)] = len(var)
    n = len(var)
    rows = []

    def add(a, b):  # Y_a + conj(Y_b) = 0, real and imaginary parts
        r = np.zeros(2 * n); r[2 * var[a]] += 1; r[2 * var[b]] += 1; rows.append(r)
        r = np.zeros(2 * n); r[2 * var[a] + 1] += 1; r[2 * var[b] + 1] -= 1; rows.append(r)

    for i in range(N):
        for j in range(N):
            for k in range(N):
                if k != j:
                    add((i, j, L[i][k]), (i, k, L[i][j]))   # rows
                if k != i:
                    add((i, j, L[k][j]), (k, j, L[i][j]))   # columns
    A = np.array(rows)
    _, s, Vt = np.linalg.svd(A)
    null = Vt[np.sum(s > 1e-10):]
    triv = trivial_directions(L, var, n)
    Uq, sq, _ = np.linalg.svd(triv.T, full_matrices=False)
    Q = Uq[:, sq > 1e-10]
    rest = null - (null @ Q) @ Q.T
    U, s2, Vt2 = np.linalg.svd(rest.T, full_matrices=False)
    null = U[:, s2 > 1e-8].T          # nontrivial tangent directions
    basis = []
    for w in null:
        y = np.zeros((N, N, N), dtype=complex)
        for (i, j, c), k in var.items():
            y[i, j, c] = w[2 * k] + 1j * w[2 * k + 1]
        basis.append(y)
    return L, basis


def apply_legs(Ps, v, N, p):
    """(P^(1) (x) ... (x) P^(p)) applied to v (x) e_b for all b; P^(s)[i,j] are K x K matrices."""
    K = Ps[0].shape[2]
    T = np.zeros([N] * p + [K, K], dtype=complex)
    T[..., np.arange(K), np.arange(K)] = v.reshape([N] * p)[..., None]
    for leg in reversed(range(p)):
        M = Ps[leg].transpose(0, 2, 1, 3).reshape(N * K, N * K)
        T = np.moveaxis(T, [leg, p], [0, 1])
        sh = T.shape
        T = (M @ T.reshape(N * K, -1)).reshape(sh)
        T = np.moveaxis(T, [0, 1], [leg, p])
    return T.ravel()


def joint_kernel(N, p, cyclic=False):
    L, basis = tangent_basis(N, cyclic)
    E = np.eye(N)
    P0 = np.array([[np.outer(E[L[i][j]], E[L[i][j]]) for j in range(N)] for i in range(N)], dtype=complex)
    parts = [pi for pi in set_partitions(p) if len(pi) <= N]
    vecs = [partition_vector(pi, N, p).astype(complex) for pi in parts]
    G = np.zeros((len(parts), len(parts)), dtype=complex)
    for y in basis:
        dP = np.array([[np.outer(y[i, j], E[L[i][j]]) + np.outer(E[L[i][j]], y[i, j].conj())
                        for j in range(N)] for i in range(N)])
        cols = []
        for v in vecs:
            cols.append(sum(apply_legs([dP if s == t else P0 for s in range(p)], v, N, p) for t in range(p)))
        A = np.array(cols).T
        G += A.conj().T @ A
    ev = np.linalg.eigvalsh(G)
    kern = int(np.sum(ev < 1e-8 * max(ev.max(), 1)))
    cat = sum(1 for pi in set_partitions(p) if noncrossing(pi))
    return len(basis), kern, cat, len(parts)


if __name__ == "__main__":
    import sys
    runs = [(4, 6, False), (5, 4, True), (5, 6, False), (6, 4, False)]
    for N, pmax, cyc in runs:
        L = latin(N, cyc)
        print(f"N={N} {'cyclic' if cyc else 'with 2x2 subsquares'}: intercalates {intercalates(L)}, "
              f"nontrivial tangent dim {len(tangent_basis(N, cyc)[1])}", flush=True)
        for p in range(2, pmax + 1):
            dim, kern, cat, tot = joint_kernel(N, p, cyc)
            print(f"   p={p}: joint kernel {kern}, Catalan {cat}, S_N-fixed {tot}", flush=True)
