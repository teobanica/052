"""The Klein tangent vector on the top S_N-invariant vectors.

T_p is the space of S_N-invariant vectors of (C^N)^{(x)p} which are killed by the merging of
2 adjacent legs and by the summation over one leg, that is, by all the noncrossing maps to
lower degrees. It is the space of S_N-invariant vectors in the copy of the irreducible
representation r_p of S_N^+ inside u^{(x)p}. The quantum groups S_N and S_4^+ generate S_N^+
precisely when the tangent operator D_1 at (12)(34), with x = 1/2 on {1,2} and -1/2 on {3,4},
is injective on every T_p. We print dim T_p and the eigenvalues of D_1^* D_1 on T_p.
"""
import itertools
import numpy as np
import scipy.sparse as sp
from partitions import set_partitions


def invariants(N, p):
    parts = [pi for pi in set_partitions(p) if len(pi) <= N]
    idx = np.array(list(itertools.product(range(N), repeat=p)))
    cols = []
    for pi in parts:
        ok = np.ones(len(idx), bool)
        for blk in pi:
            for t in blk[1:]:
                ok &= idx[:, t] == idx[:, blk[0]]
        cols.append(ok.astype(float))
    u, s, _ = np.linalg.svd(np.array(cols).T, full_matrices=False)
    return u[:, s > 1e-9 * s.max()], idx


def top(N, p):
    F, idx = invariants(N, p)
    M = N ** p
    blocks = []
    for t in range(p - 1):
        blocks.append(F[idx[:, t] == idx[:, t + 1]])
    w = N ** np.arange(p - 2, -1, -1)
    for t in range(p):
        code = (np.delete(idx, t, axis=1) * w).sum(1)
        S = sp.csr_matrix((np.ones(M), (code, np.arange(M))), shape=(N ** (p - 1), M))
        blocks.append(S @ F)
    A = np.vstack(blocks)
    ev, vec = np.linalg.eigh(A.T @ A)
    return F @ vec[:, ev < 1e-8 * max(ev.max(), 1)]


def tangent_apply(N, p, T):
    g = [1, 0, 3, 2] + list(range(4, N))
    x = np.zeros(N)
    x[[0, 1]], x[[2, 3]] = .5, -.5
    d = np.zeros((N, N))
    P = np.zeros((N, N))
    for i in range(N):
        P[i, g[i]] = 1
        if g[i] != i:
            d[i, i] += x[i]
            d[i, g[i]] -= x[i]
    out = np.zeros_like(T)
    for k in range(T.shape[1]):
        v = T[:, k].reshape([N] * p)
        acc = np.zeros_like(v)
        for t in range(p):
            w = v
            for s, A in enumerate([None] * t + [d] + [P] * (p - t - 1)):
                if A is not None:
                    w = np.moveaxis(np.tensordot(A, w, axes=([1], [s])), 0, s)
            acc += w
        out[:, k] = acc.reshape(-1)
    return out


if __name__ == "__main__":
    for N, p in [(4, 4), (4, 5), (4, 6), (5, 4), (5, 5), (5, 6), (5, 7), (6, 4), (6, 5), (6, 6)]:
        T = top(N, p)
        if T.shape[1] == 0:
            print(f"N={N} p={p}: dim T_p = 0", flush=True)
            continue
        DT = tangent_apply(N, p, T)
        ev = np.linalg.eigvalsh(DT.T @ DT)
        print(f"N={N} p={p}: dim T_p = {T.shape[1]}, eigenvalues of D_1^*D_1 on T_p: "
              + " ".join(f"{e:.4f}" for e in ev), flush=True)
