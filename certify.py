"""Exact certification of the string lemma in small cases.

J = sum_t Q^{(x)(t-1)} (x) ff^* (x) 1^{(x)(p-t)},  f = e_a - e_b,  Q e_j = e_{tau(j)},
with tau a fixed point free permutation swapping a and b. On the partition vectors xi_pi,
pi with at most N blocks (a basis of the S_N-invariant tensors), J has integer entries:
  (J xi_pi)_i = sum_t f_{i_t} ( xi_pi(tau^{-1} i_<t, a, i_>t) - xi_pi(tau^{-1} i_<t, b, i_>t) ).
The noncrossing vectors are in the kernel, and they span a space of dimension Catalan(p), so
rank J <= #columns - Catalan(p) over Q. We compute the rank modulo the prime P = 2^31 - 1 of the
submatrix formed by a sample of rows; since rank mod P <= rank over Q, equality with
#columns - Catalan(p) proves that the kernel is exactly the noncrossing span.
"""
import sys
import time
import numpy as np
from partitions import set_partitions, noncrossing

P = 2147483647
rng = np.random.default_rng(2026)


def rank_mod_p(M):
    M = M.copy() % P
    R, C = M.shape
    rank, row = 0, 0
    for j in range(C):
        piv = np.nonzero(M[row:, j])[0]
        if len(piv) == 0:
            continue
        k = row + piv[0]
        M[[row, k]] = M[[k, row]]
        inv = pow(int(M[row, j]), P - 2, P)
        M[row] = (M[row] * inv) % P
        col = M[row + 1:, j].copy()
        nz = np.nonzero(col)[0]
        if len(nz):
            M[row + 1 + nz] = (M[row + 1 + nz] - (col[nz, None] * M[row]) % P) % P
        row += 1
        rank += 1
        if row == R:
            break
    return rank


def centralizer(tau, a, b):
    """permutations g with g tau = tau g and g{a,b} = {a,b} (small brute force over S_N, N <= 7)."""
    from itertools import permutations
    N = len(tau)
    out = []
    for g in permutations(range(N)):
        g = np.array(g)
        if {g[a], g[b]} == {a, b} and np.array_equal(g[tau], tau[g]):
            out.append(g)
    return out


def orbit_rows(N, p, tau, a, b):
    """representatives of the rows i with >= 2 entries in {a,b}, modulo the centralizer;
    (J v)_{g i} = (J v)_i for v S_N-invariant, since g commutes with Q and g f = +-f."""
    allrows = np.array(np.meshgrid(*[np.arange(N)] * p, indexing="ij")).reshape(p, -1).T
    allrows = allrows[np.isin(allrows, [a, b]).sum(1) >= 2]
    weights = N ** np.arange(p - 1, -1, -1)
    codes = None
    for g in centralizer(tau, a, b):
        c = (g[allrows] * weights).sum(1)
        codes = c if codes is None else np.minimum(codes, c)
    codes = np.unique(codes)
    return np.stack([(codes // w) % N for w in weights], axis=1)


class Echelon:
    def __init__(self, C):
        self.rows, self.piv = [], []

    def add(self, M):
        M = M % P
        for B, c in zip(self.rows, self.piv):
            col = M[:, c]
            nz = np.nonzero(col)[0]
            if len(nz):
                M[nz] = (M[nz] - (col[nz, None] * B) % P) % P
        M = M[np.any(M, axis=1)]
        while len(M):
            c = int(np.nonzero(M[0])[0][0])
            inv = pow(int(M[0, c]), P - 2, P)
            B = (M[0] * inv) % P
            self.rows.append(B); self.piv.append(c)
            M = M[1:]
            col = M[:, c]
            nz = np.nonzero(col)[0]
            if len(nz):
                M[nz] = (M[nz] - (col[nz, None] * B) % P) % P
            M = M[np.any(M, axis=1)]
        return len(self.rows)


def sample_rows(N, p, a, b, R):
    X = [x for x in range(N) if x not in (a, b)]
    rows = np.empty((R, p), dtype=np.int64)
    for r in range(R):
        k = rng.integers(2, p + 1)
        pos = rng.choice(p, size=k, replace=False)
        idx = rng.choice(X, size=p)
        idx[pos] = rng.choice([a, b], size=k)
        rows[r] = idx
    return rows


def matrix(N, p, tau, a, b, rows):
    tinv = np.argsort(tau)
    parts = [pi for pi in set_partitions(p) if len(pi) <= N]
    reps = []
    for pi in parts:
        rep = np.empty(p, dtype=np.int64)
        for blk in pi:
            rep[blk] = blk[0]
        reps.append(rep)
    fval = np.where(rows == a, 1, np.where(rows == b, -1, 0))
    cols = np.zeros((rows.shape[0], len(parts)), dtype=np.int64)
    for t in range(p):
        if not fval[:, t].any():
            continue
        base = rows.copy()
        base[:, :t] = tinv[rows[:, :t]]
        Ka, Kb = base.copy(), base.copy()
        Ka[:, t], Kb[:, t] = a, b
        for c, rep in enumerate(reps):
            ea = np.all(Ka == Ka[:, rep], axis=1)
            eb = np.all(Kb == Kb[:, rep], axis=1)
            cols[:, c] += fval[:, t] * (ea.astype(np.int64) - eb.astype(np.int64))
    cat = sum(1 for pi in parts if noncrossing(pi))
    return cols, len(parts), cat


def derangement(cycles, N):
    tau = list(range(N))
    for c in cycles:
        for k in range(len(c)):
            tau[c[k]] = c[(k + 1) % len(c)]
    return np.array(tau)


if __name__ == "__main__":
    cases = [(4, 5), (4, 6), (4, 7), (4, 8), (5, 5), (5, 6), (5, 7), (5, 8), (6, 6), (6, 7), (6, 8), (7, 7), (7, 8)]
    if len(sys.argv) > 1:
        cases = [tuple(map(int, s.split(","))) for s in sys.argv[1:]]
    for N, p in cases:
        tau = derangement([(0, 1)] + ([(k, k + 1) for k in range(2, N, 2)] if N % 2 == 0
                                      else [(k, k + 1) for k in range(2, N - 3, 2)] + [(N - 3, N - 2, N - 1)]), N)
        t0 = time.time()
        parts = sum(1 for pi in set_partitions(p) if len(pi) <= N)
        cat = sum(1 for pi in set_partitions(p) if noncrossing(pi))
        target = parts - cat
        if N ** p <= 6000000:
            rows = orbit_rows(N, p, tau, 0, 1)
            R = len(rows)
            E = Echelon(parts)
            for s in range(0, R, 3000):
                M, ncols, _ = matrix(N, p, tau, 0, 1, rows[s:s + 3000])
                r = E.add(M)
                if r == target:
                    break
        else:
            R = 3 * target
            while True:
                rows = sample_rows(N, p, 0, 1, R)
                M, ncols, _ = matrix(N, p, tau, 0, 1, rows)
                r = rank_mod_p(M)
                if r == target or R >= 24 * target:
                    break
                R *= 2
        status = "certified" if r == target else "NOT certified"
        print(f"N={N} p={p}: columns {ncols}, Catalan {cat}, rank mod P {r} (target {target}), "
              f"rows {R}: kernel = noncrossing span {status}  [{time.time() - t0:.0f}s]", flush=True)
