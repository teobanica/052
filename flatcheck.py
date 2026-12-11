"""Checks of the examples and formulas of Sections 1, 3 and 11.

1. Coproduct formula T^{(rho x sigma)Delta} = T^rho T^sigma, and balancedness
   of the convolution (Proposition 1.4), for a flat Fourier model and a 2x2 dihedral model.
2. Section 3: the order 2 Haar values h(u_ij u_kl) = 1/(N(N-1)) for S_N^+.
3. Proposition 11.2, Theorem 11.4, Theorem 11.5 on random row arrays x in A,
   comparing the direct definition of Phi_pi with the matrix formulas, for all p <= 4.
4. The example of order 2 after Theorem 11.5, exactly, with Psi the map from Section 11.
5. Theorem 11.6 (the phase family): the table of squared values, the coordinate (1+z)/16,
   Phi_{12|34} = (277 + Re z)/256, and z-independence of the one-block tensors for p <= 5.
"""
import numpy as np
from itertools import product
from fractions import Fraction as F

rng = np.random.default_rng(7)


def set_partitions(k):
    def rec(i, blocks):
        if i == k:
            yield [list(b) for b in blocks]
            return
        for b in blocks:
            b.append(i)
            yield from rec(i + 1, blocks)
            b.pop()
        blocks.append([i])
        yield from rec(i + 1, blocks)
        blocks.pop()
    yield from rec(0, [])


def noncrossing(pi):
    lab = {x: n for n, b in enumerate(pi) for x in b}
    k = len(lab)
    return not any(a < b < c < d and lab[a] == lab[c] != lab[b] == lab[d]
                   for a, b, c, d in product(range(k), repeat=4))


def xi(pi, N, p):
    v = np.zeros([N] * p, dtype=complex)
    for idx in product(range(N), repeat=len(pi)):
        full = [0] * p
        for n, b in enumerate(pi):
            for x in b:
                full[x] = idx[n]
        v[tuple(full)] = 1
    return v.ravel()


def proj(v):
    v = np.asarray(v, dtype=complex)
    return np.outer(v, v.conj()) / np.vdot(v, v).real


def T_matrix(P, p):
    """(T_p)_{i,j} = tr(P[i1,j1] ... P[ip,jp]), P[i,j] = K x K matrices."""
    N, K = P.shape[0], P.shape[2]
    T = np.zeros((N ** p, N ** p), dtype=complex)
    idx = list(product(range(N), repeat=p))
    for a, i in enumerate(idx):
        for b, j in enumerate(idx):
            X = np.eye(K, dtype=complex)
            for s in range(p):
                X = X @ P[i[s], j[s]]
            T[a, b] = np.trace(X) / K
    return T


def random_A(N):
    """random row array: each row an orthonormal basis (columns of a random unitary)."""
    x = np.zeros((N, N, N), dtype=complex)
    for i in range(N):
        Z = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
        Q, _ = np.linalg.qr(Z)
        for a in range(N):
            x[i, a] = Q[:, a]
    return x


def fourier_K(N):
    w = np.exp(2j * np.pi / N)
    H = np.array([[w ** (i * k) for k in range(N)] for i in range(N)])
    return np.array([[H[i] * H[j].conj() / np.sqrt(N) for j in range(N)] for i in range(N)])


def projs(x):
    N = x.shape[0]
    return np.array([[proj(x[i, a]) for a in range(N)] for i in range(N)])


# ---------------------------------------------------------------- 1. convolution
def check_convolution():
    N = 4
    rho = projs(fourier_K(N))                       # flat model, size 4
    s = np.array([[1, 0], [0, -1]]); t = np.array([[3, 4], [4, -3]]) / 5
    p, q = (np.eye(2) + s) / 2, (np.eye(2) + t) / 2
    sig = np.zeros((N, N, 2, 2))
    for (a, b), r in [((0, 1), p), ((2, 3), q)]:
        sig[a, a] = sig[b, b] = r
        sig[a, b] = sig[b, a] = np.eye(2) - r
    conv = np.zeros((N, N, 8, 8), dtype=complex)
    for i in range(N):
        for j in range(N):
            conv[i, j] = sum(np.kron(rho[i, k], sig[k, j]) for k in range(N))
    ranks = {round(np.trace(conv[i, j]).real) for i in range(N) for j in range(N)}
    err = max(np.abs(T_matrix(conv, p_) - T_matrix(rho, p_) @ T_matrix(sig, p_)).max() for p_ in (1, 2, 3))
    return ranks, err


# ---------------------------------------------------------------- 2. order-2 Haar values
def check_order_two(N=5):
    vs = [xi(pi, N, 2) for pi in set_partitions(2)]
    V = np.array(vs).T
    E = V @ np.linalg.pinv(V)                       # projection onto Fix(u^{x2}) for S_N^+
    i, j, k, l = 0, 1, 2, 3
    return E[i * N + k, j * N + l].real, 1 / (N * (N - 1))


# ---------------------------------------------------------------- 3. partition formulas
def Phi_direct(Px, pi, p):
    N = Px.shape[0]
    T = T_matrix(Px, p)
    v = xi(pi, N, p)
    return np.linalg.norm(T @ v) ** 2 / N ** len(pi), T, v


def S_mats(Px):
    N = Px.shape[0]
    return [[sum(np.kron(Px[i, a], Px[i, b].conj()) for i in range(N)) for b in range(N)] for a in range(N)]


def Phi_matrix(Px, pi, p):
    N = Px.shape[0]
    S = S_mats(Px)
    k = len(pi)
    blk = {x: n for n, b in enumerate(pi) for x in b}
    tot = 0
    for a in product(range(N), repeat=k):
        for c in product(range(N), repeat=k):
            X = np.eye(N * N, dtype=complex)
            for t_ in range(p):
                X = X @ S[a[blk[t_]]][c[blk[t_]]]
            tot += np.trace(X) / N ** 2
    return (tot / N ** k).real


def check_partition_formulas(N=3):
    x = random_A(N)
    Px = projs(x)
    worst_81, worst_72 = 0, 0
    for p in range(1, 5):
        for pi in set_partitions(p):
            g, T, v = Phi_direct(Px, pi, p)
            worst_81 = max(worst_81, abs(g - Phi_matrix(Px, pi, p)))
            if noncrossing(pi):
                worst_72 = max(worst_72, abs(np.vdot(v, T @ v) - N ** len(pi)))
                worst_72 = max(worst_72, abs(g - 1 - np.linalg.norm(T @ v - v) ** 2 / N ** len(pi)))
    S = S_mats(Px)
    M = sum(S[a][b] @ S[a][b] for a in range(N) for b in range(N)) / N
    D = sum(S[a][b] @ M @ S[a][b] for a in range(N) for b in range(N)) / N
    tr = lambda X: np.trace(X).real / N ** 2
    g3 = Phi_direct(Px, [[0, 1], [2, 3], [4, 5]], 6)[0] if N <= 2 else None
    lhs = tr(M @ M @ M) - tr(M @ D)
    rhs = sum(tr((M @ S[a][b] - S[a][b] @ M).conj().T @ (M @ S[a][b] - S[a][b] @ M))
              for a in range(N) for b in range(N)) / (2 * N)
    # magic basis: every Phi_pi with a block of size >= 2 equals 1
    Pm = projs(fourier_K(N))
    worst_magic = max(abs(Phi_direct(Pm, pi, p)[0] - 1) for p in range(1, 5)
                      for pi in set_partitions(p) if noncrossing(pi))
    return worst_81, worst_72, abs(lhs - rhs), worst_magic


# ---------------------------------------------------------------- 4. order-two example
def check_order_two_example():
    e1, e2 = np.eye(2)
    x = np.array([[e1, e2], [(e1 + e2) / np.sqrt(2), (-e1 + e2) / np.sqrt(2)]])
    Px = projs(x)
    S = S_mats(Px)
    M = sum(S[a][b] @ S[a][b] for a in range(2) for b in range(2)) / 2
    D = sum(S[a][b] @ M @ S[a][b] for a in range(2) for b in range(2)) / 2
    g1 = Phi_direct(Px, [[0, 1], [2, 3], [4, 5]], 6)[0]
    g2 = Phi_direct(Px, [[0, 5], [1, 4], [2, 3]], 6)[0]
    Mpaper = np.array([[5, 0, 0, 1], [0, 5, -1, 0], [0, -1, 5, 0], [1, 0, 0, 5]]) / 4
    Dpaper = np.array([[13, 0, 0, 3], [0, 13, -3, 0], [0, -3, 13, 0], [3, 0, 0, 13]]) / 8
    return (np.allclose(M, Mpaper), np.allclose(D, Dpaper), np.allclose(D, 1.5 * M - np.eye(4) / 4),
            F(g1).limit_denominator(1000), F(g2).limit_denominator(1000))


# ---------------------------------------------------------------- 5. phase family
def phase_family(z):
    e = np.eye(4)
    u = lambda z: (e[0] + z * e[2]) / np.sqrt(2)
    v = lambda z: (e[0] - z * e[2]) / np.sqrt(2)
    return np.array([[u(z), v(z), e[1], e[3]],
                     [e[0], e[3], e[2], e[1]],
                     [e[1], e[2], e[3], e[0]],
                     [e[3], e[1], v(1), u(1)]])


def check_phase_family():
    out = {}
    one_block_diff = 0
    for z in [1, -1, 1j, np.exp(0.7j)]:
        x = phase_family(z)
        Px = projs(x)
        B = [[sum(Px[i, a] @ Px[j, a] for a in range(4)) for j in range(4)] for i in range(4)]
        vals = [abs(np.trace(B[i][j] @ B[k][l])) ** 2 for i, j, k, l in product(range(4), repeat=4)]
        coord = np.trace(B[0][1] @ B[2][3]) / 4
        G = sum(vals) / 256
        dets = [abs(np.linalg.det(x[:, a].T)) for a in range(4)]
        rows = all(np.allclose(x[i] @ x[i].conj().T, np.eye(4)) for i in range(4))
        out[z] = (np.round(coord, 12), (1 + z) / 16, G, (277 + np.real(z)) / 256, rows,
                  np.allclose(dets, 1 / np.sqrt(2)), vals)
    # table at generic z
    z = np.exp(0.7j)
    vals = out[z][-1]
    classes = {"16": 0, "1/4": 0, "1/16": 0, "|1+z|^2/16": 0, "0": 0}
    for w in vals:
        if abs(w - 16) < 1e-9: classes["16"] += 1
        elif abs(w - 0.25) < 1e-9: classes["1/4"] += 1
        elif abs(w - 1 / 16) < 1e-9: classes["1/16"] += 1
        elif abs(w - abs(1 + z) ** 2 / 16) < 1e-9: classes["|1+z|^2/16"] += 1
        elif abs(w) < 1e-12: classes["0"] += 1
    # one-block tensors: tr(B_I) over all words I of length <= 5
    def one_block(z, r):
        Px = projs(phase_family(z))
        res = []
        for I in product(range(4), repeat=r):
            X = sum(np.linalg.multi_dot([Px[i, a] for i in I]) if r > 1 else Px[I[0], a] for a in range(4))
            res.append(np.trace(X) / 4)
        return np.array(res)
    for r in range(1, 6):
        one_block_diff = max(one_block_diff, max(abs(one_block(z, r) - one_block(1, r)).max()
                                                 for z in [-1, 1j, np.exp(0.7j)]))
    return out, classes, one_block_diff


if __name__ == "__main__":
    ranks, err = check_convolution()
    print("1. convolution of flat Fourier model (N=4) with 2x2 dihedral model: ranks", ranks,
          "(balanced: all 2), max |T^conv - T^rho T^sigma| for p<=3:", f"{err:.1e}")
    a, b = check_order_two()
    print(f"2. h(u_ij u_kl), i!=k, j!=l, N=5: {a:.6f} vs 1/(N(N-1)) = {b:.6f}")
    w81, w72, w83, wm = check_partition_formulas()
    print(f"3. random x in A, N=3, all partitions p<=4: Thm 10.4 err {w81:.1e}, Prop 10.2 err {w72:.1e}, "
          f"Thm 10.5 identity err {w83:.1e}; Fourier magic basis, noncrossing Phi_pi - 1: {wm:.1e}")
    print("4. example of order 2: M ok, Psi(M) ok, Psi(M)=3M/2-I/4, Phi_12|34|56, Phi_16|25|34 =",
          check_order_two_example())
    out, classes, ob = check_phase_family()
    for z, r in out.items():
        print(f"5. z={z}: coord {r[0]} vs (1+z)/16={r[1]}, Phi_12|34={r[2]:.12f} vs (277+Re z)/256={r[3]:.12f}, "
              f"rows orthonormal {r[4]}, |det col|=1/sqrt2 {r[5]}")
    print("   table at generic z:", classes)
    print(f"   one-block tensors tr(B_I), |I|<=5, max variation in z: {ob:.1e}")
