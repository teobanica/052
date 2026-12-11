"""Generic free products of matrix models (Section 6).

1. For the regular representation lambda of C(S_3) on C^6, and for the 2 nontrivial
   irreducible corepresentations a of S_3 (sign and standard), the compression
   (1 x e^*)(id x lambda)(a)(1 x f) is invertible for a random orthonormal pair e,f,
   as in Proposition 6.2; for e,f in the standard basis it vanishes.
2. For S_3 * S_3 acting on 3+3 points, and the model rho_U = lambda * Ad(U)lambda in
   dimension K=6, the space ker(T_p - 1) of fixed vectors of its Hopf image is computed
   for p <= 4, at U=1 and at a random unitary U. At random U it agrees with the span
   of the partition vectors xi_pi, with pi having monochromatic blocks and no crossing
   between blocks of different colors, which are fixed by S_3 * S_3.
"""
from itertools import permutations, product
import numpy as np

rng = np.random.default_rng(2026)
S3 = list(permutations(range(3)))
K = 6


def haar_unitary(n):
    z = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / abs(np.diag(r)))


def std_rep(s):
    # the 2-dimensional representation of S_3, realized on the sum-zero vectors of C^3
    B = np.array([[1, -1, 0], [1, 1, -2]], dtype=float)
    B = (B.T / np.linalg.norm(B, axis=1)).T
    P = np.zeros((3, 3))
    for i in range(3):
        P[s[i], i] = 1
    return B @ P @ B.T


def sign(s):
    return np.linalg.det(np.array([[1 if s[i] == j else 0 for j in range(3)] for i in range(3)]))


def compression_check():
    for name, rep in [("sign", lambda s: np.array([[sign(s)]])), ("standard", std_rep)]:
        A = np.zeros((rep(S3[0]).shape[0], rep(S3[0]).shape[0], K, K), dtype=complex)
        for k, s in enumerate(S3):
            A[:, :, k, k] = rep(s)          # (id x lambda)(a) is block diagonal
        V = haar_unitary(K)
        e, f = V[:, 0], V[:, 1]
        C = np.einsum("abkl,k,l->ab", A, e.conj(), f)
        C0 = np.einsum("abkl,k,l->ab", A, np.eye(K)[0], np.eye(K)[1])
        print(f"{name}: smallest singular value of the compression, random pair "
              f"{np.linalg.svd(C, compute_uv=False).min():.4f}, basis pair {np.abs(C0).max():.1f}")


def model(U):
    """R[i,j] = rho_U(u_ij), for the magic unitary of S_3 * S_3 on 6 points."""
    R = np.zeros((6, 6, K, K), dtype=complex)
    for k, s in enumerate(S3):
        for i in range(3):
            R[i, s[i], k, k] += 1
    D = np.zeros((3, 3, K, K), dtype=complex)
    for k, s in enumerate(S3):
        for i in range(3):
            D[i, s[i], k, k] += 1
    for i in range(3):
        for j in range(3):
            R[3 + i, 3 + j] = U @ D[i, j] @ U.conj().T
    return R


def T_matrix(R, p):
    N = R.shape[0]
    # products of p consecutive matrices, indexed by (i_1..i_p),(j_1..j_p)
    if p == 1:
        return np.einsum("ijkk->ij", R) / K
    half = p // 2
    def chain(q):
        M = R.copy()
        for _ in range(q - 1):
            M = np.einsum("ijab,klbc->ikjlac", M, R).reshape(M.shape[0] * N, M.shape[1] * N, K, K)
        return M
    A, B = chain(half), chain(p - half)
    T = np.einsum("IJab,KLba->IKJL", A, B) / K
    return T.reshape(N ** p, N ** p)


def fixed_dim(T):
    L = np.eye(T.shape[0]) - (T + T.conj().T) / 2
    w = np.linalg.eigvalsh(L)
    return int(np.sum(w < 1e-8))


def partitions(s):
    if not s:
        yield []
        return
    first, rest = s[0], s[1:]
    for p in partitions(rest):
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]
        yield [[first]] + p


def crosses(b, c):
    return any(a1 < x1 < a2 < x2 or x1 < a1 < x2 < a2 for a1 in b for a2 in b for x1 in c for x2 in c)


def free_span_dim(p):
    vecs = []
    for col in product([0, 1], repeat=p):
        for pi in partitions(list(range(p))):
            if any(len({col[t] for t in blk}) > 1 for blk in pi):
                continue
            if any(col[b[0]] != col[c[0]] and crosses(b, c) for b in pi for c in pi):
                continue
            v = np.zeros([6] * p)
            for idx in product(range(3), repeat=p):
                if all(idx[t] == idx[blk[0]] for blk in pi for t in blk):
                    v[tuple(3 * col[t] + idx[t] for t in range(p))] = 1
            vecs.append(v.flatten())
    return np.linalg.matrix_rank(np.array(vecs))


if __name__ == "__main__":
    compression_check()
    U = haar_unitary(K)
    for p in range(1, 5):
        d1 = fixed_dim(T_matrix(model(np.eye(K)), p))
        dU = fixed_dim(T_matrix(model(U), p))
        print(f"p={p}: fixed dimension at U=1: {d1}, at random U: {dU}, "
              f"free partition vectors: {free_span_dim(p)}")
