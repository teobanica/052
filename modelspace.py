"""Points and local structure of the flat model space X_N of S_N^+ (magic bases, or quantum Latin squares).

1. The cyclic Latin squares of odd order N = 3, 5, 7 have no nontrivial first order deformations,
   so their U_N-orbits are connected components of X_N. The Latin squares with 2x2 subsquares
   used in tangent.py have nontrivial deformations.
2. The Weyl families: for N = n^2 and the Weyl basis W_{ab} = X^a Z^b / sqrt(n) of M_n, the vectors
   xi_ij = W_i x W_j^* in M_n = C^N form a magic basis for any unitary x, and for x = 1 this is the
   Latin square of Z_n x Z_n.
3. The Hadamard points: for a complex Hadamard matrix H, the vectors xi_ij = H_i / H_j / sqrt(N)
   form a magic basis. We check this on the Fourier matrices and on the 4 x 4 one-parameter family.
"""
import numpy as np
from tangent import tangent_basis, intercalates, latin

rng = np.random.default_rng(2026)


def is_magic_basis(xi, tol=1e-10):
    """xi[i][j] unit vectors in C^N; rows and columns must be orthonormal bases"""
    N = len(xi)
    for i in range(N):
        R = np.array([xi[i][j] for j in range(N)])
        C = np.array([xi[j][i] for j in range(N)])
        if not (np.allclose(R.conj() @ R.T, np.eye(N), atol=tol) and np.allclose(C.conj() @ C.T, np.eye(N), atol=tol)):
            return False
    return True


def latin_pattern(xi, basis):
    """if each xi_ij is proportional to a basis vector, return the corresponding array of indices"""
    N = len(xi)
    L = np.zeros((N, N), dtype=int)
    for i in range(N):
        for j in range(N):
            c = np.abs(np.array(basis).conj() @ xi[i][j])
            k = int(np.argmax(c))
            if not np.isclose(c[k], 1):
                return None
            L[i, j] = k
    ok = all(len(set(L[i])) == N and len(set(L[:, i])) == N for i in range(N))
    return L if ok else None


def weyl(n, x):
    w = np.exp(2j * np.pi / n)
    X = np.roll(np.eye(n), 1, axis=0)
    Z = np.diag(w ** np.arange(n))
    W = [np.linalg.matrix_power(X, a) @ np.linalg.matrix_power(Z, b) / np.sqrt(n) for a in range(n) for b in range(n)]
    xi = [[(Wi @ x @ Wj.conj().T).reshape(-1) * np.sqrt(n) for Wj in W] for Wi in W]
    return xi, [Wk.reshape(-1) for Wk in W]


def random_unitary(n):
    q, r = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    return q * (np.diag(r) / np.abs(np.diag(r)))


def hadamard_points(H):
    N = len(H)
    return [[H[i] / H[j] / np.sqrt(N) for j in range(N)] for i in range(N)]


if __name__ == "__main__":
    for N in (3, 5, 7):
        L, basis = tangent_basis(N, cyclic=True)
        print(f"cyclic Latin square, N={N}: intercalates {intercalates(L)}, nontrivial first order deformations {len(basis)}")
    for N in (4, 5, 6):
        L, basis = tangent_basis(N, cyclic=False)
        print(f"Latin square with 2x2 subsquares, N={N}: intercalates {intercalates(L)}, "
              f"nontrivial first order deformations {len(basis)}")
    for N in (4, 5, 6, 7):
        print(f"N={N}: expected dimension 2N^2(N-1) - N(N-1)(2N-1) = {2 * N * N * (N - 1) - N * (N - 1) * (2 * N - 1)}, "
              f"dimension of the orbit U_N/T^N of a Latin square point = {N * N - N}")
    for n in (2, 3):
        xi, basis = weyl(n, random_unitary(n))
        xi1, _ = weyl(n, np.eye(n))
        L = latin_pattern(xi1, basis)
        print(f"Weyl family, n={n}, N={n * n}: random x gives a magic basis: {is_magic_basis(xi)}; "
              f"x=1 gives a Latin square point: {L is not None}")
    for N in (4, 5, 6):
        F = np.exp(2j * np.pi * np.outer(np.arange(N), np.arange(N)) / N)
        print(f"Fourier matrix F_{N}: magic basis {is_magic_basis(hadamard_points(F))}")
    for q in (0.3, 1.1):
        w = np.exp(1j * q)
        H = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, w, -1, -w], [1, -w, -1, w]])
        print(f"4 x 4 Hadamard family, q={q}: Hadamard {np.allclose(H @ H.conj().T, 4 * np.eye(4))}, "
              f"magic basis {is_magic_basis(hadamard_points(H))}")
