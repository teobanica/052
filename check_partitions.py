"""Exact finite checks for flat-1.tex (Flat models and partition tensors).

All checks use rational projections and fractions.Fraction. No square
roots or floating-point operations enter the assertions. The order-four
phase family is checked at z=+1,-1; one-block tensors are checked only
through degree four. The all-phase/all-degree statements are proved in the paper,
not by these finite checks.
"""
from fractions import Fraction as Q
from itertools import product
import numpy as np

if not __debug__:
    raise RuntimeError('Run with assertions enabled (no python -O).')


def identity(N):
    return np.array([[Q(i == j) for j in range(N)] for i in range(N)], dtype=object)


def projection(v):
    v = np.array([Q(int(t)) for t in v], dtype=object)
    return np.outer(v, v) / sum(t*t for t in v)


def trace(A):
    return sum(A.diagonal()) / len(A)


def coordinate(p, rows, blocks):
    """Direct definition of (T xi_pi)_rows, blocks numbered 0,...,k-1."""
    N = len(p)
    total = Q(0)
    for labels in product(range(N), repeat=max(blocks)+1):
        word = identity(N)
        for i, b in zip(rows, blocks):
            word = word @ p[i, labels[b]]
        total += trace(word)
    return total


def G(p, blocks):
    N = len(p)
    return sum(coordinate(p, rows, blocks)**2
               for rows in product(range(N), repeat=len(blocks))) / N**(max(blocks)+1)


def check_pairings():
    p = np.array([[projection([1, 0]), projection([0, 1])],
                  [projection([1, 1]), projection([-1, 1])]], dtype=object)
    N = 2
    S = [sum((np.kron(p[i, a], p[i, b]) for i in range(N)))
         for a in range(N) for b in range(N)]
    M = sum(s @ s for s in S) / N
    D = sum(s @ M @ s for s in S) / N
    assert np.array_equal(M, np.array([[5,0,0,1],[0,5,-1,0],
                                      [0,-1,5,0],[1,0,0,5]], dtype=object) * Q(1,4))
    assert np.array_equal(D, Q(3,2)*M - Q(1,4)*identity(4))
    interval = G(p, [0,0,1,1,2,2])
    nested = G(p, [0,1,2,2,1,0])
    comm = sum(trace((M@s-s@M).T @ (M@s-s@M)) for s in S)/(2*N)
    assert interval == trace(M@M@M) == Q(35,16)
    assert nested == trace(M@D) == Q(17,8)
    assert interval-nested == comm == Q(1,16)
    print('N=2: interval=35/16, nested=17/8, commutator difference=1/16 (exact)')


def phase_projections(z):
    e = np.eye(4, dtype=int)
    u, v = e[0]+z*e[2], e[0]-z*e[2]
    rows = [[u, v, e[1], e[3]], [e[0], e[3], e[2], e[1]],
            [e[1], e[2], e[3], e[0]], [e[3], e[1], e[0]-e[2], e[0]+e[2]]]
    return np.array([[projection(v) for v in row] for row in rows], dtype=object)


def check_phases():
    tensors = {}
    for z in (1, -1):
        p = phase_projections(z)
        assert all(np.array_equal(sum(row), identity(4)) for row in p)
        B = [[sum(p[i,a] @ p[j,a] for a in range(4))
              for j in range(4)] for i in range(4)]
        entry = coordinate(p, (0,1,2,3), [0,0,1,1])
        assert entry == trace(B[0][1] @ B[2][3]) == Q(1+z,16)
        norm = sum(trace(B[i][j] @ B[k][l])**2
                   for i,j,k,l in product(range(4), repeat=4))/16
        assert norm == Q(277+z,256)
        tensors[z] = [[coordinate(p, rows, [0]*degree)
                       for rows in product(range(4), repeat=degree)]
                      for degree in range(1,5)]
        print(f'N=4, z={z:+}: two-block coordinate={entry}, G={norm} (exact)')
    assert tensors[1] == tensors[-1]
    print('One-block tensors agree at z=+1,-1 in degrees 1,2,3,4 (exact finite check)')


if __name__ == '__main__':
    check_pairings()
    check_phases()
    print('RESULT: all partition checks passed')
