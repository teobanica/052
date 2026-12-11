"""Exact check for the classical six-point action of Section 4.

For A4 acting on the 6 edges of the tetrahedron, the fiber-sum map T_F of
Theorem 4.8 is injective: its incidence matrix has full column rank over F_5,
hence over the rationals.
"""
from itertools import permutations

import numpy as np


def even_permutations(n):
    for p in permutations(range(n)):
        inversions = sum(p[i] > p[j] for i in range(n) for j in range(i + 1, n))
        if inversions % 2 == 0:
            yield p


def check_six_point_classical_action():
    # A4 acts on the six edges of the tetrahedron. A point stabilizer has order 2.
    edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    group = list(even_permutations(4))
    incidence = np.zeros((36, 12), dtype=int)
    for col, p in enumerate(group):
        for j, (a, b) in enumerate(edges):
            image = tuple(sorted((p[a], p[b])))
            incidence[6 * edges.index(image) + j, col] = 1
    assert np.all(incidence.sum(axis=1) == 2)
    # Exact rank modulo 5 suffices for full column rank over the rationals.
    work = incidence.copy() % 5
    rank = 0
    for col in range(len(group)):
        pivot = next((i for i in range(rank, len(work)) if work[i, col]), None)
        if pivot is None:
            continue
        work[[rank, pivot]] = work[[pivot, rank]]
        work[rank] = work[rank] * pow(int(work[rank, col]), -1, 5) % 5
        for i in range(rank + 1, len(work)):
            work[i] = (work[i] - work[i, col] * work[rank]) % 5
        rank += 1
    assert rank == 12
    print(f"A4 on 6 edges: column rank {rank}, each fiber has size 2.")


if __name__ == "__main__":
    check_six_point_classical_action()
