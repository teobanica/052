"""Helper module: set partitions, the noncrossing test, and partition vectors xi_pi."""
import numpy as np
from itertools import product


def set_partitions(k):
    """all set partitions of {0,...,k-1}, as lists of blocks."""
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
    for a, b, c, d in product(range(k), repeat=4):
        if a < b < c < d and lab[a] == lab[c] != lab[b] == lab[d]:
            return False
    return True


def partition_vector(pi, N, k):
    """xi_pi = sum of e_{i_1} (x) ... (x) e_{i_k} over indices constant on the blocks of pi."""
    v = np.zeros([N] * k)
    for idx in product(range(N), repeat=len(pi)):
        full = [0] * k
        for n, b in enumerate(pi):
            for x in b:
                full[x] = idx[n]
        v[tuple(full)] = 1.0
    return v.ravel()
