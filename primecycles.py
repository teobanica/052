"""Finite, exact tests for the two steps of the odd prime argument.
No dimension cutoff is used in the mathematical proof.
"""
from itertools import product
from collections import deque

def arithmetic(q,length):
    # Each letter is a block (0 or 1) and a nonzero Fourier label.
    # The other letters, of label 0, can simply be deleted.
    alphabet = list(product((0,1), range(1,q)))
    tested = hits = 0
    for letters in product(alphabet,repeat=length):
        if any(sum(k for i,k in letters if i==b)%q for b in (0,1)):
            continue
        tested += 1
        coeff = [0]*q
        suffix = 0
        for i,k in reversed(letters):
            if i == 0:
                coeff[suffix] += 1
                coeff[(suffix+k)%q] -= 1
            suffix = (suffix+k)%q
        # A rational linear dependence of the q-th roots has constant coefficients.
        if len(set(coeff)) != 1:
            continue
        hits += 1
        prefix = area = 0
        for i,k in letters:
            if i == 0:
                prefix += k
            else:
                area += prefix*k
        assert area%q == 0
    return tested,hits

def change(word,side,r,q):
    total = 0
    result = []
    for j,k in enumerate(word):
        if j%2 == side:
            total = (total+k)%q
        elif total == r:
            k = -k
        result.append(k)
    return tuple(result)

def orbit(q,initial):
    seen = {initial}
    queue = deque(seen)
    while queue:
        x = queue.popleft()
        for side,r in product([0,1],range(q)):
            y = change(x,side,r,q)
            if y not in seen:
                seen.add(y)
                queue.append(y)
    assert len(seen) == 2**len(initial)
    return len(seen)

if __name__ == "__main__":
    for q,n in [(3,8),(5,6),(7,5)]:
        count,hits = arithmetic(q,n)
        print(f"q={q}, length {n}: {count} balanced, {hits} tangent zeros, all pass congruence")
    for q in (3,5,7):
        for n in range(1,7):
            for w in product(range(1,1+(q-1)//2),repeat=n):
                orbit(q,w)
        k=orbit(q,tuple(1+(i*i+i//3)%((q-1)//2) for i in range(13)))
        print(f"q={q}: transitivity for every choice through length 6, sample orbit at 13 = {k}")


def multiplier_orbit(q, initial):
    d = 2 if q == 3 else 4
    order = 1
    while pow(d,order,q) != 1:
        order += 1
    seen = {initial}
    queue = deque(seen)
    while queue:
        word = queue.popleft()
        for side,r in product([0,1],range(q)):
            prefix = 0
            y = list(word)
            for j,k in enumerate(word):
                if j%2 == side:
                    prefix = (prefix+k)%q
                elif prefix == r:
                    y[j] = k*d % q
            z = tuple(y)
            if z not in seen:
                seen.add(z)
                queue.append(z)
    assert len(seen) == order**len(initial)
    return order,len(seen)

def heisenberg(q,n):
    # Group law (x,y,z)(a,b,c) = (x+a,y+b,z+c+x*b).
    # Collect all letters on the second axis first. Prefix control
    # on the first axis recovers the exact central coordinate.
    count = 0
    for w in product(range(1,q),repeat=n):
        x=y=z=0
        for j,a in enumerate(w):
            if j%2:
                y,z=(y+a)%q,(z+x*a)%q
            else:
                x=(x+a)%q
        area=sum(w[i]*w[j] for i in range(0,n,2) for j in range(i+1,n,2))%q
        assert z == area
        count += int((x,y,z)==(0,0,0))
    return count

if __name__ == '__main__':
    for q,n in [(3,10),(5,8),(7,7),(11,5)]:
        d,size=multiplier_orbit(q,tuple((j*j+j)%(q-1)+1 for j in range(n)))
        print(f"q={q}: multiplier order {d}, orbit at length {n} = {size} of {d**n}")
        print(f"q={q}: {heisenberg(q,6)} trivial alternating Heisenberg words of length 6")

