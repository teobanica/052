"""Finite exact checks for the nine-point argument in Section 16.
Letters are pairs of a color and a residue. A free product word is in
normal form when its residues are nonzero and its neighbors differ in color.
"""
from itertools import product
from collections import deque

def reduce_word(word, orders):
    stack=[]
    for i,k in word:
        if stack and stack[-1][0]==i:
            k+=stack.pop()[1]
        k%=orders[i]
        if k:
            stack.append((i,k))
    return tuple(stack)

def colored(word,l):
    r=0
    out=[]
    for i,k in word:
        if i==0:
            r=(r+k)%l
        else:
            out.append((r,k))
    return r,reduce_word(out,[3]*l)

def flip(word,i,r):
    s=0
    new=[]
    for j,k in word:
        if j==i:
            if s==r:
                k=-k%3
        else:
            s=(s+k)%3
        new.append((j,k))
    return tuple(new)

def check_words(l,n):
    letters=[(0,i) for i in range(1,l)]+[(1,1),(1,2)]
    count=0
    for word in product(letters,repeat=n):
        r,z=colored(word,l)
        old=reduce_word(word,(l,3))
        assert (not old)==(r==0 and not z)
        count+=not old
        if l==3:
            for i,s in product(range(2),range(3)):
                assert reduce_word(flip(word,i,s),(3,3))==flip(old,i,s)
    print(f"Z{l} * Z3, length {n}: {len(letters)**n} words, {count} identities, all color tests passed")
    if l==3:
        print("All six sign changes commute with reduction on those words")

def check_orbits(n):
    count=0
    for pattern in product(range(3),repeat=n):
        if any(j==k for j,k in zip(pattern,pattern[1:])):
            continue
        w=tuple((j,1) for j in pattern)
        seen={w}
        queue=deque(seen)
        while queue:
            word=queue.popleft()
            for i,r in product(range(3),repeat=2):
                t=flip(word,i,r)
                if t not in seen:
                    seen.add(t)
                    queue.append(t)
        assert len(seen)==2**n
        count+=1
    print(f"Three colors, length {n}: {count} reduced patterns with orbit size {2**n}")

if __name__=="__main__":
    check_words(2,9)
    check_words(3,7)
    for n in range(1,8):
        check_orbits(n)

