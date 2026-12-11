"""Exact density check for the n=3 Weyl point from Section 10.
A pair (a,b) stands for a+b*w in Q(w), w^2+w+1=0.
"""
from fractions import Fraction as F
from itertools import product
from weylpoints import cayley

def add(x,y):
    a,b=x
    c,d=y
    return a+c,b+d

def mul(x,y):
    a,b=x
    c,d=y
    return a*c-b*d,a*d+b*c-b*d

def bar(x):
    a,b=x
    return a-b,-b

def total(items):
    s=(0,0)
    for x in items:
        s=add(s,x)
    return s

def norm(x):
    return mul(x,bar(x))[0]

def matmul(A,B):
    return [[total(mul(x,y) for x,y in zip(row,col)) for col in zip(*B)] for row in A]

def star(A):
    return [[bar(x) for x in col] for col in zip(*A)]

def dot(A,B):
    return total(mul(bar(x),y) for r,s in zip(A,B) for x,y in zip(r,s))

def rotation(a,b,c):
    M=cayley([[0,a,b],[-a,0,c],[-b,-c,0]])
    return [[(F(t),0) for t in row] for row in M]

def weyl(a,b):
    return [[[(1,0),(0,1),(-1,-1)][j*b%3] if i==(j+a)%3 else (0,0)
             for j in range(3)] for i in range(3)]

if __name__=="__main__":
    I=weyl(0,0)
    D=[[((0,1) if i==1 else (1,0)) if i==j else (0,0) for j in range(3)] for i in range(3)]
    x=matmul(matmul(rotation(1,2,3),D),rotation(-1,1,2))
    assert matmul(x,star(x))==I
    t=dot(I,x)
    print("Trace",*map(str,t))
    print("Trace squared modulus",norm(t))
    assert norm(t).denominator>1
    U=[weyl(a,b) for a,b in product(range(3),repeat=2) if a or b]
    C=[matmul(matmul(x,B),star(x)) for B in U]
    vals=[norm(dot(A,B)) for A in U for B in C]
    print("Nonzero coefficients",sum(t>0 for t in vals),"of",len(vals))
    print("Minimum squared modulus before normalization",min(vals))
    assert min(vals)>0

