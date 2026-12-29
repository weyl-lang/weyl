"""Solve a whitened affine problem by QR and sample its Gaussian uncertainty."""
import json
import math
import random
import sys

request = json.load(sys.stdin)
columns = request["columns"]
y = request["observations"]
n = len(columns)
rng = random.Random(request["seed"])
samples = request["samples"]


def dot(a, b):
    return math.fsum(x * z for x, z in zip(a, b))


q = []
r = [[0.] * n for _ in columns]
for j, column in enumerate(columns):
    v = column[:]
    for i, u in enumerate(q):
        r[i][j] = dot(v, u)
        v = [a - r[i][j] * b for a, b in zip(v, u)]
    r[j][j] = math.sqrt(dot(v, v))
    q.append([a / r[j][j] for a in v])


def solve(rhs):
    x = [0.] * n
    for i in reversed(range(n)):
        x[i] = (rhs[i] - dot(r[i], x)) / r[i][i]
    return x


values = solve([dot(u, y) for u in q])
chi2 = math.fsum((a - dot(row, values)) ** 2 for a, row in zip(y, zip(*columns)))
inverse = [solve([int(i == j) for i in range(n)]) for j in range(n)]
errors = [math.sqrt(dot(row, row)) for row in zip(*inverse)]
sums = [0.] * n
for _ in range(samples):
    draw = solve([rng.gauss(0, 1) for _ in columns])
    for i, change in enumerate(draw):
        sums[i] += change ** 2
json.dump(dict(values=values, chi2=chi2, errors=errors,
               sampled_errors=[math.sqrt(s / samples) for s in sums]),
          sys.stdout, allow_nan=False)
