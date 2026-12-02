"""JSON reference evaluator for the neural runtime example: a Morse pair potential."""

import json
import math
import sys

configuration = json.load(sys.stdin)
positions = configuration["positions"]
forces = [[0.0, 0.0, 0.0] for _ in positions]
energy = 0.0
for i, position in enumerate(positions):
    for j in range(i):
        delta = [a - b for a, b in zip(position, positions[j])]
        distance = math.sqrt(sum(value * value for value in delta))
        x = math.exp(-1.5 * (distance - 1.0))
        energy += (1.0 - x) ** 2 - 1.0
        slope = 3.0 * (1.0 - x) * x
        for axis in range(3):
            force = -slope * delta[axis] / distance
            forces[i][axis] += force
            forces[j][axis] -= force
json.dump({"energy": energy, "forces": forces}, sys.stdout, allow_nan=False)
