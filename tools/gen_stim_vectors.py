#!/usr/bin/env python3
"""Generate the Stim reference vectors for `weyl-canonical`.

    python3 tools/gen_stim_vectors.py > crates/weyl-canonical/tests/data/stim_vectors.json

Needs `stim` (pip install stim). The vectors are checked into the repository, so the test
suite does not need Stim; rerun this only to extend them. The Pauli strings and subsets
come from the seed below, the random Cliffords from Stim's own generator, so a rerun gives
different (equally valid) groups.

Two kinds of vector:

* products: pairs of signed Pauli strings with their product (sign in {+, -, +i, -i}) and
  whether they commute, on registers that straddle the 64-bit word boundaries;
* groups: stabilizer generating sets made of the Z-outputs of a random Clifford (so they
  are independent and commute), with random signs, followed by products of random subsets
  of them, some with the wrong sign. For each dependent generator the subset it is the
  product of and whether its sign agrees with that product are recorded.
"""
import json
import random
import sys

import stim

SEED = 20261129


def text(p):
    """Stim's own rendering: sign prefix (+, -, +i, -i) then one of _XYZ per qubit."""
    return str(p)


def random_pauli(rng, n):
    body = "".join(rng.choice("_XYZ") for _ in range(n))
    return stim.PauliString(rng.choice(["+", "-", "+i", "-i"]) + body)


def products(rng):
    out = []
    for n in [1, 2, 5, 31, 63, 64, 65, 127, 128, 129, 200]:
        for _ in range(24):
            a, b = random_pauli(rng, n), random_pauli(rng, n)
            out.append({
                "n": n,
                "a": text(a),
                "b": text(b),
                "product": text(a * b),
                "commute": a.commutes(b),
            })
    return out


def groups(rng):
    out = []
    for n, k in [(3, 3), (8, 6), (20, 20), (64, 64), (70, 61), (130, 128)]:
        for round_ in range(4):
            # Every other group has all its signs right.
            flip_probability = 0.0 if round_ % 2 == 0 else 0.4
            tableau = stim.Tableau.random(n)
            independent = []
            for q in range(k):
                s = tableau.z_output(q)
                if rng.random() < 0.5:
                    s = -s
                independent.append(s)
            generators = [text(s) for s in independent]
            dependent = []
            for _ in range(6):
                subset = sorted(rng.sample(range(k), rng.randint(2, min(k, 7))))
                prod = stim.PauliString(n)
                for j in subset:
                    prod = prod * independent[j]
                assert prod.sign in (1, -1), "commuting Hermitian strings multiply to a real sign"
                flipped = rng.random() < flip_probability
                generators.append(text(-prod if flipped else prod))
                dependent.append({
                    "index": len(generators) - 1,
                    "subset": subset,
                    "sign_flip": flipped,
                })
            consistent = not any(d["sign_flip"] for d in dependent)
            # Stim's own verdict on the generating set.
            try:
                stim.Tableau.from_stabilizers(
                    [stim.PauliString(g) for g in generators],
                    allow_redundant=True,
                    allow_underconstrained=True,
                )
                stim_consistent = True
            except ValueError:
                stim_consistent = False
            assert stim_consistent == consistent
            out.append({
                "n": n,
                "rank": k,
                "generators": generators,
                "dependent": dependent,
                "consistent": consistent,
            })
    return out


def main():
    rng = random.Random(SEED)
    data = {
        "generator": "tools/gen_stim_vectors.py",
        "stim_version": stim.__version__,
        "seed": SEED,
        "products": products(rng),
        "groups": None,
    }
    data["groups"] = groups(rng)
    json.dump(data, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
