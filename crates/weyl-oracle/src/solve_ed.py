#!/usr/bin/env python3
"""Solve a reduced model exported by `weylc export-ed` with an off-the-shelf eigensolver.

    python3 solve_ed.py ed_model.json

The model (schema `weyl.ed-model`) is a Hamiltonian on `n_eff` effective qubits,

    H = constant + sum_z c_z Z~^{mask} + sum_x c_x X~^{mask},

where Z~^{mask}|b> = (-1)^{|mask & b|} |b> and X~^{mask}|b> = |b xor mask>, together with
symmetry sectors (eigenvalues of Z~ words) and the translation by one cell as an affine map
of the basis labels. For every sector and momentum listed under "expected" this script
builds the block with numpy/scipy only and prints its lowest eigenvalue next to the value
the Weyl oracle obtained with its own double-double Lanczos. It exits with status 1 if any
pair differs by more than the tolerance (1e-9 in units of the couplings).

Nothing here is shared with the oracle's solver: it is a second implementation of
everything after the stabilizer reduction.
"""
import json
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

TOLERANCE = 1e-9


def parity(x):
    x = x.copy()
    for shift in (32, 16, 8, 4, 2, 1):
        x ^= x >> np.uint64(shift)
    return (x & np.uint64(1)).astype(bool)


def rational(text):
    num, _, den = text.partition("/")
    return int(num) / int(den or 1)


def sector_basis(model, sector):
    n = model["n_eff"]
    if n > 30:
        raise SystemExit(f"{n} effective qubits are more than this script enumerates")
    states = np.arange(1 << n, dtype=np.uint64)
    keep = np.ones(len(states), dtype=bool)
    for sym in sector["symmetries"]:
        keep &= parity(states & np.uint64(int(sym["mask"], 16))) == (sym["value"] < 0)
    return states[keep]


def hamiltonian(model, basis):
    dim = len(basis)
    diagonal = np.full(dim, rational(model["constant"]))
    for term in model["z_terms"]:
        sign = np.where(parity(basis & np.uint64(int(term["mask"], 16))), -1.0, 1.0)
        diagonal += rational(term["coeff"]) * sign
    h = sp.diags(diagonal, format="csr")
    rows = np.arange(dim)
    for term in model["x_terms"]:
        target = basis ^ np.uint64(int(term["mask"], 16))
        cols = np.searchsorted(basis, target)
        if np.any(cols >= dim) or not np.array_equal(basis[cols], target):
            raise SystemExit("an X~ term leaves the sector: the export is inconsistent")
        coeff = np.full(dim, rational(term["coeff"]))
        h = h + sp.csr_matrix((coeff, (cols, rows)), shape=(dim, dim))
    return h


def translate(model, basis):
    t = model["translation"]
    out = np.full(len(basis), int(t["constant"], 16), dtype=np.uint64)
    for bit, column in enumerate(t["columns"]):
        on = ((basis >> np.uint64(bit)) & np.uint64(1)).astype(bool)
        out[on] ^= np.uint64(int(column, 16))
    perm = np.searchsorted(basis, out)
    if np.any(perm >= len(basis)) or not np.array_equal(basis[perm], out):
        raise SystemExit("translation leaves the sector: the export is inconsistent")
    if len(np.unique(perm)) != len(basis):
        raise SystemExit("translation is not a bijection on the sector: the export is inconsistent")
    return perm


def momentum_basis(perm, period, momentum):
    """Columns: the normalized orbit sums with phases e^{ikr} (k = 0 or pi)."""
    if period <= 0:
        raise SystemExit(f"invalid translation period {period}")
    if momentum not in ("0", "pi"):
        raise SystemExit(f"unsupported momentum label {momentum!r} (expected '0' or 'pi')")
    if momentum == "pi" and period % 2 == 1:
        raise SystemExit(f"momentum pi does not exist for odd period {period}")
    dim = len(perm)
    seen = np.zeros(dim, dtype=bool)
    rows, cols, vals = [], [], []
    n_orbits = 0
    for start in range(dim):
        if seen[start]:
            continue
        orbit = [start]
        seen[start] = True
        nxt = perm[start]
        while nxt != start:
            if seen[nxt]:
                raise SystemExit("translation orbit is not a cycle: the export is inconsistent")
            orbit.append(nxt)
            seen[nxt] = True
            nxt = perm[nxt]
        length = len(orbit)
        if period % length != 0:
            raise SystemExit(
                f"translation orbit length {length} does not divide declared period {period}"
            )
        if momentum == "pi" and length % 2 == 1:
            continue  # the alternating sum of an odd orbit vanishes
        signs = [(-1.0) ** r if momentum == "pi" else 1.0 for r in range(length)]
        rows.extend(orbit)
        cols.extend([n_orbits] * length)
        vals.extend(s / np.sqrt(length) for s in signs)
        n_orbits += 1
    return sp.csr_matrix((vals, (rows, cols)), shape=(dim, n_orbits))


def lowest(matrix):
    dim = matrix.shape[0]
    if dim <= 512:
        return float(np.linalg.eigvalsh(matrix.toarray())[0])
    values = sla.eigsh(matrix, k=1, which="SA", tol=1e-13, return_eigenvectors=False)
    return float(values[0])


def main(path):
    with open(path, encoding="utf-8") as handle:
        model = json.load(handle)
    if model.get("schema") != "weyl.ed-model":
        raise SystemExit(f"unsupported schema {model.get('schema')!r}")
    worst = 0.0
    comparisons = 0
    period = int(model["translation"]["period"])
    for sector in model["sectors"]:
        basis = sector_basis(model, sector)
        h = hamiltonian(model, basis)
        perm = translate(model, basis)
        dim = len(basis)
        t_mat = sp.csr_matrix((np.ones(dim), (perm, np.arange(dim))), shape=(dim, dim))
        comm = (t_mat @ h - h @ t_mat).tocsr()
        if comm.nnz > 0 and float(np.max(np.abs(comm.data))) > 1e-12:
            raise SystemExit(
                f"translation does not commute with H in sector {sector['name']}: the export is inconsistent"
            )
        for momentum, expected in sector["expected"].items():
            b = momentum_basis(perm, period, momentum)
            energy = lowest((b.T @ h @ b).tocsr())
            difference = abs(energy - expected)
            if not (np.isfinite(energy) and np.isfinite(expected) and np.isfinite(difference)):
                raise SystemExit(
                    f"non-finite energy or difference in sector {sector['name']} k={momentum}"
                )
            worst = max(worst, difference)
            comparisons += 1
            print(
                f"{sector['name']:<14} k = {momentum:<2}  dim {b.shape[1]:>8}  "
                f"E = {energy:+.12f}  oracle {expected:+.12f}  |diff| = {difference:.2e}"
            )
    if comparisons == 0:
        raise SystemExit("export contains no sector expectations to verify")
    print(f"largest difference: {worst:.2e} (tolerance {TOLERANCE:.0e})")
    return 0 if worst <= TOLERANCE else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1]))
