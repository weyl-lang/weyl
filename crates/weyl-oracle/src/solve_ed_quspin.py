#!/usr/bin/env python3
"""Solve a Weyl SW cluster or stabilizer-reduced cylinder with QuSpin.

    python3 solve_ed_quspin.py ed_model.json [energies.json]

The model is a Hamiltonian on `n_eff` effective qubits,

    H = constant + sum_z c_z Z~^{mask} + sum_x c_x X~^{mask},

with Z~^{mask}|b> = (-1)^{|mask & b|} |b> and X~^{mask}|b> = |b xor mask>, given at one or
more parameter points, together with the translation by one cell (an affine map of the
basis labels) and the symmetry sectors to diagonalize. Each sector is identified three
ways: the eigenvalues of its symmetry generators (Z~ words), the eigenvalues of the named
Wilson loops, and its unperturbed reference state (eigenvalues of the H_0 words); each
momentum by its label and QuSpin quantum number.

Before solving, the script re-derives what it can from the Hamiltonian alone and rejects
the export (exit status 2, a line starting with `rejected:`) when

  * a symmetry generator does not commute with H, or the generators do not span every Z~
    word that does (a missing stabilizer), or an X~ word commutes with H and the sector
    (an unreduced X-type stabilizer);
  * the reference state, the Wilson-loop values, the dimension or a momentum is not that
    of the sector declared (a wrong sector);
  * the translation does not preserve the sector or commute with H;
  * at the point nearest the unperturbed limit, the reference state has less than half
    its weight in the lowest level found (the level is not the reference's).

It then builds every sector as a QuSpin `user_basis`: the generators as a `pre_check_state`
constraint, the translation as a symmetry map with the momentum's quantum number. It
finds the lowest eigenvalue of each block at each point. Single-point exports with
`expected` energies are compared with them (exit status 1 above 1e-9). With a second
argument, the eigenvalues are written as `weyl.ed-energies` for the oracle's residual
protocol.

Nothing here is shared with the oracle's own solver. It is a second implementation of
everything after the stabilizer reduction.
"""
import json
from fractions import Fraction
import sys

import numpy as np

TOLERANCE = 1e-9
DENSE_LIMIT = 1024
# Least weight of the reference state in the lowest level nearest the unperturbed limit.
MIN_OVERLAP = 0.5
# QuSpin discards static coefficients of at most 10 eps.
QUSPIN_DROP = 10 * np.finfo(float).eps
# What identifies the Hamiltonian of an export, echoed with the eigenvalues.
MODEL_KEYS = ("n_eff", "z_terms", "x_terms", "translation", "points")


class Rejected(Exception):
    pass


def reject(message):
    raise Rejected(message)


def exact(text):
    return Fraction(str(text))


def popparity(x):
    return bin(x).count("1") & 1


# --- linear algebra over GF(2), vectors as Python ints ------------------------------------


def echelon(vectors):
    """Reduced rows, each with a distinct leading bit, plus a combination record."""
    rows = []
    for v in vectors:
        for r in rows:
            if v ^ r < v:
                v ^= r
        if v:
            rows = [r ^ v if r ^ v < r else r for r in rows]
            rows.append(v)
            rows.sort(reverse=True)
    return rows


def reduce_by(rows, v):
    for r in rows:
        if v ^ r < v:
            v ^= r
    return v


def in_span(rows, v):
    return reduce_by(rows, v) == 0


def complement(vectors, n):
    """Basis of {b : |b & v| even for every v}, the words commuting with every v."""
    rows = echelon(vectors)
    pivots = {r.bit_length() - 1: r for r in rows}
    basis = []
    for free in range(n):
        if free in pivots:
            continue
        b = 1 << free
        for p, r in pivots.items():
            if popparity(r & b):
                b |= 1 << p
        basis.append(b)
    return basis


def solve(conditions, n):
    """Some b with |mask & b| = bit for every (mask, bit), or None."""
    rows = []  # (mask, bit) in echelon form on the mask
    for mask, bit in conditions:
        for r, rb in rows:
            if mask ^ r < mask:
                mask ^= r
                bit ^= rb
        if mask == 0:
            if bit:
                return None
            continue
        rows = [(r ^ mask, rb ^ bit) if r ^ mask < r else (r, rb) for r, rb in rows]
        rows.append((mask, bit))
        rows.sort(reverse=True)
    b = 0
    for mask, bit in rows:
        if bit:
            b |= 1 << (mask.bit_length() - 1)
    return b


def signed_echelon(words):
    """Echelon rows (mask, value) of words Z~^mask with value +-1, products tracked."""
    rows = []
    for mask, value in words:
        for r, rv in rows:
            if mask ^ r < mask:
                mask ^= r
                value *= rv
        if mask == 0:
            continue
        rows = [(r ^ mask, rv * value) if r ^ mask < r else (r, rv) for r, rv in rows]
        rows.append((mask, value))
        rows.sort(reverse=True)
    return rows


def signed_reduce(rows, w):
    """(w', s) with Z~^w = s Z~^w' wherever the rows' words take their values."""
    value = 1
    for r, rv in rows:
        if w ^ r < w:
            w ^= r
            value *= rv
    return w, value


def product_value(words, w):
    """Value of Z~^w where each (mask, value) word has that value, if w is their product."""
    w, value = signed_reduce(signed_echelon(words), w)
    return value if w == 0 else None


# --- the export ---------------------------------------------------------------------------


class Model:
    def __init__(self, doc):
        if doc.get("schema") != "weyl.ed-model":
            reject(f"unsupported schema {doc.get('schema')!r}")
        self.doc = doc
        self.n = int(doc["n_eff"])
        if self.n > 63:
            reject(f"{self.n} effective qubits do not fit a 64-bit basis")
        self.z_masks = [int(t["mask"], 16) for t in doc["z_terms"]]
        self.x_masks = [int(t["mask"], 16) for t in doc["x_terms"]]
        for m in self.z_masks + self.x_masks:
            if m >> self.n:
                reject(f"word {m:#x} acts outside the {self.n} effective qubits")
        points = doc.get("points")
        if not points:
            points = [
                {
                    "t": None,
                    "at": doc.get("at", {}),
                    "constant": doc["constant"],
                    "z_coeffs": [t["coeff"] for t in doc["z_terms"]],
                    "x_coeffs": [t["coeff"] for t in doc["x_terms"]],
                }
            ]
        # H at each point, exactly: the coefficients of a repeated word add up, and the
        # identity word belongs to the constant.
        self.points = []
        for p in points:
            if len(p["z_coeffs"]) != len(self.z_masks) or len(p["x_coeffs"]) != len(self.x_masks):
                reject("a point does not give one coefficient per word")
            constant = exact(p["constant"])
            totals = {"z": {}, "x": {}}
            for kind, masks in (("z", self.z_masks), ("x", self.x_masks)):
                for m, c in zip(masks, p[f"{kind}_coeffs"]):
                    if m == 0:
                        constant += exact(c)
                    else:
                        totals[kind][m] = totals[kind].get(m, Fraction(0)) + exact(c)
            self.points.append({"t": p.get("t"), "constant": constant, **totals})
        # The words H actually contains: nonzero at some point.
        self.active = {
            kind: sorted({m for p in self.points for m, c in p[kind].items() if c != 0})
            for kind in ("z", "x")
        }
        t = doc["translation"]
        self.period = int(t["period"])
        self.columns = [int(c, 16) for c in t["columns"]]
        self.shift = int(t["constant"], 16)
        if len(self.columns) != self.n:
            reject("the translation does not give one column per effective qubit")
        self.loops = {}
        for lp in doc.get("wilson_loops", []):
            mask = lp.get("mask")
            self.loops[lp["name"]] = None if mask is None else (int(lp["sign"]), int(mask, 16))

    def translate(self, b):
        out = self.shift
        for bit, column in enumerate(self.columns):
            if b >> bit & 1:
                out ^= column
        return out

    def translate_mask(self, mask):
        """The word T Z~^{mask} T^-1, as (sign, mask'): Z~^{mask}(T^-1 b) on b."""
        # Z~^{m}(T^{-1} b) is linear in b up to a constant: find it column by column.
        n = self.n
        inverse = self.inverse_matrix()
        image = 0
        for bit in range(n):
            if popparity(mask & inverse[bit]):
                image |= 1 << bit
        sign = -1 if popparity(mask & self.inverse_shift()) else 1
        return sign, image

    def inverse_matrix(self):
        if hasattr(self, "_inverse"):
            return self._inverse
        n = self.n
        # Solve M y = e_k for each k: augmented Gauss-Jordan on columns.
        rows = []
        for i in range(n):
            row = 0
            for j, c in enumerate(self.columns):
                if c >> i & 1:
                    row |= 1 << j
            rows.append([row, 1 << i])
        for col in range(n):
            pivot = next((r for r in range(col, n) if rows[r][0] >> col & 1), None)
            if pivot is None:
                reject("the translation is not invertible")
            rows[col], rows[pivot] = rows[pivot], rows[col]
            for r in range(n):
                if r != col and rows[r][0] >> col & 1:
                    rows[r][0] ^= rows[col][0]
                    rows[r][1] ^= rows[col][1]
        # rows[j] = (e_j, j-th row of M^-1); inverse[bit] = column `bit` of M^-1 as a mask of
        # the input bits it depends on, transposed for Z words: Z~^m(M^-1 b) has bit-set
        # sum_j m_j (M^-1)_{j, bit}.
        inv_rows = [rows[j][1] for j in range(n)]
        self._inverse = [
            sum(1 << j for j in range(n) if inv_rows[j] >> bit & 1) for bit in range(n)
        ]
        self._inv_rows = inv_rows
        return self._inverse

    def inverse_shift(self):
        self.inverse_matrix()
        # T^-1 b = M^-1 (b xor c) = M^-1 b xor M^-1 c.
        out = 0
        for j, row in enumerate(self._inv_rows):
            if popparity(row & self.shift):
                out |= 1 << j
        return out


def check_stabilizers(model, symmetries, values):
    """The generators span exactly the Z~ words commuting with H; no X~ word is conserved
    by H restricted to the sector."""
    n = model.n
    for s in symmetries:
        bad = [m for m in model.active["x"] if popparity(s & m)]
        if bad:
            reject(f"symmetry {s:#x} anticommutes with the X~ term {bad[0]:#x}: it is not conserved")
    sym_rows = echelon(symmetries)
    if len(sym_rows) != len(symmetries):
        reject("the symmetry generators are not independent")
    for k in complement(model.active["x"], n):
        if not in_span(sym_rows, k):
            reject(
                f"missing stabilizer: Z~^{k:#x} commutes with H but is not a product of the "
                "sector's symmetry generators"
            )
    # In the sector, Z~^m is a sign times Z~^m' with m' reduced by the generators; words
    # sharing m' add up and may cancel, and those with m' = 0 are constants.
    rows = signed_echelon(list(zip(symmetries, values)))
    surviving = set()
    for p in model.points:
        totals = {}
        for m, c in p["z"].items():
            r, sign = signed_reduce(rows, m)
            if r:
                totals[r] = totals.get(r, Fraction(0)) + sign * c
        surviving |= {r for r, c in totals.items() if c != 0}
    for v in complement(sorted(surviving) + symmetries, n):
        reject(
            f"unreduced X-type stabilizer: X~^{v:#x} commutes with H and with every symmetry "
            "generator, so the sector is not irreducible"
        )


def check_sector(model, sector):
    """Everything that identifies the sector must agree; returns the reference state."""
    n = model.n
    name = sector["name"]
    symmetries = [int(s["mask"], 16) for s in sector["symmetries"]]
    values = [int(s["value"]) for s in sector["symmetries"]]
    if any(v not in (1, -1) for v in values):
        reject(f"sector {name}: a symmetry eigenvalue is not +-1")
    check_stabilizers(model, symmetries, values)
    words = list(zip(symmetries, values))

    if int(sector["dimension"]) != 1 << (n - len(symmetries)):
        reject(
            f"sector {name}: dimension {sector['dimension']} is not 2^{n - len(symmetries)}, "
            "what its symmetry generators leave"
        )

    # The reference state: Z-type conditions fix a basis state, X-type ones project it.
    reference = sector["reference"]
    z_conditions = [
        (int(c["mask"], 16), int(c["eigenvalue"])) for c in reference["conditions"] if c["type"] == "z"
    ]
    x_conditions = [
        (int(c["mask"], 16), int(c["eigenvalue"])) for c in reference["conditions"] if c["type"] == "x"
    ]
    for s, v in words:
        implied = product_value(z_conditions, s)
        if implied is None:
            reject(
                f"wrong sector {name}: its reference conditions do not fix Z~^{s:#x}, so they "
                "do not say which sector the reference state is in"
            )
        if implied != v:
            reject(
                f"wrong sector {name}: its reference state has Z~^{s:#x} = {implied}, "
                f"the sector declares {v}"
            )
    b0 = solve([(m, int(e < 0)) for m, e in z_conditions + words], n)
    if b0 is None:
        reject(f"wrong sector {name}: no basis state satisfies its reference conditions")
    for m, e in x_conditions:
        for s, v in words:
            if popparity(m & s):
                reject(
                    f"wrong sector {name}: the reference condition X~^{m:#x} = {e} leaves the "
                    f"sector (it anticommutes with Z~^{s:#x})"
                )
        for z, _ in z_conditions:
            if popparity(m & z):
                reject(f"sector {name}: reference conditions X~^{m:#x} and Z~^{z:#x} anticommute")
    state = {b0: 1.0}
    for m, e in x_conditions:
        nxt = dict(state)
        for b, a in state.items():
            nxt[b ^ m] = nxt.get(b ^ m, 0.0) + e * a
        state = {b: a for b, a in nxt.items() if a != 0.0}
    if not state:
        reject(f"sector {name}: the reference conditions have no common eigenstate")

    # Wilson loops: what the generators say each loop is in this sector.
    declared = sector.get("wilson", {})
    for loop, word in model.loops.items():
        if loop not in declared:
            reject(f"sector {name}: no value for the Wilson loop {loop}")
        want = None
        if word is not None:
            sign, mask = word
            value = product_value(words, mask)
            want = None if value is None else sign * value
        if declared[loop] != want:
            reject(f"wrong sector {name}: {loop} = {declared[loop]}, its generators give {want}")
    for loop in declared:
        if loop not in model.loops:
            reject(f"sector {name}: unknown Wilson loop {loop}")

    # Translation: preserves every generator's value and has the declared period.
    for s, v in words:
        sign, image = model.translate_mask(s)
        value = product_value(words, image)
        if value is None or sign * value != v:
            reject(f"sector {name}: the translation does not preserve Z~^{s:#x} = {v}")
    for m in sector["momenta"]:
        label, q = m["label"], int(m["quantum_number"])
        expected = {"0": 0, "pi": model.period // 2}.get(label)
        if expected is None or (label == "pi" and model.period % 2):
            reject(f"sector {name}: momentum {label!r} does not exist on {model.period} cells")
        if q != expected:
            reject(f"sector {name}: momentum {label} has quantum number {q}, not {expected}")
    return symmetries, values, state


def check_translation(model):
    """T^period = 1 and T H T^-1 = H at every point, word by word."""
    probe = [1 << k for k in range(model.n)] + [0]
    for b in probe:
        c = b
        for _ in range(model.period):
            c = model.translate(c)
        if c != b:
            reject(f"the translation does not have period {model.period}")
    for kind in ("z", "x"):
        for m in model.active[kind]:
            if kind == "z":
                sign, image = model.translate_mask(m)
            else:
                # T X~^{m} T^-1 = X~^{M m}: the constant cancels.
                image, sign = 0, 1
                for bit, column in enumerate(model.columns):
                    if m >> bit & 1:
                        image ^= column
            for p in model.points:
                here, there = p[kind].get(m, Fraction(0)), p[kind].get(image, Fraction(0))
                if sign * here != there:
                    reject(f"the translation does not commute with H (word {m:#x} at t = {p['t']})")


# --- QuSpin -------------------------------------------------------------------------------


def quspin_basis(model, symmetries, values, momentum_q):
    from numba import carray, cfunc
    from quspin.basis import user_basis
    from quspin.basis.user import (
        map_sig_32,
        map_sig_64,
        op_sig_32,
        op_sig_64,
        pre_check_state_sig_32,
        pre_check_state_sig_64,
    )

    n = model.n
    wide = n > 31
    dtype = np.uint64 if wide else np.uint32
    op_sig, map_sig, check_sig = (
        (op_sig_64, map_sig_64, pre_check_state_sig_64)
        if wide
        else (op_sig_32, map_sig_32, pre_check_state_sig_32)
    )

    # QuSpin's site i is bit N-1-i of the state; the export's bit k is site N-1-k.
    @cfunc(op_sig)
    def op(op_struct_ptr, op_str, site_ind, N, args):
        op_struct = carray(op_struct_ptr, 1)[0]
        err = 0
        site_ind = N - site_ind - 1
        n_bit = (op_struct.state >> site_ind) & 1
        if op_str == 120:  # "x"
            op_struct.state ^= 1 << site_ind
        elif op_str == 122:  # "z"
            op_struct.matrix_ele *= 1.0 - 2.0 * n_bit
        else:
            op_struct.matrix_ele = 0
            err = -1
        return err

    # args: count, then (mask, parity) pairs; a state passes if |mask & s| = parity for all.
    @cfunc(check_sig)
    def pre_check(s, N, args):
        count = args[0]
        for k in range(count):
            x = s & args[1 + 2 * k]
            p = 0
            for bit in range(N):
                p ^= (x >> bit) & 1
            if p != args[2 + 2 * k]:
                return 0
        return 1

    # args: N columns then the constant; sign_ptr untouched (a permutation).
    @cfunc(map_sig)
    def translation(x, N, sign_ptr, args):
        out = args[N]
        for bit in range(N):
            if (x >> bit) & 1:
                out ^= args[bit]
        return out

    check_args = [len(symmetries)]
    for s, v in zip(symmetries, values):
        check_args += [s, int(v < 0)]
    blocks = {
        "T_block": (
            translation,
            model.period,
            momentum_q,
            np.array(model.columns + [model.shift], dtype=dtype),
        )
    }
    return user_basis(
        dtype,
        n,
        dict(op=op, op_args=np.array([], dtype=dtype)),
        allowed_ops=set("xz"),
        sps=2,
        pre_check_state=(pre_check, np.array(check_args, dtype=dtype)),
        **blocks,
    )


def site_list(mask, n):
    return [n - 1 - k for k in range(n) if mask >> k & 1]


def quspin_hamiltonian(model, basis, point):
    """The block at one point, one sparse matrix per word, and the sum of the coefficients
    QuSpin drops (at most 10 eps each), which moves the eigenvalues by at most that sum."""
    from quspin.operators import hamiltonian

    n = model.n
    terms, dropped = [], 0.0
    for kind in ("z", "x"):
        for m, exact_c in sorted(point[kind].items()):
            # Rounding the exact coefficient is part of the matrix element's rounding.
            c = float(exact_c)
            if c == 0.0:
                continue
            if abs(c) <= QUSPIN_DROP:
                dropped += abs(exact_c)
                continue
            sites = site_list(m, n)
            # The momentum phases e^{ikr} are +-1 only up to rounding: build in complex
            # arithmetic and require the block to be real, as it is at k = 0 and k = pi.
            matrix = hamiltonian(
                [[kind * len(sites), [[c] + sites]]],
                [],
                basis=basis,
                dtype=np.complex128,
                check_herm=False,
                check_symm=False,
                check_pcon=False,
            ).tocsr()
            imaginary = float(abs(matrix.imag).max()) if matrix.nnz else 0.0
            if imaginary > 1e-12 * max(1.0, abs(c)):
                reject(f"the block has complex matrix elements (|Im| = {imaginary:.1e})")
            matrix = matrix.real.tocsr()
            matrix.eliminate_zeros()
            terms.append(matrix)
    return terms, float(dropped)


def certified_errors(terms, vectors, values, dropped):
    """For each column v (an approximate eigenvector, value E) a bound on the distance from E
    to the spectrum of the exact block: ||H v - E v|| / ||v||, with H v summed word by word
    in extended precision so the error of the f64 sum of H is measured rather than bounded,
    plus what rounding is left -- the matrix elements (a coefficient times a phase and a
    ratio of orbit norms: 8 u relative), each word's product with v, and the extended sums."""
    u = np.finfo(float).eps / 2
    ul = np.finfo(np.longdouble).eps / 2
    dim = vectors.shape[0]
    norms = np.linalg.norm(vectors, axis=0)
    v = vectors / norms
    accumulated = np.zeros(v.shape, dtype=np.longdouble)
    product_error = np.zeros(v.shape)
    magnitude = np.zeros(v.shape)  # |H| |v|, the scale of every rounding
    one_norm, inf_norm = np.zeros(dim), np.zeros(dim)
    for m in terms:
        absolute = abs(m)
        accumulated += (m @ v).astype(np.longdouble)
        per_row = int(np.diff(m.indptr).max()) if m.nnz else 0
        gamma = per_row * u / (1 - per_row * u)
        scale = absolute @ abs(v)
        magnitude += scale
        product_error += gamma * scale
        one_norm += np.asarray(absolute.sum(axis=0)).ravel()
        inf_norm += np.asarray(absolute.sum(axis=1)).ravel()
    accumulated -= values.astype(np.longdouble) * v.astype(np.longdouble)
    # Divided by ||v||, which the f64 normalization leaves only near 1.
    vl = v.astype(np.longdouble)
    residual = np.sqrt(
        np.sum(accumulated * accumulated, axis=0) / np.sum(vl * vl, axis=0)
    ).astype(float)
    # ||delta H|| <= 8u || |H| || <= 8u sqrt(||H||_1 ||H||_inf), the sums inflated for their
    # own rounding.
    inflate = 1 + 4 * (len(terms) + dim) * u
    elements = 8 * u * np.sqrt(one_norm.max(initial=0.0) * inf_norm.max(initial=0.0)) * inflate
    extended = (len(terms) + 2) * ul * (np.linalg.norm(magnitude, axis=0) + abs(values))
    return (
        residual * (1 + 4 * u)
        + np.linalg.norm(product_error, axis=0) * inflate
        + elements
        + extended * inflate
        + dropped
    )


def in_level(values, errors):
    """The levels the lowest cannot be told apart from: within both their error bounds."""
    return np.abs(values - values[0]) <= 2 * (errors[0] + errors)


def lowest(terms, dropped, v0):
    """The lowest eigenvalue of the block, its certified error, and the weight of v0 in the
    lowest level (all of it if the level is degenerate)."""
    from scipy.sparse.linalg import eigsh

    matrix = sum(terms[1:], terms[0]).tocsr() if terms else None
    dim = len(v0)
    if matrix is None:
        values, vectors = np.zeros(dim), np.eye(dim)
    elif dim <= DENSE_LIMIT:
        values, vectors = np.linalg.eigh(matrix.toarray())
    else:
        k = 2
        while True:
            values, vectors = eigsh(
                matrix, k=k, which="SA", v0=v0, tol=1e-14, ncv=min(dim, max(40, 2 * k + 1))
            )
            order = np.argsort(values)
            values, vectors = values[order], vectors[:, order]
            level = in_level(values, certified_errors(terms, vectors, values, dropped))
            # The whole lowest level must be among the vectors found.
            if not level[-1] or 2 * k >= dim:
                break
            k *= 2
        if level[-1]:
            values, vectors = np.linalg.eigh(matrix.toarray())
    errors = certified_errors(terms, vectors, values, dropped)
    level = in_level(values, errors)
    overlap = float(np.linalg.norm(vectors[:, level].T @ v0) ** 2)
    return float(values[0]), float(errors[0]), overlap


def solve_sw(doc, argv, version):
    from math import prod
    from quspin.basis import spinless_fermion_basis_1d, spin_basis_1d, boson_basis_1d
    from scipy.sparse import csr_matrix, eye, kron, diags
    from scipy.sparse.linalg import eigsh

    nf, nb = len(doc["modes"]), len(doc["bosons"])
    fermions = spinless_fermion_basis_1d(nf, Nf=doc["particles"]) if nf else None
    bosons = boson_basis_1d(nb, sps=doc["boson_cutoff"] + 1) if nb else None
    spin_groups = {}
    for i, site in enumerate(doc["spins"]):
        spin_groups.setdefault(site["two_s"], []).append(i)
    spins = []
    for twice, sites in spin_groups.items():
        label = str(Fraction(twice, 2))
        basis = spin_basis_1d(len(sites), S=label, pauli=0)
        spins.append((basis, sites, twice))
    dim = prod(int(b.Ns) for b in [fermions, bosons] if b is not None)
    dim *= prod(int(b.Ns) for b, _, _ in spins)
    keep = None
    if doc["physical"]:
        if list(spin_groups) != [1]:
            reject("encoded local spaces require qubits")
        basis, sites, _ = spins[0]
        valid = np.ones(basis.Ns, dtype=bool)
        for start, size in doc["physical"].items():
            bits = max(1, (size - 1).bit_length())
            state = sum(((basis.states >> (len(sites) - int(start) - i - 1)) & 1) << i
                        for i in range(bits))
            valid &= state < size
        keep = np.flatnonzero(np.tile(valid, dim // basis.Ns))
    dimension = dim if keep is None else len(keep)
    levels = doc["levels"]
    if levels > dimension:
        reject("more requested levels than states in the SW sector")

    def op(basis, word, indices):
        if not word:
            return eye(basis.Ns, format="csr")
        data, row, col = basis.Op(word, indices, 1.0, np.float64)
        return csr_matrix((data, (row, col)), shape=(basis.Ns, basis.Ns))

    def term_matrix(term):
        factors = []
        if fermions is not None:
            c, a = term["create"], term["annihilate"]
            if doc["particles"] is not None and len(c) != len(a):
                reject("the Hamiltonian does not conserve fermion number")
            factors.append(op(fermions, "+" * len(c) + "-" * len(a), c + a))
        if bosons is not None:
            word, indices = "", []
            for f in term["bose"]:
                word += "+" * f["create"] + "-" * f["annihilate"]
                indices.extend([f["mode"]] * (f["create"] + f["annihilate"]))
            factors.append(op(bosons, word, indices))
        for basis, sites, twice in spins:
            word, indices = "", []
            mask = None
            for f in term["spin"]:
                if f["spin"] not in sites:
                    continue
                i = sites.index(f["spin"])
                power = (twice + 1) ** (len(sites) - 1 - i)
                weight = (basis.states // power) % (twice + 1)
                selected = weight == (twice + f["m2"]) // 2
                mask = selected if mask is None else mask & selected
                word += ("+" if f["shift"] > 0 else "-") * abs(f["shift"])
                indices.extend([i] * abs(f["shift"]))
            matrix = op(basis, word, indices)
            factors.append(matrix if mask is None else matrix @ diags(mask.astype(float)))
        matrix = factors[0] if factors else eye(1, format="csr")
        for factor in factors[1:]:
            matrix = kron(matrix, factor, format="csr")
        return matrix

    def block(terms):
        matrix = csr_matrix((dim, dim), dtype=complex)
        scale = 0.
        for term in terms:
            c = complex(float(exact(term["re"])), float(exact(term["im"])))
            part = c * term_matrix(term)
            scale += float(abs(part).sum(axis=1).max())
            matrix += part
        if keep is not None:
            outside = np.ones(dim, dtype=bool)
            outside[keep] = False
            leakage = matrix[outside, :][:, keep]
            if leakage.nnz and abs(leakage.data).max() > 64 * np.finfo(float).eps * scale:
                reject("SW coefficient leaves the physical encoding")
            matrix = matrix[keep, :][:, keep]
        return matrix, scale

    h0, base_scale = block(doc["h0"])
    ray = list(map(exact, doc["ray"]))

    def series(key):
        return [(sum(e), prod(x**p for x, p in zip(ray, e, strict=True)), *block(terms))
                for e, terms in doc[key] if terms]

    def spectrum(terms, t):
        matrix, scale = h0.copy(), base_scale
        for degree, weight, part, norm in terms:
            factor = float(weight * t**degree)
            matrix += factor * part
            scale += abs(factor) * norm
        noise = 64 * np.finfo(float).eps * max(1., scale)
        if not np.isfinite(scale) or abs(matrix - matrix.getH()).max() > noise:
            reject("nonfinite or non-Hermitian SW matrix")
        if dimension <= 512:
            vals, vecs = np.linalg.eigh(matrix.toarray())
        else:
            if levels >= dimension - 1:
                reject("request fewer low-lying levels for sparse ED")
            if not matrix.imag.count_nonzero():
                matrix = matrix.real
            vals, vecs = eigsh(matrix, k=levels, which="SA", tol=1e-13)
        indices = np.argsort(vals)[:levels]
        vals, vecs = vals[indices], vecs[:, indices]
        errors = np.linalg.norm(matrix @ vecs - vecs * vals, axis=0) + noise
        return np.column_stack((vals, errors)).tolist()

    bare, effective = series("bare"), series("effective")
    spectra = [{"t": t, "bare": spectrum(bare, exact(t)),
                "effective": spectrum(effective, exact(t))} for t in doc["points"]]
    report = {"schema": "weyl.sw-ed-energies", "solver": f"QuSpin {version}",
              "model": doc, "dimension": dimension, "spectra": spectra}
    if len(argv) == 3 and argv[2] != "-":
        with open(argv[2], "w", encoding="utf-8") as out:
            json.dump(report, out, allow_nan=False)
    else:
        print(json.dumps(report, allow_nan=False))
    return 0


def main(argv):
    if len(argv) not in (2, 3):
        raise SystemExit(__doc__)
    with open(argv[1], encoding="utf-8") as handle:
        doc = json.load(handle)
    import quspin

    try:
        if doc.get("schema") == "weyl.sw-ed-model":
            return solve_sw(doc, argv, quspin.__version__)
        model = Model(doc)
        check_translation(model)
        checked = [(s, check_sector(model, s)) for s in doc["sectors"]]
    except Rejected as why:
        print(f"rejected: {why}")
        return 2

    blocks, worst, comparisons = [], 0.0, 0
    for sector, (symmetries, values, state) in checked:
        for momentum in sector["momenta"]:
            basis = quspin_basis(model, symmetries, values, int(momentum["quantum_number"]))
            # The reference state in the full space, projected onto the block.
            full = np.zeros(1 << model.n)
            for b, a in state.items():
                full[(1 << model.n) - 1 - b] = a  # QuSpin lists the full basis in descending order
            full /= np.linalg.norm(full)
            v0 = basis.project_to(full, sparse=False).ravel().real
            weight = float(np.linalg.norm(v0))
            if weight < 1e-12:
                print(
                    f"rejected: the reference state of sector {sector['name']} has no weight "
                    f"at momentum {momentum['label']}"
                )
                return 2
            v0 = v0 / weight
            energies = []
            for p in model.points:
                try:
                    terms, dropped = quspin_hamiltonian(model, basis, p)
                except Rejected as why:
                    print(f"rejected: sector {sector['name']} k = {momentum['label']}: {why}")
                    return 2
                value, error, overlap = lowest(terms, dropped, v0)
                constant = float(p["constant"])
                energy = value + constant
                eps = np.finfo(float).eps
                # The certified error of the block's eigenvalue, plus the rounding of the
                # constant and of adding it back.
                error += eps * (abs(value) + abs(constant))
                energies.append(
                    {"t": p["t"], "value": energy, "error": error, "reference_overlap": overlap}
                )
                print(
                    f"{sector['name']:<13} k = {momentum['label']:<2} dim {basis.Ns:>8}  "
                    f"t = {p['t']}  E = {energy:+.15f}  |Hv-Ev| = {error:.1e}  "
                    f"<ref|v> = {overlap:.3f}"
                )
            # At every t the lowest level must be the one issuing from the reference state:
            # at the smallest t it names the sector's level, and at the others a level
            # crossing would hand the series another branch.
            for e in energies:
                if e["reference_overlap"] < MIN_OVERLAP:
                    print(
                        f"rejected: wrong sector {sector['name']} k = {momentum['label']}: its "
                        f"reference state has weight {e['reference_overlap']:.3f} in the "
                        f"lowest level at t = {e['t']}"
                    )
                    return 2
            expected = sector.get("expected", {}).get(momentum["label"])
            if expected is not None:
                difference = abs(energies[0]["value"] - expected)
                worst = max(worst, difference)
                comparisons += 1
                print(f"{'':<13} oracle {expected:+.15f}  |diff| = {difference:.2e}")
            blocks.append(
                {
                    "sector": sector["name"],
                    "band": sector.get("band"),
                    "momentum": momentum["label"],
                    "symmetry_generators": [f"{m:#x}" for m in symmetries],
                    "symmetry_values": values,
                    "wilson": sector.get("wilson", {}),
                    "dimension": int(basis.Ns),
                    "energies": energies,
                }
            )

    if len(argv) == 3:
        out = {
            "schema": "weyl.ed-energies",
            "solver": f"QuSpin {quspin.__version__} user_basis",
            "ray": doc.get("ray", []),
            # The Hamiltonian these eigenvalues belong to, as it was given.
            "model": {k: doc.get(k) for k in MODEL_KEYS},
            "blocks": blocks,
        }
        with open(argv[2], "w", encoding="utf-8") as handle:
            json.dump(out, handle, indent=1)
    if comparisons:
        print(f"largest difference from the oracle: {worst:.2e} (tolerance {TOLERANCE:.0e})")
        return 0 if worst <= TOLERANCE else 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
