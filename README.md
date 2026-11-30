# Weyl

Weyl is a language and compiler for theoretical condensed-matter physics. A program
states a model the way a paper does: lattice, fields, Hamiltonian, and the claims made
about them. The compiler checks those claims, carries out the derivation exactly, and
labels every result with the error it carries.

```weyl
model  Hubbard dimer: superexchange by a Schrieffer-Wolff expansion

units  U = 1
given  Λ : open chain of 2 sites
given  c↑, c↓ : fermion on vertices(Λ)
given  U : energy
given  t : small parameter

define H₀ ≔ U Σ_i c↑†_i c↑_i c↓†_i c↓_i
define V  ≔ − t Σ_i (c↑†_i c↑_{i+1} + c↑†_{i+1} c↑_i + c↓†_i c↓_{i+1} + c↓†_{i+1} c↓_i)
define H  ≔ H₀ + V

claim  H : Hermitian

expand H_eff ≔ SW of H around H₀ to O(t⁵)

compare H_eff with exact spectrum
```

```console
$ weylc explain examples/hubbard_dimer_sw.weyl
H     : Hermitian operator, support {i, i@(1,0)}, exact
H_eff : Hermitian operator, support {i, i@(1,0)}, + O(t^5)

$ weylc run examples/hubbard_dimer_sw.weyl
...
verdict [oracle.sw_spectrum]: Pass
```

`H_eff` has the type "Hermitian operator, correct up to O(t⁵)". The final comparison is
made by an oracle that shares no code with the expansion.

Documentation: <https://www.weyl-lang.org>

## Status

Version 0.1.0 is a preview. These workflows run end to end and are covered by tests:

- **Toric-code boundaries.** Static checks of commutation, Hermiticity, locality and
  anyon condensation; pCUT series to 14th order by linked-cluster expansion; comparison
  with the exact free-fermion solution and with exact diagonalization; dlog-Padé
  extrapolation with the approximant spread reported as a diagnostic, not an error
  bound, so `require uncertainty of … < ε` is not satisfied by approximant agreement
  (`examples/toric_boundary.weyl`).
- **Gauge models and quantum doubles.** `stack`, `couple`, `gauge` and `dual`
  combinators; boundaries of non-abelian `D(G)` from Lagrangian algebras
  (`examples/toric_gauge_combinators.weyl`, `examples/quantum_double_boundary.weyl`).
- **Fermion, boson and Majorana algebras.** Hermiticity and (anti)commutator claims are
  decided by exact normal ordering (`examples/holstein_majorana_algebra.weyl`).
- **Schrieffer–Wolff expansions** on finite fermion clusters, to any order, in several
  small parameters, with non-equidistant spectra (`examples/hubbard_dimer_sw.weyl`,
  `examples/two_orbital_sw.weyl`).
- **Symmetry claims.** Point-group irreps of Brillouin-zone functions, nodal lines, and
  spin-group selection rules for expectation values and response tensors
  (`examples/altermagnet_selection.weyl`).
- **Theorems.** Universally quantified statements are translated to Lean 4 and decided
  by Lean's kernel (`examples/ribbon_boundary.weyl`, `weylc theorem`, `weylc diagram`).

Known limits of this version: lattices are square lattices and finite chains;
Schrieffer–Wolff clusters are one-dimensional with at most 16 fermion modes; point groups
are the subgroups of m-3m; symmetry claims are checked as stated and are not yet derived
from a momentum-space Hamiltonian. The documentation marks every feature that is designed
but not implemented with a *Draft* badge.

## Install

Weyl needs a recent stable Rust toolchain (edition 2024).

```console
$ git clone https://github.com/weyl-lang/weyl.git
$ cd weyl
$ cargo install --path crates/weylc --locked
$ weylc check examples/toric_boundary.weyl
ok: `examples/toric_boundary.weyl` passed all static checks
```

The default build is pure Rust. Optional pieces need more:

| Feature | Requirement |
| --- | --- |
| `weylc theorem`, `weylc diagram --lean` | Lean 4 via `elan`; run `lake exe cache get && lake build` in `lean/` |
| `weylc export-ed` cross-check script | Python 3 with NumPy and SciPy |
| `weyl-ffi` features `eigen`, `lapack`, `python` | Eigen headers and a C++17 compiler; libclang and LAPACK; Python development files |

## Using `weylc`

| Command | Purpose |
| --- | --- |
| `weylc check FILE` | Parse and run all static checks |
| `weylc explain FILE` | Show the inferred type and error tag of every declared name |
| `weylc run FILE` | Run the expansions, estimates and oracle comparisons of the program |
| `weylc fmt FILE` | Print the program in canonical form |
| `weylc dump-ir --emit hir\|sir FILE` | Print an intermediate representation |
| `weylc theorem`, `weylc diagram` | Prove statements with the Lean backend |
| `weylc mcp`, `weylc replay` | Serve the scheduling sandbox to an LLM; replay a recorded session |

Run `weylc help` for the full list.

## Repository layout

| Path | Contents |
| --- | --- |
| `crates/weyl-syntax` | Lexer, lossless parser, formatter, diagnostics |
| `crates/weyl-types` | The type system: operator types, error tags, typing rules, symmetry |
| `crates/weyl-hir` | Elaboration from syntax to typed IR, and lowering to the symbolic IR |
| `crates/weyl-canonical` | Exact normal forms: Pauli, Majorana, fermion and boson algebras |
| `crates/weyl-topo` | Finite groups, characters, quantum doubles, fusion categories |
| `crates/weyl-num` | Rationals, finite fields, cyclotomic numbers, polynomial solving |
| `crates/weyl-cas`, `crates/weyl-series`, `crates/weyl-egraph` | Term streams, perturbative expansions, verified rewriting |
| `crates/weyl-tir`, `crates/weyl-jit-clif`, `crates/weyl-mlir` | Numerical kernels and code generation |
| `crates/weyl-oracle` | Independent references: free fermions, exact diagonalization, spectra |
| `crates/weyl-lean`, `lean/` | Translation to Lean 4 and the supporting Lean library |
| `crates/weyl-mcp`, `crates/weyl-neural-rt`, `crates/weyl-ffi` | Scheduling sandbox, neural estimators, foreign interfaces |
| `crates/weylc` | The `weylc` command-line driver |
| `examples/` | Example programs |

## Development

```console
$ cargo test --workspace
$ cargo clippy --workspace --all-targets
$ cargo run -p xtask -- check-layers
```

`check-layers` enforces the dependency order between crates, including that
`weyl-oracle` never depends on the code it referees.

## License

MIT. See [LICENSE](LICENSE).
