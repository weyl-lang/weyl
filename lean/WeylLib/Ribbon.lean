/-
The ribbon operator algebra of a finite group, as Weyl statements are translated into it
(arXiv:2504.19512 Eqs. 8, 31, 37, 41, 104).

An element is a function `G × G → k`, the coefficient of each basis element `F[g, h]`.
Everything is computable, so that statements about a concrete group can be evaluated by
`decide` and compared with the Weyl kernel's own evaluation.
-/
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Group.Subgroup.Basic
import Mathlib.Algebra.Field.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.ZMod.Basic
import Mathlib.GroupTheory.Perm.Basic
import Mathlib.GroupTheory.SpecificGroups.Dihedral
import Mathlib.GroupTheory.SpecificGroups.Quaternion
import Mathlib.Tactic.DeriveFintype
import Mathlib.Tactic.Group
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Abel

namespace WeylLib

variable {G : Type*} [Group G]

/-! ### Labels: the action of `S` and `T` on basis elements `F[g, h]` -/

/-- `S[F[g, h]] = F[h, g⁻¹]`. -/
def labelS (p : G × G) : G × G := (p.2, p.1⁻¹)

/-- `T[F[g, h]] = F[g, g h]`. -/
def labelT (p : G × G) : G × G := (p.1, p.1 * p.2)

@[simp] theorem labelS_mk (g h : G) : labelS (g, h) = (h, g⁻¹) := rfl

@[simp] theorem labelT_mk (g h : G) : labelT (g, h) = (g, g * h) := rfl

/-! ### The algebra -/

/-- An element of `Ribbon(G)` with coefficients in `k`: the coefficient of each `F[g, h]`. -/
abbrev Ribbon (G : Type*) (k : Type*) := G × G → k

namespace Ribbon

variable {k : Type*}

/-- The basis element `F[g, h]`. -/
def basis [DecidableEq G] [Zero k] [One k] (g h : G) : Ribbon G k :=
  fun p => if p = (g, h) then 1 else 0

/-- The modular `S` transformation: the coefficient of `F[g, h]` moves to `F[h, g⁻¹]`. -/
def S (a : Ribbon G k) : Ribbon G k := fun p => a (p.2⁻¹, p.1)

/-- The modular `T` transformation: the coefficient of `F[g, h]` moves to `F[g, g h]`. -/
def T (a : Ribbon G k) : Ribbon G k := fun p => a (p.1, p.1⁻¹ * p.2)

/-- The product on a common path: `F[g, h] F[g', h'] = δ_{g,g'} F[g, h h']`. -/
def mul [Fintype G] [Semiring k] (a b : Ribbon G k) : Ribbon G k :=
  fun p => ∑ x : G, a (p.1, x) * b (p.1, x⁻¹ * p.2)

/-- The vacuum `Ω = 1/|G| Σ_h F[1, h]`. -/
def vacuum [Fintype G] [DecidableEq G] [DivisionRing k] : Ribbon G k :=
  fun p => if p.1 = 1 then (Fintype.card G : k)⁻¹ else 0

/-- The boundary element `A_H = 1/|H| Σ_{h₁, h₂ ∈ H} F[h₁, h₂]` of a subgroup. -/
def boundary [DivisionRing k] (H : Subgroup G) [DecidablePred (· ∈ H)] [Fintype H] :
    Ribbon G k :=
  fun p => if p.1 ∈ H ∧ p.2 ∈ H then (Fintype.card H : k)⁻¹ else 0

end Ribbon

end WeylLib
