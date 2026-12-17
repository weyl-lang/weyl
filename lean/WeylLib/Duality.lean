import Mathlib.Analysis.Complex.Basic
import Mathlib.RepresentationTheory.Character
/-
Milestone L3. Creating and probing in the quantum double `D(G)` for finite groups.
See Li–Yang–Dong, Phys. Rev. B 113, 035150 (2026) (arXiv:2504.19512), Section IV.2,
Eqs. (23), (28), (40), (66)–(68).

We trace the closed-ribbon operators over internal anyon indices. The resulting
character-valued operators satisfy the traced form of Eq. (40). The matrix-indexed
operators that resolve individual internal states are outside the scope of this proof.

## Formulation

An anyon `[C, R]` of `D(G)` is a conjugacy class `C` with representative `r_C` and an
irreducible character `χ_R` of the centralizer `Z(r_C)`. Transporting `χ_R` along `C` gives a
function of two group elements

  `φ_{[C,R]}(g, h) = χ_R(p⁻¹ h p)`  if `g = p r_C p⁻¹ ∈ C` and `h ∈ Z(g)`,  and `0` otherwise,

which does not depend on the choice of `p`. This is the character of the `D(G)`-module
`[C, R]`. The traced operators have the following coefficients.

  creating (Eq. 28)  `M = Σ_p Σ_{z ∈ Z(r_C)} χ_R(z) F[p z p⁻¹, p r_C p⁻¹]`
      has coefficient `φ(h, g)` at `F[g, h]`;
  probing (Eq. 23)   `P = (|C| d_R / |G|) Σ_p Σ_z conj χ_R(z) F[p r_C p⁻¹, p z p⁻¹]`
      has coefficient `(|C| d_R / |G|) conj φ(g, h)` at `F[g, h]`,

because `(p, z) ↦ (p r_C p⁻¹, p z p⁻¹)` is a bijection from (transversal) × `Z(r_C)` onto
the pairs `(g, h)` with `g ∈ C`, `h ∈ Z(g)`. The quantum dimension is
`|C| d_R = Σ_g φ(g, 1)`.

`DoubleCharacters G k A` axiomatizes a family `φ : A → G → G → k` by the four standard
properties of the irreducible characters of `D(G)` (simultaneous conjugation invariance,
support on commuting pairs, `χ(z⁻¹) = conj χ(z)`, and column orthogonality), and the duality
is proved from these alone. `CentralizerCharacters` then *constructs* such a family from
ordinary character tables of the centralizers `Z(r_C)`. Column orthogonality follows by
inverting the weighted character table and counting conjugations.
-/
import Mathlib.Algebra.Star.BigOperators
import WeylLib.Ribbon

namespace WeylLib

open Finset

variable {G : Type*} [Group G] [Fintype G] [DecidableEq G]
variable {k : Type*} [Field k] [StarRing k]
variable {A : Type*} [Fintype A]

/-- The number of `u` conjugating the pair `(g, h)` to the pair `(x, y)` simultaneously. -/
def conjCount (g h x y : G) : ℕ :=
  #{u : G | u * g * u⁻¹ = x ∧ u * h * u⁻¹ = y}

omit [StarRing k] in
/-- Summing against `conjCount` is summing over the simultaneous conjugates. -/
theorem sum_mul_conjCount (f : G → G → k) (g h : G) :
    ∑ x, ∑ y, f x y * (conjCount g h x y : k) = ∑ u : G, f (u * g * u⁻¹) (u * h * u⁻¹) := by
  have e : ∀ x y : G, (conjCount g h x y : k) =
      ∑ u : G, if u * g * u⁻¹ = x ∧ u * h * u⁻¹ = y then (1 : k) else 0 := by
    intro x y
    simp [conjCount, Finset.sum_boole]
  have step : ∀ u : G, ∑ x, ∑ y,
      f x y * (if u * g * u⁻¹ = x ∧ u * h * u⁻¹ = y then (1 : k) else 0) =
      f (u * g * u⁻¹) (u * h * u⁻¹) := by
    intro u
    rw [Finset.sum_eq_single (u * g * u⁻¹), Finset.sum_eq_single (u * h * u⁻¹)]
    · simp
    · intro y _ hy
      simp [Ne.symm hy]
    · simp
    · intro x _ hx
      simp [Ne.symm hx]
    · simp
  simp_rw [e, Finset.mul_sum]
  rw [← Finset.sum_congr rfl fun u _ => step u]
  rw [Finset.sum_comm (s := (univ : Finset G)) (t := (univ : Finset G))
    (f := fun u x => ∑ y, f x y * if u * g * u⁻¹ = x ∧ u * h * u⁻¹ = y then (1 : k) else 0)]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [Finset.sum_comm]

/-- The irreducible characters of the quantum double `D(G)`, as functions on pairs:
`φ a g h` is the character `χ^g_R(h)` of the anyon `a = [C, R]`, transported to `g ∈ C` and
evaluated at `h ∈ Z(g)`, and zero when `g ∉ C` or `h ∉ Z(g)`. -/
structure DoubleCharacters (G : Type*) [Group G] [Fintype G] [DecidableEq G]
    (k : Type*) [Field k] [StarRing k] (A : Type*) [Fintype A] where
  /-- `φ a g h = χ^g_R(h)`. -/
  φ : A → G → G → k
  /-- Transport is by conjugation. -/
  conj_inv : ∀ a x g h, φ a (x * g * x⁻¹) (x * h * x⁻¹) = φ a g h
  /-- The character at `g` lives on the centralizer of `g`. -/
  comm_supp : ∀ a g h, ¬ Commute g h → φ a g h = 0
  /-- `χ(z⁻¹) = conj χ(z)`. -/
  inv_star : ∀ a g h, φ a g h⁻¹ = star (φ a g h)
  /-- Column orthogonality of the characters of `D(G)`: on a commuting pair,
  `Σ_a χ_a(g, h) conj χ_a(x, y)` is the number of simultaneous conjugations of `(g, h)` to
  `(x, y)` (the order of the stabilizer if the pairs are conjugate, and zero otherwise). -/
  col_orth : ∀ g h x y, Commute g h →
    ∑ a, φ a g h * star (φ a x y) = (conjCount g h x y : k)

namespace DoubleCharacters

variable (D : DoubleCharacters G k A)

/-- The creating operator `M^{[C,R]}` of Eq. (28): the coefficient of `F[g, h]` is
`χ^h_R(g)`. -/
def M (a : A) : Ribbon G k := fun p => D.φ a p.2 p.1

/-- The quantum dimension `|C| d_R = Σ_{g ∈ C} χ^g_R(1)`. -/
def dim (a : A) : k := ∑ g, D.φ a g 1

/-- The probing projector `P^{[C,R]}` of Eq. (23): the coefficient of `F[g, h]` is
`(|C| d_R / |G|) conj χ^g_R(h)`. -/
def P (a : A) : Ribbon G k :=
  fun p => D.dim a / (Fintype.card G : k) * star (D.φ a p.1 p.2)

/-- The modular `S`-matrix of `D(G)`:
`S_{a,b} = (1/|G|) Σ_{g ∈ C_a, h ∈ C_b, gh = hg} conj χ^g_a(h) conj χ^h_b(g)`.
The restrictions on `g`, `h` are carried by the support of `φ`. -/
def Smat (a b : A) : k :=
  (Fintype.card G : k)⁻¹ * ∑ g, ∑ h, star (D.φ a g h) * star (D.φ b h g)

theorem Smat_symm (a b : A) : D.Smat a b = D.Smat b a := by
  unfold Smat
  rw [Finset.sum_comm]
  simp_rw [mul_comm]

theorem S_M_apply (a : A) (g h : G) : Ribbon.S (D.M a) (g, h) = star (D.φ a g h) := by
  simp [Ribbon.S, M, D.inv_star]

/-- Eq. (40), traced: `P^{[C,R]} = (|C| d_R / |G|) · S[M^{[C,R]}]`. -/
theorem P_eq_smul_S_M (a : A) :
    D.P a = (D.dim a / (Fintype.card G : k)) • Ribbon.S (D.M a) := by
  funext ⟨g, h⟩
  simp [P, S_M_apply]

theorem star_φ_swap (a : A) (g h : G) : star (D.φ a g h) = D.φ a g h⁻¹ := (D.inv_star a g h).symm

variable [CharZero k]

omit [StarRing k] [DecidableEq G] in
theorem card_ne_zero : (Fintype.card G : k) ≠ 0 :=
  Nat.cast_ne_zero.mpr Fintype.card_ne_zero

/-- The heart of the duality: averaging against the column orthogonality relation. -/
theorem sum_Smat_mul_φ (a : A) (g h : G) (c : Commute g h) :
    ∑ b, D.Smat b a * D.φ b g h = star (D.φ a h g) := by
  have key : ∀ x y : G, ∑ b, star (D.φ b x y) * D.φ b g h = (conjCount g h x y : k) := by
    intro x y
    rw [← D.col_orth g h x y c]
    exact Finset.sum_congr rfl fun b _ => mul_comm _ _
  calc ∑ b, D.Smat b a * D.φ b g h
      = (Fintype.card G : k)⁻¹ *
          ∑ x, ∑ y, star (D.φ a y x) * ∑ b, star (D.φ b x y) * D.φ b g h := by
        simp only [Smat, Finset.mul_sum, Finset.sum_mul]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun x _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun y _ => ?_
        refine Finset.sum_congr rfl fun b _ => ?_
        ring
    _ = (Fintype.card G : k)⁻¹ * ∑ u : G, star (D.φ a (u * h * u⁻¹) (u * g * u⁻¹)) := by
        simp_rw [key]
        rw [sum_mul_conjCount (fun x y => star (D.φ a y x)) g h]
    _ = star (D.φ a h g) := by
        simp_rw [D.conj_inv]
        rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← mul_assoc,
          inv_mul_cancel₀ card_ne_zero, one_mul]

/-- Eq. (66): `S[M^a] = Σ_b S_{b,a} M^b`, with the unitary modular `S`-matrix of `D(G)`. -/
theorem S_M_eq_sum (a : A) : Ribbon.S (D.M a) = ∑ b, D.Smat b a • D.M b := by
  funext ⟨g, h⟩
  rw [S_M_apply, Finset.sum_apply]
  simp only [Pi.smul_apply, smul_eq_mul, M]
  by_cases c : Commute g h
  · exact (D.sum_Smat_mul_φ a h g c.symm).symm
  · rw [D.comm_supp a g h c, star_zero]
    exact (Finset.sum_eq_zero fun b _ => by rw [D.comm_supp b h g (fun e => c e.symm), mul_zero]).symm

/-- Eq. (67): `P^a = (dim a / |G|) Σ_b S_{a,b} M^b`. -/
theorem P_eq_sum (a : A) :
    D.P a = (D.dim a / (Fintype.card G : k)) • ∑ b, D.Smat a b • D.M b := by
  rw [P_eq_smul_S_M, S_M_eq_sum]
  simp_rw [D.Smat_symm a]

/-- The inverse of Eq. (66): `M^a = Σ_b conj S_{a,b} S[M^b]`. -/
theorem M_eq_sum_S_M (a : A) : D.M a = ∑ b, star (D.Smat a b) • Ribbon.S (D.M b) := by
  funext ⟨g, h⟩
  rw [Finset.sum_apply]
  simp only [Pi.smul_apply, smul_eq_mul, S_M_apply, ← star_mul', M]
  rw [← star_sum]
  by_cases c : Commute g h
  · simp_rw [D.Smat_symm a]
    rw [D.sum_Smat_mul_φ a g h c, star_star]
  · rw [D.comm_supp a h g (fun e => c e.symm)]
    rw [Finset.sum_eq_zero fun b _ => by rw [D.comm_supp b g h c, mul_zero], star_zero]

/-- Eq. (68), second form: `M^a = |G| Σ_b conj S_{a,b} (1 / dim b) P^b`. -/
theorem M_eq_sum_P (a : A) (hdim : ∀ b, D.dim b ≠ 0) :
    D.M a = (Fintype.card G : k) • ∑ b, (star (D.Smat a b) * (D.dim b)⁻¹) • D.P b := by
  rw [M_eq_sum_S_M, Finset.smul_sum]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [P_eq_smul_S_M, smul_smul, smul_smul]
  congr 1
  have h1 := hdim b
  have h2 : (Fintype.card G : k) ≠ 0 := card_ne_zero
  field_simp

omit [CharZero k] in
/-- The creating operator of an anyon of nonzero dimension is not zero. -/
theorem M_ne_zero (a : A) (hdim : D.dim a ≠ 0) : D.M a ≠ 0 := by
  intro e
  apply hdim
  unfold dim
  refine Finset.sum_eq_zero fun g _ => ?_
  have := congrFun e (1, g)
  simpa [M] using this

/-- Eq. (68), first form as printed, `M^a = |G| Σ_b conj S_{a,b} S[M^b]`: its right-hand
side is `|G| M^a`, not `M^a`. -/
theorem printed_first_form_rhs (a : A) :
    (Fintype.card G : k) • ∑ b, star (D.Smat a b) • Ribbon.S (D.M b) =
      (Fintype.card G : k) • D.M a := by
  rw [← M_eq_sum_S_M]

/-- Eq. (68), first form as printed, holds only for the trivial group. -/
theorem printed_first_form_iff (a : A) (hdim : D.dim a ≠ 0) :
    D.M a = (Fintype.card G : k) • ∑ b, star (D.Smat a b) • Ribbon.S (D.M b) ↔
      Fintype.card G = 1 := by
  rw [printed_first_form_rhs]
  constructor
  · intro e
    by_contra hne
    have h1 : ((Fintype.card G : k) - 1) • D.M a = 0 := by
      rw [sub_smul, one_smul, ← e, sub_self]
    rcases smul_eq_zero.mp h1 with h2 | h2
    · apply hne
      have : (Fintype.card G : k) = ((1 : ℕ) : k) := by rw [Nat.cast_one]; exact sub_eq_zero.mp h2
      exact Nat.cast_injective this
    · exact D.M_ne_zero a hdim h2
  · intro e
    rw [e, Nat.cast_one, one_smul]

end DoubleCharacters

/-! ### From the characters of the centralizers to the characters of `D(G)` -/

section CharacterTable

variable {K : Type*} [Field K] [CharZero K] {H I : Type*} [Group H] [Fintype H]
    [Fintype I] [DecidableEq I] (χ : I → H → K)
    (conjInv : ∀ i t g, χ i (t * g * t⁻¹) = χ i g)
    (rowOrth : ∀ i j, (Nat.card H : K)⁻¹ * ∑ g, χ i g * χ j g⁻¹ = if i = j then 1 else 0)
    (cls : H → I) (rep : I → H)
    (classOf : ∀ g, IsConj (rep (cls g)) g)

include conjInv rowOrth classOf in
theorem character_columns (x y : I) :
    ((#{g : H | cls g = x} : K) / Nat.card H) *
      ∑ i, χ i (rep x)⁻¹ * χ i (rep y) =
        if x = y then 1 else 0 := by
  classical
  let weight (c : I) : K := (#{g : H | cls g = c} : K) / Nat.card H
  let T : Matrix I I K := fun i c => χ i (rep c)
  let U : Matrix I I K := fun c i => weight c * χ i (rep c)⁻¹
  have rows : T * U = 1 := by
    ext i j
    have row := rowOrth i j
    rw [Matrix.mul_apply, Matrix.one_apply]
    refine Eq.trans ?_ (row.trans (by split_ifs <;> rfl))
    rw [← Finset.sum_fiberwise Finset.univ cls,
      Finset.mul_sum]
    refine Finset.sum_congr rfl fun c _ => ?_
    have fiber : ∀ g ∈ Finset.univ.filter (fun g => cls g = c),
        χ i g * χ j g⁻¹ =
          χ i (rep c) * χ j (rep c)⁻¹ := by
      intro g hg
      obtain ⟨t, ht⟩ := isConj_iff.mp (classOf g)
      rw [(Finset.mem_filter.mp hg).2] at ht
      rw [← ht]
      simp [mul_inv_rev, ← mul_assoc, conjInv]
    rw [Finset.sum_congr rfl fiber, Finset.sum_const, nsmul_eq_mul]
    dsimp [T, U, weight]
    ring
  have columns : U * T = 1 := mul_eq_one_comm.mp rows
  have col := congrArg (fun m : Matrix I I K => m x y) columns
  change (U * T) x y = (1 : Matrix I I K) x y at col
  rw [Matrix.mul_apply] at col
  simpa [Matrix.mul_apply, Matrix.one_apply, T, U, weight, mul_assoc, ← Finset.mul_sum] using col

private theorem transporter_conj [DecidableEq H] (a b u : H) :
    #{t : H | t * a * t⁻¹ = u * b * u⁻¹} = #{t : H | t * a * t⁻¹ = b} := by
  apply Finset.card_nbij' (fun t => u⁻¹ * t) (fun t => u * t)
  · intro t ht
    simp only [Finset.coe_filter, Set.mem_ofPred_eq, Finset.mem_univ, true_and] at ht ⊢
    simpa [mul_inv_rev, mul_assoc] using congrArg (fun z => u⁻¹ * z * u) ht
  · intro t ht
    simp only [Finset.coe_filter, Set.mem_ofPred_eq, Finset.mem_univ, true_and] at ht ⊢
    simpa [mul_inv_rev, mul_assoc] using congrArg (fun z => u * z * u⁻¹) ht
  · intro t _
    simp
  · intro t _
    simp

omit [Fintype I] in
include classOf in
private theorem class_card_mul_transport [DecidableEq H]
    (complete : ∀ a b, IsConj a b → cls a = cls b) (a b : H) :
    #{g : H | cls g = cls b} * #{t : H | t * a * t⁻¹ = b} =
      if cls a = cls b then Fintype.card H else 0 := by
  classical
  have fiber (g : H) : #{t : H | t * a * t⁻¹ = g} =
      if cls g = cls b then #{t : H | t * a * t⁻¹ = b}
      else #{t : H | t * a * t⁻¹ = g} := by
    split_ifs with e
    · obtain ⟨u, hu⟩ := isConj_iff.mp (((classOf b).symm.trans (e ▸ classOf g)))
      rw [← hu, transporter_conj]
    · rfl
  have count := Finset.sum_fiberwise (Finset.univ : Finset H)
    (fun t => t * a * t⁻¹) (fun t => if cls (t * a * t⁻¹) = cls b then (1 : Nat) else 0)
  have step (g : H) :
      (∑ t ∈ Finset.univ.filter (fun t => t * a * t⁻¹ = g),
        if cls (t * a * t⁻¹) = cls b then 1 else 0 : Nat) =
        if cls g = cls b then #{t : H | t * a * t⁻¹ = b} else 0 := by
    rw [Finset.sum_congr rfl (g := fun _ => if cls g = cls b then (1 : Nat) else 0)
      (fun t ht => by rw [(Finset.mem_filter.mp ht).2]), Finset.sum_const, fiber]
    split_ifs <;> simp_all
  have invariant (t : H) : cls (t * a * t⁻¹) = cls a :=
    (complete _ _ (isConj_iff.mpr ⟨t, rfl⟩)).symm
  simp_rw [step] at count
  simpa [invariant, Finset.sum_ite, Finset.sum_const, nsmul_eq_mul] using count

include conjInv rowOrth classOf in
theorem character_column_transport [DecidableEq H]
    (complete : ∀ a b, IsConj a b → cls a = cls b) (a b : H) :
    ∑ i, χ i b⁻¹ * χ i a =
      (#{t : H | t * a * t⁻¹ = b} : K) := by
  classical
  have col := character_columns χ conjInv rowOrth cls rep classOf (cls b) (cls a)
  have char_at (g : H) (i : I) : χ i g = χ i (rep (cls g)) ∧
      χ i g⁻¹ = χ i (rep (cls g))⁻¹ := by
    obtain ⟨t, ht⟩ := isConj_iff.mp (classOf g)
    constructor <;> conv_lhs => rw [← ht]
    all_goals simp [mul_inv_rev, ← mul_assoc, conjInv]
  simp_rw [(char_at a _).1, (char_at b _).2]
  have pos : 0 < #{g : H | cls g = cls b} := Finset.card_pos.mpr ⟨b, by simp⟩
  have hn : (#{g : H | cls g = cls b} : K) ≠ 0 := by exact_mod_cast pos.ne'
  have hg : (Nat.card H : K) ≠ 0 := by exact_mod_cast Nat.card_pos.ne'
  apply mul_left_cancel₀ (div_ne_zero hn hg)
  rw [col]
  have hc := congrArg (Nat.cast : Nat → K) (class_card_mul_transport cls rep classOf complete a b)
  rw [div_mul_eq_mul_div, eq_div_iff hg]
  push_cast at hc
  by_cases e : cls a = cls b
  · simpa [e, Nat.card_eq_fintype_card] using hc.symm
  · simpa [e, Ne.symm e] using hc.symm

end CharacterTable

open scoped Classical in
structure CharacterTable (H I K : Type*) [Group H] [Fintype H] [Fintype I] [Field K]
    (χ : I → H → K) where
  cls : H → I
  rep : I → H
  classOf : ∀ g, IsConj (rep (cls g)) g
  complete : ∀ a b, IsConj a b → cls a = cls b
  rowOrth : ∀ i j, (Nat.card H : K)⁻¹ * ∑ g, χ i g * χ j g⁻¹ = if i = j then 1 else 0

noncomputable def CharacterTable.ofRepresentations {K H I : Type*} [Field K] [IsAlgClosed K]
    [CharZero K] [Group H] [Fintype H] [Fintype I] {V : I → Type*}
    [∀ i, AddCommGroup (V i)] [∀ i, Module K (V i)]
    (ρ : ∀ i, Representation K H (V i)) [∀ i, (ρ i).IsIrreducible]
    (distinct : ∀ i j, Nonempty ((ρ i).Equiv (ρ j)) → i = j)
    (cls : H → I) (rep : I → H) (classOf : ∀ g, IsConj (rep (cls g)) g)
    (complete : ∀ a b, IsConj a b → cls a = cls b) :
    CharacterTable H I K (fun i => (ρ i).character) where
  cls := cls
  rep := rep
  classOf := classOf
  complete := complete
  rowOrth i j := by
    classical
    let : Invertible (Nat.card H : K) := invertibleOfNonzero (by exact_mod_cast Nat.card_pos.ne')
    rw [Representation.char_orthonormal]
    by_cases e : i = j
    · subst j
      have h : Nonempty ((ρ i).Equiv (ρ i)) := ⟨Representation.Equiv.refl _⟩
      simp [h]
    · have h : ¬ Nonempty ((ρ j).Equiv (ρ i)) := fun he => e (distinct j i he).symm
      simp only [h, e, ↓reduceIte]

private instance centralizerMem (g : G) : DecidablePred (· ∈ Subgroup.centralizer {g}) :=
  fun t => decidable_of_iff (t * g = g * t) Subgroup.mem_centralizer_singleton_iff.symm

/-- Irreducible characters of the centralizers of class representatives, as the data of the
anyons of `D(G)`: `C` indexes the conjugacy classes, `rep c` is the representative `r_C`,
`R c` indexes the irreducible representations of `Z(r_C)`, and `χ c r` is the character,
extended by zero outside `Z(r_C)`. The ordinary character table supplies representatives and
orthonormal rows for each centralizer. -/
structure CentralizerCharacters (G : Type*) [Group G] [Fintype G] [DecidableEq G]
    (k : Type*) [Field k] [StarRing k] (C : Type*) [Fintype C] (R : C → Type*)
    [∀ c, Fintype (R c)] where
  /-- The representative of a class. -/
  rep : C → G
  /-- The class of an element. -/
  cls : G → C
  /-- `g` lies in the class `c` exactly when it is conjugate to `rep c`. -/
  cls_spec : ∀ g c, cls g = c ↔ ∃ t, t * rep c * t⁻¹ = g
  /-- The irreducible characters of `Z(rep c)`. -/
  χ : (c : C) → R c → G → k
  /-- Extension by zero outside the centralizer. -/
  supp : ∀ c r w, ¬ Commute (rep c) w → χ c r w = 0
  /-- A character is a class function on the centralizer. -/
  class_fn : ∀ c r z w, Commute (rep c) z → χ c r (z * w * z⁻¹) = χ c r w
  /-- `χ(w⁻¹) = conj χ(w)`. -/
  inv_star : ∀ c r w, χ c r w⁻¹ = star (χ c r w)
  table : ∀ c, CharacterTable (Subgroup.centralizer {rep c}) (R c) k
    (fun r w => χ c r w)

namespace CentralizerCharacters

variable {C : Type*} [Fintype C] {R : C → Type*} [∀ c, Fintype (R c)]
variable (X : CentralizerCharacters G k C R)

/-- The transported character `χ^g_R(h)`: `χ_R(t⁻¹ h t)` for any `t` with `t r_C t⁻¹ = g`,
and zero if `g` is not in the class. -/
noncomputable def φ (a : Σ c, R c) (g h : G) : k :=
  open Classical in
  if e : ∃ t, t * X.rep a.1 * t⁻¹ = g then X.χ a.1 a.2 (e.choose⁻¹ * h * e.choose) else 0

omit [Fintype G] [DecidableEq G] in
theorem commute_conj_iff (t r w : G) : Commute r (t⁻¹ * w * t) ↔ Commute (t * r * t⁻¹) w := by
  constructor
  · intro e
    have := e.eq
    show t * r * t⁻¹ * w = w * (t * r * t⁻¹)
    calc t * r * t⁻¹ * w = t * (r * (t⁻¹ * w * t)) * t⁻¹ := by group
      _ = t * ((t⁻¹ * w * t) * r) * t⁻¹ := by rw [this]
      _ = w * (t * r * t⁻¹) := by group
  · intro e
    have := e.eq
    show r * (t⁻¹ * w * t) = t⁻¹ * w * t * r
    calc r * (t⁻¹ * w * t) = t⁻¹ * (t * r * t⁻¹ * w) * t := by group
      _ = t⁻¹ * (w * (t * r * t⁻¹)) * t := by rw [this]
      _ = t⁻¹ * w * t * r := by group

/-- The transported character does not depend on the choice of `t`. -/
theorem φ_conj (c : C) (r : R c) (t h : G) :
    X.φ ⟨c, r⟩ (t * X.rep c * t⁻¹) h = X.χ c r (t⁻¹ * h * t) := by
  have e : ∃ s, s * X.rep c * s⁻¹ = t * X.rep c * t⁻¹ := ⟨t, rfl⟩
  unfold φ
  rw [dite_eq_left_of_eq_true (eq_true e)]
  have hs := e.choose_spec
  set s := e.choose
  have hz : Commute (X.rep c) (s⁻¹ * t) := by
    show X.rep c * (s⁻¹ * t) = s⁻¹ * t * X.rep c
    calc X.rep c * (s⁻¹ * t) = s⁻¹ * (s * X.rep c * s⁻¹) * t := by group
      _ = s⁻¹ * (t * X.rep c * t⁻¹) * t := by rw [hs]
      _ = s⁻¹ * t * X.rep c := by group
  have : s⁻¹ * h * s = (s⁻¹ * t) * (t⁻¹ * h * t) * (s⁻¹ * t)⁻¹ := by group
  show X.χ c r (s⁻¹ * h * s) = _
  rw [this, X.class_fn c r _ _ hz]

theorem φ_of_not (a : Σ c, R c) (g h : G) (e : ¬ ∃ t, t * X.rep a.1 * t⁻¹ = g) :
    X.φ a g h = 0 := by
  unfold φ
  rw [dite_eq_right_of_eq_false (eq_false e)]

theorem φ_of_cls_ne (a : Σ c, R c) (g h : G) (e : X.cls g ≠ a.1) : X.φ a g h = 0 :=
  X.φ_of_not a g h fun e' => e ((X.cls_spec g a.1).mpr e')

theorem φ_conj_inv (a : Σ c, R c) (x g h : G) :
    X.φ a (x * g * x⁻¹) (x * h * x⁻¹) = X.φ a g h := by
  obtain ⟨c, r⟩ := a
  by_cases e : ∃ t, t * X.rep c * t⁻¹ = g
  · obtain ⟨t, rfl⟩ := e
    have e1 : x * (t * X.rep c * t⁻¹) * x⁻¹ = (x * t) * X.rep c * (x * t)⁻¹ := by group
    rw [e1, φ_conj, φ_conj]
    congr 1
    group
  · rw [X.φ_of_not ⟨c, r⟩ g h e]
    refine X.φ_of_not _ _ _ ?_
    rintro ⟨t, ht⟩
    refine e ⟨x⁻¹ * t, ?_⟩
    calc x⁻¹ * t * X.rep c * (x⁻¹ * t)⁻¹ = x⁻¹ * (t * X.rep c * t⁻¹) * x := by group
      _ = g := by rw [ht]; group

theorem φ_comm_supp (a : Σ c, R c) (g h : G) (n : ¬ Commute g h) : X.φ a g h = 0 := by
  obtain ⟨c, r⟩ := a
  by_cases e : ∃ t, t * X.rep c * t⁻¹ = g
  · obtain ⟨t, rfl⟩ := e
    rw [φ_conj]
    exact X.supp c r _ fun e => n ((commute_conj_iff t _ h).mp e)
  · exact X.φ_of_not _ g h e

theorem φ_inv_star (a : Σ c, R c) (g h : G) : X.φ a g h⁻¹ = star (X.φ a g h) := by
  obtain ⟨c, r⟩ := a
  by_cases e : ∃ t, t * X.rep c * t⁻¹ = g
  · obtain ⟨t, rfl⟩ := e
    rw [φ_conj, φ_conj, ← X.inv_star]
    congr 1
    group
  · rw [X.φ_of_not _ g h e, X.φ_of_not _ g h⁻¹ e, star_zero]

theorem col_orth [CharZero k] (c : C) (w w' : G) (hw : Commute (X.rep c) w)
    (hw' : Commute (X.rep c) w') :
    ∑ r, X.χ c r w * star (X.χ c r w') =
      (#{z : G | X.rep c * z = z * X.rep c ∧ z * w * z⁻¹ = w'} : k) := by
  classical
  let H := Subgroup.centralizer {X.rep c}
  let a : H := ⟨w, Subgroup.mem_centralizer_singleton_iff.mpr hw.symm⟩
  let b : H := ⟨w', Subgroup.mem_centralizer_singleton_iff.mpr hw'.symm⟩
  let T := X.table c
  have col := character_column_transport (fun r (z : H) => X.χ c r z)
    (fun r t z => X.class_fn c r t z (Subgroup.mem_centralizer_singleton_iff.mp t.property).symm)
    T.rowOrth T.cls T.rep T.classOf T.complete a b
  simp_rw [← X.inv_star]
  calc ∑ r, X.χ c r w * X.χ c r w'⁻¹ = _ := (Finset.sum_congr rfl fun _ _ => mul_comm _ _).trans col
       _ = _ := by
         congr 1
         apply Finset.card_bij (fun (z : H) _ => (z : G))
         · intro z hz
           exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Subgroup.mem_centralizer_singleton_iff.mp z.property).symm.eq,
             congrArg Subtype.val (Finset.mem_filter.mp hz).2⟩
         · intro _ _ _ _ eq
           exact Subtype.ext eq
         · intro z hz
           obtain ⟨comm, conj⟩ := (Finset.mem_filter.mp hz).2
           exact ⟨⟨z, Subgroup.mem_centralizer_singleton_iff.mpr (Eq.symm comm)⟩,
             Finset.mem_filter.mpr ⟨Finset.mem_univ _, Subtype.ext conj⟩, rfl⟩

variable [CharZero k]

/-- Column orthogonality in a centralizer, with no hypothesis on the second argument. -/
theorem col_orth' (c : C) (w w' : G) (hw : Commute (X.rep c) w) :
    ∑ r, X.χ c r w * star (X.χ c r w') =
      (#{z : G | X.rep c * z = z * X.rep c ∧ z * w * z⁻¹ = w'} : k) := by
  by_cases hw' : Commute (X.rep c) w'
  · exact X.col_orth c w w' hw hw'
  · rw [Finset.sum_eq_zero fun r _ => by rw [X.supp c r w' hw', star_zero, mul_zero]]
    have : #{z : G | X.rep c * z = z * X.rep c ∧ z * w * z⁻¹ = w'} = 0 := by
      rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
      rintro z - ⟨hz, rfl⟩
      have hz' : Commute (X.rep c) z := hz
      exact hw' ((hz'.mul_right hw).mul_right hz'.inv_right)
    rw [this, Nat.cast_zero]

/-- Column orthogonality of the characters of `D(G)`, from that of the centralizers. -/
theorem φ_col_orth (g h x y : G) (cgh : Commute g h) :
    ∑ a, X.φ a g h * star (X.φ a x y) = (conjCount g h x y : k) := by
  rw [Fintype.sum_sigma]
  obtain ⟨c, hc⟩ : ∃ c, X.cls g = c := ⟨_, rfl⟩
  rw [Finset.sum_eq_single c]
  · obtain ⟨t, rfl⟩ := (X.cls_spec g c).mp hc
    by_cases e : ∃ s, s * X.rep c * s⁻¹ = x
    · obtain ⟨s, rfl⟩ := e
      simp_rw [φ_conj]
      rw [X.col_orth' c _ _ ((commute_conj_iff t _ h).mpr cgh)]
      congr 1
      unfold conjCount
      refine Finset.card_nbij' (fun z => s * z * t⁻¹) (fun u => s⁻¹ * u * t) ?_ ?_ ?_ ?_
      · intro z hz
        simp only [Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_ofPred_eq] at hz ⊢
        obtain ⟨hz1, hz2⟩ := hz
        constructor
        · calc s * z * t⁻¹ * (t * X.rep c * t⁻¹) * (s * z * t⁻¹)⁻¹
              = s * (z * X.rep c) * z⁻¹ * s⁻¹ := by group
            _ = s * (X.rep c * z) * z⁻¹ * s⁻¹ := by rw [hz1]
            _ = s * X.rep c * s⁻¹ := by group
        · calc s * z * t⁻¹ * h * (s * z * t⁻¹)⁻¹
              = s * (z * (t⁻¹ * h * t) * z⁻¹) * s⁻¹ := by group
            _ = s * (s⁻¹ * y * s) * s⁻¹ := by rw [hz2]
            _ = y := by group
      · intro u hu
        simp only [Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_ofPred_eq] at hu ⊢
        obtain ⟨hu1, hu2⟩ := hu
        constructor
        · calc X.rep c * (s⁻¹ * u * t) = s⁻¹ * (s * X.rep c * s⁻¹) * u * t := by group
            _ = s⁻¹ * (u * (t * X.rep c * t⁻¹) * u⁻¹) * u * t := by rw [hu1]
            _ = s⁻¹ * u * t * X.rep c := by group
        · calc s⁻¹ * u * t * (t⁻¹ * h * t) * (s⁻¹ * u * t)⁻¹
              = s⁻¹ * (u * h * u⁻¹) * s := by group
            _ = s⁻¹ * y * s := by rw [hu2]
      · intro z _
        group
      · intro u _
        group
    · rw [Finset.sum_eq_zero fun r _ => by
        rw [X.φ_of_not ⟨c, r⟩ x y e, star_zero, mul_zero]]
      have : conjCount (t * X.rep c * t⁻¹) h x y = 0 := by
        unfold conjCount
        rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
        rintro u - ⟨hu, -⟩
        refine e ⟨u * t, ?_⟩
        rw [← hu]
        group
      rw [this, Nat.cast_zero]
  · intro c' _ hc'
    exact Finset.sum_eq_zero fun r _ => by
      rw [X.φ_of_cls_ne ⟨c', r⟩ g h (fun e => hc' (e.symm.trans hc)), zero_mul]
  · intro hn
    exact absurd (Finset.mem_univ _) hn

/-- The characters of `D(G)` built from the characters of the centralizers. -/
noncomputable def toDouble : DoubleCharacters G k (Σ c, R c) where
  φ := X.φ
  conj_inv := X.φ_conj_inv
  comm_supp := X.φ_comm_supp
  inv_star := X.φ_inv_star
  col_orth := X.φ_col_orth

/-! ### Correspondence with the transversal form of Eqs. (23) and (28) -/

/-- Eq. (28): the coefficient of `F[p z p⁻¹, p r_C p⁻¹]` in `M^{[C,R]}` is `χ_R(z)`. -/
theorem M_apply_conj (c : C) (r : R c) (p z : G) :
    X.toDouble.M ⟨c, r⟩ (p * z * p⁻¹, p * X.rep c * p⁻¹) = X.χ c r z := by
  show X.φ ⟨c, r⟩ (p * X.rep c * p⁻¹) (p * z * p⁻¹) = _
  rw [φ_conj]
  congr 1
  group

/-- Eq. (28): `M^{[C,R]}` has no other terms: a nonzero coefficient at `F[g, h]` forces
`h = p r_C p⁻¹` and `g = p z p⁻¹` with `z ∈ Z(r_C)`. -/
theorem M_support (c : C) (r : R c) (g h : G) (ne : X.toDouble.M ⟨c, r⟩ (g, h) ≠ 0) :
    ∃ p z, Commute (X.rep c) z ∧ h = p * X.rep c * p⁻¹ ∧ g = p * z * p⁻¹ := by
  have ne' : X.φ ⟨c, r⟩ h g ≠ 0 := ne
  by_cases e : ∃ t, t * X.rep c * t⁻¹ = h
  · obtain ⟨t, rfl⟩ := e
    refine ⟨t, t⁻¹ * g * t, ?_, rfl, by group⟩
    by_contra n
    rw [φ_conj] at ne'
    exact ne' (X.supp c r _ n)
  · exact absurd (X.φ_of_not ⟨c, r⟩ h g e) ne'

/-- Eq. (23): the coefficient of `F[p r_C p⁻¹, p z p⁻¹]` in `P^{[C,R]}` is
`(dim / |G|) conj χ_R(z)`. -/
theorem P_apply_conj (c : C) (r : R c) (p z : G) :
    X.toDouble.P ⟨c, r⟩ (p * X.rep c * p⁻¹, p * z * p⁻¹) =
      X.toDouble.dim ⟨c, r⟩ / (Fintype.card G : k) * star (X.χ c r z) := by
  show _ * star (X.φ ⟨c, r⟩ (p * X.rep c * p⁻¹) (p * z * p⁻¹)) = _
  rw [φ_conj]
  congr 3
  group

/-- The quantum dimension is `|C| d_R`. -/
theorem dim_eq [DecidableEq C] (c : C) (r : R c) :
    X.toDouble.dim ⟨c, r⟩ = (#{g : G | X.cls g = c} : k) * X.χ c r 1 := by
  show ∑ g, X.φ ⟨c, r⟩ g 1 = _
  have : ∀ g : G, X.φ ⟨c, r⟩ g 1 = if X.cls g = c then X.χ c r 1 else 0 := by
    intro g
    split_ifs with e
    · obtain ⟨t, rfl⟩ := (X.cls_spec g c).mp e
      rw [φ_conj]
      congr 1
      group
    · exact X.φ_of_cls_ne ⟨c, r⟩ g 1 e
  simp_rw [this]
  rw [Finset.sum_ite, Finset.sum_const, Finset.sum_const_zero, add_zero, nsmul_eq_mul]

end CentralizerCharacters

/-! ### The hypotheses are satisfiable: the toric code `D(Z₂)` -/

/-- The characters of `Z₂` at each of its two classes: the four anyons of the toric code. -/
def toricCode : CentralizerCharacters (Multiplicative (ZMod 2)) ℚ (Multiplicative (ZMod 2))
    (fun _ => Multiplicative (ZMod 2)) where
  rep := id
  cls := id
  cls_spec := by decide
  χ := fun _ r w => if r = 1 ∨ w = 1 then 1 else -1
  supp := fun _ _ _ n => (n (Commute.all _ _)).elim
  class_fn := by
    intro c r z w _
    rw [mul_comm z w, mul_inv_cancel_right]
  inv_star := by decide
  table c := {
    cls := fun w => w.val
    rep := fun w => ⟨w, Subgroup.mem_centralizer_singleton_iff.mpr (Commute.all _ _)⟩
    classOf := fun _ => IsConj.refl _
    complete := fun _ _ h => congrArg Subtype.val (isConj_iff_eq.mp h)
    rowOrth := by
      intro i j
      let H := Multiplicative (ZMod 2)
      let e : Subgroup.centralizer {id c} ≃ H := {
        toFun := Subtype.val
        invFun := fun g => ⟨g, Subgroup.mem_centralizer_singleton_iff.mpr (Commute.all _ _)⟩
        left_inv := fun _ => rfl
        right_inv := fun _ => rfl
      }
      have key : ∀ i j : H, ∑ g : H,
          (if i = 1 ∨ g = 1 then (1 : ℤ) else -1) * (if j = 1 ∨ g⁻¹ = 1 then 1 else -1) =
          if i = j then 2 else 0 := by decide
      have eq := congrArg (Int.cast : ℤ → ℚ) (key i j)
      push_cast at eq
      rw [Nat.card_congr e, show Nat.card H = 2 by rw [Nat.card_eq_fintype_card]; decide,
        ← e.symm.sum_comp]
      change (2 : ℚ)⁻¹ * (∑ g : H, (if i = 1 ∨ g = 1 then 1 else -1) *
        (if j = 1 ∨ g⁻¹ = 1 then 1 else -1)) = _
      by_cases h : i = j <;> simp_all
  }

section RepresentationIndices

variable {H V W U : Type*} [Group H]
    [AddCommGroup V] [Module ℂ V] [FiniteDimensional ℂ V]
    [AddCommGroup W] [Module ℂ W] [FiniteDimensional ℂ W]
    [AddCommGroup U] [Module ℂ U] [FiniteDimensional ℂ U]

theorem character_direct_sum (ρ : Representation ℂ H V) (σ : Representation ℂ H W) :
    (ρ.prod σ).character = ρ.character + σ.character :=
  funext fun g => LinearMap.trace_prodMap' (ρ g) (σ g)

theorem character_tensor_distrib (ρ : Representation ℂ H V) (σ : Representation ℂ H W)
    (τ : Representation ℂ H U) :
    (ρ.tprod (σ.prod τ)).character = ((ρ.tprod σ).prod (ρ.tprod τ)).character := by
  simp [character_direct_sum, mul_add]

variable {B : Type*} [Ring B] [Algebra ℂ B]

noncomputable def operatorTensor (f : V →ₗ[ℂ] B) (h : W →ₗ[ℂ] B) :
    TensorProduct ℂ V W →ₗ[ℂ] B := (LinearMap.mul' ℂ B).comp (TensorProduct.map f h)

theorem operatorTensor_equivariant (act : H →* (B ≃ₐ[ℂ] B))
    (ρ : Representation ℂ H V) (σ : Representation ℂ H W) (f : V →ₗ[ℂ] B) (h : W →ₗ[ℂ] B)
    (hf : ∀ g v, f (ρ g v) = act g (f v)) (hh : ∀ g w, h (σ g w) = act g (h w))
    (g : H) (z : TensorProduct ℂ V W) :
    operatorTensor f h ((ρ.tprod σ) g z) = act g (operatorTensor f h z) := by
  induction z using TensorProduct.induction_on with
  | zero => simp
  | tmul v w => simp [operatorTensor, hf, hh]
  | add _ _ hv hw => simp only [map_add, hv, hw]

open scoped Pointwise in
theorem operatorTensor_range (f : V →ₗ[ℂ] B) (h : W →ₗ[ℂ] B) :
    LinearMap.range (operatorTensor f h) = LinearMap.range f * LinearMap.range h := by
  apply le_antisymm
  · rintro _ ⟨z, rfl⟩
    induction z using TensorProduct.induction_on with
    | zero => simp
    | tmul v w =>
      exact Submodule.mul_mem_mul (LinearMap.mem_range_self f v) (LinearMap.mem_range_self h w)
    | add _ _ hv hw => simpa only [map_add] using Submodule.add_mem _ hv hw
  · apply Submodule.mul_le.mpr
    rintro _ ⟨v, rfl⟩ _ ⟨w, rfl⟩
    exact ⟨TensorProduct.tmul ℂ v w, rfl⟩

end RepresentationIndices

theorem selection_of_character_sum_zero {H V W : Type*} [Group H] [Fintype H]
    [AddCommGroup V] [Module ℂ V] [FiniteDimensional ℂ V]
    [AddCommGroup W] [Module ℂ W] [FiniteDimensional ℂ W]
    (ρ : Representation ℂ H V) (σ : Representation ℂ H W)
    (h : ∑ g, σ.character g * ρ.character g⁻¹ = 0)
    (f : Representation.IntertwiningMap ρ σ) : f = 0 := by
  let : Invertible (Nat.card H : ℂ) := invertibleOfNonzero (by exact_mod_cast Nat.card_pos.ne')
  have eq := Representation.card_inv_mul_sum_char_mul_char_eq_finrank ρ σ
  rw [h, mul_zero] at eq
  exact (finrank_zero_iff_forall_zero.mp (by exact_mod_cast eq.symm)) f

theorem selection_matrix_element {H V W U : Type*} [Group H] [Fintype H]
    [AddCommGroup V] [Module ℂ V] [FiniteDimensional ℂ V]
    [AddCommGroup W] [Module ℂ W] [FiniteDimensional ℂ W]
    [AddCommGroup U] [Module ℂ U] [FiniteDimensional ℂ U]
    (ket : Representation ℂ H V) (op : Representation ℂ H W) (out : Representation ℂ H U)
    (h : ∑ g, out.character g * (op.character g⁻¹ * ket.character g⁻¹) = 0)
    (action : Representation.IntertwiningMap (Representation.tprod op ket) out)
    (bra : U →ₗ[ℂ] ℂ) (O : W) (ψ : V) : bra (action (TensorProduct.tmul ℂ O ψ)) = 0 := by
  rw [selection_of_character_sum_zero _ out (by simpa [Representation.char_tensor] using h) action]
  simp

end WeylLib
