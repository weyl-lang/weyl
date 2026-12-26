import WeylLib.ChiralLagrangian

namespace WeylLib.Chiral.Symbols
open CategoryTheory Module
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] {D : Symbols L}
  (p : D.Positive) (B : Crossing L ℂ)

def mass (D : Symbols L) := ∑ i, (D.size (i,i)).re

omit [DecidableEq L] in
include p in
theorem Positive.weight (i : L × L) : 0 < (D.size i).re := ((p.paired D.R).real i).1

omit [DecidableEq L] in
include p in
theorem Positive.mass_eq : ↑D.mass = ∑ i, D.dim i * D.dim i := by
  rw [mass,Complex.ofReal_sum]
  exact Finset.sum_congr rfl fun i _ => ((p.paired D.R).real (i,i)).2

omit [DecidableEq L] in
include p in
theorem Positive.maximal_mass (V : Family (L × L)) (hv : D.Maximal V) :
    (D.paired B).fpdim V = D.mass := by
  have nonneg : 0 ≤ (D.paired B).fpdim V :=
    Finset.sum_nonneg fun i _ => mul_nonneg (p.weight i).le (Nat.cast_nonneg _)
  have total : 0 ≤ D.mass := Finset.sum_nonneg fun i _ => (p.weight (i,i)).le
  apply (sq_eq_sq₀ nonneg total).mp
  rw [← Complex.ofReal_inj,Complex.ofReal_pow,Complex.ofReal_pow,p.closed,
    p.mass_eq,hv,global_eq]

omit [DecidableEq L] in
include p in
theorem Positive.heavy (V : Family (L × L)) (hv : D.Maximal V)
    (vac : finrank ℂ (V 0) = 1) (a : L) (ha : a ≠ 0)
    (large : D.mass ≤ 2 * (D.size (a,a)).re) : finrank ℂ (V (a,a)) ≤ 1 := by
  classical
  by_contra! bad
  have e : (0 : L × L) ≠ (a,a) := fun h => ha (congrArg Prod.fst h.symm)
  let f := fun i : L × L => (D.size i).re * finrank ℂ (V i)
  have lt : f (a,a) < ∑ i, f i := by
    have small : ∀ i, (if i = (a,a) then f (a,a) else 0) ≤ f i := by
      intro i
      split
      · subst i; exact le_rfl
      · exact mul_nonneg (p.weight i).le (Nat.cast_nonneg _)
    have strict : (if 0 = (a,a) then f (a,a) else 0) < f 0 := by
      rw [ite_eq_right e]
      simpa [f,vac] using p.weight 0
    simpa using Finset.sum_lt_sum (s := Finset.univ) (fun i _ => small i)
      ⟨0,Finset.mem_univ _,strict⟩
  have eq : ∑ i, f i = D.mass := p.maximal_mass D.R V hv
  have too : 2 * (D.size (a,a)).re ≤ f (a,a) := by
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_left (by exact_mod_cast (show 2 ≤ finrank ℂ (V (a,a)) by omega))
      (p.weight _).le
  exact lt.not_ge (eq.le.trans (large.trans too))

include p in
theorem Positive.exhaust (V : Family (L × L)) (hv : D.Maximal V)
    (le : ∀ i : L × L, finrank ℂ (V i) ≤ if i.1 = i.2 then 1 else 0) (a : L × L) :
    finrank ℂ (V a) = if a.1 = a.2 then 1 else 0 := by
  let k := fun i : L × L => if i.1 = i.2 then (1 : ℕ) else 0
  have eq : ∑ i : L × L, (D.size i).re * (k i : ℝ) = D.mass := by
    rw [Fintype.sum_prod_type]
    simp [k,mass]
  apply le_antisymm (le a)
  by_contra! bad
  have lt : (D.paired D.R).fpdim V < ∑ i, (D.size i).re * (k i : ℝ) := by
    refine Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left ?_ (p.weight i).le)
      ⟨a,Finset.mem_univ _,mul_lt_mul_of_pos_left ?_ (p.weight a)⟩
    · exact_mod_cast le i
    · exact_mod_cast bad
  rw [eq,p.maximal_mass _ V hv] at lt
  exact (lt_irrefl _ lt).elim

end
end WeylLib.Chiral.Symbols
