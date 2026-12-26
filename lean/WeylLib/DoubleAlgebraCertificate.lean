import WeylLib.DoubleAlgebra
import WeylLib.DoubleModulesMonoidal
import WeylLib.DoubleModulesPointed
import WeylLib.DoubleTrace

/-! From finite character data to an actual, connected, separable commutative
algebra with maximal dimension in the Drinfeld double. -/

namespace WeylLib.Topo.DoubleRep
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair RibbonCheck
open TraceTable
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {r n : ℕ}

theorem TraceTable.Realization.induced {D : TraceTable G (Fin r)}
    (R : D.Realization) (B : BoundaryData G) [DecidablePred (· ∈ B.H)] (v : Fin r → ℕ)
    (fixed : ∀ a t : G, Commute a t →
      (Fintype.card B.H : ℂ) * ∑ i, (v i : ℂ) * D.χ i a t =
        ∑ x, inducedValue B.H B.ω (source a x) (source t x)) :
    ∀ i, B.A.multiplicity (R.labels i) = v i := by
  classical
  let pairs := Finset.univ.filter (fun p : G × G => Commute p.1 p.2)
  have h := boundary_multiplicity B.H B.ω B.cocycle B.normalized
    Quotient.out (transversal B.H) (fun i => v (R.labels.symm i)) pairs
    (fun _ hp => (Finset.mem_filter.mp hp).2)
  have eq : B.A.multiplicity = fun i => v (R.labels.symm i) := by
    apply h
    · intro i j
      obtain ⟨i,rfl⟩ := R.labels.surjective i
      obtain ⟨j,rfl⟩ := R.labels.surjective j
      have char := R.character_eq
      unfold simpleObject at char
      simp only [char, R.labels.injective.eq_iff]
      rw [← R.orthogonal]
      refine Finset.sum_subset (Finset.filter_subset _ _) ?_
      intro p hp he
      have ne : ¬Commute p.1 p.2 := fun hc => he (Finset.mem_filter.mpr ⟨hp,hc⟩)
      rw [R.support _ _ _ ne,mul_zero]
    · intro a t ht
      rw [← Equiv.sum_comp R.labels]
      simpa only [simpleObject, R.labels.symm_apply_apply, ← R.character_eq] using fixed a t ht
  simp [eq]

namespace BoundaryData

/-- Use roots of order n·d, so a cocycle taking d-th roots of unity need
not itself be definable in the character field of order n. -/
def root (n : ℕ) : ℂˣ := Units.mk0 (Complex.exp (2 * Real.pi * Complex.I / n))
  (Complex.exp_ne_zero _)

theorem power_root {n : ℕ} (hn : n ≠ 0) (a : ℕ) :
    root n ^ (a % n) = root n ^ a := by
  have period : root n ^ n = 1 := by
    apply Units.ext
    rw [Units.val_pow_eq_pow_val]
    exact (Complex.isPrimitiveRoot_exp n hn).pow_eq_one
  conv => rhs; rw [← Nat.mod_add_div a n,pow_add,pow_mul,period,one_pow,mul_one]

theorem root_mul (n d : ℕ) (hn : n ≠ 0) (hd : d ≠ 0) :
    root (n*d) ^ d = root n := by
  apply Units.ext
  rw [Units.val_pow_eq_pow_val]
  change Complex.exp _ ^ d = Complex.exp _
  rw [← Complex.exp_nat_mul]
  congr 1
  push_cast
  field_simp

variable (H : Subgroup G) [Fintype H] (n d : ℕ) (hn : n ≠ 0) (hd : d ≠ 0)
  (f : G → G → ℕ)
  (normalized : ∀ a, a ∈ H → f 1 a = 0)
  (cocycle : ∀ a b k, a ∈ H → b ∈ H → k ∈ H →
    (f a b + f (a*b) k) % (n*d) = (f b k + f a (b*k)) % (n*d))

def ofTable : BoundaryData G where
  H := H
  ω a b := root (n*d) ^ f a.val b.val
  cocycle a b k := by
    rw [← pow_add,← pow_add,← power_root (mul_ne_zero hn hd),Subgroup.coe_mul,
      cocycle _ _ _ a.property b.property k.property, power_root (mul_ne_zero hn hd)]
    rfl
  normalized a := by
    change root (n*d) ^ f 1 a.val = 1
    rw [normalized _ a.property,pow_zero]

variable [DecidablePred (· ∈ H)] (p : G → G → ℕ)
  (ratio : ∀ a b, a ∈ H → b ∈ H → a*b = b*a →
    (d * p a b + f b a) % (n*d) = f a b % (n*d))

def fixed (a b : G) : Value :=
  if a ∈ H ∧ b ∈ H ∧ a*b = b*a then List.replicate (p a b) 0 ++ [1] else []

local notation "B" => (ofTable H n d hn hd f normalized cocycle)

include ratio in
omit [Fintype G] in
theorem fixed_eval (a b : G) :
    Scalar.eval (root n : ℂ) (fixed H p a b) = inducedValue H (B).ω a b := by
  unfold fixed inducedValue fixedWeight
  by_cases ha : a ∈ H
  · by_cases hb : b ∈ H
    · let x : H := ⟨a,ha⟩
      let y : H := ⟨b,hb⟩
      have eq : Commute x y ↔ a*b = b*a :=
        ⟨fun h => congrArg Subtype.val h.eq, fun h => Subtype.ext h⟩
      rw [dite_eq_left ha,dite_eq_left hb, eq]
      by_cases hc : a*b = b*a
      · rw [ite_eq_left ⟨ha,hb,hc⟩,ite_eq_left hc,Scalar.append,Scalar.zero]
        simp only [List.length_replicate,Scalar.eval,Rat.cast_one,mul_zero,
          add_zero,mul_one,zero_add]
        have id : root n ^ p a b = (B).ω x y / (B).ω y x := by
          rw [div_eq_mul_inv,eq_mul_inv_iff_mul_eq]
          change root n ^ p a b * root (n*d) ^ f b a = root (n*d) ^ f a b
          rw [← root_mul n d hn hd,← pow_mul,← pow_add,← power_root (mul_ne_zero hn hd),
            ratio _ _ ha hb hc,power_root (mul_ne_zero hn hd)]
        exact congrArg Units.val id
      · rw [ite_eq_right (fun h => hc h.2.2),ite_eq_right hc]; rfl
    · simp [ha,hb,Scalar.eval]
  · simp [ha,Scalar.eval]

def one (phi : Value) := (1 : ℚ) :: List.replicate (phi.length - 1) 0
theorem one_eval (z : ℂ) (phi : Value) : Scalar.eval z (one phi) = 1 := by
  simp [one,Scalar.eval,Scalar.zero]

/-- Reflection of the fixed-coset calculation. The cosets are summed with
multiplicity |H|, so there is no division in the computation. -/
abbrev agrees {m : ℕ} (enum : Fin m ≃ G) (phi : Value) (chi : Fin r → G → G → Value)
    (v : Fin r → ℕ) (order : ℕ) (a t : G) : Prop :=
  Scalar.dot phi (fun i => [((order : ℚ) * v i)]) (fun i => chi i a t) =
    Scalar.dot phi (fun j => fixed H p (source a (enum j)) (source t (enum j)))
      (fun _ => one phi)

include ratio in
theorem certify {m : ℕ} (enum : Fin m ≃ G) {phi : Value}
    (root_eq : Scalar.eval (root n : ℂ) phi + (root n : ℂ)^phi.length = 0)
    (pos : 0 < phi.length)
    (chi : Fin r → G → G → Value)
    (shape : ∀ i a t, (chi i a t).length = phi.length)
    {D : TraceTable G (Fin r)} (R : D.Realization)
    (input : ∀ i a t, D.χ i a t = Scalar.eval (root n : ℂ) (chi i a t))
    (v : Fin r → ℕ) (order : ℕ) (card : order = Fintype.card H)
    (check : ∀ a t, a*t = t*a → agrees H p enum phi chi v order a t) :
    ∀ i, (B).A.multiplicity (R.labels i) = v i := by
  let : DecidablePred (· ∈ (B).H) := inferInstanceAs (DecidablePred (· ∈ H))
  apply R.induced
  intro a t ht
  have h := congrArg (Scalar.eval (root n : ℂ)) (check a t ht.eq)
  have len : (one phi).length = phi.length := by simp only [one,List.length_cons,List.length_replicate]; omega
  unfold agrees at check
  rw [(Scalar.dot_eval _ root_eq pos _ _ (fun i => shape i a t)).2,
      (Scalar.dot_eval _ root_eq pos _ _ (fun _ => len)).2] at h
  rw [← Equiv.sum_comp enum,Finset.mul_sum]
  simp only [one_eval,mul_one, fixed_eval H n d hn hd f normalized cocycle p ratio,
    Scalar.eval,mul_zero,add_zero,Rat.cast_mul,Rat.cast_natCast,card, mul_assoc] at h
  simp only [input]
  exact h

end BoundaryData
end
end WeylLib.Topo.DoubleRep
