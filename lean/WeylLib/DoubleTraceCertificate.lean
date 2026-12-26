import WeylLib.DoubleTraceLabels
import WeylLib.DoubleTraceSparse
import Mathlib.Algebra.Group.MinimalAxioms

/-!
# Finite certificate for the character, dimension, S, T and fusion tables

Only rational coefficient vectors are evaluated by the kernel. The proof
below interprets the same vectors at a root of the supplied monic polynomial
and constructs a labelling of the actual simples of the double.
-/
namespace WeylLib.Topo.DoubleRep
open RibbonCheck
noncomputable section

structure TraceInput (G : Type) (r : ℕ) where
  d : Fin r → ℕ
  flux : ∀ i, Fin (d i) → G
  cell : ∀ i, G → Fin (d i) → Fin (d i) → Value
  χ : Fin r → G → G → Value
  S : Fin r → Fin r → Value
  T : Fin r → Value
  channels : Fin r → Fin r → List (Fin r × ℕ)
  pairs : Fin r → List (G × G)
  fibers : Fin r → G → List G

namespace TraceInput
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {r m : ℕ}
  (v : TraceInput G r) (e : Fin m ≃ G) (phi : Value) (z : ℂ)

/-- Nonzero entries are submitted as a list. Multiplicities at a
repeated output are summed. -/
def N (i j : Fin r) := Sparse.coeff (v.channels i j)

def table : TraceTable G (Fin r) where
  χ i a t := Scalar.eval z (v.χ i a t)
  d := v.d
  S i j := Scalar.eval z (v.S i j)
  T i := Scalar.eval z (v.T i)
  N := v.N

def pairIndex (e : Fin m ≃ G) := finProdFinEquiv.symm.trans (e.prodCongr e)

def blank (phi : Value) : Value := List.replicate phi.length 0
def natVal (phi : Value) (n : ℕ) : Value := n :: List.replicate (phi.length - 1) 0

theorem evalNat (n : ℕ) : Scalar.eval z (natVal phi n) = n := by
  simp [natVal,Scalar.eval,Scalar.zero]

/-- The scalar products for characters are over the original grading.
Each matrix column is graded and satisfies the full group law. -/
structure Valid : Prop where
  lengths : ∀ i g j k, (v.cell i g j k).length = phi.length
  one : ∀ i j k, v.cell i 1 j k = if j = k then natVal phi 1 else blank phi
  product : ∀ i g h j k, v.cell i (g*h) j k =
    Scalar.dot phi (v.cell i g j) (fun l => v.cell i h l k)
  support : ∀ i g j k, v.cell i g j k ≠ blank phi → v.flux i j = g * v.flux i k * g⁻¹
  trace : ∀ i a t, Scalar.dot phi
    (fun j => if a = v.flux i j then [1] else []) (fun j => v.cell i t⁻¹ j j) = v.χ i a t
  norm : (List.ofFn (fun i => v.d i ^ 2)).sum = m ^ 2
  pairs_unique : ∀ i, (v.pairs i).Nodup
  pairs_cover : ∀ i a t, v.χ i a t⁻¹ ≠ blank phi → (a,t) ∈ v.pairs i
  fibers_unique : ∀ i t, (v.fibers i t).Nodup
  fibers_cover : ∀ i t a, v.χ i a t ≠ blank phi → a ∈ v.fibers i t
  orthogonal : ∀ i j, Sparse.dot phi (v.pairs i)
    (fun p => v.χ i p.1 p.2⁻¹) (fun p => v.χ j p.1 p.2) =
      natVal phi (if i = j then m else 0)
  hopf : ∀ i j, Sparse.dot phi (v.pairs i)
    (fun p => v.χ i p.1 p.2⁻¹) (fun p => v.χ j p.2 p.1⁻¹) = v.S i j
  kink : ∀ i, Scalar.dot phi (fun _ => [1]) (fun l => v.χ i (e l) (e l)) =
    (v.T i).map ((v.d i : ℚ) * ·)
  symmetric : ∀ i j, v.channels i j = v.channels j i
  fusion : ∀ i j, i ≤ j → ∀ a t, a * t = t * a →
    Sparse.dot phi (v.fibers i t) (fun l => v.χ i l t) (fun l => v.χ j (l⁻¹ * a) t) =
      Sparse.combination phi (v.channels i j) (fun k => v.χ k a t)

variable {v e phi z} (root : Scalar.eval z phi + z ^ phi.length = 0) (pos : 0 < phi.length)
  (h : v.Valid e phi)

namespace Valid

def action (root : Scalar.eval z phi + z ^ phi.length = 0) (pos : 0 < phi.length)
    (h : v.Valid e phi) (i : Fin r) : GradedAction G ℂ (Fin (v.d i)) :=
  GradedAction.ofTable z phi root pos (v.flux i) (v.cell i) (h.lengths i)
    (by simpa only [natVal,blank,Nat.cast_one] using h.one i) (h.product i) (h.support i)

include root pos h

theorem trace_eval (i : Fin r) (a t : G) :
    (v.χ i a t).length = phi.length ∧
    character ((action root pos h i).rep (RingHom.id ℂ)) a t = Scalar.eval z (v.χ i a t) := by
  rw [← h.trace i a t]
  have d := Scalar.dot_eval z root pos
    (fun j => if a = v.flux i j then [1] else []) (fun j => v.cell i t⁻¹ j j)
    (fun j => h.lengths _ _ _ _)
  refine ⟨d.1,?_⟩
  rw [Coordinates.trace_formula ((action root pos h i).coordinates (RingHom.id ℂ)), d.2]
  apply Finset.sum_congr rfl
  intro j _
  change (if a = v.flux i j then Scalar.eval z (v.cell i t⁻¹ j j) else 0) = _
  split <;> simp [Scalar.eval]

omit [Fintype G] in
private theorem vanishing (i : Fin r) (a t : G) (ne : ¬ Commute a t) :
    (v.table z).χ i a t = 0 := by
  change Scalar.eval z (v.χ i a t) = 0
  rw [← h.trace i a t, (Scalar.dot_eval z root pos _ _ (fun j => h.lengths i t⁻¹ j j)).2]
  apply Finset.sum_eq_zero
  intro j _
  by_cases hq : a = v.flux i j
  · have no : v.cell i t⁻¹ j j = blank phi := by
      by_contra nz
      have eq := h.support _ _ _ _ nz
      rw [← hq,inv_inv] at eq
      exact ne (WeylLib.Ribbon.Loop.source_fixed.mp eq.symm)
    simp [no,blank,Scalar.zero]
  · simp [hq,Scalar.eval]

private def convolution (D : TraceTable G (Fin r)) (i j : Fin r) (a t : G) :=
  ∑ b, D.χ i b t * D.χ j (b⁻¹ * a) t

private theorem fusion_ordered (i j : Fin r) (ij : i ≤ j) (a t : G) :
    convolution (v.table z) i j a t =
      ∑ k, ((v.table z).N i j k : ℂ) * (v.table z).χ k a t := by
  by_cases comm : Commute a t
  · have lhs := Sparse.support root pos (v.fibers i t) (fun l => v.χ i l t)
      (fun l => v.χ j (l⁻¹ * a) t) (fun _ => (trace_eval root pos h _ _ _).1)
      (h.fibers_unique i t) (h.fibers_cover i t)
    rw [h.fusion i j ij a t comm,
      Sparse.expansion root pos _ _ (fun _ => (trace_eval root pos h _ _ _).1)] at lhs
    exact lhs.symm
  · have zero := vanishing root pos h
    simp only [zero _ _ _ comm,mul_zero,Finset.sum_const_zero]
    apply Finset.sum_eq_zero
    intro b _
    by_cases hb : Commute b t
    · have hc : ¬ Commute (b⁻¹ * a) t := fun he =>
        comm (by simpa using hb.mul_left he)
      rw [zero _ _ _ hc,mul_zero]
    · rw [zero _ _ _ hb,zero_mul]

open CategoryTheory MonoidalCategory in
private theorem exchange (i j : Fin r) (a t : G) :
    convolution (v.table z) i j a t = convolution (v.table z) j i a t := by
  let P (k : Fin r) := (action root pos h k).rep (RingHom.id ℂ)
  have e := TraceTable.character_iso (β_ (P i) (P j)) a t
  have χ (k a t) : character (P k) a t = (v.table z).χ k a t := (trace_eval root pos h k a t).2
  simpa only [convolution,tensor_character,χ] using e

theorem realized : Nonempty (v.table z).Realization := by
  have len (i a t) := (trace_eval root pos h i a t).1
  have card : Fintype.card G = m := (Fintype.card_congr e).symm.trans (Fintype.card_fin m)
  apply TraceTable.Witness.realize
  refine ⟨action root pos h, fun i a t => (trace_eval root pos h i a t).2,?_,?_,?_,?_,?_,?_⟩
  · exact vanishing root pos h
  · change ∑ i, v.d i ^ 2 = _
    rw [card]
    simpa only [Fin.sum_ofFn] using h.norm
  · intro i j
    have d := Sparse.support root pos (v.pairs i)
      (fun p => v.χ i p.1 p.2⁻¹) (fun p => v.χ j p.1 p.2) (fun _ => len _ _ _)
      (h.pairs_unique i) (fun p => h.pairs_cover i p.1 p.2)
    rw [h.orthogonal,evalNat] at d
    rw [card]
    simpa only [table,Nat.cast_ite,Nat.cast_zero] using d.symm
  · intro i j
    have d := Sparse.support root pos (v.pairs i)
      (fun p => v.χ i p.1 p.2⁻¹) (fun p => v.χ j p.2 p.1⁻¹) (fun _ => len _ _ _)
      (h.pairs_unique i) (fun p => h.pairs_cover i p.1 p.2)
    rw [h.hopf,Fintype.sum_prod_type] at d
    exact d.symm
  · intro i
    have d := (Scalar.dot_eval z root pos (fun _ => [1])
      (fun l => v.χ i (e l) (e l)) (fun _ => len _ _ _)).2
    rw [h.kink,Scalar.scale,Rat.cast_natCast,mul_comm] at d
    rw [← Equiv.sum_comp e]
    simpa [Scalar.eval,table] using d.symm
  · intro i j a t
    rcases le_total i j with ij|ji
    · exact fusion_ordered root pos h i j ij a t
    · have swap : (v.table z).N i j = (v.table z).N j i :=
        congrArg Sparse.coeff (h.symmetric i j)
      rw [swap]
      exact (exchange root pos h i j a t).trans (fusion_ordered root pos h j i ji a t)

end Valid
end TraceInput
end
end WeylLib.Topo.DoubleRep
