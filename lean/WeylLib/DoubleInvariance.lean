import WeylLib.DoubleClassification

/-!
# Modular S obstruction for the untwisted double

Subgroup classification identifies the character of any Lagrangian algebra
with an induced two-cocycle character. A quarter turn of the two holonomies
preserves that character. Orthogonality then gives the required eigenvalue
for the unnormalized inverse Hopf-link matrix.
-/
namespace WeylLib.Topo.DoubleRep
open CategoryTheory MonoidalCategory ModularCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]

namespace BoundaryData
variable (B : BoundaryData G)

omit [Fintype G] [DecidableEq G] in
private theorem ratio (x y : B.H) (h : Commute x y) :
    B.ω y x⁻¹ / B.ω x⁻¹ y = B.ω x y / B.ω y x := by
  have law := phase_transport B.ω B.cocycle
  have one : phase B.ω y 1 = 1 := by
    have e := law y 1 1
    rw [one_mul,show source y 1 = y by simp [source]] at e
    exact mul_left_cancel ((mul_one _).trans e).symm
  have e := law y x x⁻¹
  rw [mul_inv_cancel,one,source_fixed.mpr h.symm,
    phase_commute _ h.symm,phase_commute _ h.symm.inv_right] at e
  exact (eq_inv_of_mul_eq_one_right e.symm).trans (inv_div _ _)

omit [Fintype G] [DecidableEq G] in
private theorem turn [DecidablePred (· ∈ B.H)] (a b : G) :
    inducedValue B.H B.ω b a⁻¹ = inducedValue B.H B.ω a b := by
  classical
  by_cases ha : a ∈ B.H
  · by_cases hb : b ∈ B.H
    · let x : B.H := ⟨a,ha⟩
      let y : B.H := ⟨b,hb⟩
      rw [inducedValue,inducedValue,dite_eq_left hb,dite_eq_left ha,
        fixedWeight,fixedWeight,dite_eq_left (B.H.inv_mem ha),dite_eq_left hb]
      change (if Commute y x⁻¹ then ((B.ω y x⁻¹ / B.ω x⁻¹ y : ℂˣ) : ℂ) else 0) =
        if Commute x y then ((B.ω x y / B.ω y x : ℂˣ) : ℂ) else 0
      by_cases h : Commute x y
      · rw [ite_eq_left h,ite_eq_left h.symm.inv_right,B.ratio x y h]
      · rw [ite_eq_right h,ite_eq_right (fun e => h (by simpa using e.inv_right.symm))]
    · simp [inducedValue,fixedWeight,ha,hb]
  · simp [inducedValue,fixedWeight,ha]

theorem character_turn (a b : G) : character B.A.X b a⁻¹ = character B.A.X a b := by
  classical
  let := Fintype.ofFinite (G ⧸ B.H)
  have eq (x y : G) : character B.A.X x y =
      ∑ i : G ⧸ B.H, inducedValue B.H B.ω (source x i.out) (source y i.out) :=
    character_formula B.H B.ω B.cocycle Quotient.out (transversal B.H) x y
  rw [eq,eq]
  apply Finset.sum_congr rfl
  intro i _
  rw [show source a⁻¹ i.out = (source a i.out)⁻¹ by simp [source,mul_assoc],B.turn]

end BoundaryData

theorem lagrangian_character_turn (A : LagrangianAlgebra (DoubleRep G)) (a b : G) :
    character A.X b a⁻¹ = character A.X a b := by
  obtain ⟨B,e,_⟩ := classification A
  rw [TraceTable.character_iso e,TraceTable.character_iso e,B.character_turn]

namespace TraceTable.Realization
variable {I : Type} [Fintype I] [DecidableEq I] {D : TraceTable G I}
    (R : D.Realization) (v : I → ℕ)

theorem invariant (A : LagrangianAlgebra (DoubleRep G))
    (h : BoundaryObstruction.Occurs (fun j => simpleObject (R.labels j)) v A) (i : I) :
    ∑ j, D.S i j * (v j : ℂ) = (Fintype.card G : ℂ) * v i := by
  have expand (a t : G) : ∑ j, D.χ j a t * (v j : ℂ) = character A.X a t := by
    rw [character_expansion, ← Equiv.sum_comp R.labels]
    apply Finset.sum_congr rfl
    intro j _
    rw [mul_comm,← R.character_eq,← h]
    rfl
  have row (j : I) : D.S i j = ∑ p : G × G, D.χ i p.1 p.2⁻¹ * D.χ j p.2 p.1⁻¹ := by
    rw [← R.S_eq,inverseLinkS,inverse_hopf_trace,Fintype.sum_prod_type]
    simp only [← R.character_eq,simpleObject]
  calc
    _ = ∑ p : G × G, D.χ i p.1 p.2⁻¹ * character A.X p.2 p.1⁻¹ := by
      simp only [row,Finset.sum_mul,mul_assoc]
      rw [Finset.sum_comm]
      simp only [← Finset.mul_sum,expand]
    _ = ∑ j, (∑ p : G × G, D.χ i p.1 p.2⁻¹ * D.χ j p.1 p.2) * (v j : ℂ) := by
      simp only [lagrangian_character_turn]
      simp only [← expand,Finset.mul_sum,Finset.sum_mul,mul_assoc]
      rw [Finset.sum_comm]
    _ = _ := by simp [R.orthogonal]

omit [Fintype I] in
/-- The product of two nonzero channels cannot disappear. At least one
simple in their fusion product must occur in the algebra. -/
theorem not_occurs_of_product (i j : I) (hi : v i ≠ 0) (hj : v j ≠ 0)
    (bad : ∀ k, v k ≠ 0 → D.N i j k = 0) :
    ¬ ∃ A, BoundaryObstruction.Occurs (fun a => simpleObject (R.labels a)) v A := by
  rintro ⟨A,h⟩
  obtain ⟨x,hx⟩ := Module.finrank_pos_iff_exists_ne_zero.mp (Nat.pos_of_ne_zero ((h i).trans_ne hi))
  obtain ⟨y,hy⟩ := Module.finrank_pos_iff_exists_ne_zero.mp (Nat.pos_of_ne_zero ((h j).trans_ne hj))
  let f := (x ⊗ₘ y) ≫ MonObj.mul (X := A.X)
  have ne : f ≠ 0 := A.toCondensableAlgebra.channel_product hx hy
  obtain ⟨n,t,⟨e⟩⟩ := modular.decompose (simpleObject (R.labels i) ⊗ simpleObject (R.labels j))
  let p := Splitting.ofBiproduct (fun l => modular.representative (t l)) e
  have hit : ∃ l, p.inc l ≫ f ≠ 0 := by
    by_contra! miss
    apply ne
    rw [← Category.id_comp f,← p.total,Preadditive.sum_comp]
    exact Finset.sum_eq_zero (fun l _ => by rw [Category.assoc,miss,Limits.comp_zero])
  obtain ⟨l,hl⟩ := hit
  obtain ⟨k,eq⟩ := R.labels.surjective (t l)
  have vk : v k ≠ 0 := by
    rw [← h k]
    change Module.finrank ℂ (simpleObject (R.labels k) ⟶ A.X) ≠ 0
    rw [eq]
    apply Nat.ne_of_gt
    apply Module.finrank_pos_iff_exists_ne_zero.mpr
    exact ⟨_,hl⟩
  have fusion := bad k vk
  rw [← R.fusion_eq,eq] at fusion
  apply Nat.ne_of_gt _ fusion
  apply Module.finrank_pos_iff_exists_ne_zero.mpr
  refine ⟨p.inc l,?_⟩
  exact fun q => hl (by erw [q,Limits.zero_comp])

end TraceTable.Realization
namespace TraceInput
open RibbonCheck
variable {r m : ℕ} (D : TraceInput G r)

/-- An inverse of the residual certifies that the proposed multiplicities
violate this row over the same cyclotomic field as the character table. -/
theorem not_occurs_of_row {z : ℂ} (R : (D.table z).Realization) (v : Fin r → ℕ)
    (i : Fin r) (e : Fin m ≃ G) {phi : Value}
    (root : Scalar.eval z phi + z ^ phi.length = 0) (pos : 0 < phi.length)
    (len : ∀ j, (D.S i j).length = phi.length) (inv : Value) (size : inv.length = phi.length)
    (check : RibbonCheck.mul phi (RibbonCheck.add
      (Scalar.dot phi (fun j => [(v j : ℚ)]) (D.S i))
      ((natVal phi (m * v i)).map ((-1 : ℚ) * ·))) inv = natVal phi 1) :
    ¬ ∃ B, BoundaryObstruction.Occurs (fun j => TraceTable.simpleObject (R.labels j)) v B := by
  rintro ⟨B,h⟩
  have row := R.invariant v B h i
  rw [← Fintype.card_congr e, Fintype.card_fin] at row
  have d := Scalar.dot_eval z root pos (fun j => [(v j : ℚ)]) (D.S i) len
  have ne := congrArg (Scalar.eval z) check
  have l : (Scalar.dot phi (fun j => [(v j : ℚ)]) (D.S i)).length =
      ((natVal phi (m * v i)).map ((-1 : ℚ) * ·)).length := by
    rw [d.1,List.length_map,natVal,List.length_cons,List.length_replicate]
    omega
  rw [(Scalar.product z root pos _ _ size).2,Scalar.sum z l,d.2,Scalar.scale,evalNat,evalNat] at ne
  have dot : ∑ j, Scalar.eval z [(v j : ℚ)] * Scalar.eval z (D.S i j) =
      (m : ℂ) * v i := by
    convert row using 1
    apply Finset.sum_congr rfl
    intro j _
    simp [Scalar.eval,table,mul_comm]
  rw [dot] at ne
  simp at ne

end TraceInput
end
end WeylLib.Topo.DoubleRep
