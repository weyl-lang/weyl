import WeylLib.DoubleModulesReconstruct

/-!
# Size of nonzero subgroup modules

Choose a nonzero homogeneous vector in the identity corner. Its translates
under the twisted subgroup algebra lie in different graded pieces. Translate
the whole family to each coset. The corner projections separate the resulting
families, giving |G| linearly independent vectors in the underlying object.
-/
namespace WeylLib.Topo.DoubleRep.BoundaryData.Hecke
open CategoryTheory WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped Classical
noncomputable section
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B : BoundaryData G}

theorem independent (Y : Hecke B) {I : Type} [Fintype I] (a : I → G) (u : I → Y.X.V)
    (hu : ∀ i, Y.X.op (a i) (u i) ≠ 0)
    (disjoint : Function.Injective (fun p : I × B.H => p.2.val * a p.1)) :
    ∃ w : I × B.H → Y.X.V, LinearIndependent ℂ w := by
  let w (x : I × B.H) := Y.rho (B.basis x.2 1) (Y.X.op (a x.1) (u x.1))
  have ne (x : I × B.H) : w x ≠ 0 := by
    intro he
    have t := Y.multiply x.2⁻¹ x.2 (Y.X.op (a x.1) (u x.1))
    unfold w at he
    rw [he, map_zero, inv_mul_cancel, Y.fixed] at t
    exact smul_ne_zero (Units.ne_zero _) (hu x.1) t.symm
  have proj (x y : I × B.H) : Y.X.op (x.2.val * a x.1) (w y) = if x = y then w y else 0 := by
    unfold w
    rw [Y.grade, Y.X.laws.2]
    have test : (source y.2.val 1)⁻¹ * (x.2.val * a x.1) = a y.1 ↔ x = y := by
      rw [inv_mul_eq_iff_eq_mul]
      simp only [source,inv_one,one_mul,mul_one]
      exact disjoint.eq_iff
    simp only [test]
    split <;> simp
  refine ⟨w, Fintype.linearIndependent_iff.mpr ?_⟩
  intro c h x
  have e := congrArg (Y.X.op (x.2.val * a x.1)) h
  simp only [map_sum, map_smul, proj, map_zero] at e
  rw [Finset.sum_eq_single_of_mem x (Finset.mem_univ _)] at e
  · rw [ite_eq_left rfl] at e
    exact (smul_eq_zero.mp e).resolve_right (ne x)
  · exact fun y _ hxy => by rw [ite_eq_right (Ne.symm hxy), smul_zero]

variable (M : B.Modules)

theorem coord_out (i j : G ⧸ B.H) (v : (restrict M).X.V) :
    coord M i.out (M.X.data.act j.out⁻¹ (v : B.electric.space M).val) =
    if i = j then v else 0 := by
  rw [coord_act]
  split
  · next e =>
    subst j
    rw [inv_mul_cancel]
    apply Subtype.ext
    rw [coordinate, M.X.data.identity _ (M.X.mem _)]
    exact B.electric.fixed M _
  · next h =>
    apply coord_vanish
    intro h'
    apply Ne.symm h
    rw [← Quotient.out_eq' j, ← Quotient.out_eq' i]
    exact QuotientGroup.eq.mpr h'

theorem rank_of_disjoint {I : Type} [Fintype I] (a : I → G) (u : I → (restrict M).X.V)
    (hu : ∀ i, (restrict M).X.op (a i) (u i) ≠ 0)
    (disjoint : Function.Injective (fun p : I × B.H => p.2.val * a p.1)) :
    Fintype.card I * Fintype.card G ≤ Module.finrank ℂ M.X.carrier := by
  obtain ⟨w,hw⟩ := independent (restrict M) a u hu disjoint
  let t (p : (G ⧸ B.H) × (I × B.H)) :=
    M.X.data.act p.1.out⁻¹ (w p.2 : B.electric.space M).val
  suffices ind : LinearIndependent ℂ t by
    have e := ind.fintype_card_le_finrank
    rw [Fintype.card_prod,Fintype.card_prod,mul_left_comm] at e
    rw [← Fintype.card_congr (Equiv.ofBijective _ (transversal B.H)),Fintype.card_prod]
    exact e
  apply Fintype.linearIndependent_iff.mpr
  rintro c h ⟨i,x⟩
  have e := congrArg (coord M i.out) h
  rw [Fintype.sum_prod_type] at e
  simp only [map_sum, map_smul, map_zero, t, coord_out] at e
  rw [Finset.sum_eq_single_of_mem i (Finset.mem_univ _)] at e
  · simp only [ite_true] at e
    exact Fintype.linearIndependent_iff.mp hw (fun y => c (i,y)) e x
  · intro j _ ne
    simp [Ne.symm ne]

theorem rank [Simple M] : Fintype.card G ≤ Module.finrank ℂ M.X.carrier := by
  have nz : ∃ v : M.X.carrier, v ≠ 0 := by
    by_contra! h
    apply id_ne_zero M
    apply Mod.Hom.ext
    apply hom_ext
    intro v
    rw [h v, map_zero, map_zero]
  obtain ⟨v,hv⟩ := nz
  obtain ⟨g,hg⟩ : ∃ g, coord M g v ≠ 0 := by
    by_contra! h
    exact hv (injective M (by intro g; rw [h,map_zero]))
  obtain ⟨a, _, ha⟩ := Finset.exists_ne_zero_of_sum_ne_zero
    (((restrict M).X.laws.1 _).trans_ne hg)
  have dis : Function.Injective (fun p : Unit × B.H => p.2.val * a) := by
    intro x y h
    exact Prod.ext (Subsingleton.elim _ _) (Subtype.ext (mul_right_cancel h))
  simpa using rank_of_disjoint M (fun _ : Unit => a) (fun _ => coord M g v) (fun _ => ha) dis


/-- Distinct left cosets inside the double coset give independent copies
of the subgroup basis, even with a nontrivial twisting cocycle. -/
theorem orbit_rank {n : ℕ} (a : G) (v : M.X.carrier)
    (hv : M.X.data.grade a v ≠ 0)
    (move : G → Fin n → G) (mem : ∀ t j, move t j ∈ B.H)
    (apart : ∀ t i j, source a t * move t i * (move t j)⁻¹ * (source a t)⁻¹ ∈ B.H → i = j) :
    n * Fintype.card G ≤ Module.finrank ℂ M.X.carrier := by
  obtain ⟨t,ht⟩ : ∃ t, coord M t (M.X.data.grade a v) ≠ 0 := by
    by_contra! h
    exact hv (injective M (by intro t; rw [h,map_zero]))
  rw [coord_grade] at ht
  let Y := restrict M
  let b (i) : B.H := ⟨move t i,mem t i⟩
  let w (i) := Y.act (b i) (coord M t v)
  let g (i) := source (source a t) (move t i)
  have nz (i) : Y.X.op (g i) (w i) ≠ 0 := by
    change Y.X.op (source (source a t) (b i).val) (Y.act (b i) _) ≠ 0
    rw [Y.covariance]
    intro e
    have h := congrArg (Y.act (b i)⁻¹) e
    rw [Y.product,mul_inv_cancel,Y.identity,map_zero] at h
    exact ht h
  have dis : Function.Injective (fun p : Fin n × B.H => p.2.val * g p.1) := by
    rintro ⟨i,x⟩ ⟨j,y⟩ e
    change x.val * g i = y.val * g j at e
    have eq : i = j := by
      apply apart t
      have id (i) : source a t * move t i = (b i).val * g i := by
        simp [b,g,source,mul_assoc]
      have h : source a t * move t i * (move t j)⁻¹ * (source a t)⁻¹ =
          ((b i) * x⁻¹ * y * (b j)⁻¹ : B.H).val := by
        rw [mul_inv_eq_iff_eq_mul,mul_inv_eq_iff_eq_mul,mul_assoc,id,id]
        simp only [Subgroup.coe_mul,Subgroup.coe_inv,mul_assoc,inv_mul_cancel_left,← e]
      exact h ▸ (show ((b i) * x⁻¹ * y * (b j)⁻¹ : B.H).val ∈ B.H from Subtype.property _)
    subst j
    exact Prod.ext rfl (Subtype.ext (mul_right_cancel e))
  simpa using rank_of_disjoint M g w nz dis

end
end WeylLib.Topo.DoubleRep.BoundaryData.Hecke
