import WeylLib.BoundaryObstruction

/-!
# Multiplicities in a pointed bulk

Multiplication by any nonzero channel into the algebra is injective on
the other channel space. When tensor products of simples are simple, the
resulting dimension inequality forces the occupied labels to be closed
under multiplication. Connectedness and the order of the support are
also checked in the given enumeration of simples.
-/
namespace WeylLib.Topo.BoundaryObstruction
open CategoryTheory MonoidalCategory MonObj CategoryTheory.Limits
universe v u
variable {C : Type u} [F : FusionCategory.{v} C] [BraidedCategory C]
  {I : Type*} (P : I → C) (v : I → ℕ)

/-- On each channel the product with a fixed nonzero channel has no kernel. -/
theorem product_bound {A : LagrangianAlgebra C} (h : Occurs P v A)
    {i j k : I} (e : P i ⊗ P j ≅ P k) (hj : v j ≠ 0) : v i ≤ v k := by
  let := F.homFinite (P i ⊗ P j) A.X
  have := Module.nontrivial_of_finrank_pos (Nat.pos_of_ne_zero ((h j).trans_ne hj))
  obtain ⟨g,hg⟩ := exists_ne (0 : P j ⟶ A.X)
  let m : (P i ⟶ A.X) →ₗ[ℂ] (P i ⊗ P j ⟶ A.X) := {
    toFun f := (f ⊗ₘ g) ≫ μ[A.X]
    map_add' f f' := by rw [MonoidalPreadditive.add_tensor, Preadditive.add_comp]
    map_smul' z f := by
      simp only [RingHom.id_apply,tensorHom_def,MonoidalLinear.smul_whiskerRight,Linear.smul_comp]
  }
  have inj : Function.Injective m := by
    apply (injective_iff_map_eq_zero m).mpr
    intro f eq
    by_contra hf
    exact A.toCondensableAlgebra.channel_product hf hg eq
  rw [← h i, ← h k, ← (Linear.homCongr ℂ e (Iso.refl _)).finrank_eq]
  exact LinearMap.finrank_le_finrank_of_injective inj

omit [BraidedCategory C] in
private theorem label (closed : IsAlgClosed ℂ) (X : C) (simple : Simple X)
    (dim : F.fpdim X = 1) : ∃ i, Nonempty (X ≅ F.representative i) := by
  have pos : 0 < F.fpdim X := by rw [dim]; exact one_pos
  rw [FusionCategory.dim_by_channels closed] at pos
  obtain ⟨i, _, ne⟩ := Finset.exists_ne_zero_of_sum_ne_zero pos.ne'
  have := Module.nontrivial_of_finrank_pos (Nat.pos_of_ne_zero (show
    Module.finrank ℂ (F.representative i ⟶ X) ≠ 0 by
    intro zero
    simp [zero] at ne))
  obtain ⟨f,h⟩ := exists_ne (0 : F.representative i ⟶ X)
  let := F.simple i
  let := isIso_of_hom_simple h
  exact ⟨i, ⟨(asIso f).symm⟩⟩

theorem pointed [Fintype I] (closed : IsAlgClosed ℂ)
    (simple : ∀ i, Simple (P i)) (dim : ∀ i, F.fpdim (P i) = 1)
    (complete : ∀ X, Simple X → ∃ i, Nonempty (X ≅ P i))
    (distinct : ∀ i j, (P i ≅ P j) → i = j)
    (mul : I → I → I) (fusion : ∀ i j, Nonempty (P i ⊗ P j ≅ P (mul i j)))
    (o : I) (unit : ∀ i, mul o i = i)
    (bad : ¬ (v o = 1 ∧ (∑ i, v i)^2 = Fintype.card I ∧
      ∀ i j, v j ≠ 0 → v i ≤ v (mul i j))) :
    ¬ ∃ A : LagrangianAlgebra C, Occurs P v A := by
  rintro ⟨A, h⟩
  obtain ⟨j,⟨u⟩⟩ := complete (𝟙_ C) F.unitSimple
  have iso : P o ≅ 𝟙_ C := (ρ_ (P o)).symm ≪≫ whiskerLeftIso (P o) u ≪≫
    (fusion o j).some ≪≫ eqToIso (congrArg P (unit j)) ≪≫ u.symm
  apply bad
  refine ⟨?_,?_,fun _ _ => product_bound P v h (fusion _ _).some⟩
  · rw [← h o, (Linear.homCongr ℂ iso (Iso.refl _)).finrank_eq]
    exact A.connected
  choose f hf using fun i => label closed (P i) (simple i) (dim i)
  have bij : Function.Bijective f := by
    constructor
    · intro i j e
      exact distinct i j ((hf i).some ≪≫ eqToIso (congrArg _ e) ≪≫ (hf j).some.symm)
    · intro i
      obtain ⟨a,⟨e⟩⟩ := complete (F.representative i) (F.simple i)
      exact ⟨a,F.distinct _ _ ⟨(hf a).some.symm ≪≫ e.symm⟩⟩
  by_contra ne
  apply dimension P v closed (Equiv.ofBijective f bij) (fun i => (hf i).some)
    (fun _ => 1) dim _ ⟨A,h⟩
  simp only [_root_.mul_one, one_pow, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  exact_mod_cast ne

end WeylLib.Topo.BoundaryObstruction
