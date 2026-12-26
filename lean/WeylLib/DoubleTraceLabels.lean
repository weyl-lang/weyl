import WeylLib.DoubleTrace

/-!
# Identifying the simple objects from graded representations

Orthogonality computes Hom dimensions by the group average. The sum of
squared dimensions excludes missing simples. No enumeration or sorting
convention for the abstract representatives enters the identification.
-/
namespace WeylLib.Topo.DoubleRep
open CategoryTheory MonoidalCategory ModularCategory
noncomputable section
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {X Y : DoubleRep G}

section Coordinates
variable {K I J : Type} [Field K] [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J]
  {σ : K →+* ℂ} (x : Coordinates σ X I) (y : Coordinates σ Y J)

theorem Coordinates.trace_formula (a t : G) :
    DoubleRep.character X a t = ∑ i, if a = x.flux i then σ (x.action t⁻¹ i i) else 0 := by
  rw [DoubleRep.character,LinearMap.trace_eq_matrix_trace ℂ x.basis,Matrix.trace]
  apply Finset.sum_congr rfl
  intro i _
  have h := congrFun (congrFun (x.act t) i) i
  rw [LinearMap.toMatrix_apply,Matrix.map_apply] at h
  simp only [Matrix.diag_apply,LinearMap.toMatrix_apply,LinearMap.comp_apply,x.grade]
  split <;> simp [h]

include x y in
theorem Coordinates.hom_character :
    (Fintype.card G : ℂ) * Module.finrank ℂ (X ⟶ Y) =
      ∑ p : G × G, DoubleRep.character X p.1 p.2⁻¹ * DoubleRep.character Y p.1 p.2 := by
  rw [x.character y]
  simp only [x.trace_formula, y.trace_formula, Finset.sum_mul, inv_inv]
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm (s := (Finset.univ : Finset (G × G)))]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm (s := (Finset.univ : Finset (G × G)))]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Fintype.sum_prod_type]
  conv_rhs => rw [Finset.sum_eq_single_of_mem (x.flux i) (Finset.mem_univ _) (by
    intro a _ ne
    simp [ne])]
  · split <;> rename_i h
    · simp only [h,ite_true,map_mul]
      simpa using (Equiv.sum_comp (Equiv.inv G) (fun t => σ (x.action t i i) * σ (y.action t⁻¹ j j)))
    · simp

end Coordinates

namespace TraceTable
variable {I : Type} [Fintype I] [DecidableEq I]

private theorem simple_of_end (h : Module.finrank ℂ (X ⟶ X) = 1) :
    ∃ k : SimpleLabel G, Nonempty (simpleObject k ≅ X) := by
  have nz : 𝟙 X ≠ 0 := by
    have := Module.nontrivial_of_finrank_pos (show 0 < Module.finrank ℂ (X ⟶ X) by omega)
    obtain ⟨f,hf⟩ := exists_ne (0 : X ⟶ X)
    exact fun e => hf (by rw [← Category.id_comp f,e,Limits.zero_comp])
  obtain ⟨n,k,⟨e⟩⟩ := modular.decompose X
  let p := Splitting.ofBiproduct (fun j => modular.representative (k j)) e
  have existsPart : ∃ j, p.proj j ≫ p.inc j ≠ 0 := by
    by_contra! bad
    exact nz (p.total.symm.trans (Finset.sum_eq_zero fun j _ => bad j))
  obtain ⟨j,hj⟩ := existsPart
  obtain ⟨c,hc⟩ := (finrank_eq_one_iff_of_ne_zero' (K := ℂ) _ nz).mp h (p.proj j ≫ p.inc j)
  have ne : p.inc j ≠ 0 := fun z => hj (by rw [z, Limits.comp_zero])
  have one : c = 1 := by
    apply smul_left_injective ℂ ne
    change c • p.inc j = (1 : ℂ) • p.inc j
    rw [← Category.comp_id (p.inc j), ← Linear.comp_smul, hc, ← Category.assoc, p.diag,
      Category.id_comp, one_smul, Category.comp_id]
  rw [one,one_smul] at hc
  exact ⟨k j,⟨⟨p.inc j,p.proj j,p.diag j,hc.symm⟩⟩⟩

private theorem label_equiv (P : I → DoubleRep G)
    (hom : ∀ i j, Module.finrank ℂ (P i ⟶ P j) = if i = j then 1 else 0)
    (total : ∑ i, (Module.finrank ℂ (P i).carrier)^2 = (Fintype.card G)^2) :
    ∃ e : I ≃ SimpleLabel G, ∀ i, Nonempty (simpleObject (e i) ≅ P i) := by
  choose k iso using fun i => simple_of_end (X := P i) ((hom i i).trans (ite_eq_left rfl))
  have inj : Function.Injective k := by
    intro i j h
    by_contra ne
    let u := (iso i).some.symm ≪≫ eqToIso (congrArg simpleObject h) ≪≫ (iso j).some
    have t := (Linear.homCongr ℂ (Iso.refl (P i)) u).finrank_eq
    rw [hom i i,hom i j,ite_eq_left rfl,ite_eq_right ne] at t
    contradiction
  let d (j : SimpleLabel G) := modular.fpdim (simpleObject j) ^ 2
  have sum : ∑ i, d (k i) = ∑ j, d j := by
    change _ = ∑ j, modular.fpdim (modular.representative j : DoubleRep G) ^ 2
    rw [(fiber G).regular.global_dimension inferInstance]
    simp only [d,fun i => modular.dim_iso (iso i).some]
    change ∑ i, (Module.finrank ℂ (P i).carrier : ℝ)^2 =
      (Module.finrank ℂ (G × G → ℂ) : ℝ)
    simp [Fintype.card_prod, ← sq]
    exact_mod_cast total
  have sur : Function.Surjective k := by
    classical
    have rest : ∑ j ∈ Finset.univ \ Finset.univ.image k, d j = 0 := by
      rw [Finset.sum_sdiff_eq_sub (Finset.subset_univ _), Finset.sum_image inj.injOn, sum, sub_self]
    intro j
    by_contra bad
    have pos (l) : 0 < d l := pow_pos (modular.dim_positive _) _
    exact (pos j).ne' ((Finset.sum_eq_zero_iff_of_nonneg (fun l _ => (pos l).le)).mp rest j
      (by simp [bad]))
  exact ⟨Equiv.ofBijective k ⟨inj,sur⟩,iso⟩

theorem character_iso (e : X ≅ Y) (a t : G) : character X a t = character Y a t := by
  let op (Z : DoubleRep G) := (Z.data.act t).comp (Z.data.grade a)
  have eq : (lin e.inv).comp ((op Y).comp (lin e.hom)) = op X := by
    ext x
    have h := congrArg (fun f => lin f (op X x)) e.hom_inv_id
    simpa only [lin_comp,lin_id,op,LinearMap.comp_apply,e.hom.property.2,e.hom.property.1] using h
  change LinearMap.trace ℂ _ (op X) = _
  rw [← eq, LinearMap.trace_comp_comm',LinearMap.comp_assoc]
  change LinearMap.trace ℂ _ ((op Y).comp (lin (e.inv ≫ e.hom))) = _
  rw [e.inv_hom_id]
  rfl

/-- Semantic equations checked by the finite certificate. The only matrix
inputs are the actions on individual simples. No F or R tensors are required. -/
structure Witness (D : TraceTable G I) where
  act : ∀ i, GradedAction G ℂ (Fin (D.d i))
  trace : ∀ i a t, character ((act i).rep (RingHom.id ℂ)) a t = D.χ i a t
  support : ∀ i a t, ¬ Commute a t → D.χ i a t = 0
  norm : ∑ i, D.d i ^ 2 = Fintype.card G ^ 2
  orthogonal : ∀ i j, ∑ p : G × G, D.χ i p.1 p.2⁻¹ * D.χ j p.1 p.2 =
    if i = j then (Fintype.card G : ℂ) else 0
  hopf : ∀ i j, ∑ a, ∑ b, D.χ i a b⁻¹ * D.χ j b a⁻¹ = D.S i j
  kink : ∀ i, ∑ a, D.χ i a a = D.T i * D.d i
  fusion : ∀ i j a t, ∑ b, D.χ i b t * D.χ j (b⁻¹ * a) t =
    ∑ k, (D.N i j k : ℂ) * D.χ k a t

namespace Witness
variable {D : TraceTable G I} (w : Witness D)

def obj (i : I) := (w.act i).rep (RingHom.id ℂ)

theorem hom (i j : I) :
    Module.finrank ℂ (w.obj i ⟶ w.obj j) = if i = j then 1 else 0 := by
  apply Nat.cast_injective (R := ℂ)
  apply mul_left_cancel₀ (show (Fintype.card G : ℂ) ≠ 0 by exact_mod_cast Fintype.card_ne_zero)
  unfold obj
  rw [Coordinates.hom_character ((w.act i).coordinates (RingHom.id ℂ))
    ((w.act j).coordinates (RingHom.id ℂ))]
  simp only [w.trace, w.orthogonal]
  split <;> simp

theorem fusion_dim (i j k : I) :
    Module.finrank ℂ (w.obj k ⟶ w.obj i ⊗ w.obj j) = D.N i j k := by
  apply Nat.cast_injective (R := ℂ)
  apply mul_left_cancel₀ (show (Fintype.card G : ℂ) ≠ 0 by exact_mod_cast Fintype.card_ne_zero)
  unfold obj
  rw [Coordinates.hom_character ((w.act k).coordinates (RingHom.id ℂ))
    (((w.act i).coordinates (RingHom.id ℂ)).tensor ((w.act j).coordinates (RingHom.id ℂ)))]
  simp only [tensor_character, w.trace, w.fusion, Finset.mul_sum, mul_left_comm (D.χ k _ _)]
  rw [Finset.sum_comm]
  simp only [← Finset.mul_sum, w.orthogonal, mul_ite,mul_zero,Finset.sum_ite_eq,
    Finset.mem_univ,ite_true]
  exact mul_comm _ _

theorem size (i : I) : Module.finrank ℂ (w.obj i).carrier = D.d i := by
  change Module.finrank ℂ (Fin (D.d i) → ℂ) = _
  simp

include w in
theorem realize : Nonempty D.Realization := by
  have norm : ∑ i, (Module.finrank ℂ (w.obj i).carrier)^2 = (Fintype.card G)^2 := by
    simp only [w.size,w.norm]
  obtain ⟨e,h⟩ := label_equiv w.obj w.hom norm
  have χ (i a t) : character (simpleObject (e i)) a t = D.χ i a t :=
    (character_iso (h i).some a t).trans (w.trace i a t)
  have dim (i) : modular.fpdim (simpleObject (e i)) = D.d i := by
    rw [modular.dim_iso (h i).some]
    exact congrArg Nat.cast (w.size i)
  have nonzero (i) : (D.d i : ℂ) ≠ 0 := by
    have pos : 0 < (D.d i : ℝ) := (dim i) ▸ modular.dim_positive (e i)
    exact_mod_cast (show D.d i ≠ 0 by exact_mod_cast pos.ne')
  refine ⟨⟨e,χ,dim,?_,?_,?_,?_,w.orthogonal,w.support⟩⟩
  · intro i j
    unfold inverseLinkS
    rw [inverse_hopf_trace]
    change ∑ a, ∑ b, character (simpleObject (e i)) a b⁻¹ *
      character (simpleObject (e j)) b a⁻¹ = _
    simp only [χ,w.hopf]
  · intro i
    change linkTrace (β_ (simpleObject (e i)) (simpleObject (e i))).hom /
      (modular.fpdim (simpleObject (e i)) : ℂ) = _
    rw [kink_trace,dim,Complex.ofReal_natCast]
    simp only [χ,w.kink,mul_div_cancel_right₀ _ (nonzero i)]
  · intro i
    let X := simpleObject (e i)
    have : Simple X := modular.simple _
    obtain ⟨z,hz⟩ := endomorphism_simple_eq_smul_id ℂ
      (show X ⟶ X from modular.twist.hom.app X)
    have eq := congrArg (fun f : X ⟶ X => LinearMap.trace ℂ X.carrier (lin f)) hz
    change LinearMap.trace ℂ _ (z • (LinearMap.id : Module.End ℂ X.carrier)) =
      LinearMap.trace ℂ _ (lin (modular.twist.hom.app X)) at eq
    rw [twist_formula,map_smul,LinearMap.trace_id,smul_eq_mul,DoubleModule.twist,map_sum] at eq
    have d : Module.finrank ℂ X.carrier = D.d i :=
      Nat.cast_injective (R := ℝ) (dim i)
    rw [d] at eq
    change z * (D.d i : ℂ) = ∑ a, character (simpleObject (e i)) a a at eq
    simp only [χ,w.kink] at eq
    rw [mul_right_cancel₀ (nonzero i) eq] at hz
    exact hz.symm
  · intro i j k
    rw [(Linear.homCongr ℂ (h k).some ((h i).some ⊗ᵢ (h j).some)).finrank_eq]
    exact w.fusion_dim i j k

end Witness

omit [Fintype I] in
/-- The object serving as the left unit in the displayed fusion table
must be the tensor unit of the double. -/
theorem Realization.vacuum {D : TraceTable G I} (R : D.Realization)
    (i : I) (unit : ∀ j, D.N i j j = 1) :
    Nonempty (simpleObject (R.labels i) ≅ 𝟙_ (DoubleRep G)) := by
  have : Simple (𝟙_ (DoubleRep G)) := modular.unitSimple
  obtain ⟨k,⟨u⟩⟩ := (labelsExist G).some.cover (𝟙_ (DoubleRep G))
  obtain ⟨j,eq⟩ := R.labels.surjective k
  let X := simpleObject (R.labels i)
  let U := simpleObject (R.labels j)
  let iso : U ≅ 𝟙_ (DoubleRep G) := eqToIso (congrArg simpleObject eq) ≪≫ u
  have : Simple X := modular.simple _
  have : Simple U := modular.simple _
  have : Nontrivial (U ⟶ X ⊗ U) := Module.nontrivial_of_finrank_pos
    (show 0 < Module.finrank ℂ (U ⟶ X ⊗ U) from
      lt_of_lt_of_eq zero_lt_one ((R.fusion_eq i j j).trans (unit j)).symm)
  obtain ⟨f,hf⟩ := exists_ne (0 : U ⟶ X ⊗ U)
  let r := (Iso.refl X ⊗ᵢ iso) ≪≫ ρ_ X
  have ne : f ≫ r.hom ≠ 0 := fun h => hf ((cancel_mono r.hom).mp (by rw [h, Limits.zero_comp]))
  have := isIso_of_hom_simple ne
  exact ⟨(asIso (f ≫ r.hom)).symm ≪≫ iso⟩

end TraceTable
end
end WeylLib.Topo.DoubleRep
