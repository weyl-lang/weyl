import WeylLib.TwistedModular
import Mathlib.Analysis.Complex.Polynomial.Basic

/-!
The regular object represents the underlying vector space of a twisted
double. Its dimension bounds the number of inequivalent simple objects.
For a pointed double, a projective character gives a genuine half-braiding
and the bound certifies completeness of the list of characters.
-/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Twist Topo
noncomputable section

variable {G : Type} [Group G] {ω : Twist G}

theorem theta_start (ω : Twist G) (g x : G) : ω.theta g 1 x = 1 := by
  simp [theta, ω.normalized, first_one]

theorem theta_unit (ω : Twist G) (x y : G) : ω.theta 1 x y = 1 := by
  simp [theta, conjugate, ω.normalized, first_one, ω.last_one]

theorem gamma_unit (ω : Twist G) (g x : G) : gamma ω 1 g x = 1 := by
  simp [gamma, conjugate, ω.normalized, first_one]

section Regular
variable [Fintype G] [DecidableEq G]

/-- Evaluate an equivariant map on the identity in each flux block. -/
def atIdentity (X : TwistedDouble ω) : (ω.regularObject ⟶ X) →ₗ[ℂ] (X.1.I → ℂ) where
  toFun f i := f.f.mat (X.1.deg i, 1) i
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

theorem atIdentity_inj (X : TwistedDouble ω) : Function.Injective (atIdentity X) := by
  apply (injective_iff_map_eq_zero _).mpr
  intro f h
  have z (g : G) (i : X.1.I) : f.f.mat (g,1) i = 0 := by
    by_contra ne
    have e : conjugate g 1 = X.1.deg i := f.f.preserves _ _ ne
    have e' : g = X.1.deg i := by simpa [conjugate] using e
    exact ne (e'.symm ▸ congrFun h i : f.f.mat (g,1) i = 0)
  apply Center.ext
  apply Map.ext
  rintro ⟨g,x⟩ j
  have t := congrFun₂ ((commute _ _ f.f).mp f.comm x) (g,1) j
  change (∑ i, f.f.mat (g,1) i * act X x i j) =
    ∑ k : G × G, (if ((),g,1*x) = ((),k) then (ω.theta g 1 x : ℂ) else 0) * f.f.mat k j at t
  change f.f.mat (g,x) j = 0
  simpa [z, theta_start, ite_mul] using t.symm

theorem regularHom (X : TwistedDouble ω) :
    Module.finrank ℂ (ω.regularObject ⟶ X) = Fintype.card X.1.I := by
  have surj : Function.Surjective (atIdentity X) := by
    intro v
    refine ⟨∑ i, v i • orbit X i, ?_⟩
    rw [map_sum]
    funext j
    simp only [map_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    change (∑ i, v i * (if X.1.deg j = X.1.deg i then act X 1 i j else 0)) = v j
    rw [Fintype.sum_eq_single j]
    · simp [act_one]
    · intro i ne
      simp [act_one,ne]
  rw [(LinearEquiv.ofBijective _ ⟨atIdentity_inj X, surj⟩).finrank_eq, Module.finrank_pi]

theorem regular_generates (ω : Twist G) : FusionCategory.Regular ω.regularObject where
  generates i := by
    rw [regularHom]
    let := FusionCategory.simple (C := TwistedDouble ω) i
    exact positive (id_ne_zero _)
  tensor X Y := by
    rw [regularHom,regularHom,regularHom]
    exact Fintype.card_prod X.1.I Y.1.I

theorem global_dimension (ω : Twist G) :
    (∑ i, (FusionCategory.fpdim (C := TwistedDouble ω)
      (FusionCategory.representative i)) ^ 2) = (Fintype.card G : ℝ)^2 := by
  rw [(regular_generates ω).global_dimension inferInstance]
  change (Fintype.card (G × G) : ℝ) = _
  rw [Fintype.card_prod, Nat.cast_mul,sq]

theorem rank_bound (ω : Twist G) :
    FusionCategory.rank (C := TwistedDouble ω) ≤ Fintype.card G ^ 2 := by
  let F := modular (ω := ω)
  have le : ∑ _i : Fin F.rank, (1:ℝ) ≤ ∑ i, F.fpdim (F.representative i)^2 := by
    apply Finset.sum_le_sum
    intro i _
    let := F.simple i
    have pos := positive (id_ne_zero (F.representative i))
    apply one_le_pow₀
    change (1:ℝ) ≤ Fintype.card (F.representative i).1.I
    exact_mod_cast pos
  rw [global_dimension ω] at le
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at le
  exact_mod_cast le

theorem simple_label (X : TwistedDouble ω) [Simple X] :
    ∃ i, Nonempty (X ≅ FusionCategory.representative i) := by
  let F := modular (ω := ω)
  have pos : 0 < F.fpdim X := by
    change 0 < (Fintype.card X.1.I : ℝ)
    exact_mod_cast positive (id_ne_zero X)
  rw [FusionCategory.dim_by_channels inferInstance] at pos
  obtain ⟨i, _, ne⟩ := Finset.exists_ne_zero_of_sum_ne_zero pos.ne'
  have := Module.nontrivial_of_finrank_pos (Nat.pos_of_ne_zero (show
    Module.finrank ℂ (F.representative i ⟶ X) ≠ 0 by
    intro z
    simp [z] at ne))
  obtain ⟨f,h⟩ := exists_ne (0 : F.representative i ⟶ X)
  let := F.simple i
  let := isIso_of_hom_simple h
  exact ⟨i, ⟨(asIso f).symm⟩⟩

theorem complete_of_card {I : Type} [Fintype I] (X : I → TwistedDouble ω)
    (simple : ∀ i, Simple (X i)) (distinct : ∀ i j, (X i ≅ X j) → i = j)
    (size : Fintype.card I = Fintype.card G ^ 2) :
    ∀ Y : TwistedDouble ω, Simple Y → ∃ i, Nonempty (Y ≅ X i) := by
  choose f hf using fun i => @simple_label G _ ω _ _ (X i) (simple i)
  have inj : Function.Injective f := by
    intro i j eq
    exact distinct i j ((hf i).some ≪≫ eqToIso (congrArg _ eq) ≪≫ (hf j).some.symm)
  have onto := (Fintype.bijective_iff_injective_and_card f).mpr
    ⟨inj, le_antisymm (Fintype.card_le_of_injective f inj) (by rw [Fintype.card_fin,size]; exact rank_bound ω)⟩
  intro Y _
  obtain ⟨i,⟨e⟩⟩ := simple_label Y
  obtain ⟨j,rfl⟩ := onto.2 i
  exact ⟨j,⟨e ≪≫ (hf j).some.symm⟩⟩

end Regular

/-- A central flux and a one-dimensional representation of its twisted group algebra. -/
structure Charge (ω : Twist G) where
  g : G
  central : ∀ x, g * x = x * g
  χ : G → ℂˣ
  projective : ∀ x y, χ x * χ y = ω.theta g x y * χ (x*y)

namespace Charge
variable (a b : Charge ω)

theorem conj (x : G) : conjugate a.g x = a.g := by
  rw [conjugate, mul_assoc, a.central, ← mul_assoc, inv_mul_cancel, one_mul]

def exchange (Y : Graded ω) : line ω a.g ⊗ Y ≅ Y ⊗ line ω a.g :=
  permIso (Equiv.prodComm _ _) (fun i => a.central (Y.deg i.2)) (fun i => a.χ (Y.deg i.2))

theorem natural {Y Z : Graded ω} (f : Y ⟶ Z) :
    (line ω a.g ◁ f) ≫ (a.exchange Z).hom =
      (a.exchange Y).hom ≫ (f ▷ line ω a.g) := by
  apply Map.ext
  rintro ⟨⟨⟩,y⟩ ⟨z,⟨⟩⟩
  unfold exchange
  dsimp only [permIso]
  erw [comp_perm, perm_comp]
  · change (1:Matrix Unit Unit ℂ) () () * f.mat y z * (a.χ (Z.deg z) : ℂ) =
      (a.χ (Y.deg y) : ℂ) * (f.mat y z * (1:Matrix Unit Unit ℂ) () ())
    by_cases h : f.mat y z = 0
    · simp [h]
    simp [f.preserves _ _ h, mul_comm]

theorem actExchange (Y : Graded ω) : Acts (a.exchange Y).hom
    (fun i => (i.2, i.1)) (fun i => ↑(a.χ (Y.deg i.2))) := fun _ _ => rfl

theorem exchange_monoidal (Y Z : Graded ω) :
    (a.exchange (Y ⊗ Z)).hom = (α_ (line ω a.g) Y Z).inv ≫
      ((a.exchange Y).hom ▷ Z) ≫ (α_ Y (line ω a.g) Z).hom ≫
      (Y ◁ (a.exchange Z).hom) ≫ (α_ Y Z (line ω a.g)).inv := by
  have h := (actInv (line ω a.g) Y Z).comp (((a.actExchange Y).tensor (actId Z)).comp
    ((actAssoc Y (line ω a.g) Z).comp (((actId Y).tensor (a.actExchange Z)).comp
      (actInv Y Z (line ω a.g)))))
  apply Map.ext
  rintro ⟨⟨⟩,y,z⟩ j
  refine (a.actExchange (Y ⊗ Z) _ _).trans (Eq.trans ?_ (h _ _).symm)
  have e : a.χ (Y.deg y * Z.deg z) =
      (ω.phase a.g (Y.deg y) (Z.deg z))⁻¹ * (a.χ (Y.deg y) *
      (ω.phase (Y.deg y) a.g (Z.deg z) * (a.χ (Z.deg z) *
      (ω.phase (Y.deg y) (Z.deg z) a.g)⁻¹))) := by
    rw [← mul_left_cancel_iff (a := ω.theta a.g (Y.deg y) (Z.deg z)), ← a.projective]
    simp [theta, a.conj, div_eq_mul_inv, mul_comm, mul_left_comm, mul_assoc]
  simp only [id_eq, one_mul, mul_one]
  split
  · exact congrArg (fun x : ℂˣ => (x : ℂ)) e
  · rfl

def obj : TwistedDouble ω :=
  ⟨line ω a.g, a.exchange, a.exchange_monoidal, a.natural⟩

theorem act_eq (x : G) : act a.obj x () () = ↑(a.χ x) := by
  change (if ((),()) = ((),()) then ↑(a.χ x) else (0:ℂ)) = _
  exact ite_eq_left rfl

instance [Fintype G] [DecidableEq G] : Simple a.obj :=
  (dimension ω).simple_of_one Fintype.card_unit

theorem distinct (e : a.obj ≅ b.obj) : a.g = b.g ∧ a.χ = b.χ := by
  have hn : e.hom.f.mat () () ≠ 0 := by
    have h := congrArg (fun f : a.obj ⟶ a.obj => f.f.mat () ()) e.hom_inv_id
    change (∑ _ : Unit, e.hom.f.mat () () * e.inv.f.mat () ()) = (1:Matrix Unit Unit ℂ) () () at h
    intro z
    simp [z] at h
  refine ⟨e.hom.f.preserves _ _ hn, ?_⟩
  funext x
  have h := congrFun₂ ((commute _ _ e.hom.f).mp e.hom.comm x) () ()
  change (∑ _ : Unit, e.hom.f.mat () () * act b.obj x () ()) =
    ∑ _ : Unit, act a.obj x () () * e.hom.f.mat () () at h
  simp only [Fintype.sum_unique, act_eq, mul_comm (e.hom.f.mat () ())] at h
  exact Units.ext (mul_right_cancel₀ hn h.symm)

theorem twist : rotation a.obj = (a.χ a.g : ℂ) • 𝟙 a.obj := by
  apply Center.ext
  apply Map.ext
  rintro ⟨⟩ ⟨⟩
  change act a.obj a.g () () = (a.χ a.g : ℂ) * (1 : Matrix Unit Unit ℂ) () ()
  simp [act_eq]

theorem inv_braid : (β_ a.obj b.obj).inv.f = (a.exchange (line ω b.g)).inv := by
  erw [← cancel_epi (a.exchange (line ω b.g)).hom, Iso.hom_inv_id]
  exact congrArg (fun f => f.f) (β_ a.obj b.obj).hom_inv_id

theorem inverse_trace :
    trace (a.obj ⊗ b.obj) ((β_ b.obj a.obj).inv ≫ (β_ a.obj b.obj).inv) =
      ↑((b.χ a.g)⁻¹ * (a.χ b.g)⁻¹) := by
  change (∑ i : Unit × Unit, ∑ j : Unit × Unit,
    (β_ b.obj a.obj).inv.f.mat i j * (β_ a.obj b.obj).inv.f.mat j i) = _
  erw [Fintype.sum_eq_single ((),()) (fun _ ne => (ne (Subsingleton.elim _ _)).elim),
    Fintype.sum_eq_single ((),()) (fun _ ne => (ne (Subsingleton.elim _ _)).elim)]
  erw [inv_braid, inv_braid]
  simp [exchange,permIso,perm,line]
  split_ifs with h k <;> first | rfl | exact (h rfl).elim | exact (k rfl).elim

end Charge
end
end WeylLib.Cohomology.TwistedDouble
