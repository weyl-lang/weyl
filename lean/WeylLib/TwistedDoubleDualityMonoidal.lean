import WeylLib.TwistedDoubleDuality

/-!
# The braided monoidal category of correspondences

The coherence laws hold in both centers, so only the compatibility of the structure
morphisms with the matrices of a correspondence has to be checked. The
associator uses the four pentagons. The braiding uses the two module
constraints once each.
-/

namespace WeylLib.Cohomology.TwistedDouble.PointedBimodule

open CategoryTheory MonoidalCategory Graded Twist
noncomputable section

variable {G H K : Type} [Group G] [Group H] [Group K] {ω : Twist G} {ω' : Twist H}
  (B : PointedBimodule ω ω' K)

/-- A pair of central objects with the same action on the bimodule category. -/
structure Pair where
  fst : TwistedDouble ω
  snd : TwistedDouble ω'
  iso : B.Correspondence fst snd

namespace Pair
variable {B} {P Q S T : Pair B}

/-- A pair of central morphisms with the same action. -/
@[ext] structure Hom (P Q : Pair B) where
  fst : P.fst ⟶ Q.fst
  snd : P.snd ⟶ Q.snd
  comm : ∀ k, P.iso.φ k * snd.f.mat = fst.f.mat * Q.iso.φ k

instance : Category (Pair B) where
  Hom := Hom
  id P := ⟨𝟙 _, 𝟙 _, fun k => (Matrix.mul_one _).trans (Matrix.one_mul _).symm⟩
  comp f g := ⟨f.fst ≫ g.fst, f.snd ≫ g.snd, fun k => by
    change _ * (f.snd.f.mat * g.snd.f.mat) = (f.fst.f.mat * g.fst.f.mat) * _
    rw [← Matrix.mul_assoc, f.comm, Matrix.mul_assoc, g.comm, Matrix.mul_assoc]⟩
  id_comp _ := Hom.ext (Category.id_comp _) (Category.id_comp _)
  comp_id _ := Hom.ext (Category.comp_id _) (Category.comp_id _)
  assoc _ _ _ := Hom.ext (Category.assoc _ _ _) (Category.assoc _ _ _)

@[ext] lemma hom_ext {f g : P ⟶ Q} (h : Hom.fst f = Hom.fst g) (k : Hom.snd f = Hom.snd g) :
    f = g := Hom.ext h k

/-- An isomorphism of pairs from isomorphisms of both components. -/
def isoMk (e : P.fst ≅ Q.fst) (d : P.snd ≅ Q.snd)
    (h : ∀ k, P.iso.φ k * d.hom.f.mat = e.hom.f.mat * Q.iso.φ k) : P ≅ Q where
  hom := ⟨e.hom, d.hom, h⟩
  inv := ⟨e.inv, d.inv, fun k => by
    have a : e.inv.f.mat * e.hom.f.mat = 1 := congrArg (fun f => f.f.mat) e.inv_hom_id
    have b : d.hom.f.mat * d.inv.f.mat = 1 := congrArg (fun f => f.f.mat) d.hom_inv_id
    calc
      _ = e.inv.f.mat * (e.hom.f.mat * Q.iso.φ k) * d.inv.f.mat := by
        rw [← Matrix.mul_assoc, a, Matrix.one_mul]
      _ = _ := by rw [← h, Matrix.mul_assoc, Matrix.mul_assoc, b, Matrix.mul_one]⟩
  hom_inv_id := Hom.ext e.hom_inv_id d.hom_inv_id
  inv_hom_id := Hom.ext e.inv_hom_id d.inv_hom_id

/-- Projection to the left center. -/
@[simps] def left (B : PointedBimodule ω ω' K) : Pair B ⥤ TwistedDouble ω where
  obj P := P.fst
  map f := Hom.fst f

/-- Projection to the right center. -/
@[simps] def right (B : PointedBimodule ω ω' K) : Pair B ⥤ TwistedDouble ω' where
  obj P := P.snd
  map f := Hom.snd f

lemma tensor_comm {X X' U U' : TwistedDouble ω} {Y Y' V V' : TwistedDouble ω'}
    (C : B.Correspondence X Y) (C' : B.Correspondence X' Y')
    (D : B.Correspondence U V) (D' : B.Correspondence U' V')
    (f : X ⟶ U) (f' : X' ⟶ U') (g : Y ⟶ V) (g' : Y' ⟶ V') (k : K)
    (h : C.φ k * g.f.mat = f.f.mat * D.φ k) (h' : C'.φ k * g'.f.mat = f'.f.mat * D'.φ k) :
    (C.tensor C').φ k * (g ⊗ₘ g').f.mat = (f ⊗ₘ f').f.mat * (D.tensor D').φ k := by
  ext ⟨a, b⟩ ⟨c, d⟩
  trans (B.join k (X.1.deg a) (X'.1.deg b) (V.1.deg c) (V'.1.deg d) : ℂ) *
    ((C.φ k * g.f.mat) a c * (C'.φ k * g'.f.mat) b d)
  · change (∑ r : Y.1.I × Y'.1.I,
      ((B.join k (X.1.deg a) (X'.1.deg b) (Y.1.deg r.1) (Y'.1.deg r.2) : ℂ) *
        (C.φ k a r.1 * C'.φ k b r.2)) * (g.f.mat r.1 c * g'.f.mat r.2 d)) = _
    rw [Matrix.mul_apply, Matrix.mul_apply, Finset.sum_mul_sum, Finset.mul_sum,
      Fintype.sum_prod_type]
    apply Finset.sum_congr rfl
    intro r _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro s _
    by_cases hr : g.f.mat r c = 0
    · simp [hr]
    by_cases hs : g'.f.mat s d = 0
    · simp [hs]
    rw [g.f.preserves r c hr, g'.f.preserves s d hs]
    ring
  · rw [h, h']
    change _ = ∑ r : U.1.I × U'.1.I, (f.f.mat a r.1 * f'.f.mat b r.2) *
      ((B.join k (U.1.deg r.1) (U'.1.deg r.2) (V.1.deg c) (V'.1.deg d) : ℂ) *
        (D.φ k r.1 c * D'.φ k r.2 d))
    rw [Matrix.mul_apply, Matrix.mul_apply, Finset.sum_mul_sum, Finset.mul_sum,
      Fintype.sum_prod_type]
    apply Finset.sum_congr rfl
    intro r _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro s _
    by_cases hr : f.f.mat a r = 0
    · simp [hr]
    by_cases hs : f'.f.mat b s = 0
    · simp [hs]
    rw [f.f.preserves a r hr, f'.f.preserves b s hs]
    ring

lemma assoc_comm {X X' X'' : TwistedDouble ω} {Y Y' Y'' : TwistedDouble ω'}
    (C : B.Correspondence X Y) (C' : B.Correspondence X' Y') (C'' : B.Correspondence X'' Y'')
    (k : K) : ((C.tensor C').tensor C'').φ k * (α_ Y Y' Y'').hom.f.mat =
      (α_ X X' X'').hom.f.mat * (C.tensor (C'.tensor C'')).φ k := by
  ext ⟨⟨a, b⟩, c⟩ ⟨d, e, f⟩
  change (∑ r : (Y.1.I × Y'.1.I) × Y''.1.I,
      ((B.join k (X.1.deg a * X'.1.deg b) (X''.1.deg c)
        (Y.1.deg r.1.1 * Y'.1.deg r.1.2) (Y''.1.deg r.2) : ℂ) *
        (((B.join k (X.1.deg a) (X'.1.deg b) (Y.1.deg r.1.1) (Y'.1.deg r.1.2) : ℂ) *
          (C.φ k a r.1.1 * C'.φ k b r.1.2)) * C''.φ k c r.2)) *
      (if (r.1.1, r.1.2, r.2) = (d, e, f) then
        (ω'.phase (Y.1.deg r.1.1) (Y'.1.deg r.1.2) (Y''.1.deg r.2) : ℂ) else 0)) =
    ∑ r : X.1.I × X'.1.I × X''.1.I,
      (if (a, b, c) = r then
        (ω.phase (X.1.deg a) (X'.1.deg b) (X''.1.deg c) : ℂ) else 0) *
      ((B.join k (X.1.deg r.1) (X'.1.deg r.2.1 * X''.1.deg r.2.2)
        (Y.1.deg d) (Y'.1.deg e * Y''.1.deg f) : ℂ) *
        (C.φ k r.1 d * ((B.join k (X'.1.deg r.2.1) (X''.1.deg r.2.2)
          (Y'.1.deg e) (Y''.1.deg f) : ℂ) * (C'.φ k r.2.1 e * C''.φ k r.2.2 f))))
  rw [Finset.sum_eq_single_of_mem ((d, e), f) (Finset.mem_univ _),
    Finset.sum_eq_single_of_mem (a, b, c) (Finset.mem_univ _)]
  · rw [ite_eq_left rfl, ite_eq_left rfl]
    by_cases hd : C.φ k a d = 0
    · simp [hd]
    by_cases he : C'.φ k b e = 0
    · simp [he]
    by_cases hf : C''.φ k c f = 0
    · simp [hf]
    have t := congrArg (fun u : ℂˣ => (u : ℂ)) (B.join_assoc _ _ _ _ _ _ k
      (C.graded k a d hd) (C'.graded k b e he) (C''.graded k c f hf))
    simp only [Units.val_mul] at t
    linear_combination (C.φ k a d * C'.φ k b e * C''.φ k c f) * t
  · intro r _ ne
    rw [ite_eq_right (Ne.symm ne), zero_mul]
  · rintro ⟨⟨r, s⟩, t⟩ _ ne
    rw [ite_eq_right, mul_zero]
    rintro ⟨⟩
    exact ne rfl

lemma join_one_left (k : K) (x : G) (y : H) : B.join k 1 x 1 y = 1 := by
  simp [join, B.one_left, B.one_mid, B.right_one]

lemma join_one_right (k : K) (x : G) (y : H) : B.join k x 1 y 1 = 1 := by
  simp [join, B.left_one, B.mid_one, B.one_right]

lemma unitor_left_comm {X : TwistedDouble ω} {Y : TwistedDouble ω'} (C : B.Correspondence X Y)
    (k : K) : ((Correspondence.unit B).tensor C).φ k * (λ_ Y).hom.f.mat =
      (λ_ X).hom.f.mat * C.φ k := by
  ext ⟨⟨⟩, a⟩ b
  change (∑ r : Unit × Y.1.I, ((B.join k 1 (X.1.deg a) 1 (Y.1.deg r.2) : ℂ) *
      (1 * C.φ k a r.2)) * (if r.2 = b then 1 else 0)) =
    ∑ r : X.1.I, (if a = r then 1 else 0) * C.φ k r b
  simp [join_one_left, Fintype.sum_prod_type]

lemma unitor_right_comm {X : TwistedDouble ω} {Y : TwistedDouble ω'} (C : B.Correspondence X Y)
    (k : K) : (C.tensor (Correspondence.unit B)).φ k * (ρ_ Y).hom.f.mat =
      (ρ_ X).hom.f.mat * C.φ k := by
  ext ⟨a, ⟨⟩⟩ b
  change (∑ r : Y.1.I × Unit, ((B.join k (X.1.deg a) 1 (Y.1.deg r.1) 1 : ℂ) *
      (C.φ k a r.1 * 1)) * (if r.1 = b then 1 else 0)) =
    ∑ r : X.1.I, (if a = r then 1 else 0) * C.φ k r b
  simp [join_one_right, Fintype.sum_prod_type]

/-- Compatibility with the braidings: the left module constraint of `C` at the
degree of `X'` and its right module constraint at the degree of `Y'` agree. -/
lemma braid_comm {X X' : TwistedDouble ω} {Y Y' : TwistedDouble ω'}
    (C : B.Correspondence X Y) (C' : B.Correspondence X' Y') (k : K) :
    (C.tensor C').φ k * (β_ Y Y').hom.f.mat = (β_ X X').hom.f.mat * (C'.tensor C).φ k := by
  ext ⟨a, b⟩ ⟨d, c⟩
  change (∑ r : Y.1.I × Y'.1.I,
      ((B.join k (X.1.deg a) (X'.1.deg b) (Y.1.deg r.1) (Y'.1.deg r.2) : ℂ) *
        (C.φ k a r.1 * C'.φ k b r.2)) * (Y.2.β Y'.1).hom.mat r (d, c)) =
    ∑ r : X'.1.I × X.1.I, (X.2.β X'.1).hom.mat (a, b) r *
      ((B.join k (X'.1.deg r.1) (X.1.deg r.2) (Y'.1.deg d) (Y.1.deg c) : ℂ) *
        (C'.φ k r.1 d * C.φ k r.2 c))
  have one : (∑ r : Y.1.I × Y'.1.I,
      ((B.join k (X.1.deg a) (X'.1.deg b) (Y.1.deg r.1) (Y'.1.deg r.2) : ℂ) *
        (C.φ k a r.1 * C'.φ k b r.2)) * (Y.2.β Y'.1).hom.mat r (d, c)) =
      (B.L (X.1.deg a) (X'.1.deg b) k * (B.M (X.1.deg a) k (Y'.1.deg d))⁻¹ : ℂˣ) *
        C'.φ k b d * ∑ r, C.φ k a r * (B.R k (Y.1.deg r) (Y'.1.deg d) *
          act Y (Y'.1.deg d) r c) := by
    rw [Fintype.sum_prod_type, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro r _
    rw [Finset.sum_eq_single_of_mem d (Finset.mem_univ _)]
    · rw [braid_entry, ite_eq_left rfl]
      simp only [join, Units.val_mul]
      ring
    · intro s _ ne
      rw [braid_entry, ite_eq_right ne, mul_zero]
  have two : (∑ r : X'.1.I × X.1.I, (X.2.β X'.1).hom.mat (a, b) r *
      ((B.join k (X'.1.deg r.1) (X.1.deg r.2) (Y'.1.deg d) (Y.1.deg c) : ℂ) *
        (C'.φ k r.1 d * C.φ k r.2 c))) =
      ((B.M (X'.1.deg b) k (Y.1.deg c))⁻¹ * B.R k (Y'.1.deg d) (Y.1.deg c) : ℂˣ) *
        C'.φ k b d * ∑ r, act X (X'.1.deg b) a r *
          (B.L (X'.1.deg b) (X.1.deg r) k * C.φ k r c) := by
    rw [Fintype.sum_prod_type, Finset.sum_eq_single_of_mem b (Finset.mem_univ _), Finset.mul_sum]
    · apply Finset.sum_congr rfl
      intro r _
      rw [braid_entry, ite_eq_left rfl]
      simp only [join, Units.val_mul]
      ring
    · intro s _ ne
      apply Finset.sum_eq_zero
      intro r _
      rw [braid_entry, ite_eq_right (Ne.symm ne), zero_mul]
  rw [one, two]
  by_cases h : C'.φ k b d = 0
  · simp [h]
  have l := C.left (X'.1.deg b) k a c
  have r := C.right k (Y'.1.deg d) a c
  rw [C'.graded k b d h] at l
  rw [l] at r
  have cancel (u v s t : ℂˣ) (S T : ℂ) (e : ((u * v)⁻¹ : ℂˣ) * S = ((s * t)⁻¹ : ℂˣ) * T) :
      ((u * s⁻¹ : ℂˣ) : ℂ) * T = ((v⁻¹ * t : ℂˣ) : ℂ) * S := by
    have w := congrArg (fun x => ((u * t : ℂˣ) : ℂ) * x) e
    simp only [← mul_assoc, ← Units.val_mul] at w
    rw [show u * t * (u * v)⁻¹ = v⁻¹ * t by
      rw [mul_inv]; calc
        _ = u * u⁻¹ * (v⁻¹ * t) := by ac_rfl
        _ = _ := by rw [mul_inv_cancel, one_mul],
      show u * t * (s * t)⁻¹ = u * s⁻¹ by
        rw [mul_inv]; calc
          _ = t * t⁻¹ * (u * s⁻¹) := by ac_rfl
          _ = _ := by rw [mul_inv_cancel, one_mul]] at w
    exact w.symm
  have t := cancel _ _ _ _ _ _ r
  linear_combination C'.φ k b d * t

instance : MonoidalCategoryStruct (Pair B) where
  tensorObj P Q := ⟨P.fst ⊗ Q.fst, P.snd ⊗ Q.snd, P.iso.tensor Q.iso⟩
  tensorHom {P Q S T} f g := ⟨Hom.fst f ⊗ₘ Hom.fst g, Hom.snd f ⊗ₘ Hom.snd g, fun k =>
    tensor_comm P.iso S.iso Q.iso T.iso _ _ _ _ k (Hom.comm f k) (Hom.comm g k)⟩
  whiskerLeft P {S T} g := ⟨P.fst ◁ Hom.fst g, P.snd ◁ Hom.snd g, fun k =>
    tensor_comm P.iso S.iso P.iso T.iso (𝟙 _) _ (𝟙 _) _ k (Hom.comm (𝟙 P) k) (Hom.comm g k)⟩
  whiskerRight {P Q} f S := ⟨Hom.fst f ▷ S.fst, Hom.snd f ▷ S.snd, fun k =>
    tensor_comm P.iso S.iso Q.iso S.iso _ (𝟙 _) _ (𝟙 _) k (Hom.comm f k) (Hom.comm (𝟙 S) k)⟩
  tensorUnit := ⟨𝟙_ _, 𝟙_ _, Correspondence.unit B⟩
  associator P Q S := isoMk (α_ _ _ _) (α_ _ _ _) (assoc_comm P.iso Q.iso S.iso)
  leftUnitor P := isoMk (λ_ _) (λ_ _) (unitor_left_comm P.iso)
  rightUnitor P := isoMk (ρ_ _) (ρ_ _) (unitor_right_comm P.iso)

instance : MonoidalCategory (Pair B) where
  tensorHom_def _ _ := Hom.ext (MonoidalCategory.tensorHom_def _ _) (MonoidalCategory.tensorHom_def _ _)
  id_tensorHom_id _ _ := Hom.ext (id_tensorHom_id _ _) (id_tensorHom_id _ _)
  tensorHom_comp_tensorHom _ _ _ _ :=
    Hom.ext (tensorHom_comp_tensorHom _ _ _ _) (tensorHom_comp_tensorHom _ _ _ _)
  whiskerLeft_id _ _ := Hom.ext (whiskerLeft_id _ _) (whiskerLeft_id _ _)
  id_whiskerRight _ _ := Hom.ext (id_whiskerRight _ _) (id_whiskerRight _ _)
  associator_naturality _ _ _ :=
    Hom.ext (associator_naturality _ _ _) (associator_naturality _ _ _)
  leftUnitor_naturality _ := Hom.ext (leftUnitor_naturality _) (leftUnitor_naturality _)
  rightUnitor_naturality _ := Hom.ext (rightUnitor_naturality _) (rightUnitor_naturality _)
  pentagon _ _ _ _ := Hom.ext (MonoidalCategory.pentagon _ _ _ _) (MonoidalCategory.pentagon _ _ _ _)
  triangle _ _ := Hom.ext (MonoidalCategory.triangle _ _) (MonoidalCategory.triangle _ _)

instance : BraidedCategory (Pair B) where
  braiding P Q := isoMk (β_ _ _) (β_ _ _) (braid_comm P.iso Q.iso)
  braiding_naturality_right _ _ _ _ := Hom.ext
    (BraidedCategory.braiding_naturality_right _ _) (BraidedCategory.braiding_naturality_right _ _)
  braiding_naturality_left _ _ := Hom.ext
    (BraidedCategory.braiding_naturality_left _ _) (BraidedCategory.braiding_naturality_left _ _)
  hexagon_forward _ _ _ := Hom.ext
    (BraidedCategory.hexagon_forward _ _ _) (BraidedCategory.hexagon_forward _ _ _)
  hexagon_reverse _ _ _ := Hom.ext
    (BraidedCategory.hexagon_reverse _ _ _) (BraidedCategory.hexagon_reverse _ _ _)

/-- The left projection preserves all structure strictly. -/
def leftCore (B : PointedBimodule ω ω' K) : (left B).CoreMonoidal where
  εIso := Iso.refl _
  μIso _ _ := Iso.refl _
  μIso_hom_natural_left _ _ := (Category.comp_id _).trans (Category.id_comp _).symm
  μIso_hom_natural_right _ _ := (Category.comp_id _).trans (Category.id_comp _).symm
  associativity P Q S := by
    change 𝟙 (P.fst ⊗ Q.fst) ▷ S.fst ≫ 𝟙 _ ≫ (α_ _ _ _).hom =
      (α_ _ _ _).hom ≫ P.fst ◁ 𝟙 (Q.fst ⊗ S.fst) ≫ 𝟙 _
    simp
  left_unitality P := by
    change (λ_ P.fst).hom = 𝟙 (𝟙_ _) ▷ P.fst ≫ 𝟙 _ ≫ (λ_ P.fst).hom
    simp
  right_unitality P := by
    change (ρ_ P.fst).hom = P.fst ◁ 𝟙 (𝟙_ _) ≫ 𝟙 _ ≫ (ρ_ P.fst).hom
    simp

/-- The right projection preserves all structure strictly. -/
def rightCore (B : PointedBimodule ω ω' K) : (right B).CoreMonoidal where
  εIso := Iso.refl _
  μIso _ _ := Iso.refl _
  μIso_hom_natural_left _ _ := (Category.comp_id _).trans (Category.id_comp _).symm
  μIso_hom_natural_right _ _ := (Category.comp_id _).trans (Category.id_comp _).symm
  associativity P Q S := by
    change 𝟙 (P.snd ⊗ Q.snd) ▷ S.snd ≫ 𝟙 _ ≫ (α_ _ _ _).hom =
      (α_ _ _ _).hom ≫ P.snd ◁ 𝟙 (Q.snd ⊗ S.snd) ≫ 𝟙 _
    simp
  left_unitality P := by
    change (λ_ P.snd).hom = 𝟙 (𝟙_ _) ▷ P.snd ≫ 𝟙 _ ≫ (λ_ P.snd).hom
    simp
  right_unitality P := by
    change (ρ_ P.snd).hom = P.snd ◁ 𝟙 (𝟙_ _) ≫ 𝟙 _ ≫ (ρ_ P.snd).hom
    simp

instance : (left B).Monoidal := (leftCore B).toMonoidal
instance : (right B).Monoidal := (rightCore B).toMonoidal

instance : (left B).Braided where
  braided P Q := by
    change 𝟙 _ ≫ (β_ P.fst Q.fst).hom = (β_ P.fst Q.fst).hom ≫ 𝟙 _
    simp

instance : (right B).Braided where
  braided P Q := by
    change 𝟙 _ ≫ (β_ P.snd Q.snd).hom = (β_ P.snd Q.snd).hom ≫ 𝟙 _
    simp

end Pair
end
end WeylLib.Cohomology.TwistedDouble.PointedBimodule
