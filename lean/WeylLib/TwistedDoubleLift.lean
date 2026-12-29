import WeylLib.TwistedMonomialBoundary

/-!
# Braided autoequivalences of twisted doubles from gauge automorphisms

A group automorphism `e : G ≃* G` together with a normalized 2-cochain
`η : G → G → ℂˣ` whose coboundary relates `ω ∘ e` to `ω` induces a braided
monoidal autoequivalence of `TwistedDouble ω = Center (Graded ω)`. This covers
both outer automorphisms preserving `[ω]` and pure 2-cocycle twists
(`e = 1`, `η ∈ Z²(G, U(1))`). Every such autoequivalence fixes the electric
boundary algebra `Electric.algebra ω` as a monoid object.
-/

namespace WeylLib.Cohomology.TwistedDouble

open CategoryTheory MonoidalCategory Graded Twist Topo
noncomputable section

variable {G : Type} [Group G] {ω : Twist G}

/-- A group automorphism `e` and normalized 2-cochain `η` twisting `ω` to `ω ∘ e`. -/
structure GaugeAuto (ω : Twist G) where
  e : G ≃* G
  η : G → G → ℂˣ
  left : ∀ g, η 1 g = 1
  right : ∀ g, η g 1 = 1
  coboundary : ∀ a b c,
    η a b * η (a * b) c * ω.phase a b c =
      ω.phase (e a) (e b) (e c) * η b c * η a (b * c)

namespace GaugeAuto

variable (A : GaugeAuto ω)

private lemma coboundary_symm_add {M : Type} [AddCommGroup M]
    (e : G ≃* G) (η : G → G → M) (w : G → G → G → M)
    (h : ∀ a b c, η a b + η (a * b) c + w a b c = w (e a) (e b) (e c) + η b c + η a (b * c))
    (a b c : G) :
    (-η (e.symm a) (e.symm b)) + (-η (e.symm (a * b)) (e.symm c)) + w a b c =
      w (e.symm a) (e.symm b) (e.symm c) + (-η (e.symm b) (e.symm c)) +
        (-η (e.symm a) (e.symm (b * c))) := by
  have hc := h (e.symm a) (e.symm b) (e.symm c)
  simp only [map_mul, MulEquiv.apply_symm_apply] at hc ⊢
  linear_combination (norm := abel) -hc

/-- The inverse gauge automorphism `(e⁻¹, (η ∘ e⁻¹)⁻¹)`. -/
def symm : GaugeAuto ω where
  e := A.e.symm
  η a b := (A.η (A.e.symm a) (A.e.symm b))⁻¹
  left g := by simp [A.left]
  right g := by simp [A.right]
  coboundary a b c :=
    coboundary_symm_add (M := Additive ℂˣ) A.e
      (fun x y => Additive.ofMul (A.η x y))
      (fun x y z => Additive.ofMul (ω.phase x y z))
      (fun x y z => congrArg Additive.ofMul (A.coboundary x y z)) a b c

lemma symm_symm : A.symm.symm = A := by
  cases A
  simp only [symm, MulEquiv.symm_symm, inv_inv, MulEquiv.symm_apply_apply]

/-- The regraded space `e_* X`, keeping the same index type `X.I`. -/
abbrev gradedObj (X : Graded ω) : Graded ω where
  I := X.I
  deg i := A.e (X.deg i)

/-- The strict functor `Graded ω ⥤ Graded ω` pushing degrees along `e`. -/
abbrev gradedFunctor : Graded ω ⥤ Graded ω where
  obj := A.gradedObj
  map f := ⟨f.mat, fun i j h => congrArg A.e (f.preserves i j h)⟩
  map_id _ := rfl
  map_comp _ _ := rfl

private def halfBraidHom (X : TwistedDouble ω) (Y : Graded ω) :
    A.gradedObj X.1 ⊗ Y ⟶ Y ⊗ A.gradedObj X.1 where
  mat a b :=
    if a.2 = b.1 then
      (A.η (X.1.deg a.1) (A.e.symm (Y.deg a.2)) : ℂ) *
        act X (A.e.symm (Y.deg a.2)) a.1 b.2 *
        ((A.η (A.e.symm (Y.deg a.2)) (X.1.deg b.2))⁻¹ : ℂ)
    else 0
  preserves := by
    rintro ⟨i, y⟩ ⟨z, j⟩ h
    by_cases hy : y = z
    · subst z
      rw [ite_eq_left rfl] at h
      have hact : act X (A.e.symm (Y.deg y)) i j ≠ 0 :=
        right_ne_zero_of_mul (left_ne_zero_of_mul h)
      have hj := shifted X (A.e.symm (Y.deg y)) i j hact
      change A.e (X.1.deg i) * Y.deg y = Y.deg y * A.e (X.1.deg j)
      have hm := congrArg A.e (move (X.1.deg i) (A.e.symm (Y.deg y)))
      simpa [hj, map_mul] using hm
    · exact (h (ite_eq_right hy)).elim

private lemma undo_shifted (X : TwistedDouble ω) (x : G) (i j : X.1.I) (h : undo X x i j ≠ 0) :
    X.1.deg i = conjugate (X.1.deg j) x := by
  have t : x * X.1.deg i = X.1.deg j * x :=
    (X.2.β (line ω x)).inv.preserves ((), i) (j, ()) h
  exact mul_left_cancel (t.trans (move _ _))

private def halfBraidInv (X : TwistedDouble ω) (Y : Graded ω) :
    Y ⊗ A.gradedObj X.1 ⟶ A.gradedObj X.1 ⊗ Y where
  mat a b :=
    if a.1 = b.2 then
      (A.η (A.e.symm (Y.deg a.1)) (X.1.deg a.2) : ℂ) *
        undo X (A.e.symm (Y.deg a.1)) a.2 b.1 *
        ((A.η (X.1.deg b.1) (A.e.symm (Y.deg a.1)))⁻¹ : ℂ)
    else 0
  preserves := by
    rintro ⟨y, i⟩ ⟨j, z⟩ h
    by_cases hy : y = z
    · subst z
      rw [ite_eq_left rfl] at h
      have hu : undo X (A.e.symm (Y.deg y)) i j ≠ 0 :=
        right_ne_zero_of_mul (left_ne_zero_of_mul h)
      have hi := undo_shifted X (A.e.symm (Y.deg y)) i j hu
      change Y.deg y * A.e (X.1.deg i) = A.e (X.1.deg j) * Y.deg y
      have hm := congrArg A.e (move (X.1.deg j) (A.e.symm (Y.deg y)))
      simpa [hi, map_mul] using hm.symm
    · exact (h (ite_eq_right hy)).elim

private lemma undo_act (X : TwistedDouble ω) (x : G) : undo X x * act X x = 1 :=
  mul_eq_one_comm.mp (act_undo X x)

/-- The half-braiding of `A.centerObj X` on `Y`. -/
def halfBraid (X : TwistedDouble ω) (Y : Graded ω) :
    A.gradedObj X.1 ⊗ Y ≅ Y ⊗ A.gradedObj X.1 where
  hom := A.halfBraidHom X Y
  inv := A.halfBraidInv X Y
  hom_inv_id := by
    apply Map.ext
    rintro ⟨i, y⟩ ⟨j, z⟩
    change (∑ p : Y.I × X.1.I, (A.halfBraidHom X Y).mat (i, y) p *
        (A.halfBraidInv X Y).mat p (j, z)) = if (i, y) = (j, z) then (1 : ℂ) else 0
    rw [Fintype.sum_prod_type, Finset.sum_eq_single_of_mem y (Finset.mem_univ _)]
    · by_cases hy : y = z
      · subst z
        simp only [halfBraidHom, halfBraidInv]
        have hterm (k : X.1.I) :
            ((A.η (X.1.deg i) (A.e.symm (Y.deg y)) : ℂ) * act X (A.e.symm (Y.deg y)) i k *
              ((A.η (A.e.symm (Y.deg y)) (X.1.deg k))⁻¹ : ℂ)) *
            ((A.η (A.e.symm (Y.deg y)) (X.1.deg k) : ℂ) * undo X (A.e.symm (Y.deg y)) k j *
              ((A.η (X.1.deg j) (A.e.symm (Y.deg y)))⁻¹ : ℂ)) =
            (A.η (X.1.deg i) (A.e.symm (Y.deg y)) : ℂ) *
              ((A.η (X.1.deg j) (A.e.symm (Y.deg y)))⁻¹ : ℂ) *
              (act X (A.e.symm (Y.deg y)) i k * undo X (A.e.symm (Y.deg y)) k j) := by
          have nz : (A.η (A.e.symm (Y.deg y)) (X.1.deg k) : ℂ) ≠ 0 := Units.ne_zero _
          field_simp [nz]
        rw [Finset.sum_congr rfl (fun k _ => by rw [ite_eq_left trivial, ite_eq_left trivial, hterm k]), ← Finset.mul_sum]
        have h1 := congrFun₂ (act_undo X (A.e.symm (Y.deg y))) i j
        rw [Matrix.mul_apply, Matrix.one_apply] at h1
        rw [h1]
        by_cases hij : i = j
        · subst j
          have nz : (A.η (X.1.deg i) (A.e.symm (Y.deg y)) : ℂ) ≠ 0 := Units.ne_zero _
          rw [ite_eq_left rfl, ite_eq_left rfl, mul_one, mul_inv_cancel₀ nz]
        · rw [ite_eq_right hij, mul_zero, ite_eq_right (fun h => hij (Prod.ext_iff.mp h).1)]
      · simp [halfBraidInv, hy]
    · intro a _ hne
      apply Finset.sum_eq_zero
      intro k _
      change (if y = a then _ else (0 : ℂ)) * _ = 0
      rw [ite_eq_right (Ne.symm hne), zero_mul]
  inv_hom_id := by
    apply Map.ext
    rintro ⟨y, i⟩ ⟨z, j⟩
    change (∑ p : X.1.I × Y.I, (A.halfBraidInv X Y).mat (y, i) p *
        (A.halfBraidHom X Y).mat p (z, j)) = if (y, i) = (z, j) then (1 : ℂ) else 0
    rw [Fintype.sum_prod_type]
    have hinner (k : X.1.I) :
        (∑ a : Y.I, (A.halfBraidInv X Y).mat (y, i) (k, a) * (A.halfBraidHom X Y).mat (k, a) (z, j)) =
          (A.halfBraidInv X Y).mat (y, i) (k, y) * (A.halfBraidHom X Y).mat (k, y) (z, j) :=
      Finset.sum_eq_single_of_mem y (Finset.mem_univ _)
        (fun a _ hne => by
          change (if y = a then _ else (0 : ℂ)) * _ = 0
          rw [ite_eq_right (Ne.symm hne), zero_mul])
    simp_rw [hinner]
    by_cases hy : y = z
    · subst z
      simp only [halfBraidInv, halfBraidHom]
      have hterm (k : X.1.I) :
          ((A.η (A.e.symm (Y.deg y)) (X.1.deg i) : ℂ) * undo X (A.e.symm (Y.deg y)) i k *
            ((A.η (X.1.deg k) (A.e.symm (Y.deg y)))⁻¹ : ℂ)) *
          ((A.η (X.1.deg k) (A.e.symm (Y.deg y)) : ℂ) * act X (A.e.symm (Y.deg y)) k j *
            ((A.η (A.e.symm (Y.deg y)) (X.1.deg j))⁻¹ : ℂ)) =
          (A.η (A.e.symm (Y.deg y)) (X.1.deg i) : ℂ) *
            ((A.η (A.e.symm (Y.deg y)) (X.1.deg j))⁻¹ : ℂ) *
            (undo X (A.e.symm (Y.deg y)) i k * act X (A.e.symm (Y.deg y)) k j) := by
        have nz : (A.η (X.1.deg k) (A.e.symm (Y.deg y)) : ℂ) ≠ 0 := Units.ne_zero _
        field_simp [nz]
      rw [Finset.sum_congr rfl (fun k _ => by rw [ite_eq_left trivial, ite_eq_left trivial, hterm k]), ← Finset.mul_sum]
      have h1 := congrFun₂ (undo_act X (A.e.symm (Y.deg y))) i j
      rw [Matrix.mul_apply, Matrix.one_apply] at h1
      rw [h1]
      by_cases hij : i = j
      · subst j
        have nz : (A.η (A.e.symm (Y.deg y)) (X.1.deg i) : ℂ) ≠ 0 := Units.ne_zero _
        rw [ite_eq_left rfl, ite_eq_left rfl, mul_one, mul_inv_cancel₀ nz]
      · rw [ite_eq_right hij, mul_zero, ite_eq_right (fun h => hij (Prod.ext_iff.mp h).2)]
    · rw [ite_eq_right (fun h => hy (Prod.ext_iff.mp h).1)]
      apply Finset.sum_eq_zero
      intro k _
      change _ * (if y = z then _ else (0 : ℂ)) = 0
      rw [ite_eq_right hy, mul_zero]

lemma halfBraid_entry (X : TwistedDouble ω) (Y : Graded ω)
    (i j : X.1.I) (y z : Y.I) :
    (A.halfBraid X Y).hom.mat (i, y) (z, j) =
      if y = z then
        (A.η (X.1.deg i) (A.e.symm (Y.deg y)) : ℂ) *
          act X (A.e.symm (Y.deg y)) i j *
          ((A.η (A.e.symm (Y.deg y)) (X.1.deg j))⁻¹ : ℂ)
      else 0 := rfl

lemma halfBraid_natural (X : TwistedDouble ω) {Y Z : Graded ω} (f : Y ⟶ Z) :
    A.gradedObj X.1 ◁ f ≫ (A.halfBraid X Z).hom =
      (A.halfBraid X Y).hom ≫ f ▷ A.gradedObj X.1 := by
  apply Map.ext
  rintro ⟨i, y⟩ ⟨z, j⟩
  change (∑ k : X.1.I × Z.I, ((if i = k.1 then (1 : ℂ) else 0) * f.mat y k.2) *
      (A.halfBraid X Z).hom.mat k (z, j)) =
    ∑ k : Y.I × X.1.I, (A.halfBraid X Y).hom.mat (i, y) k *
      (f.mat k.1 z * (if k.2 = j then (1 : ℂ) else 0))
  rw [Finset.sum_eq_single_of_mem (i, z) (Finset.mem_univ _),
    Finset.sum_eq_single_of_mem (y, j) (Finset.mem_univ _)]
  · rw [ite_eq_left rfl, one_mul, ite_eq_left rfl, mul_one,
      halfBraid_entry, halfBraid_entry, ite_eq_left rfl, ite_eq_left rfl]
    by_cases hf : f.mat y z = 0
    · simp [hf]
    rw [f.preserves y z hf]
    ring
  · rintro ⟨a, b⟩ _ hne
    rw [halfBraid_entry]
    by_cases ha : y = a
    · subst a
      have hb : b ≠ j := fun h => hne (by rw [h])
      simp [hb]
    · simp [ha]
  · rintro ⟨a, b⟩ _ hne
    rw [halfBraid_entry]
    by_cases ha : i = a
    · subst a
      have hb : b ≠ z := fun h => hne (by rw [h])
      simp [hb]
    · simp [ha]

private lemma phase_twist_add {M : Type} [AddCommGroup M]
    (e : G ≃* G) (η : G → G → M) (w : G → G → G → M)
    (h : ∀ a b c, η a b + η (a * b) c + w a b c = w (e a) (e b) (e c) + η b c + η a (b * c))
    (g x y : G) :
    (-w (e g) (e x) (e y)) + (η g x - η x (conjugate g x)) +
      w (e x) (e (conjugate g x)) (e y) + (η (conjugate g x) y - η y (conjugate g (x * y))) +
      (-w (e x) (e y) (e (conjugate g (x * y)))) +
      (w g x y + w x y (conjugate g (x * y)) - w x (conjugate g x) y) =
    η g (x * y) - η (x * y) (conjugate g (x * y)) := by
  have c1 := h g x y
  have c2 := h x (conjugate g x) y
  have c3 := h x y (conjugate g (x * y))
  have m1 : g * x = x * conjugate g x := move g x
  have m2 : conjugate g x * y = y * conjugate g (x * y) := by
    rw [← twice]; exact move (conjugate g x) y
  rw [m1] at c1
  rw [m2] at c2
  linear_combination (norm := abel) c1 - c2 + c3

private lemma phase_twist (g x y : G) :
    (ω.phase (A.e g) (A.e x) (A.e y))⁻¹ *
      (A.η g x * (A.η x (conjugate g x))⁻¹) *
      ω.phase (A.e x) (A.e (conjugate g x)) (A.e y) *
      (A.η (conjugate g x) y * (A.η y (conjugate g (x * y)))⁻¹) *
      (ω.phase (A.e x) (A.e y) (A.e (conjugate g (x * y))))⁻¹ *
      ω.theta g x y =
    A.η g (x * y) * (A.η (x * y) (conjugate g (x * y)))⁻¹ :=
  phase_twist_add (M := Additive ℂˣ) A.e
    (fun a b => Additive.ofMul (A.η a b))
    (fun a b c => Additive.ofMul (ω.phase a b c))
    (fun a b c => congrArg Additive.ofMul (A.coboundary a b c)) g x y

lemma halfBraid_monoidal (X : TwistedDouble ω) (Y Z : Graded ω) :
    (A.halfBraid X (Y ⊗ Z)).hom =
      (α_ (A.gradedObj X.1) Y Z).inv ≫
      ((A.halfBraid X Y).hom ▷ Z) ≫
      (α_ Y (A.gradedObj X.1) Z).hom ≫
      (Y ◁ (A.halfBraid X Z).hom) ≫
      (α_ Y Z (A.gradedObj X.1)).inv := by
  apply Map.ext
  rintro ⟨i, y, z⟩ ⟨⟨y', z'⟩, j⟩
  erw [halfBraid_entry, assoc_inv_before]
  have step :
      (((A.halfBraid X Y).hom ▷ Z) ≫
        (α_ Y (A.gradedObj X.1) Z).hom ≫
        (Y ◁ (A.halfBraid X Z).hom) ≫
        (α_ Y Z (A.gradedObj X.1)).inv).mat ((i, y), z) ((y', z'), j) =
      if y = y' ∧ z = z' then
        ∑ k : X.1.I,
          (A.halfBraid X Y).hom.mat (i, y) (y', k) *
          (ω.phase (Y.deg y') (A.e (X.1.deg k)) (Z.deg z') : ℂ) *
          (A.halfBraid X Z).hom.mat (k, z) (z', j) *
          ((ω.phase (Y.deg y') (Z.deg z') (A.e (X.1.deg j)) : ℂ)⁻¹)
      else 0 := by
    change (∑ p : (Y.I × X.1.I) × Z.I,
      ((A.halfBraid X Y).hom.mat (i, y) p.1 * (if z = p.2 then (1 : ℂ) else 0)) *
      ((α_ Y (A.gradedObj X.1) Z).hom ≫ (Y ◁ (A.halfBraid X Z).hom) ≫
        (α_ Y Z (A.gradedObj X.1)).inv).mat p ((y', z'), j)) = _
    rw [Fintype.sum_prod_type]
    have inner (p1 : Y.I × X.1.I) :
        (∑ p2 : Z.I, ((A.halfBraid X Y).hom.mat (i, y) p1 * (if z = p2 then (1 : ℂ) else 0)) *
          ((α_ Y (A.gradedObj X.1) Z).hom ≫ (Y ◁ (A.halfBraid X Z).hom) ≫
            (α_ Y Z (A.gradedObj X.1)).inv).mat (p1, p2) ((y', z'), j)) =
        (A.halfBraid X Y).hom.mat (i, y) p1 *
          ((α_ Y (A.gradedObj X.1) Z).hom ≫ (Y ◁ (A.halfBraid X Z).hom) ≫
            (α_ Y Z (A.gradedObj X.1)).inv).mat (p1, z) ((y', z'), j) := by
      rw [Finset.sum_eq_single_of_mem z (Finset.mem_univ _)]
      · rw [ite_eq_left rfl, mul_one]
      · intro p2 _ hne; rw [ite_eq_right (Ne.symm hne), mul_zero, zero_mul]
    erw [Finset.sum_congr rfl (fun p1 _ => inner p1), Fintype.sum_prod_type]
    have outer (k : X.1.I) :
        ((α_ Y (A.gradedObj X.1) Z).hom ≫ (Y ◁ (A.halfBraid X Z).hom) ≫
          (α_ Y Z (A.gradedObj X.1)).inv).mat ((y', k), z) ((y', z'), j) =
        (ω.phase (Y.deg y') (A.e (X.1.deg k)) (Z.deg z) : ℂ) *
          (A.halfBraid X Z).hom.mat (k, z) (z', j) *
          ((ω.phase (Y.deg y') (Z.deg z') (A.e (X.1.deg j)) : ℂ)⁻¹) := by
      erw [assoc_before, comp_perm]
      · change _ * (((if y' = y' then (1 : ℂ) else 0) *
          (A.halfBraid X Z).hom.mat (k, z) (z', j)) * _) = _
        rw [ite_eq_left rfl, one_mul, Units.val_inv_eq_inv_val, ← mul_assoc]
        rfl
      · exact fun _ => (mul_assoc _ _ _).symm
    by_cases hyz : y = y' ∧ z = z'
    · obtain ⟨rfl, rfl⟩ := hyz
      rw [ite_eq_left ⟨rfl, rfl⟩, Finset.sum_eq_single_of_mem y (Finset.mem_univ _)]
      · apply Finset.sum_congr rfl
        intro k _
        rw [outer k]; ring
      · intro a _ hne
        apply Finset.sum_eq_zero
        intro k _
        rw [halfBraid_entry, ite_eq_right (Ne.symm hne), zero_mul]
    · rw [ite_eq_right hyz]
      apply Finset.sum_eq_zero
      intro a _
      apply Finset.sum_eq_zero
      intro k _
      by_cases ha : y = a
      · subst a
        have hzero : ((α_ Y (A.gradedObj X.1) Z).hom ≫ (Y ◁ (A.halfBraid X Z).hom) ≫
            (α_ Y Z (A.gradedObj X.1)).inv).mat ((y, k), z) ((y', z'), j) = 0 := by
          erw [assoc_before, comp_perm]
          · change _ * (((if y = y' then (1 : ℂ) else 0) *
              (A.halfBraid X Z).hom.mat (k, z) (z', j)) * _) = _
            by_cases hy : y = y'
            · have hz : z ≠ z' := fun h => hyz ⟨hy, h⟩
              rw [halfBraid_entry, ite_eq_right hz]; simp
            · rw [ite_eq_right hy]; simp
          · exact fun _ => (mul_assoc _ _ _).symm
        rw [hzero, mul_zero]
      · rw [halfBraid_entry, ite_eq_right ha, zero_mul]
  rw [step]
  by_cases hyz : y = y' ∧ z = z'
  · obtain ⟨rfl, rfl⟩ := hyz
    erw [ite_eq_left rfl, ite_eq_left ⟨rfl, rfl⟩]
    set x := A.e.symm (Y.deg y)
    set w := A.e.symm (Z.deg z)
    have hxy : A.e.symm ((Y ⊗ Z).deg (y, z)) = x * w := map_mul A.e.symm _ _
    have hx : Y.deg y = A.e x := (A.e.apply_symm_apply _).symm
    have hw : Z.deg z = A.e w := (A.e.apply_symm_apply _).symm
    rw [hxy, Finset.mul_sum]
    have hterm (k : X.1.I) :
        ((ω.phase (A.e (X.1.deg i)) (Y.deg y) (Z.deg z) : ℂ)⁻¹) *
          ((A.halfBraid X Y).hom.mat (i, y) (y, k) *
           (ω.phase (Y.deg y) (A.e (X.1.deg k)) (Z.deg z) : ℂ) *
           (A.halfBraid X Z).hom.mat (k, z) (z, j) *
           ((ω.phase (Y.deg y) (Z.deg z) (A.e (X.1.deg j)) : ℂ)⁻¹)) =
        (((ω.phase (A.e (X.1.deg i)) (A.e x) (A.e w) : ℂ)⁻¹) *
          ((A.η (X.1.deg i) x : ℂ) * (A.η x (conjugate (X.1.deg i) x) : ℂ)⁻¹) *
          (ω.phase (A.e x) (A.e (conjugate (X.1.deg i) x)) (A.e w) : ℂ) *
          ((A.η (conjugate (X.1.deg i) x) w : ℂ) * (A.η w (conjugate (X.1.deg i) (x * w)) : ℂ)⁻¹) *
          ((ω.phase (A.e x) (A.e w) (A.e (conjugate (X.1.deg i) (x * w))) : ℂ)⁻¹)) *
          (act X x i k * act X w k j) := by
      rw [halfBraid_entry, halfBraid_entry, ite_eq_left rfl, ite_eq_left rfl, hx, hw,
        MulEquiv.symm_apply_apply, MulEquiv.symm_apply_apply]
      by_cases h1 : act X x i k = 0
      · simp [h1]
      by_cases h2 : act X w k j = 0
      · simp [h2]
      have hk : X.1.deg k = conjugate (X.1.deg i) x := shifted X x i k h1
      have hj : X.1.deg j = conjugate (X.1.deg i) (x * w) := by
        rw [shifted X w k j h2, hk, twice]
      rw [hk, hj]; ring
    rw [Units.val_inv_eq_inv_val]
    erw [Finset.sum_congr rfl (fun k _ => hterm k), ← Finset.mul_sum]
    change _ = _ * (act X x * act X w) i j
    rw [projective X x w i j]
    by_cases hact : act X (x * w) i j = 0
    · rw [hact]; simp only [mul_zero, zero_mul]
    have hj : X.1.deg j = conjugate (X.1.deg i) (x * w) := shifted X (x * w) i j hact
    have pt := congrArg (fun u : ℂˣ => (u : ℂ)) (A.phase_twist (X.1.deg i) x w)
    simp only [Units.val_mul, Units.val_inv_eq_inv_val] at pt
    rw [hj, ← mul_assoc, pt]
    ring
  · have hne : ((y, z) : (Y ⊗ Z).I) ≠ (y', z') := fun h => hyz (Prod.ext_iff.mp h)
    erw [ite_eq_right hne, ite_eq_right hyz, mul_zero]

/-- The image of `X : TwistedDouble ω` under `A`. -/
abbrev centerObj (X : TwistedDouble ω) : TwistedDouble ω :=
  ⟨A.gradedObj X.1, A.halfBraid X, A.halfBraid_monoidal X, A.halfBraid_natural X⟩

/-- Action on `centerObj X` matches `halfBraid_entry`. -/
lemma act_centerObj (X : TwistedDouble ω) (g : G) (i j : X.1.I) :
    act (A.centerObj X) g i j =
      (A.η (X.1.deg i) (A.e.symm g) : ℂ) *
        act X (A.e.symm g) i j *
        ((A.η (A.e.symm g) (X.1.deg j))⁻¹ : ℂ) := by
  change (A.halfBraid X (line ω g)).hom.mat (i, ()) ((), j) = _
  erw [halfBraid_entry, ite_eq_left rfl]
  rfl

/-- The braided monoidal autoequivalence of `TwistedDouble ω` induced by `A`. -/
abbrev centerFunctor : TwistedDouble ω ⥤ TwistedDouble ω where
  obj := A.centerObj
  map {X Y} f :=
    ⟨A.gradedFunctor.map f.f, (commute _ _ _).mpr fun g => by
      ext i j
      have hcomm := congrFun₂ ((commute X Y f.f).mp f.comm (A.e.symm g)) i j
      change (∑ k, f.f.mat i k * act (A.centerObj Y) g k j) =
        ∑ k, act (A.centerObj X) g i k * f.f.mat k j
      have lhs : (∑ k, f.f.mat i k * act (A.centerObj Y) g k j) =
          (A.η (X.1.deg i) (A.e.symm g) : ℂ) *
            (f.f.mat * act Y (A.e.symm g)) i j *
            ((A.η (A.e.symm g) (Y.1.deg j))⁻¹ : ℂ) := by
        erw [Matrix.mul_apply, Finset.mul_sum, Finset.sum_mul]
        apply Finset.sum_congr rfl
        intro k _
        rw [act_centerObj]
        by_cases hf : f.f.mat i k = 0
        · simp [hf]
        rw [f.f.preserves i k hf]; ring
      have rhs : (∑ k, act (A.centerObj X) g i k * f.f.mat k j) =
          (A.η (X.1.deg i) (A.e.symm g) : ℂ) *
            (act X (A.e.symm g) * f.f.mat) i j *
            ((A.η (A.e.symm g) (Y.1.deg j))⁻¹ : ℂ) := by
        erw [Matrix.mul_apply, Finset.mul_sum, Finset.sum_mul]
        apply Finset.sum_congr rfl
        intro k _
        rw [act_centerObj]
        by_cases hf : f.f.mat k j = 0
        · simp [hf]
        rw [f.f.preserves k j hf]; ring
      rw [lhs, rhs, hcomm]⟩
  map_id _ := rfl
  map_comp _ _ := rfl

instance : A.centerFunctor.Additive where map_add := by intros; rfl
instance : A.centerFunctor.Linear ℂ where map_smul := by intros; rfl

/-- `A.symm.centerFunctor ∘ A.centerFunctor ≅ 𝟭`. -/
def centerCancel : A.centerFunctor ⋙ A.symm.centerFunctor ≅ 𝟭 (TwistedDouble ω) :=
  NatIso.ofComponents (fun X =>
    let isoG : A.symm.gradedObj (A.gradedObj X.1) ≅ X.1 :=
      permIso (Equiv.refl X.1.I) (fun x => A.e.symm_apply_apply (X.1.deg x)) (fun _ => 1)
    @Center.isoMk _ _ _ (A.symm.centerObj (A.centerObj X)) X
      ⟨isoG.hom, (commute _ _ _).mpr fun g => by
        ext i j
        change (∑ k : X.1.I, (if i = k then (1 : ℂ) else 0) * act X g k j) =
          ∑ k : X.1.I, act (A.symm.centerObj (A.centerObj X)) g i k * (if k = j then (1 : ℂ) else 0)
        simp only [ite_mul, one_mul, zero_mul, mul_ite, mul_one, mul_zero,
          Finset.sum_ite_eq, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
        rw [act_centerObj, act_centerObj]
        simp only [symm, MulEquiv.symm_symm, MulEquiv.symm_apply_apply,
          Units.val_inv_eq_inv_val, inv_inv]
        have nz1 : (A.η (X.1.deg i) g : ℂ) ≠ 0 := Units.ne_zero _
        have nz2 : (A.η g (X.1.deg j) : ℂ) ≠ 0 := Units.ne_zero _
        field_simp [nz1, nz2]⟩
      (inferInstance : IsIso isoG.hom))
    (fun {X Y} f => by
      apply Center.ext; apply Map.ext; intro i j
      change (∑ k : Y.1.I, f.f.mat i k * (if k = j then (1 : ℂ) else 0)) =
        ∑ k : X.1.I, (if i = k then (1 : ℂ) else 0) * f.f.mat k j
      simp)

instance : A.centerFunctor.IsEquivalence :=
  (CategoryTheory.Equivalence.mk A.centerFunctor A.symm.centerFunctor
    A.centerCancel.symm
    (by simpa only [A.symm_symm] using A.symm.centerCancel)).isEquivalence_functor

private lemma gamma_twist_add {M : Type} [AddCommGroup M]
    (e : G ≃* G) (η : G → G → M) (w : G → G → G → M)
    (h : ∀ a b c, η a b + η (a * b) c + w a b c = w (e a) (e b) (e c) + η b c + η a (b * c))
    (a b t : G) :
    η a b + η (a * b) t - η t (conjugate (a * b) t) +
      (w a b t - w a t (conjugate b t) + w t (conjugate a t) (conjugate b t)) =
    (w (e a) (e b) (e t) - w (e a) (e t) (e (conjugate b t)) +
      w (e t) (e (conjugate a t)) (e (conjugate b t))) +
      (η a t - η t (conjugate a t)) + (η b t - η t (conjugate b t)) +
      η (conjugate a t) (conjugate b t) := by
  have c1 := h a b t
  have c2 := h a t (conjugate b t)
  have c3 := h t (conjugate a t) (conjugate b t)
  have m1 : t * conjugate b t = b * t := (move b t).symm
  have m2 : t * conjugate a t = a * t := (move a t).symm
  have m3 : conjugate a t * conjugate b t = conjugate (a * b) t := by
    simp [conjugate, mul_assoc]
  rw [m1] at c2
  rw [m2, m3] at c3
  linear_combination (norm := abel) c1 - c2 + c3

private lemma gamma_twist (a b t : G) :
    A.η a b * A.η (a * b) t * (A.η t (conjugate (a * b) t))⁻¹ * gamma ω a b t =
    gamma ω (A.e a) (A.e b) (A.e t) *
      (A.η a t * (A.η t (conjugate a t))⁻¹) *
      (A.η b t * (A.η t (conjugate b t))⁻¹) *
      A.η (conjugate a t) (conjugate b t) := by
  have ec1 : A.e (conjugate a t) = conjugate (A.e a) (A.e t) := by simp [conjugate]
  have ec2 : A.e (conjugate b t) = conjugate (A.e b) (A.e t) := by simp [conjugate]
  rw [gamma, gamma, ← ec1, ← ec2]
  exact gamma_twist_add (M := Additive ℂˣ) A.e
    (fun x y => Additive.ofMul (A.η x y))
    (fun x y z => Additive.ofMul (ω.phase x y z))
    (fun x y z => congrArg Additive.ofMul (A.coboundary x y z)) a b t

/-- Monoidal tensorator on `TwistedDouble ω`. -/
def centerMu (X Y : TwistedDouble ω) :
    A.centerObj X ⊗ A.centerObj Y ≅ A.centerObj (X ⊗ Y) :=
  let isoG : A.gradedObj X.1 ⊗ A.gradedObj Y.1 ≅ A.gradedObj (X.1 ⊗ Y.1) :=
    permIso (Equiv.refl (X.1.I × Y.1.I)) (fun _ => (map_mul A.e _ _).symm)
      (fun p => A.η (X.1.deg p.1) (Y.1.deg p.2))
  @Center.isoMk _ _ _ (A.centerObj X ⊗ A.centerObj Y) (A.centerObj (X ⊗ Y))
    ⟨isoG.hom, (commute _ _ _).mpr fun g => by
      ext ⟨i, j⟩ ⟨k, l⟩
      change (∑ p : X.1.I × Y.1.I, (if (i, j) = p then (A.η (X.1.deg i) (Y.1.deg j) : ℂ) else 0) *
          act (A.centerObj (X ⊗ Y)) g p (k, l)) =
        ∑ p : X.1.I × Y.1.I, act (A.centerObj X ⊗ A.centerObj Y) g (i, j) p *
          (if p = (k, l) then (A.η (X.1.deg p.1) (Y.1.deg p.2) : ℂ) else 0)
      rw [Finset.sum_eq_single_of_mem (i, j) (Finset.mem_univ _),
        Finset.sum_eq_single_of_mem (k, l) (Finset.mem_univ _)]
      · rw [ite_eq_left rfl, ite_eq_left rfl]
        change (A.η (X.1.deg i) (Y.1.deg j) : ℂ) * act (A.centerObj (X ⊗ Y)) g (i, j) (k, l) =
          act (A.centerObj X ⊗ A.centerObj Y) g (i, j) (k, l) * (A.η (X.1.deg k) (Y.1.deg l) : ℂ)
        have hL : act (A.centerObj (X ⊗ Y)) g (i, j) (k, l) =
            (A.η (X.1.deg i * Y.1.deg j) (A.e.symm g) : ℂ) *
              ((gamma ω (X.1.deg i) (Y.1.deg j) (A.e.symm g) : ℂ) *
                (act X (A.e.symm g) i k * act Y (A.e.symm g) j l)) *
              ((A.η (A.e.symm g) ((X ⊗ Y).1.deg (k, l)))⁻¹ : ℂ) := by
          rw [A.act_centerObj (X ⊗ Y) g (i, j) (k, l), act_tensor X Y]; rfl
        rw [hL, act_tensor (A.centerObj X) (A.centerObj Y), A.act_centerObj X, A.act_centerObj Y]
        by_cases h1 : act X (A.e.symm g) i k = 0
        · simp [h1]
        by_cases h2 : act Y (A.e.symm g) j l = 0
        · simp [h2]
        set t := A.e.symm g
        have hk : X.1.deg k = conjugate (X.1.deg i) t := shifted X t i k h1
        have hl : Y.1.deg l = conjugate (Y.1.deg j) t := shifted Y t j l h2
        have hkl : (X ⊗ Y).1.deg (k, l) = conjugate (X.1.deg i * Y.1.deg j) t := by
          change X.1.deg k * Y.1.deg l = _
          rw [hk, hl]; simp [conjugate, mul_assoc]
        have hg : g = A.e t := (A.e.apply_symm_apply g).symm
        change (A.η (X.1.deg i) (Y.1.deg j) : ℂ) *
            ((A.η (X.1.deg i * Y.1.deg j) t : ℂ) *
              ((gamma ω (X.1.deg i) (Y.1.deg j) t : ℂ) * (act X t i k * act Y t j l)) *
              ((A.η t ((X ⊗ Y).1.deg (k, l)))⁻¹ : ℂ)) =
          (gamma ω (A.e (X.1.deg i)) (A.e (Y.1.deg j)) g : ℂ) *
            (((A.η (X.1.deg i) t : ℂ) * act X t i k * ((A.η t (X.1.deg k))⁻¹ : ℂ)) *
             ((A.η (Y.1.deg j) t : ℂ) * act Y t j l * ((A.η t (Y.1.deg l))⁻¹ : ℂ))) *
            (A.η (X.1.deg k) (Y.1.deg l) : ℂ)
        rw [hkl, hk, hl, hg]
        have gt := congrArg (fun u : ℂˣ => (u : ℂ)) (A.gamma_twist (X.1.deg i) (Y.1.deg j) t)
        simp only [Units.val_mul, Units.val_inv_eq_inv_val] at gt
        calc
          _ = ((A.η (X.1.deg i) (Y.1.deg j) : ℂ) * (A.η (X.1.deg i * Y.1.deg j) t : ℂ) *
                ((A.η t (conjugate (X.1.deg i * Y.1.deg j) t))⁻¹ : ℂ) *
                (gamma ω (X.1.deg i) (Y.1.deg j) t : ℂ)) *
                (act X t i k * act Y t j l) := by ring
          _ = _ := by rw [gt]; ring
      · intro p _ hne; rw [ite_eq_right hne, mul_zero]
      · intro p _ hne; rw [ite_eq_right (Ne.symm hne), zero_mul]⟩
    (inferInstance : IsIso isoG.hom)

private lemma act_unit_one (g : G) : act (𝟙_ (TwistedDouble ω)) g () () = 1 := by
  change ((λ_ (line ω g)).hom ≫ (ρ_ (line ω g)).inv).mat ((), ()) ((), ()) = 1
  erw [perm_comp]
  · change (1 : ℂ) * (if ((), ()) = ((), ()) then (1 : ℂ) else 0) = 1
    simp
  · exact fun _ => one_mul _

/-- Unit comparison on `TwistedDouble ω`. -/
def centerEps : 𝟙_ (TwistedDouble ω) ≅ A.centerObj (𝟙_ (TwistedDouble ω)) :=
  let isoG : 𝟙_ (Graded ω) ≅ A.gradedObj (𝟙_ (Graded ω)) :=
    permIso (Equiv.refl Unit) (fun _ => (map_one A.e).symm) (fun _ => 1)
  @Center.isoMk _ _ _ (𝟙_ (TwistedDouble ω)) (A.centerObj (𝟙_ (TwistedDouble ω)))
    ⟨isoG.hom, (commute _ _ _).mpr fun g => by
      ext ⟨⟩ ⟨⟩
      change (∑ _ : Unit, (1 : ℂ) * act (A.centerObj (𝟙_ (TwistedDouble ω))) g () ()) =
        ∑ _ : Unit, act (𝟙_ (TwistedDouble ω)) g () () * 1
      simp only [Fintype.sum_unique, one_mul, mul_one]
      erw [act_centerObj]
      change (A.η 1 (A.e.symm g) : ℂ) * act (𝟙_ (TwistedDouble ω)) (A.e.symm g) () () *
        ((A.η (A.e.symm g) 1)⁻¹ : ℂ) = _
      rw [A.left, A.right, act_unit_one, act_unit_one]
      simp⟩
    (inferInstance : IsIso isoG.hom)

/-- Monoidal structure on `A.centerFunctor`. -/
def centerMonoidal : A.centerFunctor.CoreMonoidal where
  εIso := A.centerEps
  μIso := A.centerMu
  μIso_hom_natural_left {X Y} f Z := by
    apply Center.ext; apply Map.ext; rintro ⟨i, k⟩ ⟨j, l⟩
    change (∑ p : Y.1.I × Z.1.I, (f.f.mat i p.1 * (if k = p.2 then (1 : ℂ) else 0)) *
        (if p = (j, l) then (A.η (Y.1.deg p.1) (Z.1.deg p.2) : ℂ) else 0)) =
      ∑ p : X.1.I × Z.1.I, (if (i, k) = p then (A.η (X.1.deg i) (Z.1.deg k) : ℂ) else 0) *
        (f.f.mat p.1 j * (if p.2 = l then (1 : ℂ) else 0))
    rw [Finset.sum_eq_single_of_mem (j, l) (Finset.mem_univ _),
      Finset.sum_eq_single_of_mem (i, k) (Finset.mem_univ _)]
    · rw [ite_eq_left rfl, ite_eq_left rfl]
      by_cases hf : f.f.mat i j = 0
      · simp [hf]
      rw [f.f.preserves i j hf]
      by_cases hkl : k = l <;> simp [hkl, mul_comm]
    · intro p _ hne; rw [ite_eq_right (Ne.symm hne), zero_mul]
    · intro p _ hne; rw [ite_eq_right hne, mul_zero]
  μIso_hom_natural_right {X Y} Z f := by
    apply Center.ext; apply Map.ext; rintro ⟨k, i⟩ ⟨l, j⟩
    change (∑ p : Z.1.I × Y.1.I, ((if k = p.1 then (1 : ℂ) else 0) * f.f.mat i p.2) *
        (if p = (l, j) then (A.η (Z.1.deg p.1) (Y.1.deg p.2) : ℂ) else 0)) =
      ∑ p : Z.1.I × X.1.I, (if (k, i) = p then (A.η (Z.1.deg k) (X.1.deg i) : ℂ) else 0) *
        ((if p.1 = l then (1 : ℂ) else 0) * f.f.mat p.2 j)
    rw [Finset.sum_eq_single_of_mem (l, j) (Finset.mem_univ _),
      Finset.sum_eq_single_of_mem (k, i) (Finset.mem_univ _)]
    · rw [ite_eq_left rfl, ite_eq_left rfl]
      by_cases hf : f.f.mat i j = 0
      · simp [hf]
      rw [f.f.preserves i j hf]
      by_cases hkl : k = l <;> simp [hkl, mul_comm]
    · intro p _ hne; rw [ite_eq_right (Ne.symm hne), zero_mul]
    · intro p _ hne; rw [ite_eq_right hne, mul_zero]
  associativity X Y Z := by
    apply Center.ext; apply Map.ext; rintro ⟨⟨x, y⟩, z⟩ ⟨x', y', z'⟩
    have h1 : ((A.centerMu X Y).hom ▷ A.centerObj Z ≫ (A.centerMu (X ⊗ Y) Z).hom ≫
        A.centerFunctor.map (α_ X Y Z).hom).f.mat ((x, y), z) (x', y', z') =
      if (x, y, z) = (x', y', z') then
        (A.η (X.1.deg x) (Y.1.deg y) : ℂ) * (A.η (X.1.deg x * Y.1.deg y) (Z.1.deg z) : ℂ) *
          (ω.phase (X.1.deg x) (Y.1.deg y) (Z.1.deg z) : ℂ)
      else 0 := by
      have ha : Acts ((A.centerMu X Y).hom.f ▷ A.gradedObj Z.1) id
          (fun p => (A.η (X.1.deg p.1.1) (Y.1.deg p.1.2) : ℂ)) := by
        rintro ⟨⟨a, b⟩, c⟩ ⟨⟨a', b'⟩, c'⟩
        change (if (a, b) = (a', b') then (A.η (X.1.deg a) (Y.1.deg b) : ℂ) else 0) *
          (if c = c' then (1 : ℂ) else 0) = if ((a, b), c) = ((a', b'), c') then _ else 0
        by_cases h1 : (a, b) = (a', b') <;> by_cases h2 : c = c' <;> simp [h1, h2]
      have hb : Acts (A.centerMu (X ⊗ Y) Z).hom.f id
          (fun p => (A.η (X.1.deg p.1.1 * Y.1.deg p.1.2) (Z.1.deg p.2) : ℂ)) := fun _ _ => rfl
      have hc : Acts (A.gradedFunctor.map (α_ X.1 Y.1 Z.1).hom)
          (fun p => (p.1.1, p.1.2, p.2))
          (fun p => (ω.phase (X.1.deg p.1.1) (Y.1.deg p.1.2) (Z.1.deg p.2) : ℂ)) := fun _ _ => rfl
      erw [(ha.comp (hb.comp hc)) ((x, y), z) (x', y', z')]
      dsimp only [id]
      by_cases h : (x, y, z) = (x', y', z')
      · erw [ite_eq_left h, ite_eq_left h]; ring
      · erw [ite_eq_right h, ite_eq_right h]
    have h2 : ((α_ (A.centerObj X) (A.centerObj Y) (A.centerObj Z)).hom ≫
        A.centerObj X ◁ (A.centerMu Y Z).hom ≫ (A.centerMu X (Y ⊗ Z)).hom).f.mat
          ((x, y), z) (x', y', z') =
      if (x, y, z) = (x', y', z') then
        (ω.phase (A.e (X.1.deg x)) (A.e (Y.1.deg y)) (A.e (Z.1.deg z)) : ℂ) *
          (A.η (Y.1.deg y) (Z.1.deg z) : ℂ) *
          (A.η (X.1.deg x) (Y.1.deg y * Z.1.deg z) : ℂ)
      else 0 := by
      have ha : Acts (α_ (A.gradedObj X.1) (A.gradedObj Y.1) (A.gradedObj Z.1)).hom
          (fun p => (p.1.1, p.1.2, p.2))
          (fun p => (ω.phase (A.e (X.1.deg p.1.1)) (A.e (Y.1.deg p.1.2))
            (A.e (Z.1.deg p.2)) : ℂ)) := fun _ _ => rfl
      have hb : Acts (A.gradedObj X.1 ◁ (A.centerMu Y Z).hom.f) id
          (fun p => (A.η (Y.1.deg p.2.1) (Z.1.deg p.2.2) : ℂ)) := by
        rintro ⟨a, b, c⟩ ⟨a', b', c'⟩
        change (if a = a' then (1 : ℂ) else 0) *
          (if (b, c) = (b', c') then (A.η (Y.1.deg b) (Z.1.deg c) : ℂ) else 0) =
          if (a, b, c) = (a', b', c') then _ else 0
        by_cases h1 : a = a' <;> by_cases h2 : (b, c) = (b', c') <;> simp [h1, h2]
      have hc : Acts (A.centerMu X (Y ⊗ Z)).hom.f id
          (fun p => (A.η (X.1.deg p.1) (Y.1.deg p.2.1 * Z.1.deg p.2.2) : ℂ)) := fun _ _ => rfl
      erw [(ha.comp (hb.comp hc)) ((x, y), z) (x', y', z')]
      dsimp only [id]
      by_cases h : (x, y, z) = (x', y', z')
      · erw [ite_eq_left h, ite_eq_left h]; ring
      · erw [ite_eq_right h, ite_eq_right h]
    erw [h1, h2]
    have cob := congrArg (fun u : ℂˣ => (u : ℂ)) (A.coboundary (X.1.deg x) (Y.1.deg y) (Z.1.deg z))
    simp only [Units.val_mul] at cob
    by_cases h : (x, y, z) = (x', y', z')
    · rw [ite_eq_left h, ite_eq_left h]; exact cob
    · rw [ite_eq_right h, ite_eq_right h]
  left_unitality X := by
    apply Center.ext; apply Map.ext; rintro ⟨⟨⟩, i⟩ j
    change (if i = j then (1 : ℂ) else 0) = _
    have h1 : Acts (A.centerEps.hom.f ▷ A.gradedObj X.1) id (fun _ => 1) := by
      rintro ⟨⟨⟩, a⟩ ⟨⟨⟩, b⟩
      change (if () = () then (1 : ℂ) else 0) * (if a = b then 1 else 0) =
        if ((), a) = ((), b) then 1 else 0
      by_cases h : a = b <;> simp [h]
    have h2 : Acts (A.centerMu (𝟙_ (TwistedDouble ω)) X).hom.f id
        (fun p : Unit × X.1.I => (A.η 1 (X.1.deg p.2) : ℂ)) := fun _ _ => rfl
    have h3 : Acts (A.gradedFunctor.map (λ_ X.1).hom) (fun p : Unit × X.1.I => p.2) (fun _ => 1) :=
      fun _ _ => rfl
    erw [(h1.comp (h2.comp h3)) ((), i) j]
    dsimp only [id]
    rw [A.left]
    simp
  right_unitality X := by
    apply Center.ext; apply Map.ext; rintro ⟨i, ⟨⟩⟩ j
    change (if i = j then (1 : ℂ) else 0) = _
    have h1 : Acts (A.gradedObj X.1 ◁ A.centerEps.hom.f) id (fun _ => 1) := by
      rintro ⟨a, ⟨⟩⟩ ⟨b, ⟨⟩⟩
      change (if a = b then (1 : ℂ) else 0) * (if () = () then 1 else 0) =
        if (a, ()) = (b, ()) then 1 else 0
      by_cases h : a = b <;> simp [h]
    have h2 : Acts (A.centerMu X (𝟙_ (TwistedDouble ω))).hom.f id
        (fun p : X.1.I × Unit => (A.η (X.1.deg p.1) 1 : ℂ)) := fun _ _ => rfl
    have h3 : Acts (A.gradedFunctor.map (ρ_ X.1).hom) (fun p : X.1.I × Unit => p.1) (fun _ => 1) :=
      fun _ _ => rfl
    erw [(h1.comp (h2.comp h3)) (i, ()) j]
    dsimp only [id]
    rw [A.right]
    simp

instance : A.centerFunctor.Monoidal := A.centerMonoidal.toMonoidal

instance : A.centerFunctor.Braided where
  braided X Y := by
    apply Center.ext; apply Map.ext; rintro ⟨i, y⟩ ⟨z, j⟩
    change (∑ p : X.1.I × Y.1.I, (if (i, y) = p then (A.η (X.1.deg i) (Y.1.deg y) : ℂ) else 0) *
        (X.2.β Y.1).hom.mat p (z, j)) =
      ∑ p : Y.1.I × X.1.I, (A.halfBraid X (A.gradedObj Y.1)).hom.mat (i, y) p *
        (if p = (z, j) then (A.η (Y.1.deg p.1) (X.1.deg p.2) : ℂ) else 0)
    simp only [ite_mul, zero_mul, mul_ite, mul_zero,
      Finset.sum_ite_eq, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    rw [halfBraid_entry, braid_entry]
    change (A.η (X.1.deg i) (Y.1.deg y) : ℂ) * (if y = z then act X (Y.1.deg y) i j else 0) =
      (if y = z then
        (A.η (X.1.deg i) (A.e.symm (A.e (Y.1.deg y))) : ℂ) *
          act X (A.e.symm (A.e (Y.1.deg y))) i j *
          ((A.η (A.e.symm (A.e (Y.1.deg y))) (X.1.deg j))⁻¹ : ℂ)
      else 0) * (A.η (Y.1.deg z) (X.1.deg j) : ℂ)
    simp only [MulEquiv.symm_apply_apply]
    by_cases hy : y = z
    · subst z
      rw [ite_eq_left rfl, ite_eq_left rfl]
      have nz : (A.η (Y.1.deg y) (X.1.deg j) : ℂ) ≠ 0 := Units.ne_zero _
      field_simp [nz]
    · rw [ite_eq_right hy, ite_eq_right hy, mul_zero, zero_mul]

theorem braidedLift :
    Nonempty A.centerFunctor.Braided ∧ A.centerFunctor.IsEquivalence ∧
      A.centerFunctor.Linear ℂ :=
  ⟨⟨inferInstance⟩, inferInstance, inferInstance⟩

section Transport
variable [Fintype G] [DecidableEq G]

/-- Every gauge automorphism preserves the electric boundary algebra `Electric.algebra ω`
by reindexing `Unit × G` along `e`. -/
def electricIso :
    A.centerFunctor.mapMon.obj (Mon.mk (Electric.algebra ω).X) ≅
      Mon.mk (Electric.algebra ω).X := by
  let reindex : Unit × G ≃ Unit × G := Equiv.prodCongr (Equiv.refl Unit) A.e.toEquiv
  have hdeg : ∀ p : Unit × G,
      (A.gradedObj (Electric.bulk ω).1).deg p = (Electric.bulk ω).1.deg (reindex p) := by
    rintro ⟨⟨⟩, a⟩
    change A.e ((Electric.bulk ω).1.deg ((), a)) = (Electric.bulk ω).1.deg ((), A.e a)
    rw [Electric.neutral, Electric.neutral, map_one]
  let isoG : A.gradedObj (Electric.bulk ω).1 ≅ (Electric.bulk ω).1 :=
    permIso reindex hdeg (fun _ => 1)
  let base : A.centerObj (Electric.bulk ω) ≅ Electric.bulk ω :=
    @Center.isoMk _ _ _ (A.centerObj (Electric.bulk ω)) (Electric.bulk ω)
      ⟨isoG.hom, (commute _ _ _).mpr fun g => by
          ext ⟨⟨⟩, a⟩ ⟨⟨⟩, b⟩
          change (∑ p : Unit × G, (if ((), A.e a) = p then (1 : ℂ) else 0) *
              act (Electric.bulk ω) g p ((), b)) =
            ∑ p : Unit × G, act (A.centerObj (Electric.bulk ω)) g ((), a) p *
              (if ((), A.e p.2) = ((), b) then (1 : ℂ) else 0)
          rw [Finset.sum_eq_single_of_mem ((), A.e a) (Finset.mem_univ _),
            Finset.sum_eq_single_of_mem ((), A.e.symm b) (Finset.mem_univ _)]
          · rw [ite_eq_left rfl, ite_eq_left (by simp), mul_one, one_mul]
            erw [act_centerObj, Electric.shift, Electric.shift]
            change _ = (A.η ((Electric.bulk ω).1.deg ((), a)) (A.e.symm g) : ℂ) * _ *
              ((A.η (A.e.symm g) ((Electric.bulk ω).1.deg ((), A.e.symm b)))⁻¹ : ℂ)
            rw [Electric.neutral, Electric.neutral, A.left, A.right]
            simp only [Units.val_one, inv_one, one_mul, mul_one]
            have iff : A.e a * g = b ↔ a * A.e.symm g = A.e.symm b := by
              constructor
              · intro h; apply A.e.injective; simpa [map_mul] using h
              · intro h; have := congrArg A.e h; simpa [map_mul] using this
            by_cases h : A.e a * g = b
            · rw [ite_eq_left h, ite_eq_left (iff.mp h)]
            · rw [ite_eq_right h, ite_eq_right (mt iff.mpr h)]
          · rintro ⟨⟨⟩, c⟩ _ hne
            have hc : A.e c ≠ b := fun h => hne (by
              ext; exact A.e.injective (h.trans (A.e.apply_symm_apply b).symm))
            simp [hc]
          · intro p _ hne
            rw [ite_eq_right (Ne.symm hne), zero_mul]⟩
      (inferInstance : IsIso isoG.hom)
  refine Mon.mkIso base ?_ ?_
  · apply Center.ext; apply Map.ext; rintro ⟨⟩ ⟨⟨⟩, b⟩
    change (∑ p : Unit × G, (∑ q : Unit, (if () = q then (1 : ℂ) else 0) * (1 : ℂ)) *
        (if ((), A.e p.2) = ((), b) then (1 : ℂ) else 0)) = 1
    rw [Finset.sum_eq_single_of_mem ((), A.e.symm b) (Finset.mem_univ _)]
    · simp
    · rintro ⟨⟨⟩, c⟩ _ hne
      have hc : A.e c ≠ b := fun h => hne (by
        ext; exact A.e.injective (h.trans (A.e.apply_symm_apply b).symm))
      simp [hc]
  · apply Center.ext; apply Map.ext; rintro ⟨⟨⟨⟩, s⟩, ⟨⟩, t⟩ ⟨⟨⟩, u⟩
    let M := A.centerFunctor.mapMon.obj (Mon.mk (Electric.algebra ω).X)
    have hmulL : (MonObj.mul (X := M.X) ≫ base.hom : M.X ⊗ M.X ⟶
        Electric.bulk ω).f.mat (((), s), ((), t)) ((), u) =
      if s = t ∧ t = A.e.symm u then (1 : ℂ) else 0 := by
      change (∑ p : Unit × G,
          (∑ q : (Unit × G) × (Unit × G),
            (if (((), s), ((), t)) = q then (A.η ((Electric.bulk ω).1.deg ((), s)) ((Electric.bulk ω).1.deg ((), t)) : ℂ) else 0) *
            (if q.1.2 = q.2.2 ∧ q.2 = p then (1 : ℂ) else 0)) *
          (if ((), A.e p.2) = ((), u) then (1 : ℂ) else 0)) = _
      rw [Finset.sum_eq_single_of_mem ((), A.e.symm u) (Finset.mem_univ _),
        Finset.sum_eq_single_of_mem (((), s), ((), t)) (Finset.mem_univ _)]
      · rw [Electric.neutral, Electric.neutral, A.left]
        simp
      · intro q _ hne
        rw [ite_eq_right (Ne.symm hne), zero_mul]
      · rintro ⟨⟨⟩, c⟩ _ hne
        have hc : A.e c ≠ u := fun h => hne (by
          ext; exact A.e.injective (h.trans (A.e.apply_symm_apply u).symm))
        simp [hc]
    have hmulR : ((base.hom ⊗ₘ base.hom) ≫ MonObj.mul : A.centerObj (Electric.bulk ω) ⊗ A.centerObj (Electric.bulk ω) ⟶
        Electric.bulk ω).f.mat (((), s), ((), t)) ((), u) =
      if A.e s = A.e t ∧ A.e t = u then (1 : ℂ) else 0 := by
      change (∑ q : (Unit × G) × (Unit × G),
          ((if ((), A.e s) = q.1 then (1 : ℂ) else 0) * (if ((), A.e t) = q.2 then (1 : ℂ) else 0)) *
          (if q.1.2 = q.2.2 ∧ q.2 = ((), u) then (1 : ℂ) else 0)) = _
      rw [Finset.sum_eq_single_of_mem (((), A.e s), ((), A.e t)) (Finset.mem_univ _)]
      · simp
      · rintro ⟨⟨⟨⟩, a⟩, ⟨⟩, b⟩ _ hne
        by_cases ha : A.e s = a
        · subst a
          have hb : A.e t ≠ b := fun h => hne (by rw [h])
          simp [hb]
        · simp [ha]
    erw [hmulL, hmulR]
    have iff1 : s = t ↔ A.e s = A.e t := A.e.injective.eq_iff.symm
    have iff2 : t = A.e.symm u ↔ A.e t = u := by
      constructor
      · intro h; rw [h, A.e.apply_symm_apply]
      · intro h; rw [← h, A.e.symm_apply_apply]
    simp only [iff1, iff2]

end Transport

end GaugeAuto

namespace MonomialData

/-- Finite exponent table witnessing a `GaugeAuto` and its monomial action on
all simple objects `X i` of a `MonomialData`. -/
structure GaugeLift {J : Type} (D : MonomialData G J) (n step : ℕ) where
  e : G ≃* G
  eta : G → G → ℕ
  image : J → J
  dimEq : ∀ i, D.dim (image i) = D.dim i
  perm : J → ℕ → ℕ
  invPerm : J → ℕ → ℕ
  scale : J → ℕ → ℕ

namespace GaugeLift
variable {J : Type} {D : MonomialData G J} {n step : ℕ} (L : D.GaugeLift n step)

def permFin (i : J) (k : Fin (D.dim i)) : Fin (D.dim (L.image i)) :=
  if h : L.perm i k.val < D.dim (L.image i) then ⟨_, h⟩ else k.cast (L.dimEq i).symm

def invFin (i : J) (k : Fin (D.dim (L.image i))) : Fin (D.dim i) :=
  if h : L.invPerm i k.val < D.dim i then ⟨_, h⟩ else k.cast (L.dimEq i)

abbrev Valid : Prop :=
  (∀ g, L.eta 1 g % (n * step) = 0) ∧
  (∀ g, L.eta g 1 % (n * step) = 0) ∧
  (∀ a b c, (L.eta a b + L.eta (a * b) c + step * D.phase a b c) % (n * step) =
    (step * D.phase (L.e a) (L.e b) (L.e c) + L.eta b c + L.eta a (b * c)) % (n * step)) ∧
  (∀ i k, L.invFin i (L.permFin i k) = k) ∧
  (∀ i k, L.permFin i (L.invFin i k) = k) ∧
  (∀ i k, L.e (D.flux i k) = D.flux (L.image i) (L.permFin i k)) ∧
  (∀ i k t, D.step (L.image i) (L.permFin i k) (L.e t) = L.permFin i (D.step i k t)) ∧
  (∀ i k t,
    (L.scale i k.val + step * D.χ (L.image i) (L.permFin i k) (L.e t) +
      L.eta t (D.flux i (D.step i k t))) % (n * step) =
    (L.eta (D.flux i k) t + step * D.χ i k t + L.scale i (D.step i k t).val) % (n * step))

variable {z y : ℂˣ} {phi : RibbonCheck.Value}
  (hD : D.Valid n phi) (ζ : IsPrimitiveRoot (z : ℂ) n)
  (hy : IsPrimitiveRoot (y : ℂ) (n * step)) (hext : y ^ step = z)
  (hL : L.Valid)

/-- The `GaugeAuto` built from the checked exponent table. -/
def gaugeAuto : GaugeAuto (hD.twist ζ) where
  e := L.e
  η a b := y ^ L.eta a b
  left g := by
    have h := PointedData.Valid.same hy ((hL.1 g).trans (Nat.zero_mod _).symm)
    simpa using h
  right g := by
    have h := PointedData.Valid.same hy ((hL.2.1 g).trans (Nat.zero_mod _).symm)
    simpa using h
  coboundary a b c := by
    have h := PointedData.Valid.same hy (hL.2.2.1 a b c)
    simp only [MonomialData.Valid.twist, ← hext, ← pow_mul, ← pow_add] at h ⊢
    exact h

/-- Action of the lifted functor on each monomial simple object `X i`. -/
theorem onSimples (i : J) :
    Nonempty ((L.gaugeAuto hD ζ hy hext hL).centerFunctor.obj (hD.X ζ i) ≅
      hD.X ζ (L.image i)) := by
  let A := L.gaugeAuto hD ζ hy hext hL
  let pEquiv : Fin (D.dim i) ≃ Fin (D.dim (L.image i)) :=
    ⟨L.permFin i, L.invFin i, hL.2.2.2.1 i, hL.2.2.2.2.1 i⟩
  have hdeg : ∀ k : Fin (D.dim i),
      (A.gradedObj (hD.X ζ i).1).deg k = (hD.X ζ (L.image i)).1.deg (pEquiv k) :=
    hL.2.2.2.2.2.1 i
  let isoG : A.gradedObj (hD.X ζ i).1 ≅ (hD.X ζ (L.image i)).1 :=
    permIso pEquiv hdeg (fun k => y ^ L.scale i k.val)
  refine ⟨@Center.isoMk _ _ _ (A.centerObj (hD.X ζ i)) (hD.X ζ (L.image i))
    ⟨isoG.hom, (commute _ _ _).mpr fun g => by
      obtain ⟨t, rfl⟩ := L.e.surjective g
      ext (k : Fin (D.dim i)) (m : Fin (D.dim (L.image i)))
      change (∑ r : Fin (D.dim (L.image i)),
          (if L.permFin i k = r then ((y ^ L.scale i k.val : ℂˣ) : ℂ) else 0) *
            act (hD.X ζ (L.image i)) (L.e t) r m) =
        ∑ r : Fin (D.dim i), act (A.centerObj (hD.X ζ i)) (L.e t) k r *
          (if L.permFin i r = m then ((y ^ L.scale i r.val : ℂˣ) : ℂ) else 0)
      rw [Finset.sum_eq_single_of_mem (L.permFin i k) (Finset.mem_univ _),
        Finset.sum_eq_single_of_mem (D.step i k t) (Finset.mem_univ _)]
      · rw [ite_eq_left rfl]
        erw [Monomial.act_eq, GaugeAuto.act_centerObj, MulEquiv.symm_apply_apply,
          Monomial.act_eq, ite_eq_left rfl]
        change ((y ^ L.scale i k.val : ℂˣ) : ℂ) *
            (if D.step (L.image i) (L.permFin i k) (L.e t) = m then
              ((z ^ D.χ (L.image i) (L.permFin i k) (L.e t) : ℂˣ) : ℂ) else 0) =
          (A.η (D.flux i k) t : ℂ) * ((z ^ D.χ i k t : ℂˣ) : ℂ) *
            ((A.η t (D.flux i (D.step i k t)))⁻¹ : ℂ) *
            (if L.permFin i (D.step i k t) = m then ((y ^ L.scale i (D.step i k t).val : ℂˣ) : ℂ) else 0)
        rw [hL.2.2.2.2.2.2.1 i k t]
        by_cases hm : L.permFin i (D.step i k t) = m
        · rw [ite_eq_left hm, ite_eq_left hm]
          have hmod := PointedData.Valid.same hy (hL.2.2.2.2.2.2.2 i k t)
          have hval := congrArg (fun u : ℂˣ => (u : ℂ)) hmod
          simp only [pow_add, pow_mul, hext, Units.val_mul, Units.val_pow_eq_pow_val] at hval
          change (y : ℂ) ^ L.scale i k.val * (z : ℂ) ^ D.χ (L.image i) (L.permFin i k) (L.e t) =
            (y : ℂ) ^ L.eta (D.flux i k) t * (z : ℂ) ^ D.χ i k t *
              ((y : ℂ) ^ L.eta t (D.flux i (D.step i k t)))⁻¹ *
              (y : ℂ) ^ L.scale i (D.step i k t).val
          have nz : (y : ℂ) ^ L.eta t (D.flux i (D.step i k t)) ≠ 0 :=
            pow_ne_zero _ (Units.ne_zero y)
          field_simp [nz]
          linear_combination hval
        · rw [ite_eq_right hm, ite_eq_right hm, mul_zero, mul_zero]
      · intro r _ hne
        erw [GaugeAuto.act_centerObj, MulEquiv.symm_apply_apply, Monomial.act_eq,
          ite_eq_right (Ne.symm hne)]
        simp
      · intro r _ hne
        rw [ite_eq_right (Ne.symm hne), zero_mul]⟩
    (inferInstance : IsIso isoG.hom)⟩

end GaugeLift
end MonomialData

end
end WeylLib.Cohomology.TwistedDouble
