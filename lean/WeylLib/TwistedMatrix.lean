import WeylLib.TwistedMonomialBoundary

/-!
# General matrix projective representations in twisted doubles

Unlike `TwistedMonomial`, which requires an inducing one-dimensional character
(so every action matrix is monomial), this module handles arbitrary finite
matrix projective half-braidings over `ℂ` and exact cyclotomic tables
(`RibbonCheck.Value`). Irreducibility, distinctness, and fusion ranks follow
from the universal Reynolds projector trace formula on `TwistedDouble ω`.
-/

namespace WeylLib.Cohomology.TwistedDouble

open CategoryTheory MonoidalCategory Graded Twist Topo PointedData
open WeylLib.Topo.DoubleRep.Scalar RibbonCheck
noncomputable section

variable {G : Type} [Group G] {ω : Twist G}

/-! ## General matrix projective half-braidings -/

/-- A graded finite-dimensional space with a matrix-valued projective action of `G`
matching the slant product `ω.theta`. -/
structure MatrixRep (ω : Twist G) where
  V : Graded ω
  M : G → Matrix V.I V.I ℂ
  preserves : ∀ x i j, M x i j ≠ 0 → V.deg j = conjugate (V.deg i) x
  one : M 1 = 1
  projective : ∀ x y i j, (M x * M y) i j = (ω.theta (V.deg i) x y : ℂ) * M (x * y) i j

namespace MatrixRep

variable (A : MatrixRep ω)

/-- Inverse action matrix `U x = diag(θ(deg i, x⁻¹, x)⁻¹) * M x⁻¹`. -/
def U (x : G) : Matrix A.V.I A.V.I ℂ :=
  fun i j => ((ω.theta (A.V.deg i) x⁻¹ x : ℂ)⁻¹) * A.M x⁻¹ i j

theorem inv_mul (x : G) : A.U x * A.M x = 1 := by
  ext i k
  change (∑ j : A.V.I, ((ω.theta (A.V.deg i) x⁻¹ x : ℂ)⁻¹) * A.M x⁻¹ i j * A.M x j k) = _
  simp_rw [mul_assoc, ← Finset.mul_sum]
  change ((ω.theta (A.V.deg i) x⁻¹ x : ℂ)⁻¹) * (A.M x⁻¹ * A.M x) i k = _
  rw [A.projective, inv_mul_cancel, A.one]
  have nz : (ω.theta (A.V.deg i) x⁻¹ x : ℂ) ≠ 0 := Units.ne_zero _
  rw [← mul_assoc, inv_mul_cancel₀ nz, one_mul]

theorem mul_inv (x : G) : A.M x * A.U x = 1 := by
  let R : Matrix A.V.I A.V.I ℂ := fun i j => A.M x⁻¹ i j * ((ω.theta (A.V.deg j) x x⁻¹ : ℂ)⁻¹)
  have hMR : A.M x * R = 1 := by
    ext i k
    change (∑ j : A.V.I, A.M x i j * (A.M x⁻¹ j k * ((ω.theta (A.V.deg k) x x⁻¹ : ℂ)⁻¹))) = _
    simp_rw [← mul_assoc, ← Finset.sum_mul]
    change (A.M x * A.M x⁻¹) i k * ((ω.theta (A.V.deg k) x x⁻¹ : ℂ)⁻¹) = _
    rw [A.projective, mul_inv_cancel, A.one, Matrix.one_apply]
    by_cases hik : i = k
    · subst k
      have nz : (ω.theta (A.V.deg i) x x⁻¹ : ℂ) ≠ 0 := Units.ne_zero _
      rw [ite_eq_left rfl, mul_one, mul_inv_cancel₀ nz]
    · rw [ite_eq_right hik, mul_zero, zero_mul]
  have hUR : A.U x = R := by
    calc
      A.U x = A.U x * (A.M x * R) := by rw [hMR, Matrix.mul_one]
      _ = (A.U x * A.M x) * R := by rw [Matrix.mul_assoc]
      _ = R := by rw [A.inv_mul, Matrix.one_mul]
  rw [hUR, hMR]

theorem undo_preserves (x : G) (i j : A.V.I) (h : A.U x i j ≠ 0) :
    A.V.deg i = conjugate (A.V.deg j) x := by
  have hm : A.M x⁻¹ i j ≠ 0 := right_ne_zero_of_mul h
  have hj := A.preserves x⁻¹ i j hm
  rw [hj, twice, inv_mul_cancel]
  simp [conjugate]

private def exchangeHom (Y : Graded ω) : A.V ⊗ Y ⟶ Y ⊗ A.V where
  mat a b := if a.2 = b.1 then A.M (Y.deg a.2) a.1 b.2 else 0
  preserves := by
    rintro ⟨i, y⟩ ⟨z, j⟩ h
    by_cases hy : y = z
    · subst z
      rw [ite_eq_left rfl] at h
      have hj := A.preserves (Y.deg y) i j h
      change A.V.deg i * Y.deg y = Y.deg y * A.V.deg j
      rw [hj, move]
    · exact (h (ite_eq_right hy)).elim

private def exchangeInv (Y : Graded ω) : Y ⊗ A.V ⟶ A.V ⊗ Y where
  mat a b := if a.1 = b.2 then A.U (Y.deg a.1) a.2 b.1 else 0
  preserves := by
    rintro ⟨y, i⟩ ⟨j, z⟩ h
    by_cases hy : y = z
    · subst z
      rw [ite_eq_left rfl] at h
      have hi := A.undo_preserves (Y.deg y) i j h
      change Y.deg y * A.V.deg i = A.V.deg j * Y.deg y
      rw [hi]
      exact (move (A.V.deg j) (Y.deg y)).symm
    · exact (h (ite_eq_right hy)).elim

def exchange (Y : Graded ω) : A.V ⊗ Y ≅ Y ⊗ A.V where
  hom := A.exchangeHom Y
  inv := A.exchangeInv Y
  hom_inv_id := by
    apply Map.ext; rintro ⟨i, y⟩ ⟨j, z⟩
    change (∑ p : Y.I × A.V.I, (A.exchangeHom Y).mat (i, y) p * (A.exchangeInv Y).mat p (j, z)) =
      if (i, y) = (j, z) then (1 : ℂ) else 0
    rw [Fintype.sum_prod_type, Finset.sum_eq_single_of_mem y (Finset.mem_univ _)]
    · by_cases hy : y = z
      · subst z
        simp only [exchangeHom, exchangeInv]
        rw [Finset.sum_congr rfl fun k _ => by rw [ite_eq_left trivial, ite_eq_left trivial]]
        have h := congrFun₂ (A.mul_inv (Y.deg y)) i j
        rw [Matrix.mul_apply, Matrix.one_apply] at h
        rw [h]
        by_cases hij : i = j <;> simp [hij]
      · simp [exchangeInv, hy]
    · intro a _ hne
      apply Finset.sum_eq_zero; intro k _
      change (if y = a then _ else (0 : ℂ)) * _ = 0
      rw [ite_eq_right (Ne.symm hne), zero_mul]
  inv_hom_id := by
    apply Map.ext; rintro ⟨y, i⟩ ⟨z, j⟩
    change (∑ p : A.V.I × Y.I, (A.exchangeInv Y).mat (y, i) p * (A.exchangeHom Y).mat p (z, j)) =
      if (y, i) = (z, j) then (1 : ℂ) else 0
    rw [Fintype.sum_prod_type]
    have hinner (k : A.V.I) :
        (∑ a : Y.I, (A.exchangeInv Y).mat (y, i) (k, a) * (A.exchangeHom Y).mat (k, a) (z, j)) =
          (A.exchangeInv Y).mat (y, i) (k, y) * (A.exchangeHom Y).mat (k, y) (z, j) :=
      Finset.sum_eq_single_of_mem y (Finset.mem_univ _) fun a _ hne => by
        change (if y = a then _ else (0 : ℂ)) * _ = 0
        rw [ite_eq_right (Ne.symm hne), zero_mul]
    rw [Finset.sum_congr rfl (fun k _ => hinner k)]
    by_cases hy : y = z
    · subst z
      simp only [exchangeInv, exchangeHom]
      rw [Finset.sum_congr rfl fun k _ => by rw [ite_eq_left trivial, ite_eq_left trivial]]
      have h := congrFun₂ (A.inv_mul (Y.deg y)) i j
      rw [Matrix.mul_apply, Matrix.one_apply] at h
      rw [h]
      by_cases hij : i = j <;> simp [hij]
    · rw [ite_eq_right (fun h => hy (Prod.ext_iff.mp h).1)]
      apply Finset.sum_eq_zero; intro k _
      change _ * (if y = z then _ else (0 : ℂ)) = 0
      rw [ite_eq_right hy, mul_zero]

lemma exchange_entry (Y : Graded ω) (i j : A.V.I) (y z : Y.I) :
    (A.exchange Y).hom.mat (i, y) (z, j) = if y = z then A.M (Y.deg y) i j else 0 := rfl

lemma exchangeInv_entry (Y : Graded ω) (i j : A.V.I) (y z : Y.I) :
    (A.exchange Y).inv.mat (y, i) (j, z) = if y = z then A.U (Y.deg y) i j else 0 := rfl

theorem natural {Y Z : Graded ω} (f : Y ⟶ Z) :
    (A.V ◁ f) ≫ (A.exchange Z).hom = (A.exchange Y).hom ≫ (f ▷ A.V) := by
  apply Map.ext; rintro ⟨i, y⟩ ⟨z, j⟩
  change (∑ p : A.V.I × Z.I, ((if i = p.1 then (1 : ℂ) else 0) * f.mat y p.2) *
      (A.exchange Z).hom.mat p (z, j)) =
    ∑ p : Y.I × A.V.I, (A.exchange Y).hom.mat (i, y) p *
      (f.mat p.1 z * (if p.2 = j then (1 : ℂ) else 0))
  rw [Finset.sum_eq_single_of_mem (i, z) (Finset.mem_univ _),
    Finset.sum_eq_single_of_mem (y, j) (Finset.mem_univ _)]
  · rw [ite_eq_left rfl, ite_eq_left rfl, one_mul, mul_one,
      exchange_entry, exchange_entry, ite_eq_left rfl, ite_eq_left rfl]
    by_cases hf : f.mat y z = 0
    · simp [hf]
    rw [f.preserves y z hf, mul_comm]
  · rintro ⟨a, k⟩ _ hne
    by_cases ha : y = a
    · subst a
      have hk : k ≠ j := fun h => hne (by rw [h])
      rw [ite_eq_right hk, mul_zero, mul_zero]
    · rw [exchange_entry, ite_eq_right ha, zero_mul]
  · rintro ⟨k, b⟩ _ hne
    by_cases hk : i = k
    · subst k
      have hb : b ≠ z := fun h => hne (by rw [h])
      rw [exchange_entry, ite_eq_right hb, mul_zero]
    · rw [ite_eq_right hk, zero_mul, zero_mul]

theorem exchange_monoidal (Y Z : Graded ω) :
    (A.exchange (Y ⊗ Z)).hom =
      (α_ A.V Y Z).inv ≫
        ((A.exchange Y).hom ▷ Z) ≫
          (α_ Y A.V Z).hom ≫
            (Y ◁ (A.exchange Z).hom) ≫
              (α_ Y Z A.V).inv := by
  apply Map.ext; rintro ⟨i, y, z⟩ ⟨⟨y', z'⟩, j⟩
  erw [assoc_inv_before]
  have step : ((A.exchange Y).hom ▷ Z ≫ (α_ Y A.V Z).hom ≫
      (Y ◁ (A.exchange Z).hom) ≫ (α_ Y Z A.V).inv).mat ((i, y), z) ((y', z'), j) =
      if y = y' ∧ z = z' then
        ∑ k : A.V.I,
          (A.exchange Y).hom.mat (i, y) (y', k) *
            (ω.phase (Y.deg y') (A.V.deg k) (Z.deg z') : ℂ) *
            (A.exchange Z).hom.mat (k, z) (z', j) *
            ((ω.phase (Y.deg y') (Z.deg z') (A.V.deg j) : ℂ)⁻¹)
      else 0 := by
    change (∑ p : (Y.I × A.V.I) × Z.I,
        ((A.exchange Y).hom.mat (i, y) p.1 * (if z = p.2 then (1 : ℂ) else 0)) *
        ((α_ Y A.V Z).hom ≫ (Y ◁ (A.exchange Z).hom) ≫ (α_ Y Z A.V).inv).mat p ((y', z'), j)) = _
    rw [Fintype.sum_prod_type]
    have inner (p1 : Y.I × A.V.I) :
        (∑ p2 : Z.I, ((A.exchange Y).hom.mat (i, y) p1 * (if z = p2 then (1 : ℂ) else 0)) *
          ((α_ Y A.V Z).hom ≫ (Y ◁ (A.exchange Z).hom) ≫ (α_ Y Z A.V).inv).mat (p1, p2) ((y', z'), j)) =
        (A.exchange Y).hom.mat (i, y) p1 *
          ((α_ Y A.V Z).hom ≫ (Y ◁ (A.exchange Z).hom) ≫ (α_ Y Z A.V).inv).mat (p1, z) ((y', z'), j) := by
      rw [Finset.sum_eq_single_of_mem z (Finset.mem_univ _)]
      · rw [ite_eq_left rfl, mul_one]
      · intro p2 _ hne; rw [ite_eq_right (Ne.symm hne), mul_zero, zero_mul]
    erw [Finset.sum_congr rfl (fun p1 _ => inner p1), Fintype.sum_prod_type]
    have outer (k : A.V.I) :
        ((α_ Y A.V Z).hom ≫ (Y ◁ (A.exchange Z).hom) ≫ (α_ Y Z A.V).inv).mat ((y', k), z) ((y', z'), j) =
        (ω.phase (Y.deg y') (A.V.deg k) (Z.deg z) : ℂ) *
          (A.exchange Z).hom.mat (k, z) (z', j) *
          ((ω.phase (Y.deg y') (Z.deg z') (A.V.deg j) : ℂ)⁻¹) := by
      erw [assoc_before, comp_perm]
      · change _ * (((if y' = y' then (1 : ℂ) else 0) * (A.exchange Z).hom.mat (k, z) (z', j)) * _) = _
        rw [ite_eq_left rfl, one_mul, Units.val_inv_eq_inv_val, ← mul_assoc]
        rfl
      · exact fun _ => (mul_assoc _ _ _).symm
    by_cases hyz : y = y' ∧ z = z'
    · obtain ⟨rfl, rfl⟩ := hyz
      rw [ite_eq_left ⟨rfl, rfl⟩, Finset.sum_eq_single_of_mem y (Finset.mem_univ _)]
      · apply Finset.sum_congr rfl; intro k _
        rw [outer k]; ring
      · intro a _ hne
        apply Finset.sum_eq_zero; intro k _
        rw [exchange_entry, ite_eq_right (Ne.symm hne), zero_mul]
    · rw [ite_eq_right hyz]
      apply Finset.sum_eq_zero; intro a _
      apply Finset.sum_eq_zero; intro k _
      by_cases ha : y = a
      · subst a
        have hzero : ((α_ Y A.V Z).hom ≫ (Y ◁ (A.exchange Z).hom) ≫ (α_ Y Z A.V).inv).mat
            ((y, k), z) ((y', z'), j) = 0 := by
          erw [assoc_before, comp_perm]
          · change _ * (((if y = y' then (1 : ℂ) else 0) * (A.exchange Z).hom.mat (k, z) (z', j)) * _) = _
            by_cases hy : y = y'
            · have hz : z ≠ z' := fun h => hyz ⟨hy, h⟩
              rw [exchange_entry, ite_eq_right hz]; simp
            · rw [ite_eq_right hy]; simp
          · exact fun _ => (mul_assoc _ _ _).symm
        rw [hzero, mul_zero]
      · rw [exchange_entry, ite_eq_right ha, zero_mul]
  rw [step]
  by_cases hyz : y = y' ∧ z = z'
  · obtain ⟨rfl, rfl⟩ := hyz
    erw [exchange_entry, ite_eq_left rfl, ite_eq_left ⟨rfl, rfl⟩]
    rw [Finset.mul_sum, Units.val_inv_eq_inv_val]
    set x := Y.deg y
    set w := Z.deg z
    have hterm (k : A.V.I) :
        ((ω.phase (A.V.deg i) x w : ℂ)⁻¹) *
          ((A.exchange Y).hom.mat (i, y) (y, k) *
           (ω.phase x (A.V.deg k) w : ℂ) *
           (A.exchange Z).hom.mat (k, z) (z, j) *
           ((ω.phase x w (A.V.deg j) : ℂ)⁻¹)) =
        ((ω.theta (A.V.deg i) x w : ℂ)⁻¹) * (A.M x i k * A.M w k j) := by
      rw [exchange_entry, exchange_entry, ite_eq_left rfl, ite_eq_left rfl]
      change ((ω.phase (A.V.deg i) x w : ℂ)⁻¹) *
          (A.M x i k * (ω.phase x (A.V.deg k) w : ℂ) * A.M w k j *
            ((ω.phase x w (A.V.deg j) : ℂ)⁻¹)) = _
      by_cases h1 : A.M x i k = 0
      · simp [h1]
      by_cases h2 : A.M w k j = 0
      · simp [h2]
      have hk : A.V.deg k = conjugate (A.V.deg i) x := A.preserves x i k h1
      have hj : A.V.deg j = conjugate (A.V.deg i) (x * w) := by
        rw [A.preserves w k j h2, hk, twice]
      rw [hk, hj]
      simp only [theta, div_eq_mul_inv, Units.val_mul, Units.val_inv_eq_inv_val]
      have nz1 : (ω.phase (A.V.deg i) x w : ℂ) ≠ 0 := Units.ne_zero _
      have nz2 : (ω.phase x w (conjugate (A.V.deg i) (x * w)) : ℂ) ≠ 0 := Units.ne_zero _
      have nz3 : (ω.phase x (conjugate (A.V.deg i) x) w : ℂ) ≠ 0 := Units.ne_zero _
      field_simp [nz1, nz2, nz3]
    rw [Finset.sum_congr rfl (fun k _ => hterm k), ← Finset.mul_sum]
    change A.M (x * w) i j = _ * (A.M x * A.M w) i j
    rw [A.projective]
    have nz : (ω.theta (A.V.deg i) x w : ℂ) ≠ 0 := Units.ne_zero _
    rw [← mul_assoc, inv_mul_cancel₀ nz, one_mul]
  · have hne : ((y, z) : (Y ⊗ Z).I) ≠ (y', z') := fun h => hyz (Prod.ext_iff.mp h)
    erw [exchange_entry, ite_eq_right hne, ite_eq_right hyz, mul_zero]

/-- The object of `TwistedDouble ω` built from `A`. -/
def obj : TwistedDouble ω :=
  ⟨A.V, A.exchange, A.exchange_monoidal, A.natural⟩

theorem act_eq (x : G) (i j : A.V.I) : act A.obj x i j = A.M x i j := by
  change (if () = () then A.M x i j else (0 : ℂ)) = A.M x i j
  exact ite_eq_left rfl

theorem undo_eq (x : G) (i j : A.V.I) : undo A.obj x i j = A.U x i j := by
  change (if () = () then A.U x i j else (0 : ℂ)) = A.U x i j
  exact ite_eq_left rfl

theorem spin (t : ℂ) (h : ∀ i j, A.M (A.V.deg i) i j = if i = j then t else 0) :
    rotation A.obj = t • 𝟙 A.obj := by
  apply Center.ext; apply Map.ext; intro (i : A.V.I) (j : A.V.I)
  change act A.obj (A.V.deg i) i j = t * (1 : Matrix A.V.I A.V.I ℂ) i j
  rw [A.act_eq, h i j, Matrix.one_apply]
  split_ifs <;> simp

theorem inv_braid (B : MatrixRep ω) : (β_ A.obj B.obj).inv.f = (A.exchange B.V).inv := by
  erw [← cancel_epi (A.exchange B.V).hom, Iso.hom_inv_id]
  exact congrArg (fun f => f.f) (β_ A.obj B.obj).hom_inv_id

theorem inverse_trace (B : MatrixRep ω) :
    trace (A.obj ⊗ B.obj) ((β_ B.obj A.obj).inv ≫ (β_ A.obj B.obj).inv) =
      ∑ i : A.V.I, ∑ j : B.V.I, A.U (B.V.deg j) i i * B.U (A.V.deg i) j j := by
  change (∑ p : A.V.I × B.V.I, ∑ q : B.V.I × A.V.I,
    (β_ B.obj A.obj).inv.f.mat p q * (β_ A.obj B.obj).inv.f.mat q p) = _
  rw [Fintype.sum_prod_type]
  apply Finset.sum_congr rfl; intro i _
  apply Finset.sum_congr rfl; intro j _
  erw [Fintype.sum_eq_single (j, i), inv_braid, inv_braid, exchangeInv_entry, exchangeInv_entry]
  · simp [mul_comm]
  · rintro ⟨k, l⟩ hne
    erw [inv_braid, inv_braid, exchangeInv_entry, exchangeInv_entry]
    by_cases h1 : i = l
    · subst l
      have h2 : k ≠ j := fun h => hne (by rw [h])
      rw [ite_eq_right h2, mul_zero]
    · rw [ite_eq_right h1, zero_mul]

end MatrixRep

/-! ## Universal Reynolds projector trace formula on `TwistedDouble ω` -/

section HomTrace

variable [Fintype G] [DecidableEq G]

omit [Fintype G] [DecidableEq G] in
private lemma undo_act_eq (X : TwistedDouble ω) (x : G) : undo X x * act X x = 1 := by
  ext i j
  have h := congrArg (fun f : (line ω x ⊗ X.1 ⟶ line ω x ⊗ X.1) => f.mat ((), i) ((), j))
    (X.2.β (line ω x)).inv_hom_id
  change (∑ p : X.1.I × Unit, (X.2.β (line ω x)).inv.mat ((), i) p *
      (X.2.β (line ω x)).hom.mat p ((), j)) = (1 : Matrix (Unit × X.1.I) (Unit × X.1.I) ℂ) ((), i) ((), j) at h
  rw [Fintype.sum_prod_type] at h
  simp only [Fintype.sum_unique, Matrix.one_apply, Prod.mk.injEq, true_and] at h
  exact h

omit [Fintype G] [DecidableEq G] in
private lemma undo_projective (Y : TwistedDouble ω) (x y : G) (l j : Y.1.I) :
    (undo Y y * undo Y x) l j = ((ω.theta (Y.1.deg j) x y : ℂ)⁻¹) * undo Y (x * y) l j := by
  have h1 : act Y (x * y) * (undo Y y * undo Y x) =
      Matrix.diagonal (fun r : Y.1.I => ((ω.theta (Y.1.deg r) x y : ℂ)⁻¹)) := by
    ext r s
    have hmul : (act Y x * act Y y) * (undo Y y * undo Y x) = 1 := by
      rw [Matrix.mul_assoc, ← Matrix.mul_assoc (act Y y), act_undo, Matrix.one_mul, act_undo]
    have entry := congrFun₂ hmul r s
    rw [Matrix.mul_apply] at entry ⊢
    have hrow (k : Y.1.I) :
        (act Y x * act Y y) r k = (ω.theta (Y.1.deg r) x y : ℂ) * act Y (x * y) r k :=
      projective Y x y r k
    simp_rw [hrow, mul_assoc, ← Finset.mul_sum] at entry
    have nz : (ω.theta (Y.1.deg r) x y : ℂ) ≠ 0 := Units.ne_zero _
    rw [Matrix.one_apply] at entry
    rw [Matrix.diagonal_apply]
    by_cases hrs : r = s
    · subst s
      rw [ite_eq_left rfl] at entry ⊢
      exact eq_inv_of_mul_eq_one_right entry
    · rw [ite_eq_right hrs] at entry ⊢
      exact (mul_eq_zero.mp entry).resolve_left nz
  have h2 : undo Y y * undo Y x =
      undo Y (x * y) * Matrix.diagonal (fun r : Y.1.I => ((ω.theta (Y.1.deg r) x y : ℂ)⁻¹)) := by
    calc
      undo Y y * undo Y x = (undo Y (x * y) * act Y (x * y)) * (undo Y y * undo Y x) := by
        rw [undo_act_eq, Matrix.one_mul]
      _ = undo Y (x * y) * (act Y (x * y) * (undo Y y * undo Y x)) := by rw [Matrix.mul_assoc]
      _ = _ := by rw [h1]
  have h3 := congrFun₂ h2 l j
  rw [h3, Matrix.mul_diagonal, mul_comm]

/-- Linear representation of `G` on `Graded` morphisms `X.1 ⟶ Y.1` by conjugation. -/
private def conjAct (X Y : TwistedDouble ω) (x : G) :
    (X.1 ⟶ Y.1) →ₗ[ℂ] (X.1 ⟶ Y.1) where
  toFun f :=
    { mat := act X x * f.mat * undo Y x
      preserves := by
        intro i j h
        rw [Matrix.mul_apply] at h
        obtain ⟨l, _, hl⟩ := Finset.exists_ne_zero_of_sum_ne_zero h
        have h1 : (act X x * f.mat) i l ≠ 0 := left_ne_zero_of_mul hl
        have h2 : undo Y x l j ≠ 0 := right_ne_zero_of_mul hl
        rw [Matrix.mul_apply] at h1
        obtain ⟨k, _, hk⟩ := Finset.exists_ne_zero_of_sum_ne_zero h1
        have hax : act X x i k ≠ 0 := left_ne_zero_of_mul hk
        have hfk : f.mat k l ≠ 0 := right_ne_zero_of_mul hk
        have dk : X.1.deg k = conjugate (X.1.deg i) x := shifted X x i k hax
        have dkl : X.1.deg k = Y.1.deg l := f.preserves k l hfk
        have dl : Y.1.deg l = conjugate (Y.1.deg j) x := undo_shift Y x l j h2
        have eqc : conjugate (X.1.deg i) x = conjugate (Y.1.deg j) x := dk.symm.trans (dkl.trans dl)
        have hinv := congrArg (fun g => conjugate g x⁻¹) eqc
        simpa [twice, mul_inv_cancel, conjugate] using hinv }
  map_add' f g := Map.ext fun i j => by
    change (act X x * (f.mat + g.mat) * undo Y x) i j =
      (act X x * f.mat * undo Y x + act X x * g.mat * undo Y x) i j
    rw [Matrix.mul_add, Matrix.add_mul]
  map_smul' c f := Map.ext fun i j => by
    change (act X x * (c • f.mat) * undo Y x) i j = (c • (act X x * f.mat * undo Y x)) i j
    rw [Matrix.mul_smul, Matrix.smul_mul]

omit [Fintype G] [DecidableEq G] in
private lemma conjAct_one (X Y : TwistedDouble ω) (f : X.1 ⟶ Y.1) :
    conjAct X Y 1 f = f := by
  apply Map.ext; intro i j
  change (act X 1 * f.mat * undo Y 1) i j = f.mat i j
  have hu : undo Y 1 = 1 := by
    have h := act_undo Y 1
    rw [act_one, Matrix.one_mul] at h
    exact h
  rw [act_one, hu, Matrix.one_mul, Matrix.mul_one]

omit [Fintype G] in
private lemma conjAct_mul (X Y : TwistedDouble ω) (x y : G) (f : X.1 ⟶ Y.1) :
    conjAct X Y x (conjAct X Y y f) = conjAct X Y (x * y) f := by
  apply Map.ext; intro i j
  change (act X x * (act X y * f.mat * undo Y y) * undo Y x) i j =
    (act X (x * y) * f.mat * undo Y (x * y)) i j
  have assoc : act X x * (act X y * f.mat * undo Y y) * undo Y x =
      (act X x * act X y) * f.mat * (undo Y y * undo Y x) := by
    simp only [Matrix.mul_assoc]
  rw [assoc]
  change (∑ l, (∑ k, (act X x * act X y) i k * f.mat k l) * (undo Y y * undo Y x) l j) =
    ∑ l, (∑ k, act X (x * y) i k * f.mat k l) * undo Y (x * y) l j
  by_cases hij : X.1.deg i = Y.1.deg j
  · apply Finset.sum_congr rfl; intro l _
    rw [undo_projective Y x y l j]
    have hinner : (∑ k, (act X x * act X y) i k * f.mat k l) =
        (ω.theta (X.1.deg i) x y : ℂ) * ∑ k, act X (x * y) i k * f.mat k l := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl; intro k _
      rw [projective X x y i k, mul_assoc]
    rw [hinner, hij]
    have nz : (ω.theta (Y.1.deg j) x y : ℂ) ≠ 0 := Units.ne_zero _
    calc
      (ω.theta (Y.1.deg j) x y : ℂ) * (∑ k, act X (x * y) i k * f.mat k l) *
          (((ω.theta (Y.1.deg j) x y : ℂ)⁻¹) * undo Y (x * y) l j) =
        ((ω.theta (Y.1.deg j) x y : ℂ) * ((ω.theta (Y.1.deg j) x y : ℂ)⁻¹)) *
          ((∑ k, act X (x * y) i k * f.mat k l) * undo Y (x * y) l j) := by ring
      _ = _ := by rw [mul_inv_cancel₀ nz, one_mul]
  · have hL : (conjAct X Y x (conjAct X Y y f)).mat i j = 0 := by
      by_contra hn; exact hij ((conjAct X Y x (conjAct X Y y f)).preserves i j hn)
    have hR : (conjAct X Y (x * y) f).mat i j = 0 := by
      by_contra hn; exact hij ((conjAct X Y (x * y) f).preserves i j hn)
    have hL' : ((act X x * act X y) * f.mat * (undo Y y * undo Y x)) i j = 0 := by
      rw [← assoc]; exact hL
    exact hL'.trans hR.symm

/-- Reynolds projector onto equivariant morphisms `X ⟶ Y`. -/
private def reynolds (X Y : TwistedDouble ω) : Module.End ℂ (X.1 ⟶ Y.1) :=
  ((Fintype.card G : ℂ)⁻¹) • ∑ x : G, conjAct X Y x

omit [DecidableEq G] in
private lemma reynolds_apply (X Y : TwistedDouble ω) (f : X.1 ⟶ Y.1) :
    reynolds X Y f = ((Fintype.card G : ℂ)⁻¹) • ∑ x : G, conjAct X Y x f := by
  simp only [reynolds, LinearMap.smul_apply, LinearMap.sum_apply]

private lemma reynolds_idem (X Y : TwistedDouble ω) :
    IsIdempotentElem (reynolds X Y) := by
  change reynolds X Y ∘ₗ reynolds X Y = reynolds X Y
  apply LinearMap.ext; intro f
  have hG : (Fintype.card G : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  rw [LinearMap.comp_apply, reynolds_apply, reynolds_apply]
  have hstep (x : G) :
      conjAct X Y x (((Fintype.card G : ℂ)⁻¹) • ∑ y : G, conjAct X Y y f) =
        ((Fintype.card G : ℂ)⁻¹) • ∑ z : G, conjAct X Y z f := by
    rw [map_smul, map_sum]
    congr 1
    rw [Finset.sum_congr rfl (fun y _ => conjAct_mul X Y x y f)]
    exact Equiv.sum_comp (Equiv.mulLeft x) (fun z => conjAct X Y z f)
  rw [Finset.sum_congr rfl (fun x _ => hstep x), Finset.sum_const, Finset.card_univ,
    ← Nat.cast_smul_eq_nsmul ℂ, smul_smul, smul_smul, mul_assoc, mul_inv_cancel₀ hG, mul_one]

private lemma mem_range_reynolds_iff (X Y : TwistedDouble ω) (f : X.1 ⟶ Y.1) :
    f ∈ LinearMap.range (reynolds X Y) ↔ ∀ x : G, conjAct X Y x f = f := by
  constructor
  · rintro ⟨g, rfl⟩ x
    rw [reynolds_apply, map_smul, map_sum]
    congr 1
    rw [Finset.sum_congr rfl (fun y _ => conjAct_mul X Y x y g)]
    exact Equiv.sum_comp (Equiv.mulLeft x) (fun z => conjAct X Y z g)
  · intro hf
    refine ⟨f, ?_⟩
    have hG : (Fintype.card G : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
    rw [reynolds_apply, Finset.sum_congr rfl (fun x _ => hf x), Finset.sum_const, Finset.card_univ,
      ← Nat.cast_smul_eq_nsmul ℂ, smul_smul, inv_mul_cancel₀ hG, one_smul]

/-- Basis of `X.1 ⟶ Y.1` indexed by degree-matching index pairs. -/
private abbrev Matching (X Y : TwistedDouble ω) := { p : X.1.I × Y.1.I // X.1.deg p.1 = Y.1.deg p.2 }

private def homCoords (X Y : TwistedDouble ω) :
    (X.1 ⟶ Y.1) ≃ₗ[ℂ] (Matching X Y → ℂ) where
  toFun f p := f.mat p.val.1 p.val.2
  invFun v :=
    { mat i j := if h : X.1.deg i = Y.1.deg j then v ⟨(i, j), h⟩ else 0
      preserves := fun i j h => by
        by_contra hne
        exact h (dite_eq_right hne) }
  left_inv f := Map.ext fun i j => by
    change (if h : X.1.deg i = Y.1.deg j then f.mat i j else 0) = f.mat i j
    by_cases h : X.1.deg i = Y.1.deg j
    · exact dite_eq_left h
    · rw [dite_eq_right h]
      by_contra hn
      exact h (f.preserves i j (Ne.symm hn))
  right_inv v := by
    funext ⟨⟨i, j⟩, h⟩
    exact dite_eq_left h
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

private def equivRange (X Y : TwistedDouble ω) :
    (X ⟶ Y) ≃ₗ[ℂ] LinearMap.range (reynolds X Y) where
  toFun f := ⟨f.f, (mem_range_reynolds_iff X Y f.f).mpr fun x => by
    apply Map.ext; intro i j
    have hc := (commute X Y f.f).mp f.comm x
    change (act X x * f.f.mat * undo Y x) i j = f.f.mat i j
    rw [← hc, Matrix.mul_assoc, act_undo, Matrix.mul_one]⟩
  invFun g :=
    ⟨g.val, (commute X Y g.val).mpr fun x => by
      have hx := (mem_range_reynolds_iff X Y g.val).mp g.property x
      have hmat : act X x * g.val.mat * undo Y x = g.val.mat :=
        Matrix.ext fun i j => congrArg (fun m : X.1 ⟶ Y.1 => m.mat i j) hx
      calc
        g.val.mat * act Y x = (act X x * g.val.mat * undo Y x) * act Y x := by rw [hmat]
        _ = act X x * g.val.mat := by rw [Matrix.mul_assoc, undo_act_eq, Matrix.mul_one]⟩
  left_inv f := Center.ext _ _ rfl
  right_inv g := Subtype.ext rfl
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

/-- Universal character-inner-product formula for `Hom` dimensions in `TwistedDouble ω`. -/
theorem hom_finrank_eq (X Y : TwistedDouble ω) :
    ((Fintype.card G * Module.finrank ℂ (X ⟶ Y) : ℕ) : ℂ) =
      ∑ x : G, ∑ i : X.1.I, ∑ j : Y.1.I,
        if X.1.deg i = Y.1.deg j then act X x i i * undo Y x j j else 0 := by
  have : Module.Finite ℂ (X.1 ⟶ Y.1) := Module.Finite.equiv (homCoords X Y).symm
  have : Module.Free ℂ (X.1 ⟶ Y.1) := Module.Free.of_equiv (homCoords X Y).symm
  have htr : (Module.finrank ℂ (X ⟶ Y) : ℂ) = LinearMap.trace ℂ (X.1 ⟶ Y.1) (reynolds X Y) := by
    rw [(equivRange X Y).finrank_eq]
    exact ((LinearMap.isProj_range_iff_isIdempotentElem _).mpr (reynolds_idem X Y)).trace.symm
  let b : Module.Basis (Matching X Y) ℂ (X.1 ⟶ Y.1) :=
    (Pi.basisFun ℂ (Matching X Y)).map (homCoords X Y).symm
  have hconjTrace (x : G) :
      LinearMap.trace ℂ (X.1 ⟶ Y.1) (conjAct X Y x) =
        ∑ p : Matching X Y, act X x p.val.1 p.val.1 * undo Y x p.val.2 p.val.2 := by
    rw [LinearMap.trace_eq_matrix_trace ℂ b, Matrix.trace]
    apply Finset.sum_congr rfl; intro p _
    have hb (q : Matching X Y) : b q = (homCoords X Y).symm (Pi.single q 1) := by
      simp [b]
    have hbr (f : X.1 ⟶ Y.1) (q : Matching X Y) : b.repr f q = f.mat q.val.1 q.val.2 := by
      simp [b, homCoords]; rfl
    rw [Matrix.diag_apply, LinearMap.toMatrix_apply, hb, hbr]
    change (act X x * ((homCoords X Y).symm (Pi.single p 1)).mat * undo Y x) p.val.1 p.val.2 = _
    rw [Matrix.mul_apply, Finset.sum_eq_single_of_mem p.val.2 (Finset.mem_univ _)]
    · rw [Matrix.mul_apply, Finset.sum_eq_single_of_mem p.val.1 (Finset.mem_univ _)]
      · have h1 : ((homCoords X Y).symm (Pi.single p 1)).mat p.val.1 p.val.2 = 1 := by
          change (if h : X.1.deg p.val.1 = Y.1.deg p.val.2 then
            (Pi.single p (1 : ℂ) : Matching X Y → ℂ) ⟨(p.val.1, p.val.2), h⟩ else 0) = 1
          rw [dite_eq_left p.property]
          exact Pi.single_eq_same (M := fun _ : Matching X Y => ℂ) p (1 : ℂ)
        rw [h1, mul_one]
      · intro k _ hne
        have h0 : ((homCoords X Y).symm (Pi.single p 1)).mat k p.val.2 = 0 := by
          change (if h : X.1.deg k = Y.1.deg p.val.2 then
            (Pi.single p (1 : ℂ) : Matching X Y → ℂ) ⟨(k, p.val.2), h⟩ else 0) = 0
          by_cases hk : X.1.deg k = Y.1.deg p.val.2
          · rw [dite_eq_left hk]
            exact Pi.single_eq_of_ne (fun h => hne (congrArg (fun q : Matching X Y => q.val.1) h)) _
          · exact dite_eq_right hk
        rw [h0, mul_zero]
    · intro l _ hne
      have h0 : (act X x * ((homCoords X Y).symm (Pi.single p 1)).mat) p.val.1 l = 0 := by
        rw [Matrix.mul_apply]
        apply Finset.sum_eq_zero; intro k _
        have hz : ((homCoords X Y).symm (Pi.single p 1)).mat k l = 0 := by
          change (if h : X.1.deg k = Y.1.deg l then
            (Pi.single p (1 : ℂ) : Matching X Y → ℂ) ⟨(k, l), h⟩ else 0) = 0
          by_cases hk : X.1.deg k = Y.1.deg l
          · rw [dite_eq_left hk]
            exact Pi.single_eq_of_ne (fun h => hne (congrArg (fun q : Matching X Y => q.val.2) h)) _
          · exact dite_eq_right hk
        rw [hz, mul_zero]
      rw [h0, zero_mul]
  have hG : (Fintype.card G : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  rw [Nat.cast_mul, htr]
  simp only [reynolds, map_smul, map_sum, smul_eq_mul, hconjTrace, ← mul_assoc,
    mul_inv_cancel₀ hG, one_mul]
  apply Finset.sum_congr rfl; intro x _
  rw [← Fintype.sum_prod_type', ← Finset.sum_filter]
  exact Finset.sum_bij (fun p _ => p.val)
    (fun p _ => Finset.mem_filter.mpr ⟨Finset.mem_univ _, p.property⟩)
    (fun _ _ _ _ h => Subtype.ext h)
    (fun q hq => ⟨⟨q, (Finset.mem_filter.mp hq).2⟩, Finset.mem_univ _, rfl⟩)
    (fun _ _ => rfl)

theorem simple_of_finrank_one {X : TwistedDouble ω}
    (h1 : Module.finrank ℂ (X ⟶ X) = 1) : Simple X where
  mono_isIso_iff_nonzero {Y} f _ := by
    have id_ne : (𝟙 X : X ⟶ X) ≠ 0 := by
      intro z
      have : Subsingleton (X ⟶ X) := ⟨fun a b => by
        rw [← Category.comp_id a, ← Category.comp_id b, z,
          CategoryTheory.Limits.comp_zero, CategoryTheory.Limits.comp_zero]⟩
      have h0 : Module.finrank ℂ (X ⟶ X) = 0 := Module.finrank_zero_of_subsingleton
      omega
    constructor
    · intro hf z
      exact id_ne ((IsIso.inv_hom_id f).symm.trans
        ((congrArg (inv f ≫ ·) z).trans CategoryTheory.Limits.comp_zero))
    · intro ne
      obtain ⟨s, hs⟩ := FusionCategory.mono_retraction f
      obtain ⟨c, hc⟩ := (finrank_eq_one_iff_of_ne_zero' (K := ℂ) (𝟙 X) id_ne).mp h1 (s ≫ f)
      have h := congrArg (f ≫ ·) hc
      rw [← Category.assoc, hs, Category.id_comp, Linear.comp_smul, Category.comp_id] at h
      have one := smul_left_injective ℂ ne (h.trans (one_smul ℂ f).symm)
      rw [one, one_smul] at hc
      exact ⟨s, hs, hc.symm⟩

theorem distinct_of_finrank_zero {X Y : TwistedDouble ω} [Simple X]
    (h0 : Module.finrank ℂ (X ⟶ Y) = 0) (e : X ≅ Y) : False := by
  have : Module.Finite ℂ (X ⟶ Y) := by
    have : Module.Finite ℂ (X.1 ⟶ Y.1) := Module.Finite.equiv (homCoords X Y).symm
    exact Module.Finite.equiv (equivRange X Y).symm
  have : Subsingleton (X ⟶ Y) := Module.finrank_zero_iff.mp h0
  have hz : e.hom = 0 := Subsingleton.elim _ _
  exact id_ne_zero X (by rw [← e.hom_inv_id, hz, CategoryTheory.Limits.zero_comp])

end HomTrace

/-! ## Finite cyclotomic certificates for matrix projective representations -/

/-- Exact cyclotomic polynomial representation of a single projective matrix object
in `TwistedDouble ω`. -/
structure MatrixObjectData (G : Type) where
  phase : G → G → G → ℕ
  dim : ℕ
  flux : Fin dim → G
  act : G → Fin dim → Fin dim → Value
  T : Value

namespace MatrixObjectData

variable {n : ℕ} {z : ℂˣ} {phi : Value} (D : MatrixObjectData G)

def zeroVal (phi : Value) : Value := List.replicate phi.length 0

def natVal (phi : Value) (k : ℕ) : Value :=
  (k : ℚ) :: List.replicate (phi.length - 1) 0

lemma zeroVal_eval (z : ℂ) (phi : Value) : eval z (zeroVal phi) = 0 := by
  simp [zeroVal, zero]

lemma natVal_eval (z : ℂ) (phi : Value) (k : ℕ) : eval z (natVal phi k) = (k : ℂ) := by
  simp [natVal, eval, zero]

/-- Multiplication by a root power, with no rational arithmetic for a shift
whose leading coefficient is zero. This case dominates sparse actions. -/
def rotate (phi a : Value) : Value :=
  let tail := 0 :: a.dropLast
  let high := a.getLast?.getD 0
  if high = 0 then tail else tail.zipWith (fun x y => x - high * y) phi

def timesRoot (phi : Value) (e : ℕ) (a : Value) : Value :=
  if a = zeroVal phi then a else (rotate phi)^[e] a

theorem timesRoot_eval (z : ℂ) (root : eval z phi + z ^ phi.length = 0)
    (pos : 0 < phi.length) (e : ℕ) (a : Value) (ha : a.length = phi.length) :
    (timesRoot phi e a).length = phi.length ∧
    eval z (timesRoot phi e a) = eval z (power e) * eval z a := by
  rw [power_eval]
  unfold timesRoot
  split
  · rename_i eq
    rw [eq,zeroVal_eval,mul_zero]; exact ⟨List.length_replicate,rfl⟩
  induction e with
  | zero => simp [ha]
  | succ e ih =>
    rw [Function.iterate_succ_apply']
    let b := (rotate phi)^[e] a
    have eq : rotate phi b =
        (0 :: b.dropLast).zipWith (fun x y => x - b.getLast?.getD 0 * y) phi := by
      unfold rotate
      dsimp only
      split
      · rename_i hz
        have len : b.length = phi.length := ih.1
        simp only [hz,zero_mul,sub_zero]
        have h : (0 :: b.dropLast).length ≤ phi.length := by simp; omega
        have aux (u v : Value) (le : u.length ≤ v.length) :
            u = u.zipWith (fun x _ => x) v := by
          induction u generalizing v with
          | nil => rfl
          | cons a l ih =>
            cases v with
            | nil => simp at le
            | cons b r => exact congrArg (a :: ·) (ih r (Nat.le_of_succ_le_succ le))
        exact aux _ _ h
      · rfl
    rw [eq]
    have t := WeylLib.Topo.DoubleRep.Scalar.shift z root pos b ih.1
    refine ⟨t.1, t.2.trans ?_⟩
    rw [show eval z b = _ from ih.2, pow_succ']
    exact (mul_assoc _ _ _).symm

def thetaExp (n : ℕ) (g x y : G) : ℕ :=
  (D.phase g x y + D.phase x y (conjugate g (x * y)) +
    (n - D.phase x (conjugate g x) y % n)) % n

def undoVal (n : ℕ) (phi : Value) (x : G) (i j : Fin D.dim) : Value :=
  timesRoot phi ((n - D.thetaExp n (D.flux i) x⁻¹ x % n) % n) (D.act x⁻¹ i j)

def diagTrace {m : ℕ} (enum : Fin m ≃ G) [DecidableEq G] (n : ℕ) (phi : Value)
    (E : MatrixObjectData G) : Value :=
  dot phi
    (fun p : Fin (m * (D.dim * E.dim)) =>
      let q := finProdFinEquiv.symm p
      let r := finProdFinEquiv.symm q.2
      let x := enum q.1
      if D.flux r.1 = E.flux r.2 then D.act x r.1 r.1 else zeroVal phi)
    (fun p : Fin (m * (D.dim * E.dim)) =>
      let q := finProdFinEquiv.symm p
      let r := finProdFinEquiv.symm q.2
      let x := enum q.1
      if D.flux r.1 = E.flux r.2 then E.undoVal n phi x r.2 r.2 else zeroVal phi)

/-- Certificate validity for a single simple object of `TwistedDouble ω`, independent
of whether the projective representation is monomial. -/
structure Valid {m : ℕ} (enum : Fin m ≃ G) [DecidableEq G] (n : ℕ) (phi : Value) : Prop where
  posN : 0 < n
  normalized : ∀ x y, D.phase x 1 y = 0
  cocycle : ∀ a b c d, (D.phase b c d + D.phase a (b * c) d + D.phase a b c) % n =
    (D.phase (a * b) c d + D.phase a b (c * d)) % n
  positive : 0 < D.dim
  lengths : ∀ x i j, (D.act x i j).length = phi.length
  preserves : ∀ x i j, D.flux j ≠ conjugate (D.flux i) x → D.act x i j = zeroVal phi
  one : ∀ i j, D.act 1 i j = if i = j then one phi else zeroVal phi
  projective : ∀ x y i j,
    dot phi (fun k => D.act x i k) (fun k => D.act y k j) =
      timesRoot phi (D.thetaExp n (D.flux i) x y) (D.act (x * y) i j)
  spin : ∀ i j, D.act (D.flux i) i j = if i = j then D.T else zeroVal phi
  simple : D.diagTrace enum n phi D = natVal phi m

namespace Valid

variable [Fintype G] [DecidableEq G] {m : ℕ} {enum : Fin m ≃ G} {D}
  (h : D.Valid enum n phi) (ζ : IsPrimitiveRoot (z : ℂ) n)
  (root : eval (z : ℂ) phi + (z : ℂ) ^ phi.length = 0) (pos : 0 < phi.length)

def twist : Twist G where
  phase x y t := z ^ D.phase x y t
  normalized x y := by rw [h.normalized, pow_zero]
  cocycle a b c d := by
    simp only [← pow_add]
    exact PointedData.Valid.same ζ (h.cocycle a b c d)

omit [Fintype G] root pos in
include ζ in
lemma thetaExp_eval (g x y : G) :
    eval (z : ℂ) (power (D.thetaExp n g x y)) = ((h.twist ζ).theta g x y : ℂ) := by
  have hn : 0 < n := h.posN
  rw [power_eval]
  have hmod (k : ℕ) : (z : ℂ) ^ (k % n) = (z : ℂ) ^ k := by
    conv_rhs => rw [← Nat.mod_add_div k n, pow_add, pow_mul, ζ.pow_eq_one, one_pow, mul_one]
  unfold thetaExp
  rw [hmod, pow_add, pow_add]
  have hsub : (z : ℂ) ^ (n - D.phase x (conjugate g x) y % n) =
      ((z : ℂ) ^ D.phase x (conjugate g x) y)⁻¹ := by
    have hlt : D.phase x (conjugate g x) y % n ≤ n := le_of_lt (Nat.mod_lt _ hn)
    apply eq_inv_of_mul_eq_one_left
    rw [← hmod (D.phase x (conjugate g x) y), ← pow_add, Nat.sub_add_cancel hlt, ζ.pow_eq_one]
  rw [hsub]
  simp [twist, theta, div_eq_mul_inv, Units.val_mul, Units.val_inv_eq_inv_val,
    Units.val_pow_eq_pow_val]

include root pos in
def rep : MatrixRep (h.twist ζ) where
  V := { I := Fin D.dim, deg := D.flux }
  M x i j := eval (z : ℂ) (D.act x i j)
  preserves x i j hne := by
    by_contra hdeg
    exact hne (by rw [h.preserves x i j hdeg, zeroVal_eval])
  one := by
    ext i j
    rw [h.one i j, Matrix.one_apply]
    by_cases hij : i = j
    · rw [ite_eq_left hij, ite_eq_left hij, one_eval]
    · rw [ite_eq_right hij, ite_eq_right hij, zeroVal_eval]
  projective x y i j := by
    change (∑ k : Fin D.dim, eval (z : ℂ) (D.act x i k) * eval (z : ℂ) (D.act y k j)) = _
    rw [← (dot_eval (z : ℂ) root pos _ _ (fun k => h.lengths y k j)).2,
      h.projective x y i j,
      (MatrixObjectData.timesRoot_eval (z : ℂ) root pos _ _ (h.lengths (x * y) i j)).2,
      h.thetaExp_eval ζ]

abbrev X : TwistedDouble (h.twist ζ) := (h.rep ζ root pos).obj

omit [Fintype G] in
theorem undoVal_eval (x : G) (i j : Fin D.dim) :
    eval (z : ℂ) (D.undoVal n phi x i j) = (h.rep ζ root pos).U x i j := by
  have hn : 0 < n := h.posN
  unfold undoVal MatrixRep.U
  rw [(MatrixObjectData.timesRoot_eval (z : ℂ) root pos _ _ (h.lengths x⁻¹ i j)).2,
    power_eval]
  have hmod (k : ℕ) : (z : ℂ) ^ (k % n) = (z : ℂ) ^ k := by
    conv_rhs => rw [← Nat.mod_add_div k n, pow_add, pow_mul, ζ.pow_eq_one, one_pow, mul_one]
  rw [hmod]
  have hsub : (z : ℂ) ^ (n - D.thetaExp n (D.flux i) x⁻¹ x % n) =
      (((h.twist ζ).theta (D.flux i) x⁻¹ x : ℂ)⁻¹) := by
    have hlt : D.thetaExp n (D.flux i) x⁻¹ x % n ≤ n := le_of_lt (Nat.mod_lt _ hn)
    apply eq_inv_of_mul_eq_one_left
    rw [← h.thetaExp_eval ζ, power_eval, ← hmod (D.thetaExp n (D.flux i) x⁻¹ x),
      ← pow_add, Nat.sub_add_cancel hlt, ζ.pow_eq_one]
  rw [hsub]; rfl

omit [Fintype G] in
theorem spin_eq : rotation (h.X ζ root pos) = eval (z : ℂ) D.T • 𝟙 _ := by
  apply MatrixRep.spin
  intro (i : Fin D.dim) (j : Fin D.dim)
  change eval (z : ℂ) (D.act (D.flux i) i j) = _
  rw [h.spin i j]
  by_cases hij : i = j
  · erw [ite_eq_left hij, ite_eq_left hij]
  · erw [ite_eq_right hij, ite_eq_right hij, zeroVal_eval]

theorem simple_obj : Simple (h.X ζ root pos) := by
  apply simple_of_finrank_one
  have hm : m = Fintype.card G := (Fintype.card_fin m).symm.trans (Fintype.card_congr enum)
  let fA : Fin (m * (D.dim * D.dim)) → Value := fun p =>
    let q := finProdFinEquiv.symm p
    let r := finProdFinEquiv.symm q.2
    let x := enum q.1
    if D.flux r.1 = D.flux r.2 then D.act x r.1 r.1 else zeroVal phi
  let fB : Fin (m * (D.dim * D.dim)) → Value := fun p =>
    let q := finProdFinEquiv.symm p
    let r := finProdFinEquiv.symm q.2
    let x := enum q.1
    if D.flux r.1 = D.flux r.2 then D.undoVal n phi x r.2 r.2 else zeroVal phi
  have hlen : ∀ p, (fB p).length = phi.length := by
    intro p; dsimp only [fB]; split_ifs
    · exact (MatrixObjectData.timesRoot_eval (z : ℂ) root pos _ _ (h.lengths _ _ _)).1
    · exact List.length_replicate
  have hdot := (dot_eval (z : ℂ) root pos fA fB hlen).2
  have hval : eval (z : ℂ) (dot phi fA fB) = (m : ℂ) := by
    change eval (z : ℂ) (D.diagTrace enum n phi D) = _
    rw [h.simple, natVal_eval]
  rw [hval] at hdot
  have hsum : (∑ x : G, ∑ i : (h.X ζ root pos).1.I, ∑ j : (h.X ζ root pos).1.I,
      if (h.X ζ root pos).1.deg i = (h.X ζ root pos).1.deg j then
        TwistedDouble.act (h.X ζ root pos) x i i * TwistedDouble.undo (h.X ζ root pos) x j j else 0) =
      (m : ℂ) := by
    rw [hdot]
    dsimp only [fA, fB]
    let eAll : (G × (Fin D.dim × Fin D.dim)) ≃ Fin (m * (D.dim * D.dim)) :=
      (enum.symm.prodCongr finProdFinEquiv).trans finProdFinEquiv
    have hcomp := (eAll.symm.sum_comp (fun t : G × (Fin D.dim × Fin D.dim) =>
      eval (z : ℂ) (if D.flux t.2.1 = D.flux t.2.2 then D.act t.1 t.2.1 t.2.1 else zeroVal phi) *
        eval (z : ℂ) (if D.flux t.2.1 = D.flux t.2.2 then D.undoVal n phi t.1 t.2.2 t.2.2 else zeroVal phi))).symm
    refine Eq.trans ?_ hcomp
    rw [Fintype.sum_prod_type]
    apply Finset.sum_congr rfl; intro x _
    rw [Fintype.sum_prod_type]
    apply Finset.sum_congr rfl; intro i _
    apply Finset.sum_congr rfl; intro j _
    change (if D.flux i = D.flux j then
      TwistedDouble.act (h.X ζ root pos) x i i * TwistedDouble.undo (h.X ζ root pos) x j j else 0) = _
    by_cases hdeg : D.flux i = D.flux j
    · erw [ite_eq_left hdeg, ite_eq_left hdeg, ite_eq_left hdeg, MatrixRep.act_eq, MatrixRep.undo_eq,
        ← h.undoVal_eval ζ root pos]
      rfl
    · erw [ite_eq_right hdeg, ite_eq_right hdeg, ite_eq_right hdeg, zeroVal_eval, mul_zero]
  have hfr := hom_finrank_eq (h.X ζ root pos) (h.X ζ root pos)
  rw [hsum] at hfr
  have hnat : Fintype.card G * Module.finrank ℂ (h.X ζ root pos ⟶ h.X ζ root pos) = m :=
    Nat.cast_injective (R := ℂ) hfr
  have hnat' : Fintype.card G * Module.finrank ℂ (h.X ζ root pos ⟶ h.X ζ root pos) =
      Fintype.card G * 1 := by
    rw [hnat, hm, mul_one]
  exact Nat.eq_of_mul_eq_mul_left Fintype.card_pos hnat'

end Valid
end MatrixObjectData

/-! ## Full category certificate for general matrix twisted doubles -/

/-- Exact cyclotomic matrix data realizing an entire twisted double `TwistedDouble ω`,
covering both monomial and non-monomial projective representations uniformly. -/
structure MatrixData (G I : Type) where
  phase : G → G → G → ℕ
  dim : I → ℕ
  flux : ∀ a, Fin (dim a) → G
  act : ∀ a, G → Fin (dim a) → Fin (dim a) → Value
  S : I → I → Value
  T : I → Value

namespace MatrixData

variable {I : Type} {n : ℕ} {z : ℂˣ} {phi : Value} (D : MatrixData G I)

def obj (a : I) : MatrixObjectData G where
  phase := D.phase
  dim := D.dim a
  flux := D.flux a
  act := D.act a
  T := D.T a

def count [DecidableEq G] (a : I) (g : G) : ℕ :=
  Fintype.card { j : Fin (D.dim a) // D.flux a j = g }

def gammaExp (n : ℕ) (g h x : G) : ℕ :=
  (D.phase g h x + D.phase x (conjugate g x) (conjugate h x) +
    (n - D.phase g x (conjugate h x) % n)) % n

def link (n : ℕ) (phi : Value) (a b : I) : Value :=
  dot phi
    (fun p : Fin (D.dim a * D.dim b) =>
      let r := finProdFinEquiv.symm p
      (D.obj a).undoVal n phi (D.flux b r.2) r.1 r.1)
    (fun p : Fin (D.dim a * D.dim b) =>
      let r := finProdFinEquiv.symm p
      (D.obj b).undoVal n phi (D.flux a r.1) r.2 r.2)

def fusionTrace {m : ℕ} (enum : Fin m ≃ G) [DecidableEq G] (n : ℕ) (phi : Value)
    (a b c : I) : Value :=
  dot phi
    (fun p : Fin (m * (D.dim a * D.dim b * D.dim c)) =>
      let q := finProdFinEquiv.symm p
      let r := finProdFinEquiv.symm q.2
      let ab := finProdFinEquiv.symm r.1
      let x := enum q.1
      if D.flux a ab.1 * D.flux b ab.2 = D.flux c r.2 then
        mul phi (power (D.gammaExp n (D.flux a ab.1) (D.flux b ab.2) x))
          (mul phi (D.act a x ab.1 ab.1) (D.act b x ab.2 ab.2))
      else MatrixObjectData.zeroVal phi)
    (fun p : Fin (m * (D.dim a * D.dim b * D.dim c)) =>
      let q := finProdFinEquiv.symm p
      let r := finProdFinEquiv.symm q.2
      let ab := finProdFinEquiv.symm r.1
      let x := enum q.1
      if D.flux a ab.1 * D.flux b ab.2 = D.flux c r.2 then
        (D.obj c).undoVal n phi x r.2 r.2
      else MatrixObjectData.zeroVal phi)

structure Realization [Fintype G] [DecidableEq G] {ω : Twist G} (z : ℂ) (X : I → TwistedDouble ω)
    (fusion : I → I → I → ℕ) : Prop where
  simple : ∀ i, Simple (X i)
  complete : ∀ Y : TwistedDouble ω, Simple Y → ∃ i, Nonempty (Y ≅ X i)
  distinct : ∀ i j, (X i ≅ X j) → i = j
  dimension : ∀ i, FusionCategory.fpdim (X i) = D.dim i
  channels : ∀ i j k, Module.finrank ℂ (X i ⊗ X j ⟶ X k) = fusion i j k
  spin : ∀ i, rotation (X i) = eval z (D.T i) • 𝟙 _
  link : ∀ i j, trace (X i ⊗ X j) ((β_ (X j) (X i)).inv ≫ (β_ (X i) (X j)).inv) =
    eval z (D.S i j)

structure Valid {m : ℕ} (enum : Fin m ≃ G) [DecidableEq G] (n : ℕ) (phi : Value) : Prop where
  posN : 0 < n
  normalized : ∀ x y, D.phase x 1 y = 0
  cocycle : ∀ a b c d, (D.phase b c d + D.phase a (b * c) d + D.phase a b c) % n =
    (D.phase (a * b) c d + D.phase a b (c * d)) % n
  objects : ∀ a, (D.obj a).Valid enum n phi
  distinct : ∀ a b, a ≠ b → (D.obj a).diagTrace enum n phi (D.obj b) = MatrixObjectData.zeroVal phi
  linkEq : ∀ a b, D.link n phi a b = D.S a b

namespace Valid

variable [Fintype G] [DecidableEq G] {m : ℕ} {enum : Fin m ≃ G} {D}
  (h : D.Valid enum n phi) (ζ : IsPrimitiveRoot (z : ℂ) n)
  (root : eval (z : ℂ) phi + (z : ℂ) ^ phi.length = 0) (pos : 0 < phi.length)

def twist : Twist G where
  phase x y t := z ^ D.phase x y t
  normalized x y := by rw [h.normalized, pow_zero]
  cocycle a b c d := by
    simp only [← pow_add]
    exact PointedData.Valid.same ζ (h.cocycle a b c d)

include root pos in
def rep (a : I) : MatrixRep (h.twist ζ) := (h.objects a).rep ζ root pos

abbrev X (a : I) : TwistedDouble (h.twist ζ) := (h.rep ζ root pos a).obj

theorem simple (a : I) : Simple (h.X ζ root pos a) :=
  (h.objects a).simple_obj ζ root pos

theorem distinct_obj (a b : I) (e : h.X ζ root pos a ≅ h.X ζ root pos b) : a = b := by
  by_contra hne
  have := h.simple ζ root pos a
  let fA : Fin (m * (D.dim a * D.dim b)) → Value := fun p =>
    let q := finProdFinEquiv.symm p
    let r := finProdFinEquiv.symm q.2
    let x := enum q.1
    if D.flux a r.1 = D.flux b r.2 then D.act a x r.1 r.1 else MatrixObjectData.zeroVal phi
  let fB : Fin (m * (D.dim a * D.dim b)) → Value := fun p =>
    let q := finProdFinEquiv.symm p
    let r := finProdFinEquiv.symm q.2
    let x := enum q.1
    if D.flux a r.1 = D.flux b r.2 then (D.obj b).undoVal n phi x r.2 r.2
    else MatrixObjectData.zeroVal phi
  have hlen : ∀ p, (fB p).length = phi.length := by
    intro p; dsimp only [fB]; split_ifs
    · exact (MatrixObjectData.timesRoot_eval (z : ℂ) root pos _ _ ((h.objects b).lengths _ _ _)).1
    · exact List.length_replicate
  have hdot := (dot_eval (z : ℂ) root pos fA fB hlen).2
  have hval : eval (z : ℂ) (dot phi fA fB) = 0 := by
    change eval (z : ℂ) ((D.obj a).diagTrace enum n phi (D.obj b)) = 0
    rw [h.distinct a b hne, MatrixObjectData.zeroVal_eval]
  rw [hval] at hdot
  have hsum : (∑ x : G, ∑ i : (h.X ζ root pos a).1.I, ∑ j : (h.X ζ root pos b).1.I,
      if (h.X ζ root pos a).1.deg i = (h.X ζ root pos b).1.deg j then
        TwistedDouble.act (h.X ζ root pos a) x i i * TwistedDouble.undo (h.X ζ root pos b) x j j
      else 0) = 0 := by
    refine Eq.trans ?_ hdot.symm
    dsimp only [fA, fB]
    let eAll : (G × (Fin (D.dim a) × Fin (D.dim b))) ≃ Fin (m * (D.dim a * D.dim b)) :=
      (enum.symm.prodCongr finProdFinEquiv).trans finProdFinEquiv
    have hcomp := (eAll.symm.sum_comp (fun t : G × (Fin (D.dim a) × Fin (D.dim b)) =>
      eval (z : ℂ) (if D.flux a t.2.1 = D.flux b t.2.2 then D.act a t.1 t.2.1 t.2.1 else MatrixObjectData.zeroVal phi) *
        eval (z : ℂ) (if D.flux a t.2.1 = D.flux b t.2.2 then (D.obj b).undoVal n phi t.1 t.2.2 t.2.2 else MatrixObjectData.zeroVal phi))).symm
    refine Eq.trans ?_ hcomp
    rw [Fintype.sum_prod_type]
    apply Finset.sum_congr rfl; intro x _
    rw [Fintype.sum_prod_type]
    apply Finset.sum_congr rfl; intro i _
    apply Finset.sum_congr rfl; intro j _
    change (if D.flux a i = D.flux b j then
      TwistedDouble.act (h.X ζ root pos a) x i i * TwistedDouble.undo (h.X ζ root pos b) x j j else 0) = _
    by_cases hdeg : D.flux a i = D.flux b j
    · erw [ite_eq_left hdeg, ite_eq_left hdeg, ite_eq_left hdeg, MatrixRep.act_eq, MatrixRep.undo_eq,
        ← (h.objects b).undoVal_eval ζ root pos]
      rfl
    · erw [ite_eq_right hdeg, ite_eq_right hdeg, ite_eq_right hdeg,
        MatrixObjectData.zeroVal_eval, mul_zero]
  have hfr := hom_finrank_eq (h.X ζ root pos a) (h.X ζ root pos b)
  rw [hsum] at hfr
  have hnat : Fintype.card G * Module.finrank ℂ (h.X ζ root pos a ⟶ h.X ζ root pos b) = 0 := by
    apply Nat.cast_injective (R := ℂ)
    simpa using hfr
  have h0 : Module.finrank ℂ (h.X ζ root pos a ⟶ h.X ζ root pos b) = 0 :=
    (Nat.mul_eq_zero.mp hnat).resolve_left Fintype.card_ne_zero
  exact distinct_of_finrank_zero h0 e

omit [Fintype G] in
theorem spin_eq (a : I) : rotation (h.X ζ root pos a) = eval (z : ℂ) (D.T a) • 𝟙 _ :=
  (h.objects a).spin_eq ζ root pos

omit [Fintype G] in
theorem link_eq (a b : I) :
    trace (h.X ζ root pos a ⊗ h.X ζ root pos b)
      ((β_ (h.X ζ root pos b) (h.X ζ root pos a)).inv ≫
        (β_ (h.X ζ root pos a) (h.X ζ root pos b)).inv) =
      eval (z : ℂ) (D.S a b) := by
  rw [← h.linkEq a b, link]
  let fA : Fin (D.dim a * D.dim b) → Value := fun p =>
    let r := finProdFinEquiv.symm p
    (D.obj a).undoVal n phi (D.flux b r.2) r.1 r.1
  let fB : Fin (D.dim a * D.dim b) → Value := fun p =>
    let r := finProdFinEquiv.symm p
    (D.obj b).undoVal n phi (D.flux a r.1) r.2 r.2
  have hlen : ∀ p, (fB p).length = phi.length := fun p =>
    (MatrixObjectData.timesRoot_eval (z : ℂ) root pos _ _ ((h.objects b).lengths _ _ _)).1
  rw [(dot_eval (z : ℂ) root pos fA fB hlen).2]
  erw [MatrixRep.inverse_trace]
  refine Eq.trans ?_ (finProdFinEquiv.symm.sum_comp (fun r : Fin (D.dim a) × Fin (D.dim b) =>
    eval (z : ℂ) ((D.obj a).undoVal n phi (D.flux b r.2) r.1 r.1) *
      eval (z : ℂ) ((D.obj b).undoVal n phi (D.flux a r.1) r.2 r.2))).symm
  rw [Fintype.sum_prod_type]
  apply Finset.sum_congr rfl; intro i _
  apply Finset.sum_congr rfl; intro j _
  erw [(h.objects a).undoVal_eval ζ root pos, (h.objects b).undoVal_eval ζ root pos]
  rfl

omit [Fintype G] root pos in
include ζ in
private lemma gammaExp_eval (g h0 x : G) :
    eval (z : ℂ) (power (D.gammaExp n g h0 x)) = (gamma (h.twist ζ) g h0 x : ℂ) := by
  have hn : 0 < n := h.posN
  rw [power_eval]
  have hmod (k : ℕ) : (z : ℂ) ^ (k % n) = (z : ℂ) ^ k := by
    conv_rhs => rw [← Nat.mod_add_div k n, pow_add, pow_mul, ζ.pow_eq_one, one_pow, mul_one]
  unfold gammaExp
  rw [hmod, pow_add, pow_add]
  have hsub : (z : ℂ) ^ (n - D.phase g x (conjugate h0 x) % n) =
      ((z : ℂ) ^ D.phase g x (conjugate h0 x))⁻¹ := by
    have hlt : D.phase g x (conjugate h0 x) % n ≤ n := le_of_lt (Nat.mod_lt _ hn)
    apply eq_inv_of_mul_eq_one_left
    rw [← hmod (D.phase g x (conjugate h0 x)), ← pow_add, Nat.sub_add_cancel hlt, ζ.pow_eq_one]
  rw [hsub]
  simp [twist, gamma, Units.val_mul, Units.val_inv_eq_inv_val,
    Units.val_pow_eq_pow_val]
  ring

theorem fusion_eq (a b c : I) (k0 : ℕ)
    (hm : D.fusionTrace enum n phi a b c = MatrixObjectData.natVal phi (m * k0)) :
    Module.finrank ℂ (h.X ζ root pos a ⊗ h.X ζ root pos b ⟶ h.X ζ root pos c) = k0 := by
  have hcard : m = Fintype.card G := (Fintype.card_fin m).symm.trans (Fintype.card_congr enum)
  let fA : Fin (m * (D.dim a * D.dim b * D.dim c)) → Value := fun p =>
    let q := finProdFinEquiv.symm p
    let r := finProdFinEquiv.symm q.2
    let ab := finProdFinEquiv.symm r.1
    let x := enum q.1
    if D.flux a ab.1 * D.flux b ab.2 = D.flux c r.2 then
      mul phi (power (D.gammaExp n (D.flux a ab.1) (D.flux b ab.2) x))
        (mul phi (D.act a x ab.1 ab.1) (D.act b x ab.2 ab.2))
    else MatrixObjectData.zeroVal phi
  let fB : Fin (m * (D.dim a * D.dim b * D.dim c)) → Value := fun p =>
    let q := finProdFinEquiv.symm p
    let r := finProdFinEquiv.symm q.2
    let ab := finProdFinEquiv.symm r.1
    let x := enum q.1
    if D.flux a ab.1 * D.flux b ab.2 = D.flux c r.2 then
      (D.obj c).undoVal n phi x r.2 r.2
    else MatrixObjectData.zeroVal phi
  have hlen : ∀ p, (fB p).length = phi.length := by
    intro p; dsimp only [fB]; split_ifs
    · exact (MatrixObjectData.timesRoot_eval (z : ℂ) root pos _ _ ((h.objects c).lengths _ _ _)).1
    · exact List.length_replicate
  have hdot := (dot_eval (z : ℂ) root pos fA fB hlen).2
  have hval : eval (z : ℂ) (dot phi fA fB) = ((m * k0 : ℕ) : ℂ) := by
    change eval (z : ℂ) (D.fusionTrace enum n phi a b c) = _
    rw [hm, MatrixObjectData.natVal_eval]
  rw [hval] at hdot
  have hsum : (∑ x : G, ∑ p : (h.X ζ root pos a ⊗ h.X ζ root pos b).1.I,
      ∑ k : (h.X ζ root pos c).1.I,
        if (h.X ζ root pos a ⊗ h.X ζ root pos b).1.deg p = (h.X ζ root pos c).1.deg k then
          TwistedDouble.act (h.X ζ root pos a ⊗ h.X ζ root pos b) x p p *
            TwistedDouble.undo (h.X ζ root pos c) x k k else 0) =
      ((m * k0 : ℕ) : ℂ) := by
    rw [hdot]
    dsimp only [fA, fB]
    let eAll : (G × ((Fin (D.dim a) × Fin (D.dim b)) × Fin (D.dim c))) ≃
        Fin (m * (D.dim a * D.dim b * D.dim c)) :=
      (enum.symm.prodCongr ((finProdFinEquiv.prodCongr (Equiv.refl _)).trans finProdFinEquiv)).trans finProdFinEquiv
    have hcomp := (eAll.symm.sum_comp (fun t : G × ((Fin (D.dim a) × Fin (D.dim b)) × Fin (D.dim c)) =>
      eval (z : ℂ) (if D.flux a t.2.1.1 * D.flux b t.2.1.2 = D.flux c t.2.2 then
        mul phi (power (D.gammaExp n (D.flux a t.2.1.1) (D.flux b t.2.1.2) t.1))
          (mul phi (D.act a t.1 t.2.1.1 t.2.1.1) (D.act b t.1 t.2.1.2 t.2.1.2))
        else MatrixObjectData.zeroVal phi) *
      eval (z : ℂ) (if D.flux a t.2.1.1 * D.flux b t.2.1.2 = D.flux c t.2.2 then
        (D.obj c).undoVal n phi t.1 t.2.2 t.2.2
        else MatrixObjectData.zeroVal phi))).symm
    refine Eq.trans ?_ hcomp
    rw [Fintype.sum_prod_type]
    apply Finset.sum_congr rfl; intro x _
    rw [Fintype.sum_prod_type]
    apply Finset.sum_congr rfl; rintro ⟨i, j⟩ _
    apply Finset.sum_congr rfl; intro k _
    change (if D.flux a i * D.flux b j = D.flux c k then
      TwistedDouble.act (h.X ζ root pos a ⊗ h.X ζ root pos b) x (i, j) (i, j) *
        TwistedDouble.undo (h.X ζ root pos c) x k k else 0) = _
    by_cases hdeg : D.flux a i * D.flux b j = D.flux c k
    · erw [ite_eq_left hdeg, ite_eq_left hdeg, ite_eq_left hdeg, act_tensor,
        MatrixRep.act_eq, MatrixRep.act_eq, MatrixRep.undo_eq,
        ← (h.objects c).undoVal_eval ζ root pos]
      have hlen1 := (WeylLib.Topo.DoubleRep.Scalar.product (z : ℂ) root pos
        (D.act a x i i) (D.act b x j j) ((h.objects b).lengths x j j))
      have hlen2 := (WeylLib.Topo.DoubleRep.Scalar.product (z : ℂ) root pos
        (power (D.gammaExp n (D.flux a i) (D.flux b j) x))
        (mul phi (D.act a x i i) (D.act b x j j)) hlen1.1)
      rw [hlen2.2, hlen1.2, h.gammaExp_eval ζ]
      rfl
    · erw [ite_eq_right hdeg, ite_eq_right hdeg, ite_eq_right hdeg,
        MatrixObjectData.zeroVal_eval, mul_zero]
  have hfr := hom_finrank_eq (h.X ζ root pos a ⊗ h.X ζ root pos b) (h.X ζ root pos c)
  rw [hsum] at hfr
  have hnat : Fintype.card G * Module.finrank ℂ (h.X ζ root pos a ⊗ h.X ζ root pos b ⟶ h.X ζ root pos c) =
      m * k0 :=
    Nat.cast_injective (R := ℂ) hfr
  have hnat' : Fintype.card G * Module.finrank ℂ (h.X ζ root pos a ⊗ h.X ζ root pos b ⟶ h.X ζ root pos c) =
      Fintype.card G * k0 := by
    rw [hnat, hcard]
  exact Nat.eq_of_mul_eq_mul_left Fintype.card_pos hnat'

theorem realized [Fintype I] [LinearOrder I]
    (size : ∑ i, (D.dim i) ^ 2 = Fintype.card G ^ 2)
    (fusion : I → I → I → ℕ)
    (hf : ∀ i j, i ≤ j → ∀ k,
      D.fusionTrace enum n phi i j k = MatrixObjectData.natVal phi (m * fusion i j k) ∧
        fusion i j k = fusion j i k) :
    D.Realization z (h.X ζ root pos) fusion where
  simple := h.simple ζ root pos
  complete := complete_of_dimension _ (h.simple ζ root pos) (h.distinct_obj ζ root pos) (by
    change ∑ i, (Fintype.card (Fin (D.dim i))) ^ 2 = _
    simpa using size)
  distinct := h.distinct_obj ζ root pos
  dimension i := congrArg Nat.cast (Fintype.card_fin (D.dim i))
  channels i j k := by
    rcases le_total i j with e | e
    · exact h.fusion_eq ζ root pos i j k (fusion i j k) (hf i j e k).1
    · exact (Linear.homCongr ℂ (β_ (h.X ζ root pos i) (h.X ζ root pos j))
        (Iso.refl (h.X ζ root pos k))).finrank_eq.trans
        ((h.fusion_eq ζ root pos j i k (fusion j i k) (hf j i e k).1).trans (hf j i e k).2)
  spin := h.spin_eq ζ root pos
  link := h.link_eq ζ root pos

theorem electric (v : I → ℕ) (hv : ∀ i, D.count i 1 = v i) :
    ∀ i, Module.finrank ℂ (h.X ζ root pos i ⟶ (Electric.algebra (h.twist ζ)).X) = v i := by
  intro i
  exact (Induction.homEquiv (h.X ζ root pos i) (line _ 1)).finrank_eq.trans
    ((Electric.coords _ 1).finrank_eq.trans ((Module.finrank_pi _).trans (hv i)))

theorem boundary (branch : I → G → ℕ) (fusion : G → G → G → ℕ)
    (hb : ∀ i g, D.count i g = branch i g)
    (hf : ∀ g k l, (if g * k = l then 1 else 0) = fusion g k l) :
    Electric.Boundary (h.X ζ root pos) branch fusion where
  model := Electric.model _
  branching i g := (Electric.branch_rank (h.X ζ root pos i) g).trans (hb i g)
  product g k l := (Electric.line_fusion _ g k l).trans (hf g k l)

end Valid
end MatrixData

end
end WeylLib.Cohomology.TwistedDouble
