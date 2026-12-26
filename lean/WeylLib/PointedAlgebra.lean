import WeylLib.PointedLift

namespace WeylLib.Pointed.GroupAlgebra
open CategoryTheory MonoidalCategory Cohomology Cohomology.Graded
noncomputable section

variable {A : Type} [CommGroup A] (H : Subgroup A) [Fintype H] [DecidableEq H]

abbrev carrier : Vec A where
  I := H
  deg := Subtype.val

def unit : 𝟙_ (Vec A) ⟶ carrier H where
  mat _ (h : H) := if 1 = h then 1 else 0
  preserves _ h n := by
    split at n
    · next e => exact congrArg Subtype.val e
    · contradiction

def product : carrier H ⊗ carrier H ⟶ carrier H where
  mat (p : H × H) (z : H) := if p.1*p.2 = z then 1 else 0
  preserves p z n := by
    split at n
    · next e => exact congrArg Subtype.val e
    · contradiction

theorem actUnit : Acts (unit H) (fun _ => (1:H)) (fun _ => 1) := fun _ _ => rfl
theorem actProduct : Acts (product H) (fun i : H × H => i.1 * i.2) (fun _ => 1) :=
  fun _ _ => rfl

instance algebra : MonObj (carrier H) where
  one := unit H
  mul := product H
  one_mul := by
    have h := ((actUnit H).tensor (actId (carrier H))).comp (actProduct H)
    apply Map.ext
    rintro ⟨_,i⟩ j
    erw [h _ _]
    change (if (1:H) * i = j then (1:ℂ)*1*1 else 0) = if i = j then 1 else 0
    simp
  mul_one := by
    have h := ((actId (carrier H)).tensor (actUnit H)).comp (actProduct H)
    apply Map.ext
    rintro ⟨i,_⟩ j
    erw [h _ _]
    change (if (i:H) * 1 = j then (1:ℂ)*1*1 else 0) = if i = j then 1 else 0
    simp
  mul_assoc := by
    have l := ((actProduct H).tensor (actId (carrier H))).comp (actProduct H)
    have r := (actAssoc _ _ _).comp (((actId (carrier H)).tensor (actProduct H)).comp (actProduct H))
    apply Map.ext
    rintro ⟨⟨i,j⟩,k⟩ z
    erw [l _ _,r _ _]
    change (if (i:H) * j * k = z then (1:ℂ)*1*1 else 0) =
      if i * (j*k) = z then 1*(1*1*1) else 0
    simp [mul_assoc]

theorem commutative (R : Pairing A) (iso : ∀ h k : H, R.r h k = 1) :
    (R.swap (carrier H) (carrier H)).hom ≫ product H = product H := by
  have h := (R.actSwap _ _).comp (actProduct H)
  apply Map.ext
  rintro ⟨x,y⟩ z
  erw [h _ _,actProduct _ _ _]
  change (if (y:H) * x = z then (R.r x y:ℂ) * 1 else 0) =
    if x*y = z then 1 else 0
  rw [iso,mul_comm]
  simp

/-- The averaging section supported on all factorizations of a degree. -/
def splitMul : carrier H ⟶ carrier H ⊗ carrier H where
  mat (z : H) (p : H × H) := if p.1 * p.2 = z then (Fintype.card H : ℂ)⁻¹ else 0
  preserves z p n := by
    split at n
    · next e => exact (congrArg Subtype.val e).symm
    · contradiction

theorem split_id : splitMul H ≫ product H = 𝟙 _ := by
  apply Map.ext
  intro i j
  change (∑ p : H × H, (if p.1 * p.2 = i then (Fintype.card H : ℂ)⁻¹ else 0) *
    (if p.1 * p.2 = j then 1 else 0)) = if i = j then 1 else 0
  rw [Fintype.sum_prod_type]
  have e (a : H) : (∑ b : H, (if a*b = i then (Fintype.card H : ℂ)⁻¹ else 0) *
    (if a*b = j then 1 else 0)) = if i = j then (Fintype.card H : ℂ)⁻¹ else 0 := by
    rw [Fintype.sum_eq_single (a⁻¹*i)]
    · simp [mul_ite]
    · intro b h
      rw [ite_eq_right (fun t => h ((inv_mul_eq_iff_eq_mul.mpr t.symm).symm)),zero_mul]
  change (∑ a : H, ∑ b : H, (if a*b = i then (Fintype.card H : ℂ)⁻¹ else 0) *
    (if a*b = j then 1 else 0)) = _
  simp only [e,Finset.sum_const,Finset.card_univ,nsmul_eq_mul]
  have n : (Fintype.card H : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  split <;> simp [n]

theorem split_entry (a b x y : H) :
    (product H ≫ splitMul H).mat (a,b) (x,y) =
      if x*y=a*b then (Fintype.card H:ℂ)⁻¹ else 0 := by
  change (∑ z : H, (if a*b=z then (1:ℂ) else 0) *
    (if x*y=z then (Fintype.card H:ℂ)⁻¹ else 0)) = _
  simp [ite_mul,eq_comm]

theorem linear_left :
    product H ≫ splitMul H = (carrier H ◁ splitMul H) ≫
      (α_ (carrier H) (carrier H) (carrier H)).inv ≫ (product H ▷ carrier H) := by
  apply Map.ext
  rintro ⟨a,b⟩ ⟨x,y⟩
  have t := (Pairing.actInv _ _ _).comp ((actProduct H).tensor (actId (carrier H)))
  erw [split_entry]
  change _ = (∑ p : H × H × H, ((if a=p.1 then (1:ℂ) else 0) *
    (if p.2.1*p.2.2=b then (Fintype.card H:ℂ)⁻¹ else 0)) * _)
  rw [Fintype.sum_eq_single (a,a⁻¹*x,y)]
  · erw [t _ _]
    change _ = ((if a=a then (1:ℂ) else 0) *
      (if (a⁻¹*x)*y=b then (Fintype.card H:ℂ)⁻¹ else 0)) *
      (if (a*(a⁻¹*x),y)=(x,y) then 1*(1*1) else 0)
    simp [mul_assoc,inv_mul_eq_iff_eq_mul]
  · rintro ⟨u,i,j⟩ ne
    erw [t _ _]
    by_cases h : a = u
    · subst u
      have bad : (a*i,j) ≠ (x,y) := by
        rintro e
        obtain ⟨e₁,e₂⟩ := Prod.mk.inj e
        exact ne (by rw [e₂,← e₁,inv_mul_cancel_left])
      erw [ite_eq_right bad,mul_zero]
    · rw [ite_eq_right h,zero_mul,zero_mul]

theorem linear_right :
    product H ≫ splitMul H = (splitMul H ▷ carrier H) ≫
      (α_ (carrier H) (carrier H) (carrier H)).hom ≫ (carrier H ◁ product H) := by
  apply Map.ext
  rintro ⟨a,b⟩ ⟨x,y⟩
  have t := (actAssoc _ _ _).comp ((actId (carrier H)).tensor (actProduct H))
  erw [split_entry]
  change _ = (∑ p : (H × H) × H, ((if p.1.1*p.1.2=a then (Fintype.card H:ℂ)⁻¹ else 0) *
    (if b=p.2 then (1:ℂ) else 0)) * _)
  rw [Fintype.sum_eq_single ((x,y/b),b)]
  · erw [t _ _]
    change _ = ((if x*(y/b)=a then (Fintype.card H:ℂ)⁻¹ else 0) *
      (if b=b then (1:ℂ) else 0)) * (if (x,y/b*b)=(x,y) then 1*(1*1) else 0)
    simp [← mul_div_assoc,div_eq_iff_eq_mul]
  · rintro ⟨⟨i,j⟩,u⟩ ne
    erw [t _ _]
    by_cases h : b = u
    · subst u
      have bad : (i,j*b) ≠ (x,y) := by
        rintro e
        obtain ⟨e₁,e₂⟩ := Prod.mk.inj e
        exact ne (by rw [e₁,← e₂,mul_div_cancel_right])
      erw [ite_eq_right bad,mul_zero]
    · rw [ite_eq_right h,mul_zero,zero_mul]

end
end WeylLib.Pointed.GroupAlgebra
