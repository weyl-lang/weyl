import WeylLib.TwistedSubgroupAlgebra

/-! Averaging over factorizations gives a bimodule section. The inverse
multiplication phase cancels the twisted associator on either side. -/
namespace WeylLib.Cohomology.TwistedDouble.Support
open CategoryTheory MonoidalCategory Graded Twist Topo
noncomputable section
variable {G H : Type} [Group G] {ω : Twist G} [Group H] [Fintype H] [DecidableEq H]
  (S : Support ω H)

theorem split_id : S.δ ≫ S.μ = 𝟙 _ := by
  apply Center.ext
  apply Map.ext
  intro i j
  change (∑ p : H × H, (if p.1 * p.2 = i then (Fintype.card H : ℂ)⁻¹ *
    ↑((S.m p.1 p.2)⁻¹) else 0) * (if p.1 * p.2 = j then ↑(S.m p.1 p.2) else 0)) =
      if i = j then 1 else 0
  rw [Fintype.sum_prod_type]
  have e (a : H) : (∑ b : H, (if a*b = i then (Fintype.card H : ℂ)⁻¹ *
      ↑((S.m a b)⁻¹) else 0) * (if a*b = j then ↑(S.m a b) else 0)) =
      if i = j then (Fintype.card H : ℂ)⁻¹ else 0 := by
    rw [Fintype.sum_eq_single (a⁻¹*i)]
    · simp [mul_ite,mul_assoc]
    · intro b h
      rw [ite_eq_right (fun t => h ((inv_mul_eq_iff_eq_mul.mpr t.symm).symm)),zero_mul]
  simp only [e,Finset.sum_const,Finset.card_univ,nsmul_eq_mul]
  have n : (Fintype.card H : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  split <;> simp [n]

theorem split_entry (a b x y : H) :
    (S.μ ≫ S.δ).f.mat (a,b) (x,y) =
      if x*y=a*b then ↑(S.m a b) * ((Fintype.card H:ℂ)⁻¹ * ↑((S.m x y)⁻¹)) else 0 := by
  change (∑ z : H, (if a*b=z then (S.m a b:ℂ) else 0) *
    (if x*y=z then (Fintype.card H:ℂ)⁻¹ * ↑((S.m x y)⁻¹) else 0)) = _
  simp [ite_mul,mul_ite,eq_comm]

private theorem left_factor {u v w x y : ℂˣ} (h : u*v = w*(x*y)) (c : ℂ) :
    (y : ℂ) * (c * ↑(v⁻¹)) = c * ↑(x⁻¹) * (↑(w⁻¹) * (u:ℂ)) := by
  have e : y*v⁻¹ = x⁻¹*(w⁻¹*u) := by
    rw [← mul_assoc w x y] at h
    calc
      _ = (w*x)⁻¹ * (w*x*y) * v⁻¹ := by rw [inv_mul_cancel_left]
      _ = _ := by rw [← h,mul_assoc _ (u*v),mul_inv_cancel_right,mul_inv_rev,mul_assoc]
  rw [mul_left_comm (y:ℂ),mul_assoc c,← Units.val_mul,e,Units.val_mul,Units.val_mul]

private theorem right_factor {u v w x y : ℂˣ} (h : u*v = w*(x*y)) (c : ℂ) :
    (v:ℂ) * (c * ↑(y⁻¹)) = c * ↑(u⁻¹) * ((w:ℂ) * (x:ℂ)) := by
  have e : v*y⁻¹ = u⁻¹*(w*x) := by
    calc
      _ = u⁻¹ * (u*v) * y⁻¹ := by rw [inv_mul_cancel_left]
      _ = _ := by rw [h,← mul_assoc w x y,mul_assoc _ (w*x*y),mul_inv_cancel_right]
  rw [mul_left_comm (v:ℂ),mul_assoc c,← Units.val_mul,e,Units.val_mul,Units.val_mul]

theorem linear_left :
    S.μ ≫ S.δ = (S.bulk ◁ S.δ) ≫
      (α_ S.bulk S.bulk S.bulk).inv ≫ (S.μ ▷ S.bulk) := by
  apply Center.ext
  apply Map.ext
  rintro ⟨a,b⟩ ⟨x,y⟩
  have t := (actInv _ _ _).comp (S.actProduct.tensor (actId S.bulk.1))
  erw [S.split_entry, Center.comp_f,Center.comp_f,Center.associator_inv_f,Center.whiskerRight_f]
  change _ = (∑ p : H × H × H, ((if a=p.1 then (1:ℂ) else 0) *
    (if p.2.1*p.2.2=b then (Fintype.card H:ℂ)⁻¹ * ↑((S.m p.2.1 p.2.2)⁻¹) else 0)) * _)
  rw [Fintype.sum_eq_single (a,a⁻¹*x,y)]
  · erw [t _ _]
    change _ = ((if a=a then (1:ℂ) else 0) *
      (if (a⁻¹*x)*y=b then (Fintype.card H:ℂ)⁻¹ * ↑((S.m (a⁻¹*x) y)⁻¹) else 0)) *
      (if (a*(a⁻¹*x),y)=(x,y) then (↑((ω.phase (S.a a).g (S.a (a⁻¹*x)).g (S.a y).g)⁻¹):ℂ) *
       ((S.m a (a⁻¹*x):ℂ)*1) else 0)
    by_cases e : x*y = a*b
    · have h := S.assoc a (a⁻¹*x) y
      simp only [mul_inv_cancel_left,mul_assoc,e,inv_mul_cancel_left] at h
      simp only [mul_inv_cancel_left,mul_assoc,e,inv_mul_cancel_left,ite_true,one_mul,mul_one]
      simpa only [mul_assoc] using left_factor h (Fintype.card H : ℂ)⁻¹
    · simp [mul_assoc,inv_mul_eq_iff_eq_mul,e]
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
    S.μ ≫ S.δ = (S.δ ▷ S.bulk) ≫
      (α_ S.bulk S.bulk S.bulk).hom ≫ (S.bulk ◁ S.μ) := by
  apply Center.ext
  apply Map.ext
  rintro ⟨a,b⟩ ⟨x,y⟩
  have t := (actAssoc _ _ _).comp ((actId S.bulk.1).tensor S.actProduct)
  erw [S.split_entry, Center.comp_f,Center.comp_f,Center.associator_hom_f,Center.whiskerLeft_f]
  change _ = (∑ p : (H × H) × H, ((if p.1.1*p.1.2=a then
    (Fintype.card H:ℂ)⁻¹ * ↑((S.m p.1.1 p.1.2)⁻¹) else 0) *
    (if b=p.2 then (1:ℂ) else 0)) * _)
  rw [Fintype.sum_eq_single ((x,y/b),b)]
  · erw [t _ _]
    change _ = ((if x*(y/b)=a then (Fintype.card H:ℂ)⁻¹ * ↑((S.m x (y/b))⁻¹) else 0) *
      (if b=b then (1:ℂ) else 0)) * (if (x,y/b*b)=(x,y) then
        (ω.phase (S.a x).g (S.a (y/b)).g (S.a b).g : ℂ) * (1*(S.m (y/b) b:ℂ)) else 0)
    by_cases e : x*y = a*b
    · have h := S.assoc x (y/b) b
      simp only [← mul_div_assoc,e,mul_div_cancel_right,div_mul_cancel] at h
      simp only [← mul_div_assoc,e,mul_div_cancel_right,div_mul_cancel,ite_true,one_mul,mul_one]
      exact right_factor h (Fintype.card H : ℂ)⁻¹
    · simp [← mul_div_assoc,div_eq_iff_eq_mul,e]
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
end WeylLib.Cohomology.TwistedDouble.Support
