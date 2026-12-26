import WeylLib.TwistedSubgroup

/-! Identify the subgroup algebra of pure electric charges with the regular
function algebra, including the unit and pointwise multiplication. -/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Twist Topo RibbonCheck
noncomputable section
variable {G H I : Type} [Group G] [Group H] [Fintype G] [DecidableEq G]
  [Fintype H] [DecidableEq H] {ω : Twist G}

namespace Support
variable (B : Support ω H) (flux : ∀ i, (B.a i).g = 1)

omit [Fintype G] [DecidableEq G] [Fintype H] [DecidableEq H] in
include flux in
private theorem character_mul (i : H) (x y : G) :
    (B.a i).χ (x*y) = (B.a i).χ x * (B.a i).χ y := by
  rw [(B.a i).projective,flux,theta_unit,one_mul]

def fourier : B.bulk ⟶ Electric.bulk ω where
  f := { mat := fun (i : H) (p : Unit × G) => ↑(((B.a i).χ p.2)⁻¹)
         preserves := fun i p _ => (flux i).trans (Electric.neutral p.2).symm }
  comm := (commute _ _ _).mpr (by
    intro x
    ext i ⟨⟨⟩,b⟩
    change (∑ p : Unit × G, (↑(((B.a i).χ p.2)⁻¹):ℂ) * act (Electric.bulk ω) x p ((),b)) =
      ∑ j : H, act B.bulk x i j * ↑(((B.a j).χ b)⁻¹)
    erw [Fintype.sum_eq_single ((),b*x⁻¹),Electric.shift,Fintype.sum_eq_single i,B.eig.diagonal]
    · have h := B.character_mul flux i (b*x⁻¹) x
      rw [inv_mul_cancel_right] at h
      simp only [inv_mul_cancel_right,ite_true,mul_one,← Units.val_mul]
      change ↑(((B.a i).χ (b*x⁻¹))⁻¹) = (↑((B.a i).χ x * ((B.a i).χ b)⁻¹) : ℂ)
      rw [h,mul_inv_rev,← mul_assoc,mul_inv_cancel,one_mul]
    · intro j ne
      erw [B.eig.diagonal,ite_eq_right (Ne.symm ne),zero_mul]
    · rintro ⟨⟨⟩,a⟩ ne
      erw [Electric.shift,ite_eq_right (fun e => ne (by rw [← e, mul_inv_cancel_right])),mul_zero])

def inverse : Electric.bulk ω ⟶ B.bulk where
  f := { mat := fun (p : Unit × G) (i : H) => (Fintype.card G : ℂ)⁻¹ * ↑((B.a i).χ p.2)
         preserves := fun p i _ => (Electric.neutral p.2).trans (flux i).symm }
  comm := (commute _ _ _).mpr (by
    intro x
    ext ⟨⟨⟩,a⟩ i
    change (∑ j : H, (Fintype.card G : ℂ)⁻¹ * ↑((B.a j).χ a) * act B.bulk x j i) =
      ∑ p : Unit × G, act (Electric.bulk ω) x ((),a) p *
        ((Fintype.card G : ℂ)⁻¹ * ↑((B.a i).χ p.2))
    erw [Fintype.sum_eq_single i,B.eig.diagonal,Fintype.sum_eq_single ((),a*x),Electric.shift]
    · simp only [ite_true,one_mul,B.character_mul flux,Units.val_mul,mul_assoc]
      rfl
    · rintro ⟨⟨⟩,b⟩ ne
      erw [Electric.shift,ite_eq_right (fun e => ne (by rw [e])),zero_mul]
    · intro j ne
      erw [B.eig.diagonal,ite_eq_right ne,mul_zero])

variable (inj : Function.Injective (fun i => (B.a i).χ))
  (card : Fintype.card H = Fintype.card G) (trivial : ∀ i j, B.m i j = 1)

include inj in
theorem fourier_inverse : B.fourier flux ≫ B.inverse flux = 𝟙 B.bulk := by
  apply Center.ext
  apply Map.ext
  intro i j
  by_cases e : i = j
  · subst j
    change (∑ p : Unit × G, (↑(((B.a i).χ p.2)⁻¹) : ℂ) *
      ((Fintype.card G : ℂ)⁻¹ * ↑((B.a i).χ p.2))) = (1 : Matrix H H ℂ) i i
    simp only [mul_left_comm _ ((Fintype.card G : ℂ)⁻¹),← Units.val_mul,inv_mul_cancel,
      Units.val_one,mul_one,Finset.sum_const,Finset.card_univ,Fintype.card_prod,
      Fintype.card_unique,one_mul,nsmul_eq_mul,Matrix.one_apply_eq]
    exact mul_inv_cancel₀ (Nat.cast_ne_zero.mpr Fintype.card_ne_zero)
  · refine Eq.trans ?_ (show (1 : Matrix H H ℂ) i j = 0 by exact Matrix.one_apply_ne e).symm
    exact Classical.byContradiction fun ne => e (inj (B.eig.preserves B.eig _ i j ne))

include inj card trivial in
def electricIso : Mon.mk B.bulk ≅ (Electric.algebra ω).toMon := by
  have r : B.inverse flux ≫ B.fourier flux = 𝟙 (Electric.bulk ω) := by
    apply Center.ext
    apply Map.ext
    have l : (B.fourier flux).f.mat * (B.inverse flux).f.mat = 1 :=
      congrArg (fun f : B.bulk ⟶ B.bulk => f.f.mat) (B.fourier_inverse flux inj)
    have h : Fintype.card B.bulk.1.I = Fintype.card (Electric.bulk ω).1.I := by
      change Fintype.card H = Fintype.card (Unit × G)
      simp [card]
    exact congrFun₂ ((Matrix.mul_eq_one_comm_of_equiv (Fintype.card_eq.mp h).some).mp l)
  let f : B.bulk ≅ Electric.bulk ω := ⟨B.fourier flux,B.inverse flux,B.fourier_inverse flux inj,r⟩
  refine Mon.mkIso f ?_ ?_
  · apply Center.ext
    apply Map.ext
    intro i p
    erw [Center.comp_f,Electric.before B.actUnit]
    change (1:ℂ) * ↑(((B.a 1).χ p.2)⁻¹) = 1
    simp [B.trivial]
  · apply Center.ext
    apply Map.ext
    rintro ⟨i,j⟩ ⟨⟨⟩,x⟩
    erw [Center.comp_f,Electric.before B.actProduct]
    change (B.m i j : ℂ) * ↑(((B.a (i*j)).χ x)⁻¹) =
      ∑ p : (Unit × G) × (Unit × G),
        (↑(((B.a i).χ p.1.2)⁻¹) * ↑(((B.a j).χ p.2.2)⁻¹)) *
          if p.1.2 = p.2.2 ∧ p.2 = ((),x) then (1:ℂ) else 0
    rw [Fintype.sum_eq_single (((),x),((),x))]
    · simp only [trivial,Units.val_one,one_mul,← B.character,flux,gamma_unit,ite_true,
        and_self,mul_one,← Units.val_mul,mul_inv]
    · rintro ⟨⟨⟨⟩,a⟩,p⟩ ne
      rw [ite_eq_right (by rintro ⟨h,rfl⟩; exact ne (by simp_all)),mul_zero]

end Support

namespace PointedData.SubgroupData.Valid
variable {n : ℕ} {z : ℂˣ} {phi : Value} {D : PointedData G I} {T : SubgroupData I H}
  (t : T.Valid D n) (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n)

def electricIso (flux : ∀ i, D.flux (T.label i) = 1) (inj : Function.Injective T.label)
    (card : Fintype.card H = Fintype.card G) (trivial : ∀ i j, T.m i j = 0) :
    Mon.mk (t.support h ζ).bulk ≅ (Electric.algebra (h.twist ζ)).toMon :=
  (t.support h ζ).electricIso flux
    (fun i j eq => inj ((same_label h ζ _ _).mp ⟨(flux i).trans (flux j).symm,eq⟩))
    card (by intro i j; change z ^ T.m i j = 1; rw [trivial,pow_zero])

end PointedData.SubgroupData.Valid
end
end WeylLib.Cohomology.TwistedDouble
