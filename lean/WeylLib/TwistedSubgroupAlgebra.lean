import WeylLib.TwistedSubgroupEigen

/-! A subgroup of invertible central objects with a braided trivialization
of the restricted associator. The algebra lives in the twisted center,
including its separability section and both bimodule identities. -/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Twist Topo
noncomputable section

variable {G H : Type} [Group G] {ω : Twist G} [Group H]

structure Support (ω : Twist G) (H : Type) [Group H] where
  a : H → Charge ω
  unit : (a 1).g = 1
  trivial : ∀ x, (a 1).χ x = 1
  product : ∀ i j, (a i).g * (a j).g = (a (i*j)).g
  character : ∀ i j x, gamma ω (a i).g (a j).g x * ((a i).χ x * (a j).χ x) =
    (a (i*j)).χ x
  comm : ∀ i j : H, i*j = j*i
  m : H → H → ℂˣ
  left : ∀ i, m 1 i = 1
  right : ∀ i, m i 1 = 1
  assoc : ∀ i j k, m i j * m (i*j) k =
    ω.phase (a i).g (a j).g (a k).g * (m j k * m i (j*k))
  braid : ∀ i j, (a i).χ (a j).g * m j i = m i j

namespace Support
variable [Fintype H] [DecidableEq H] (S : Support ω H)

abbrev basis : Monomial ω where
  V := { I := H, deg := fun i => (S.a i).g }
  move i _ := i
  c i := (S.a i).χ
  one _ := rfl
  mul _ _ _ := rfl
  shift i x := ((S.a i).conj x).symm
  projective i := (S.a i).projective

abbrev bulk : TwistedDouble ω :=
  ⟨S.basis.V,S.basis.exchange,S.basis.monoidal,S.basis.natural⟩

def eig : Eigenbasis S.bulk where
  χ i := (S.a i).χ
  diagonal x i j := S.basis.act_eq x i j

def η [Fintype G] [DecidableEq G] : 𝟙_ (TwistedDouble ω) ⟶ S.bulk :=
  (Eigenbasis.unit ω).hom S.eig (fun _ (j : H) => if (1:H) = j then 1 else 0)
    (by intro i j nz
        split at nz
        · next e => subst j; exact S.unit.symm
        · contradiction)
    (by intro i j nz
        split at nz
        · next e => subst j; exact funext fun x => (S.trivial x).symm
        · contradiction)

def μ : S.bulk ⊗ S.bulk ⟶ S.bulk :=
  (S.eig.tensor S.eig).hom S.eig
    (fun (p : H × H) (j : H) => if p.1 * p.2 = j then ↑(S.m p.1 p.2) else 0)
    (by intro p j nz
        split at nz
        · next e => subst j; exact S.product _ _
        · contradiction)
    (by intro p j nz
        split at nz
        · next e => subst j; exact funext (S.character _ _)
        · contradiction)

def δ : S.bulk ⟶ S.bulk ⊗ S.bulk :=
  S.eig.hom (S.eig.tensor S.eig)
    (fun (j : H) (p : H × H) => if p.1 * p.2 = j then (Fintype.card H : ℂ)⁻¹ * ↑((S.m p.1 p.2)⁻¹) else 0)
    (by intro j p nz
        split at nz
        · next e => subst j; exact (S.product _ _).symm
        · contradiction)
    (by intro j p nz
        split at nz
        · next e => subst j; exact (funext (S.character _ _)).symm
        · contradiction)

theorem actProduct : Acts S.μ.f (fun p : H × H => p.1 * p.2)
    (fun p => ↑(S.m p.1 p.2)) := fun _ _ => rfl

variable [Fintype G] [DecidableEq G]

theorem actUnit : Acts S.η.f (fun _ => (1:H)) (fun _ => 1) := fun _ _ => rfl

instance mon : MonObj S.bulk where
  one := S.η
  mul := S.μ
  one_mul := by
    have h := (S.actUnit.tensor (actId S.bulk.1)).comp S.actProduct
    apply Center.ext
    apply Map.ext
    rintro ⟨_,i⟩ j
    erw [Center.comp_f,Center.whiskerRight_f,h _ _]
    change (if (1:H) * i = j then (1:ℂ)*1*↑(S.m 1 i) else 0) = if i = j then 1 else 0
    simp [S.left]
  mul_one := by
    have h := ((actId S.bulk.1).tensor S.actUnit).comp S.actProduct
    apply Center.ext
    apply Map.ext
    rintro ⟨i,_⟩ j
    erw [Center.comp_f,Center.whiskerLeft_f,h _ _]
    change (if (i:H) * 1 = j then (1:ℂ)*1*↑(S.m i 1) else 0) = if i = j then 1 else 0
    simp [S.right]
  mul_assoc := by
    have l := (S.actProduct.tensor (actId S.bulk.1)).comp S.actProduct
    have r := (actAssoc _ _ _).comp (((actId S.bulk.1).tensor S.actProduct).comp S.actProduct)
    apply Center.ext
    apply Map.ext
    rintro ⟨⟨i,j⟩,k⟩ z
    erw [Center.comp_f, Center.whiskerRight_f, l _ _, Center.comp_f, Center.comp_f,
      Center.associator_hom_f, Center.whiskerLeft_f, r _ _]
    change (if (i:H) * j * k = z then (S.m i j:ℂ)*1*↑(S.m (i*j) k) else 0) =
      if i * (j*k) = z then (ω.phase (S.a i).g (S.a j).g (S.a k).g : ℂ) *
        ((1:ℂ)*↑(S.m j k)*↑(S.m i (j*k))) else 0
    simp only [mul_one,one_mul,← Units.val_mul,S.assoc,mul_assoc]

instance commutative : IsCommMonObj S.bulk where
  mul_comm := by
    have h := (S.basis.actExchange S.bulk.1).comp S.actProduct
    apply Center.ext
    apply Map.ext
    rintro ⟨i,j⟩ z
    erw [Center.comp_f,h _ _,S.actProduct _ _]
    change (if (j:H) * i = z then ((S.a i).χ (S.a j).g:ℂ) * ↑(S.m j i) else 0) =
      if i*j = z then ↑(S.m i j) else 0
    rw [S.comm j i,← Units.val_mul,S.braid]

end Support
end
end WeylLib.Cohomology.TwistedDouble
