import WeylLib.TwistedLiftChart
import WeylLib.TwistedSubgroup

/-! Transport twisted subgroup algebras through a braided change of charge basis.
A change of basis on each boundary line must intertwine both multiplications,
including the tensorator of the equivalence. -/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Topo RibbonCheck
noncomputable section
variable {G A H K : Type} [Group G] [Group A] [Group H] [Group K]
  {ω : Twist G} {S : Plane ω A} {B : Support ω H} {C : Support ω K}

namespace Plane
structure Sector (S : Plane ω A) (B : Support ω H) where
  label : H →* A
  actual : ∀ i, S.c (label i) = B.a i

namespace Sector
variable [Fintype H] [DecidableEq H] (U : Sector S B)

abbrev X : Graded S.twist where
  I := H
  deg := U.label

def η : 𝟙_ (Graded S.twist) ⟶ U.X where
  mat _ j := if (1:H) = j then 1 else 0
  preserves _ j nz := by
    split at nz
    · next e => subst j; exact (map_one U.label).symm
    · contradiction

def μ : U.X ⊗ U.X ⟶ U.X where
  mat p j := if p.1 * p.2 = j then ↑(B.m p.1 p.2) else 0
  preserves p j nz := by
    split at nz
    · next e => subst j; exact (map_mul U.label _ _).symm
    · contradiction

theorem actProduct : Acts U.μ (fun p : H × H => p.1 * p.2)
    (fun p => ↑(B.m p.1 p.2)) := fun _ _ => rfl
theorem actUnit : Acts U.η (fun _ => (1:H)) (fun _ => 1) := fun _ _ => rfl

instance mon : MonObj U.X where
  one := U.η
  mul := U.μ
  one_mul := by
    have h := (U.actUnit.tensor (actId U.X)).comp U.actProduct
    apply Map.ext
    rintro ⟨_,i⟩ j
    erw [h _ _]
    change (if (1:H) * i = j then (1:ℂ)*1*↑(B.m 1 i) else 0) = if i = j then 1 else 0
    simp [B.left]
  mul_one := by
    have h := ((actId U.X).tensor U.actUnit).comp U.actProduct
    apply Map.ext
    rintro ⟨i,_⟩ j
    erw [h _ _]
    change (if (i:H) * 1 = j then (1:ℂ)*1*↑(B.m i 1) else 0) = if i = j then 1 else 0
    simp [B.right]
  mul_assoc := by
    have l := (U.actProduct.tensor (actId U.X)).comp U.actProduct
    have r := (actAssoc _ _ _).comp (((actId U.X).tensor U.actProduct).comp U.actProduct)
    apply Map.ext
    rintro ⟨⟨i,j⟩,k⟩ z
    erw [l _ _,r _ _]
    change (if (i:H) * j * k = z then (B.m i j:ℂ)*1*↑(B.m (i*j) k) else 0) =
      if i * (j*k) = z then (S.twist.phase (U.label i) (U.label j) (U.label k) : ℂ) *
        ((1:ℂ)*↑(B.m j k)*↑(B.m i (j*k))) else 0
    simp only [mul_one,one_mul,← Units.val_mul,B.assoc,mul_assoc,twist,U.actual]

variable [Fintype G] [DecidableEq G] [Fintype K] [DecidableEq K]
  (L : S.Lift) (e : H ≃* K) (s : H → ℂˣ)
  (img : ∀ i, S.c (L.p (U.label i)) = C.a (e i))
  (unit : s 1 = 1)
  (mult : ∀ i j, L.J (U.label i) (U.label j) * B.m i j * s (i*j) =
    s i * s j * C.m (e i) (e j))

include img unit mult in
set_option maxHeartbeats 1000000 in
def iso : L.functor.mapMon.obj (Mon.mk U.X) ≅ Mon.mk C.bulk := by
  let f := Lift.diagonalIso (L.eig U.X) C.eig e.toEquiv
    (fun i => congrArg Charge.g (img i)) (fun i => congrArg Charge.χ (img i)) s
  have act : Acts f.hom.f (fun i => e i) (fun i => (s i : ℂ)) := fun _ _ => rfl
  refine Mon.mkIso f ?_ ?_
  · have ε : Acts L.epsilon.hom.f id (fun _ => 1) := fun _ _ => rfl
    have l := (ε.comp (L.actMap U.actUnit)).comp act
    apply Center.ext
    apply Map.ext
    intro i j
    erw [Center.comp_f,Center.comp_f,l _ _,C.actUnit _ _]
    simp only [map_one,unit,Units.val_one,mul_one]
  · have l := ((L.actMu _ _).comp (L.actMap U.actProduct)).comp act
    have r := (act.tensor act).comp C.actProduct
    apply Center.ext
    apply Map.ext
    rintro ⟨x,y⟩ z
    let i : H := x
    let j : H := y
    erw [Center.comp_f,Center.comp_f,l _ _,Center.comp_f,Center.tensorHom_f,r _ _]
    change (if e (i*j) = z then (L.J (U.label i) (U.label j):ℂ)*↑(B.m i j)*↑(s (i*j)) else 0) =
      if e i * e j = z then (s i:ℂ)*↑(s j)*↑(C.m (e i) (e j)) else 0
    simp only [map_mul,← Units.val_mul,mult]

def original : S.standard.functor.mapMon.obj (Mon.mk U.X) ≅ Mon.mk B.bulk :=
  U.iso S.standard (MulEquiv.refl H) (fun _ => 1) U.actual rfl
    (by intro i j; simp [standard])

variable [Fintype A] [DecidableEq A]
include img unit mult in
set_option maxHeartbeats 1000000 in
theorem transport : letI := L.centralBraided
    Nonempty (L.central.mapMon.obj (Mon.mk B.bulk) ≅ Mon.mk C.bulk) := by
  let := Lift.braided S
  let := L.braidedFunctor
  let E := S.standard.functor.asEquivalence
  let _ : E.functor.Braided := S.standard.braidedFunctor
  let := E.inverseMonoidal
  let := ModularCategory.braidedInverse E
  let i : E.inverse.mapMon.obj (Mon.mk B.bulk) ≅ Mon.mk U.X :=
    E.inverse.mapMon.mapIso U.original.symm ≪≫ (E.mapMon.unitIso.app _).symm
  let j := (Functor.mapMonCompIso (F := E.inverse) (G := L.functor)).app (Mon.mk B.bulk)
  exact ⟨j ≪≫ L.functor.mapMon.mapIso i ≪≫ U.iso L e s img unit mult⟩

end Sector
end Plane
end
end WeylLib.Cohomology.TwistedDouble
