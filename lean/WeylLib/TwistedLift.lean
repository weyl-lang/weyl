import WeylLib.TwistedSubgroupEigen

/-! Realize a pointed presentation of a twisted center on graded vector spaces.
A choice of tensorator compares the pulled-back associator and braiding with
the same data after permutation. -/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Limits Topo
noncomputable section
variable {G A : Type} [Group G] [Group A] {ω : Twist G}

structure Plane (ω : Twist G) (A : Type) [Group A] where
  c : A → Charge ω
  unit : (c 1).g = 1
  counit : ∀ t, (c 1).χ t = 1
  product : ∀ a b, (c a).g * (c b).g = (c (a*b)).g
  tensor : ∀ a b t, gamma ω (c a).g (c b).g t * ((c a).χ t * (c b).χ t) = (c (a*b)).χ t
  distinct : ∀ a b, (c a).g = (c b).g → (c a).χ = (c b).χ → a = b
  comm : ∀ a b : A, a*b = b*a
  cover : ∀ X : TwistedDouble ω, Simple X → ∃ a, Nonempty (X ≅ (c a).obj)

namespace Plane
variable (S : Plane ω A)

def twist : Twist A where
  phase a b c := ω.phase (S.c a).g (S.c b).g (S.c c).g
  cocycle a b c d := by
    simp only [← S.product]
    exact ω.cocycle _ _ _ _
  normalized a b := by rw [S.unit,ω.normalized]

def R (a b : A) := (S.c a).χ (S.c b).g

structure Lift where
  p : A ≃* A
  J : A → A → ℂˣ
  left : ∀ a, J 1 a = 1
  right : ∀ a, J a 1 = 1
  pentagon : ∀ a b c, J a b * J (a*b) c * S.twist.phase a b c =
    S.twist.phase (p a) (p b) (p c) * (J b c * J a (b*c))
  square : ∀ a b, J a b * S.R a b = S.R (p a) (p b) * J b a

def standard : S.Lift where
  p := MulEquiv.refl A
  J _ _ := 1
  left _ := rfl
  right _ := rfl
  pentagon _ _ _ := by simp
  square _ _ := by simp

namespace Lift
variable {S} (L : S.Lift)
abbrev Vec (S : Plane ω A) := Graded S.twist
variable (X Y : Vec S)

def basis : Monomial ω where
  V := { I := X.I, deg := fun i => (S.c (L.p (X.deg i))).g }
  move i _ := i
  c i := (S.c (L.p (X.deg i))).χ
  one _ := rfl
  mul _ _ _ := rfl
  shift _ t := ((S.c _).conj t).symm
  projective _ := (S.c _).projective

abbrev obj := (L.basis X).obj

def eig : Eigenbasis (L.obj X) where
  χ i := (S.c (L.p (X.deg i))).χ
  diagonal t i j := (L.basis X).act_eq t i j

def functor : Vec S ⥤ TwistedDouble ω where
  obj := L.obj
  map {X Y} f := (L.eig X).hom (L.eig Y) f.mat
    (fun _ _ h => congrArg (fun a => (S.c (L.p a)).g) (f.preserves _ _ h))
    (fun _ _ h => congrArg (fun a => (S.c (L.p a)).χ) (f.preserves _ _ h))
  map_id _ := rfl
  map_comp _ _ := rfl

instance : L.functor.Faithful where
  map_injective {X Y} _ _ e := Map.ext fun i j =>
    congrArg (fun f : L.obj X ⟶ L.obj Y => f.f.mat i j) e

instance : L.functor.Full where
  map_surjective {X Y} f := ⟨⟨f.f.mat,fun i j h =>
    L.p.injective (S.distinct _ _ (f.f.preserves i j h) ((L.eig X).preserves (L.eig Y) f i j h))⟩,rfl⟩

instance : L.functor.Additive where map_add := rfl
instance : L.functor.Linear ℂ where map_smul := by intros; rfl

def diagonalIso {X Y : TwistedDouble ω} (B : Eigenbasis X) (C : Eigenbasis Y)
    (e : X.1.I ≃ Y.1.I) (d : ∀ i, X.1.deg i = Y.1.deg (e i))
    (c : ∀ i, B.χ i = C.χ (e i)) (m : X.1.I → ℂˣ) : X ≅ Y :=
  @Center.isoMk _ _ _ X Y (B.hom C (permIso e d m).hom.mat
    (permIso e d m).hom.preserves (by
      intro i j h
      change (if e i = j then (m i : ℂ) else 0) ≠ 0 at h
      split at h
      · next eq => subst j; exact c i
      · contradiction)) (by exact inferInstanceAs (IsIso (permIso e d m).hom))

def onLine (a : A) : L.obj (line S.twist a) ≅ (S.c (L.p a)).obj :=
  diagonalIso (L.eig _) (Eigenbasis.charge _) (Equiv.refl Unit)
    (fun _ => rfl) (fun _ => rfl) (fun _ => 1)

variable [Fintype G] [DecidableEq G] [Fintype A] [DecidableEq A]
instance : L.functor.EssSurj where
  mem_essImage T := by
    let D := (labelsExist ω).some
    obtain ⟨n,f,⟨e⟩⟩ := (dimension _).decomposition D T
    choose a ha using fun i : Fin n => S.cover (D.obj (f i)) (D.simple _)
    let U := fun i => line S.twist (L.p.symm (a i))
    refine ⟨⨁ U,⟨L.functor.mapBiproduct U ≪≫ biproduct.mapIso (fun i => ?_) ≪≫ e.symm⟩⟩
    exact L.onLine _ ≪≫ (by rw [L.p.apply_symm_apply]; exact (ha i).some.symm)

instance : L.functor.IsEquivalence where
end Lift
end Plane
end
end WeylLib.Cohomology.TwistedDouble
