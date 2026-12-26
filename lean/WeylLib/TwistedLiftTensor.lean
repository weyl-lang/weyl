import WeylLib.TwistedLift

/-! A comparison of the two charge realizations. Coherence on arbitrary
graded spaces follows by matrix composition from the checked coefficients. -/
namespace WeylLib.Cohomology.TwistedDouble.Plane
open CategoryTheory MonoidalCategory Graded Topo
noncomputable section
variable {G A : Type} [Group G] [Group A] {ω : Twist G} {S : Plane ω A}

namespace Lift
variable (L : S.Lift)

def tensorIso (X Y : Vec S) : L.obj X ⊗ L.obj Y ≅ L.obj (X ⊗ Y) :=
  diagonalIso ((L.eig X).tensor (L.eig Y)) (L.eig (X ⊗ Y)) (Equiv.refl (X.I × Y.I))
    (fun _ => (S.product _ _).trans (congrArg (fun a => (S.c a).g) (map_mul L.p _ _).symm))
    (fun _ => funext fun t => (S.tensor _ _ t).trans
      (congrArg (fun a => (S.c a).χ t) (map_mul L.p _ _).symm))
    (fun i => L.J (X.deg i.1) (Y.deg i.2))

theorem actMu (X Y : Vec S) : Acts (L.tensorIso X Y).hom.f
    (fun i => (i.1,i.2)) (fun i => ↑(L.J (X.deg i.1) (Y.deg i.2))) :=
  fun _ _ => rfl

theorem actMap {X Y : Vec S} {f : X ⟶ Y} {e : X.I → Y.I} {c : X.I → ℂ}
    (h : Acts f e c) : Acts (L.functor.map f).f e c := h

theorem natural {X Y Z W : Vec S} (f : X ⟶ Y) (g : Z ⟶ W) :
    (L.functor.map f ⊗ₘ L.functor.map g) ≫ (L.tensorIso Y W).hom =
      (L.tensorIso X Z).hom ≫ L.functor.map (f ⊗ₘ g) := by
  apply Center.ext
  apply Map.ext
  rintro ⟨x,z⟩ ⟨y,w⟩
  erw [Center.comp_f,Center.comp_f]
  unfold tensorIso diagonalIso
  erw [comp_perm,perm_comp]
  · change f.mat x y * g.mat z w * ↑(L.J (Y.deg y) (W.deg w)) =
      ↑(L.J (X.deg x) (Z.deg z)) * (f.mat x y * g.mat z w)
    by_cases hf : f.mat x y = 0
    · simp [hf]
    by_cases hg : g.mat z w = 0
    · simp [hg]
    rw [f.preserves _ _ hf, g.preserves _ _ hg, mul_comm]
  all_goals exact fun _ => (S.product _ _).trans (congrArg (fun a => (S.c a).g) (map_mul L.p _ _).symm)

variable [Fintype G] [DecidableEq G]
def epsilon : 𝟙_ (TwistedDouble ω) ≅ L.obj (𝟙_ (Vec S)) :=
  diagonalIso (Eigenbasis.unit ω) (L.eig _) (Equiv.refl Unit)
    (fun _ => show 1 = (S.c (L.p 1)).g by rw [map_one,S.unit])
    (fun _ => funext fun t => show 1 = (S.c (L.p 1)).χ t by rw [map_one,S.counit])
    (fun _ => 1)

def monoidal : L.functor.CoreMonoidal where
  εIso := L.epsilon
  μIso := L.tensorIso
  μIso_hom_natural_left f X := L.natural f (𝟙 X)
  μIso_hom_natural_right X f := L.natural (𝟙 X) f
  associativity X Y Z := by
    have l := ((L.actMu X Y).tensor (actId (L.obj Z).1)).comp
      ((L.actMu (X ⊗ Y) Z).comp (L.actMap (actAssoc X Y Z)))
    have r := (actAssoc (L.obj X).1 (L.obj Y).1 (L.obj Z).1).comp
      (((actId (L.obj X).1).tensor (L.actMu Y Z)).comp (L.actMu X (Y ⊗ Z)))
    apply Center.ext
    apply Map.ext
    rintro ⟨⟨x,y⟩,z⟩ w
    erw [l _ _,r _ _]
    congr 1
    let a := X.deg x
    let b := Y.deg y
    let c := Z.deg z
    change ((L.J a b:ℂ) * 1) * ((L.J (a*b) c:ℂ) * ↑(S.twist.phase a b c)) =
      ↑(S.twist.phase (L.p a) (L.p b) (L.p c)) * ((1 * ↑(L.J b c)) * ↑(L.J a (b*c)))
    simp only [one_mul,mul_one,← Units.val_mul,← mul_assoc]
    exact congrArg Units.val (by simpa only [mul_assoc] using L.pentagon a b c)
  left_unitality X := by
    have a : Acts L.epsilon.hom.f id (fun _ => 1) := fun _ _ => rfl
    have b : Acts (λ_ X).hom (fun i : Unit × X.I => i.2) (fun _ => 1) := fun _ _ => rfl
    have r := (a.tensor (actId (L.obj X).1)).comp
      ((L.actMu _ _).comp (L.actMap b))
    apply Center.ext
    apply Map.ext
    rintro ⟨_,x⟩ y
    erw [r _ _]
    change (if x = y then (1:ℂ) else 0) = if x = y then (1:ℂ) * 1 * ((L.J 1 (X.deg x):ℂ) * 1) else 0
    simp [L.left]
  right_unitality X := by
    have a : Acts L.epsilon.hom.f id (fun _ => 1) := fun _ _ => rfl
    have b : Acts (ρ_ X).hom (fun i : X.I × Unit => i.1) (fun _ => 1) := fun _ _ => rfl
    have r := ((actId (L.obj X).1).tensor a).comp
      ((L.actMu _ _).comp (L.actMap b))
    apply Center.ext
    apply Map.ext
    rintro ⟨x,_⟩ y
    erw [r _ _]
    change (if x = y then (1:ℂ) else 0) = if x = y then (1:ℂ) * 1 * ((L.J (X.deg x) 1:ℂ) * 1) else 0
    simp [L.right]

instance : L.functor.Monoidal := L.monoidal.toMonoidal

def swap (S : Plane ω A) (X Y : Vec S) : X ⊗ Y ≅ Y ⊗ X :=
  permIso (Equiv.prodComm X.I Y.I) (fun _ => S.comm _ _) (fun i => S.R (X.deg i.1) (Y.deg i.2))

omit [Fintype G] [DecidableEq G] in
theorem square_map (X Y : Vec S) :
    (L.tensorIso X Y).hom ≫ L.functor.map (swap S X Y).hom =
      (β_ (L.obj X) (L.obj Y)).hom ≫ (L.tensorIso Y X).hom := by
  have a : Acts (swap S X Y).hom (fun i => (i.2,i.1))
      (fun i => ↑(S.R (X.deg i.1) (Y.deg i.2))) := fun _ _ => rfl
  have b : Acts (β_ (L.obj X) (L.obj Y)).hom.f (fun i => (i.2,i.1))
      (fun i => ↑(S.R (L.p (X.deg i.1)) (L.p (Y.deg i.2)))) := fun _ _ => rfl
  have l := (L.actMu X Y).comp (L.actMap a)
  have r := b.comp (L.actMu Y X)
  apply Center.ext
  apply Map.ext
  rintro ⟨x,y⟩ j
  erw [l _ _,r _ _]
  congr 1
  exact congrArg Units.val (L.square _ _)

@[instance_reducible] def braided (S : Plane ω A) : BraidedCategory (Vec S) :=
  .ofFaithful S.standard.functor (swap S) S.standard.square_map

@[instance_reducible] def braidedFunctor : letI := braided S; L.functor.Braided := by
  letI := braided S
  exact ⟨L.square_map⟩

end Lift
end
end WeylLib.Cohomology.TwistedDouble.Plane
