import WeylLib.PointedCore

namespace WeylLib.Pointed
open CategoryTheory MonoidalCategory Cohomology Cohomology.Graded
noncomputable section

variable {A : Type} [CommGroup A] {R : Pairing A}

/-- A group automorphism with a normalized tensorator and braided square. -/
structure Lift (R : Pairing A) where
  p : A ≃* A
  j : A → A → ℂˣ
  unital : ∀ a, j 1 a = 1 ∧ j a 1 = 1
  pentagon : ∀ a b c, j a b * j (a*b) c = j b c * j a (b*c)
  square : ∀ a b, j a b * R.r a b = R.r (p a) (p b) * j b a

namespace Lift

variable (L : Lift R)

def obj (X : Vec A) : Vec A where
  I := X.I
  deg i := L.p (X.deg i)

def regrade : Vec A ⥤ Vec A where
  obj := L.obj
  map f := ⟨f.mat,fun i j h => congrArg L.p (f.preserves i j h)⟩
  map_id _ := rfl
  map_comp _ _ := rfl

instance : L.regrade.IsEquivalence where
  faithful := ⟨by
    intro X Y f g h
    exact Map.ext fun i j => congrArg (fun u : L.obj X ⟶ L.obj Y => u.mat i j) h⟩
  full := ⟨fun f => ⟨⟨f.mat,fun i j h => L.p.injective (f.preserves i j h)⟩, rfl⟩⟩
  essSurj := ⟨fun X => by
    let Y : Vec A := ⟨X.I,fun i => L.p.symm (X.deg i)⟩
    exact ⟨Y,⟨permIso (Equiv.refl X.I) (fun i => L.p.apply_symm_apply (X.deg i))
      (fun _ => 1)⟩⟩⟩

theorem on_line (a : A) : L.regrade.obj (line a) = line (L.p a) := rfl

def mu (X Y : Vec A) : L.obj X ⊗ L.obj Y ≅ L.obj (X ⊗ Y) :=
  permIso (Equiv.refl (X.I × Y.I)) (fun i => (map_mul L.p (X.deg i.1) (Y.deg i.2)).symm)
    (fun i => L.j (X.deg i.1) (Y.deg i.2))

def epsilon : 𝟙_ (Vec A) ≅ L.obj (𝟙_ (Vec A)) :=
  permIso (Equiv.refl Unit) (fun _ => (map_one L.p).symm) (fun _ => 1)

theorem actMu (X Y : Vec A) : Acts (L.mu X Y).hom
    (fun i => (i.1,i.2)) (fun i => ↑(L.j (X.deg i.1) (Y.deg i.2))) :=
  fun _ _ => rfl

theorem actMap {X Y : Vec A} {f : X ⟶ Y} {e : X.I → Y.I} {c : X.I → ℂ}
    (h : Acts f e c) : Acts (L.regrade.map f) e c := h

theorem natural {X Y Z W : Vec A} (f : X ⟶ Y) (g : Z ⟶ W) :
    (L.regrade.map f ⊗ₘ L.regrade.map g) ≫ (L.mu Y W).hom =
      (L.mu X Z).hom ≫ L.regrade.map (f ⊗ₘ g) := by
  apply Map.ext
  rintro ⟨x,z⟩ ⟨y,w⟩
  unfold mu
  erw [comp_perm,perm_comp]
  · change f.mat x y * g.mat z w * ↑(L.j (Y.deg y) (W.deg w)) =
      ↑(L.j (X.deg x) (Z.deg z)) * (f.mat x y * g.mat z w)
    by_cases hf : f.mat x y = 0
    · simp [hf]
    by_cases hg : g.mat z w = 0
    · simp [hg]
    rw [f.preserves _ _ hf, g.preserves _ _ hg, mul_comm]
  all_goals exact fun _ => (map_mul _ _ _).symm

def monoidal : L.regrade.CoreMonoidal where
  εIso := L.epsilon
  μIso := L.mu
  μIso_hom_natural_left f X := L.natural f (𝟙 X)
  μIso_hom_natural_right X f := L.natural (𝟙 X) f
  associativity X Y Z := by
    have l := ((L.actMu X Y).tensor (actId (L.obj Z))).comp
      ((L.actMu (X ⊗ Y) Z).comp (L.actMap (actAssoc X Y Z)))
    have r := (actAssoc (L.obj X) (L.obj Y) (L.obj Z)).comp
      (((actId (L.obj X)).tensor (L.actMu Y Z)).comp (L.actMu X (Y ⊗ Z)))
    apply Map.ext
    rintro ⟨⟨x,y⟩,z⟩ w
    erw [l _ _,r _ _]
    congr 1
    change (↑(L.j (X.deg x) (Y.deg y)) * (1:ℂ)) *
      (↑(L.j (X.deg x * Y.deg y) (Z.deg z)) * 1) =
      1 * ((1 * ↑(L.j (Y.deg y) (Z.deg z))) * ↑(L.j (X.deg x) (Y.deg y * Z.deg z)))
    simp only [one_mul,mul_one,← Units.val_mul,L.pentagon]
  left_unitality X := by
    have a : Acts L.epsilon.hom id (fun _ => 1) := fun _ _ => rfl
    have b : Acts (λ_ X).hom (fun i : Unit × X.I => i.2) (fun _ => 1) := fun _ _ => rfl
    have r := (a.tensor (actId (L.obj X))).comp
      ((L.actMu _ _).comp (L.actMap b))
    apply Map.ext
    rintro ⟨_,x⟩ y
    erw [r _ _]
    change (if x = y then (1:ℂ) else 0) = if x = y then (1:ℂ) * 1 * ((L.j 1 (X.deg x):ℂ) * 1) else 0
    simp [(L.unital _).1]
  right_unitality X := by
    have a : Acts L.epsilon.hom id (fun _ => 1) := fun _ _ => rfl
    have b : Acts (ρ_ X).hom (fun i : X.I × Unit => i.1) (fun _ => 1) := fun _ _ => rfl
    have r := ((actId (L.obj X)).tensor a).comp
      ((L.actMu _ _).comp (L.actMap b))
    apply Map.ext
    rintro ⟨x,_⟩ y
    erw [r _ _]
    change (if x = y then (1:ℂ) else 0) = if x = y then (1:ℂ) * 1 * ((L.j (X.deg x) 1:ℂ) * 1) else 0
    simp [(L.unital _).2]

instance : L.regrade.Monoidal := L.monoidal.toMonoidal

@[instance_reducible] def braided : letI := R.braided; L.regrade.Braided := by
  letI := R.braided
  constructor
  intro X Y
  have l := (L.actMu X Y).comp (L.actMap (R.actSwap X Y))
  have r := (R.actSwap (L.obj X) (L.obj Y)).comp (L.actMu Y X)
  apply Map.ext
  rintro ⟨x,y⟩ z
  erw [l _ _,r _ _]
  congr 1
  exact congrArg Units.val (L.square (X.deg x) (Y.deg y))

end Lift
end
end WeylLib.Pointed
