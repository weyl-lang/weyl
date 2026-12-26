import WeylLib.ChiralMonoidal
import WeylLib.ChiralLinear

/-! Embed a chiral object on the row with vacuum in the second factor.
This extension by zero is left adjoint to restriction. -/
namespace WeylLib.Chiral.Symbols.Vacuum
open CategoryTheory
noncomputable section
variable {L : Type} [DecidableEq L] [Zero L] (X Y : Family L)

abbrev obj (X : Family L) : Family (L × L) :=
  fun i => FGModuleCat.of ℂ ({_u : Unit // i.2 = 0} → X i.1)

def put (i : L × L) : X i.1 →ₗ[ℂ] obj X i := LinearMap.pi fun _ => LinearMap.id

def get (i : L × L) : obj X i →ₗ[ℂ] X i.1 :=
  if h : i.2 = 0 then LinearMap.proj (⟨(),h⟩ : {_u : Unit // i.2 = 0}) else 0

omit [DecidableEq L] in
theorem absent (i : L × L) (h : i.2 ≠ 0) (x : obj X i) : x = 0 := by
  funext u
  exact (h u.property).elim

@[simp] theorem get_put (i : L) (x : X i) : get X (i,0) (put X (i,0) x) = x := by
  simp [get,put]

@[simp] theorem put_get (i : L × L) (x : obj X i) : put X i (get X i x) = x := by
  rcases i with ⟨a,b⟩
  by_cases h : b = 0
  · subst b
    funext u
    rcases u with ⟨⟨⟩,_⟩
    simp [get,put]
  · simp [absent X (a,b) h x]

def map {X Y : Family L} (f : X ⟶ Y) : obj X ⟶ obj Y :=
  fun i => FGModuleCat.ofHom ((put Y i).comp ((app f i.1).comp (get X i)))

@[simp] theorem map_put {X Y : Family L} (f : X ⟶ Y) (i : L) (x : X i) :
    app (map f) (i,0) (put X (i,0) x) = put Y (i,0) (app f i x) := by
  change put Y (i,0) (app f i (get X (i,0) (put X (i,0) x))) = _
  rw [get_put]

variable {X Y} {Z : Family (L × L)}

theorem ext {f g : obj X ⟶ Z} (h : ∀ i x, app f (i,0) (put X (i,0) x) =
    app g (i,0) (put X (i,0) x)) : f = g := by
  apply Symbols.ext
  rintro ⟨a,b⟩ x
  by_cases e : b = 0
  · subst b
    simpa only [put_get] using h a (get X (a,0) x)
  · simp [absent _ (a,b) e x]

def embed (L : Type) [DecidableEq L] [Zero L] : Family L ⥤ Family (L × L) where
  obj := obj
  map := map
  map_id X := by apply ext; intros; rw [map_put,app_id,app_id]
  map_comp f g := by apply ext; intros; rw [app_comp,map_put,map_put,map_put,app_comp]

def restrict (L : Type) [Zero L] : Family (L × L) ⥤ Family L where
  obj Y i := Y (i,0)
  map f i := f (i,0)
  map_id _ := rfl
  map_comp _ _ := rfl

def project (f : obj X ⟶ Z) : X ⟶ (restrict L).obj Z :=
  fun i => FGModuleCat.ofHom ((app f (i,0)).comp (put X (i,0)))

def extend (f : X ⟶ (restrict L).obj Z) : obj X ⟶ Z :=
  fun i => FGModuleCat.ofHom ((move Z (i.1,0) i).comp ((app f i.1).comp (get X i)))

theorem extend_put (f : X ⟶ (restrict L).obj Z) (i : L) (x : X i) :
    app (extend f) (i,0) (put X (i,0) x) = app f i x := by
  change move Z (i,0) (i,0) (app f i (get X (i,0) (put X (i,0) x))) = _
  rw [get_put]
  simp [move]
  rfl

def adjunction (L : Type) [DecidableEq L] [Zero L] : embed L ⊣ restrict L :=
  Adjunction.mkOfHomEquiv {
    homEquiv X Z := {
      toFun := project
      invFun := extend
      left_inv f := by
        apply ext
        intro i x
        exact extend_put (project f) i x
      right_inv f := by
        apply Symbols.ext
        intro i x
        exact extend_put f i x }
    homEquiv_naturality_left_symm := by
      intro X Y Z f g
      change extend (f ≫ g) = map f ≫ extend g
      apply ext
      intro i x
      rw [app_comp,map_put,extend_put,extend_put,app_comp]
    homEquiv_naturality_right := by intros; rfl }

end
end WeylLib.Chiral.Symbols.Vacuum
