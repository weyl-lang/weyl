import WeylLib.PointedAction

/-! Extension along the section, from orbit-graded spaces to genuine
right modules over the subgroup algebra. -/
namespace WeylLib.Pointed.Orbit
open CategoryTheory MonoidalCategory Cohomology Cohomology.Graded GroupAlgebra
noncomputable section
variable {A Q : Type} [CommGroup A] [CommGroup Q] {R : Pairing A}
  (D : Orbit R Q) [Fintype D.H] [DecidableEq D.H]

abbrev extension (X : Graded D.twist) : Vec A where
  I := X.I × D.H
  deg i := D.coordinates.symm (X.deg i.1,i.2)

def translateMap (X : Graded D.twist) : D.extension X ⊗ carrier D.H ⟶ D.extension X where
  mat p j := if (p.1.1,p.1.2*p.2) = j then 1 else 0
  preserves p j n := by
    split at n
    · next e => subst j; exact (D.translate _ _ _).symm
    · contradiction

abbrev induced (X : Graded D.twist) : Action D.H where
  X := D.extension X
  act := D.translateMap X
  unit := (Action.unital _).mpr (by
    apply Matrix.ext
    rintro ⟨i,h⟩ j
    change (if (i,h*1) = j then (1:ℂ) else 0) = if (i,h) = j then 1 else 0
    rw [mul_one])
  assoc := (Action.associative _).mpr (by
    intro h k
    apply Matrix.ext
    rintro ⟨i,l⟩ j
    change (∑ p : X.I × D.H, (if (i,l*h) = p then (1:ℂ) else 0) *
      (if (p.1,p.2*k) = j then 1 else 0)) = if (i,l*(h*k)) = j then 1 else 0
    simp only [ite_mul,zero_mul,Finset.sum_ite_eq,Finset.mem_univ,ite_true,one_mul,mul_assoc])

variable {D} {X Y Z : Graded D.twist}

theorem translateLeft (f : Matrix (D.extension X).I (D.extension Y).I ℂ)
    (l : D.H) (i : X.I) (h : D.H) (j : (D.extension Y).I) :
    ((D.induced X).op l * f) (i,h) j = f (i,h*l) j := by
  change (∑ p : X.I × D.H, (if (i,h*l) = p then (1:ℂ) else 0) * f p j) = _
  simp [ite_mul]

theorem translateRight (f : Matrix (D.extension X).I (D.extension Y).I ℂ)
    (l : D.H) (i : (D.extension X).I) (j : Y.I) (k : D.H) :
    (f * (D.induced Y).op l) i (j,k) = f i (j,k*l⁻¹) := by
  change (∑ p : Y.I × D.H, f i p * (if (p.1,p.2*l) = (j,k) then (1:ℂ) else 0)) = _
  simp [Fintype.sum_prod_type, mul_ite,ite_and,← eq_mul_inv_iff_mul_eq]

theorem equivariant (f : D.extension X ⟶ D.extension Y)
    (h : ∀ (l : D.H) (i : X.I) (j : Y.I) (a b : D.H),
      f.mat (i,a*l) (j,b*l) = f.mat (i,a) (j,b)) :
    ∀ l, (D.induced X).op l * f.mat = f.mat * (D.induced Y).op l := by
  intro l
  apply Matrix.ext
  rintro ⟨i,a⟩ ⟨j,b⟩
  erw [translateLeft (D := D) (X := X) (Y := Y) f.mat,
    translateRight (D := D) (X := X) (Y := Y) f.mat]
  simpa using h l i j a (b*l⁻¹)

def extendMap (f : X ⟶ Y) : D.extension X ⟶ D.extension Y where
  mat i j := if i.2=j.2 then f.mat i.1 j.1 else 0
  preserves i j n := by
    split at n
    · next e => exact congrArg D.coordinates.symm (Prod.ext (f.preserves _ _ n) e)
    · contradiction

def inducedMap (f : X ⟶ Y) : D.induced X ⟶ D.induced Y where
  map := extendMap f
  comm := equivariant (D := D) (X := X) (Y := Y) (extendMap f) (by
    intro l i j a b
    simp [extendMap])

variable (D)

abbrev extensionFunctor : Graded D.twist ⥤ Action D.H where
  obj := D.induced
  map := inducedMap
  map_id X := by
    apply Action.Hom.ext
    apply Map.ext
    rintro ⟨i,a⟩ ⟨j,b⟩
    change (if a = b then (1:Matrix X.I X.I ℂ) i j else 0) =
      (1:Matrix (X.I × D.H) (X.I × D.H) ℂ) (i,a) (j,b)
    by_cases h : a = b <;> simp [h,Matrix.one_apply]
  map_comp {X Y Z} f g := by
    apply Action.Hom.ext
    apply Map.ext
    rintro ⟨i,a⟩ ⟨j,b⟩
    change (if a = b then (f.mat*g.mat) i j else 0) =
      ∑ p : Y.I × D.H, (if a=p.2 then f.mat i p.1 else 0) *
        (if p.2=b then g.mat p.1 j else 0)
    by_cases h : a = b <;>
      simp [h,Fintype.sum_prod_type,Matrix.mul_apply,ite_mul]

instance : D.extensionFunctor.Additive where
  map_add {X Y} f g := by
    apply Action.Hom.ext
    apply Map.ext
    rintro ⟨i,a⟩ ⟨j,b⟩
    change (if a=b then f.mat i j + g.mat i j else 0) =
      (if a=b then f.mat i j else 0) + (if a=b then g.mat i j else 0)
    split <;> simp

instance : D.extensionFunctor.Linear ℂ where
  map_smul {X Y} f z := by
    apply Action.Hom.ext
    apply Map.ext
    rintro ⟨i,a⟩ ⟨j,b⟩
    change (if a=b then z * f.mat i j else 0) = z * (if a=b then f.mat i j else 0)
    simp [mul_ite]

instance : D.extensionFunctor.Faithful where
  map_injective {X Y} f g e := by
    apply Map.ext
    intro i j
    have t := congrArg (fun m : D.induced X ⟶ D.induced Y => m.map.mat (i,1) (j,1)) e
    simpa [extensionFunctor,inducedMap,extendMap] using t

instance : D.extensionFunctor.Full where
  map_surjective {X Y} f := by
    let g : X ⟶ Y := {
      mat := fun i j => f.map.mat (i,1) (j,1)
      preserves := fun i j n => congrArg Prod.fst
        (D.coordinates.symm.injective (f.map.preserves (i,1) (j,1) n)) }
    refine ⟨g,?_⟩
    apply Action.Hom.ext
    apply Map.ext
    rintro ⟨i,a⟩ ⟨j,b⟩
    change (if a = b then f.map.mat (i,1) (j,1) else 0) = _
    by_cases e : a = b
    · subst b
      have t := congrArg (fun m => m (i,1) (j,a)) (f.comm a)
      change ((D.induced X).op a * f.map.mat) (i,1) (j,a) =
        (f.map.mat * (D.induced Y).op a) (i,1) (j,a) at t
      erw [translateLeft (D := D) (X := X) (Y := Y) f.map.mat,
        translateRight (D := D) (X := X) (Y := Y) f.map.mat] at t
      simpa using t.symm
    · rw [ite_eq_right e]
      exact (not_not.mp (fun n => e (congrArg Prod.snd
        (D.coordinates.symm.injective (f.map.preserves _ _ n))))).symm

end
end WeylLib.Pointed.Orbit
