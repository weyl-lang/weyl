import WeylLib.PointedAlgebra
import WeylLib.PointedOrbit

/-! Right modules over the subgroup algebra in graded vector spaces.
Here the object, action and morphisms use the ordinary categorical
diagrams. The matrix criteria are equivalent to those diagrams. -/
namespace WeylLib.Pointed
open CategoryTheory MonoidalCategory Cohomology Cohomology.Graded GroupAlgebra
noncomputable section
variable {A : Type} [CommGroup A] (H : Subgroup A) [Fintype H] [DecidableEq H]

structure Action where
  X : Vec A
  act : X ⊗ carrier H ⟶ X
  unit : X ◁ GroupAlgebra.unit H ≫ act = (ρ_ X).hom
  assoc : act ▷ carrier H ≫ act =
    (α_ X (carrier H) (carrier H)).hom ≫ X ◁ product H ≫ act

namespace Action
variable {H} {X Y : Vec A}

def block (a : X ⊗ carrier H ⟶ X) (h : H) : Matrix X.I X.I ℂ :=
  fun i j => a.mat (i,h) j

theorem unital (a : X ⊗ carrier H ⟶ X) :
    X ◁ GroupAlgebra.unit H ≫ a = (ρ_ X).hom ↔ block a 1 = 1 := by
  have e (i j : X.I) :
      (X ◁ GroupAlgebra.unit H ≫ a).mat (i,()) j = block a 1 i j := by
    change (∑ k : X.I × H, ((1 : Matrix X.I X.I ℂ) i k.1 *
      (if 1 = k.2 then 1 else 0)) * a.mat k j) = _
    simp [Fintype.sum_prod_type,Matrix.one_apply,ite_mul,block]
  constructor
  · intro t
    apply Matrix.ext
    intro i j
    rw [← e,t]
    rfl
  · intro t
    apply Map.ext
    rintro ⟨i,⟨⟩⟩ j
    rw [e,t]
    rfl

private theorem right (a : Y ⊗ carrier H ⟶ Y) (f : X ⟶ Y) (h : H) (i : X.I) (j : Y.I) :
    (f ▷ carrier H ≫ a).mat (i,h) j = (f.mat * block a h) i j := by
  change (∑ k : Y.I × H, (f.mat i k.1 * (1 : Matrix H H ℂ) h k.2) * a.mat k j) = _
  simp [Fintype.sum_prod_type,Matrix.one_apply,ite_mul,mul_ite,block,Matrix.mul_apply]

theorem associative (a : X ⊗ carrier H ⟶ X) :
    a ▷ carrier H ≫ a = (α_ X (carrier H) (carrier H)).hom ≫ X ◁ product H ≫ a ↔
    ∀ h k : H, block a h * block a k = block a (h*k) := by
  have e (i j : X.I) (h k : H) :
      ((α_ X (carrier H) (carrier H)).hom ≫ X ◁ product H ≫ a).mat ((i,h),k) j =
        block a (h*k) i j := by
    rw [← Category.assoc]
    have t := (actAssoc X (carrier H) (carrier H)).comp
      ((actId X).tensor (actProduct H))
    have t' (z : X.I × H) :
        ((α_ X (carrier H) (carrier H)).hom ≫ X ◁ product H).mat ((i,h),k) z =
          if (i,h*k) = z then (1:ℂ) * (1 * 1) else 0 := t _ _
    change (∑ z : X.I × H, ((α_ X (carrier H) (carrier H)).hom ≫ X ◁ product H).mat ((i,h),k) z * a.mat z j) = _
    simp only [t',ite_mul,zero_mul,Finset.sum_ite_eq,Finset.mem_univ,ite_true]
    change (1:ℂ) * (1 * 1) * a.mat (i,h*k) j = _
    simp [block]
  constructor
  · intro t h k
    apply Matrix.ext
    intro i j
    erw [← e,← t,right a a k (i,h) j]
    rfl
  · intro t
    apply Map.ext
    rintro ⟨⟨i,h⟩,k⟩ j
    erw [e,right a a k (i,h) j,← t]
    rfl

variable (M N P : Action H)
abbrev op := block M.act

@[simp] theorem op_one : M.op 1 = 1 := (unital M.act).mp M.unit
theorem op_mul (h k : H) : M.op h * M.op k = M.op (h*k) :=
  (associative M.act).mp M.assoc h k

theorem shift (h : H) (i j : M.X.I) (e : M.op h i j ≠ 0) :
    M.X.deg i * h.val = M.X.deg j := M.act.preserves (i,h) j e

theorem intertwiner (f : M.X ⟶ N.X) :
    M.act ≫ f = f ▷ carrier H ≫ N.act ↔ ∀ h, M.op h * f.mat = f.mat * N.op h := by
  constructor
  · intro t h
    apply Matrix.ext
    intro i j
    rw [← right,t.symm]
    rfl
  · intro t
    apply Map.ext
    rintro ⟨i,h⟩ j
    rw [right,← t]
    rfl

@[ext] structure Hom where
  map : M.X ⟶ N.X
  comm : ∀ h, M.op h * map.mat = map.mat * N.op h

instance : Category (Action H) where
  Hom := Hom
  id M := ⟨𝟙 M.X, fun h => (Matrix.mul_one _).trans (Matrix.one_mul _).symm⟩
  comp {M N P} f g := ⟨f.map ≫ g.map, by
    intro h
    change M.op h * (f.map.mat * g.map.mat) = f.map.mat * g.map.mat * P.op h
    rw [← Matrix.mul_assoc,f.comm,Matrix.mul_assoc,g.comm,Matrix.mul_assoc]⟩
  id_comp f := Hom.ext (Category.id_comp f.map)
  comp_id f := Hom.ext (Category.comp_id f.map)
  assoc f g k := Hom.ext (Category.assoc f.map g.map k.map)

def maps : Submodule ℂ (M.X ⟶ N.X) where
  carrier := {f | M.act ≫ f = f ▷ carrier H ≫ N.act}
  zero_mem' := by simp [MonoidalPreadditive.zero_whiskerRight]
  add_mem' {f g} a b := by
    change M.act ≫ (f + g) = (f + g) ▷ carrier H ≫ N.act
    rw [Preadditive.comp_add,MonoidalPreadditive.add_whiskerRight,Preadditive.add_comp,a,b]
  smul_mem' z f a := by
    change M.act ≫ (z • f) = (z • f) ▷ carrier H ≫ N.act
    rw [Linear.comp_smul,MonoidalLinear.smul_whiskerRight,Linear.smul_comp,a]

def unpack : (M ⟶ N) ≃ M.maps N where
  toFun f := ⟨f.map,(M.intertwiner N f.map).mpr f.comm⟩
  invFun f := ⟨f.val,(M.intertwiner N f.val).mp f.property⟩
  left_inv _ := rfl
  right_inv _ := rfl

instance : Preadditive (Action H) where
  homGroup M N := (M.unpack N).addCommGroup
  add_comp _ _ _ f g h := Hom.ext (Preadditive.add_comp _ _ _ f.map g.map h.map)
  comp_add _ _ _ f g h := Hom.ext (Preadditive.comp_add _ _ _ f.map g.map h.map)

instance : Linear ℂ (Action H) where
  homModule M N := (M.unpack N).addEquiv.module ℂ
  smul_comp _ _ _ z f g := Hom.ext (Linear.smul_comp _ _ _ z f.map g.map)
  comp_smul _ _ _ f z g := Hom.ext (Linear.comp_smul _ _ _ f.map z g.map)

instance : FiniteDimensional ℂ (M ⟶ N) :=
  Module.Finite.equiv ((M.unpack N).addEquiv.linearEquiv ℂ).symm

end Action
end
end WeylLib.Pointed
