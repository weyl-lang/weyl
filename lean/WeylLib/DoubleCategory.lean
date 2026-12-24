import WeylLib.DoubleBraiding
import Mathlib.Algebra.Category.ModuleCat.Monoidal.Basic

namespace WeylLib.Topo

open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop
open scoped TensorProduct
noncomputable section

structure DoubleRep (G : Type) [Group G] [Fintype G] [DecidableEq G] where
  carrier : Type
  [add : AddCommGroup carrier]
  [module : Module ℂ carrier]
  [finite : FiniteDimensional ℂ carrier]
  data : DoubleModule G carrier
  full : data.space = ⊤

attribute [instance] DoubleRep.add DoubleRep.module DoubleRep.finite

namespace DoubleRep

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
variable (X Y Z : DoubleRep G)

def ofSpace {V : Type} [AddCommGroup V] [Module ℂ V] [FiniteDimensional ℂ V]
    (A : DoubleModule G V) : DoubleRep G where
  carrier := A.space
  data := A.onSpace
  full := rfl

theorem mem (x : X.carrier) : x ∈ X.data.space := by simp [X.full]

def maps : Submodule ℂ (X.carrier →ₗ[ℂ] Y.carrier) where
  carrier := {f | (∀ a x, f (X.data.grade a x) = Y.data.grade a (f x)) ∧
    ∀ t x, f (X.data.act t x) = Y.data.act t (f x)}
  zero_mem' := by simp
  add_mem' := by
    rintro f g ⟨p,q⟩ ⟨r,s⟩
    constructor <;> intros <;> simp [p,q,r,s]
  smul_mem' := by
    rintro c f ⟨p,q⟩
    constructor <;> intros <;> simp [p,q]

instance : Category (DoubleRep G) where
  Hom X Y := ↥(maps X Y)
  id X := ⟨LinearMap.id, fun _ _ => rfl, fun _ _ => rfl⟩
  comp f g := ⟨g.val.comp f.val, by
    constructor
    · intro a x
      simp only [LinearMap.comp_apply,f.property.1,g.property.1]
    · intro t x
      simp only [LinearMap.comp_apply,f.property.2,g.property.2]⟩
  id_comp _ := rfl
  comp_id _ := rfl
  assoc _ _ _ := rfl

variable {X Y Z}

abbrev lin (f : X ⟶ Y) : X.carrier →ₗ[ℂ] Y.carrier := f.val

@[ext] theorem hom_ext {f g : X ⟶ Y} (h : ∀ x, lin f x = lin g x) : f = g :=
  Subtype.ext (LinearMap.ext h)

@[simp] theorem lin_comp (f : X ⟶ Y) (g : Y ⟶ Z) (x) :
    lin (f ≫ g) x = lin g (lin f x) := rfl

@[simp] theorem lin_id (x : X.carrier) : lin (𝟙 X) x = x := rfl

instance : Preadditive (DoubleRep G) where
  homGroup X Y := inferInstanceAs (AddCommGroup ↥(maps X Y))
  add_comp _ _ _ f g h := hom_ext fun x => map_add (lin h) (lin f x) (lin g x)
  comp_add _ _ _ _ _ _ := rfl

instance : Linear ℂ (DoubleRep G) where
  homModule X Y := inferInstanceAs (Module ℂ ↥(maps X Y))
  smul_comp _ _ _ c f g := hom_ext fun x => map_smul (lin g) c (lin f x)
  comp_smul _ _ _ _ _ _ := rfl

instance : FiniteDimensional ℂ (X ⟶ Y) :=
  inferInstanceAs (FiniteDimensional ℂ ↥(maps X Y))

def underlying (G : Type) [Group G] [Fintype G] [DecidableEq G] :
    DoubleRep G ⥤ ModuleCat ℂ where
  obj X := ModuleCat.of ℂ X.carrier
  map f := ModuleCat.ofHom (lin f)
  map_id _ := rfl
  map_comp _ _ := rfl

instance : (underlying G).Faithful where
  map_injective h := hom_ext fun x => congrArg (fun f => f.hom x) h

def isoOfEquiv (e : X.carrier ≃ₗ[ℂ] Y.carrier) (h : e.toLinearMap ∈ maps X Y) :
    X ≅ Y where
  hom := ⟨e.toLinearMap,h⟩
  inv := ⟨e.symm.toLinearMap, by
    constructor
    · intro a y
      apply e.injective
      change e (e.symm _) = e (X.data.grade a (e.symm y))
      rw [e.apply_symm_apply,← LinearEquiv.coe_coe,h.1,LinearEquiv.coe_coe,e.apply_symm_apply]
    · intro t y
      apply e.injective
      change e (e.symm _) = e (X.data.act t (e.symm y))
      rw [e.apply_symm_apply,← LinearEquiv.coe_coe,h.2,LinearEquiv.coe_coe,e.apply_symm_apply]⟩
  hom_inv_id := hom_ext fun x => e.symm_apply_apply x
  inv_hom_id := hom_ext fun y => e.apply_symm_apply y

open DoubleModule

omit [Fintype G] in
theorem grade_scalar (a : G) (c : ℂ) :
    (if a = 1 then (LinearMap.id : Module.End ℂ ℂ) else 0) c = if a = 1 then c else 0 := by
  split <;> rfl

abbrev unit (G : Type) [Group G] [Fintype G] [DecidableEq G] : DoubleRep G where
  carrier := ℂ
  data := {
    space := ⊤
    grade := fun a => if a = 1 then LinearMap.id else 0
    act := fun _ => LinearMap.id
    grade_mem := by simp
    act_mem := by simp
    total := by simp [grade_scalar]
    orthogonal := by
      intro a b x _
      by_cases h : b = 1
      · subst b; simp [grade_scalar]
      · simp [h]
    identity := by intros; rfl
    product := by intros; rfl
    covariance := by
      intro a t x _
      have h : source a t = 1 ↔ a = 1 := by
        rw [source,mul_eq_one_iff_eq_inv,inv_mul_eq_iff_eq_mul,mul_inv_cancel]
      simp [h] }
  full := rfl

def fromUnit {Y : DoubleRep G} (v : Y.carrier) (h : Y.data.Fixed v) : unit G ⟶ Y :=
  ⟨LinearMap.toSpanSingleton ℂ Y.carrier v, by
    constructor
    · intro a c
      change (if a = 1 then (LinearMap.id : Module.End ℂ ℂ) else 0) c • v =
        Y.data.grade a (c • v)
      have e := Y.data.orthogonal a 1 v h.1
      rw [h.2.1] at e
      rw [grade_scalar,map_smul,e]
      split <;> simp
    · intro t c
      change c • v = Y.data.act t (c • v)
      rw [map_smul,h.2.2]⟩

abbrev pair (X Y : DoubleRep G) : DoubleRep G where
  carrier := X.carrier ⊗[ℂ] Y.carrier
  data := tensor X.data Y.data
  full := by
    apply top_unique
    intro z hz
    clear hz
    induction z using TensorProduct.inductionOn with
    | tmul x y => exact pure_mem _ _ (X.mem x) (Y.mem y)
    | add _ _ ha hb => exact Submodule.add_mem _ ha hb

theorem maps_of_comp (f : X.carrier →ₗ[ℂ] Y.carrier)
    (p : ∀ a, f.comp (X.data.grade a) = (Y.data.grade a).comp f)
    (q : ∀ t, f.comp (X.data.act t) = (Y.data.act t).comp f) : f ∈ maps X Y :=
  ⟨fun a => LinearMap.congr_fun (p a), fun t => LinearMap.congr_fun (q t)⟩

def pairHom {T : DoubleRep G} (f : X ⟶ Y) (g : Z ⟶ T) : pair X Z ⟶ pair Y T :=
  ⟨TensorProduct.map (lin f) (lin g), by
    apply maps_of_comp
    all_goals dsimp +instances only [pair,DoubleModule.tensor,unit]
    · intro a
      apply TensorProduct.ext'
      intro x y
      simp only [LinearMap.comp_apply,  pairGrade, LinearMap.sum_apply,
        map_sum, TensorProduct.map_tmul,lin,f.property.1,g.property.1]
    · intro t
      apply TensorProduct.ext'
      intro x y
      simp only [LinearMap.comp_apply,TensorProduct.map_tmul,lin,f.property.2,g.property.2]⟩

variable (X Y Z)

def leftUnit : pair (unit G) X ≅ X :=
  isoOfEquiv (TensorProduct.lid ℂ X.carrier) (by
    apply maps_of_comp
    all_goals dsimp +instances only [pair,DoubleModule.tensor,unit]
    · intro a
      apply TensorProduct.ext'
      intro c x
      simp [pairGrade,grade_scalar,TensorProduct.ite_tmul]
    · intro t
      apply TensorProduct.ext'
      intro c x
      simp)

def rightUnit : pair X (unit G) ≅ X :=
  isoOfEquiv (TensorProduct.rid ℂ X.carrier) (by
    apply maps_of_comp
    all_goals dsimp +instances only [pair,DoubleModule.tensor,unit]
    · intro a
      apply TensorProduct.ext'
      intro x c
      simp [pairGrade,inv_mul_eq_one]
      rw [Finset.sum_eq_single_of_mem a (Finset.mem_univ _)]
      · simp
      · intro b _ h; simp [h]
    · intro t
      apply TensorProduct.ext'
      intro x c
      simp)

def assocIso : pair (pair X Y) Z ≅ pair X (pair Y Z) :=
  isoOfEquiv (TensorProduct.assoc ℂ X.carrier Y.carrier Z.carrier) (by
    apply maps_of_comp
    all_goals dsimp +instances only [pair,DoubleModule.tensor,unit]
    · intro g
      apply TensorProduct.ext_threefold
      intro x y z
      simp only [LinearMap.comp_apply,LinearEquiv.coe_coe,pairGrade,
        LinearMap.sum_apply,TensorProduct.map_tmul,TensorProduct.sum_tmul,TensorProduct.tmul_sum,
        map_sum,TensorProduct.assoc_tmul]
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro a _
      apply Fintype.sum_equiv (Equiv.mulLeft a).symm
      intro b
      simp [mul_assoc]
    · intro t
      apply TensorProduct.ext_threefold
      intro x y z
      simp)

instance : MonoidalCategoryStruct (DoubleRep G) where
  tensorObj := pair
  tensorHom f g := pairHom f g
  whiskerLeft X {_ _} f := pairHom (𝟙 X) f
  whiskerRight f Y := pairHom f (𝟙 Y)
  tensorUnit := unit G
  associator := assocIso
  leftUnitor := leftUnit
  rightUnitor := rightUnit

def transportData (G : Type) [Group G] [Fintype G] [DecidableEq G] :
    Monoidal.InducingFunctorData (underlying G) where
    μIso := fun X Y => Iso.refl ((underlying G).obj X ⊗ (underlying G).obj Y)
    εIso := Iso.refl (𝟙_ (ModuleCat ℂ))
    whiskerLeft_eq := by intros; simp; rfl
    whiskerRight_eq := by intros; simp; rfl
    tensorHom_eq := by intros; simp; rfl
    associator_eq := by
      intros
      apply ModuleCat.hom_ext
      apply TensorProduct.ext_threefold
      intros
      rfl
    leftUnitor_eq := by
      intros
      apply ModuleCat.hom_ext
      apply TensorProduct.ext'
      intros
      rfl
    rightUnitor_eq := by
      intros
      apply ModuleCat.hom_ext
      apply TensorProduct.ext'
      intros
      rfl

instance : MonoidalCategory (DoubleRep G) :=
  Monoidal.induced (underlying G) (transportData G)

instance : (underlying G).Monoidal :=
  Monoidal.fromInducedMonoidal (underlying G) (transportData G)

instance : (underlying G).Additive where
  map_add := by intros; rfl

instance : (underlying G).Linear ℂ where
  map_smul := by intros; rfl

instance : MonoidalPreadditive (DoubleRep G) :=
  monoidalPreadditive_of_faithful (underlying G)

instance : MonoidalLinear ℂ (DoubleRep G) :=
  MonoidalLinear.ofFaithful ℂ (underlying G)

def braid : pair X Y ≅ pair Y X :=
  isoOfEquiv (LinearEquiv.ofLinearMap (crossing X.data Y.data) (uncross X.data Y.data)
    (TensorProduct.ext' fun y x => (crossing_inverse _ _ x (X.mem x) y (Y.mem y)).2)
    (TensorProduct.ext' fun x y => (crossing_inverse _ _ x (X.mem x) y (Y.mem y)).1))
    ⟨fun a z => (braid_morphism _ _ z ((pair X Y).mem z)).2.1 a,
     fun t z => (braid_morphism _ _ z ((pair X Y).mem z)).2.2.1 t⟩

theorem eq_of_lin {U V : DoubleRep G} {f g : U ⟶ V} (h : lin f = lin g) : f = g :=
  Subtype.ext h

instance : BraidedCategory (DoubleRep G) where
  braiding := braid
  braiding_naturality_right X Y Z f := by
    apply eq_of_lin
    apply TensorProduct.ext'
    intro x y
    change crossing X.data Z.data (TensorProduct.map LinearMap.id (lin f) (x ⊗ₜ[ℂ] y)) =
      TensorProduct.map (lin f) LinearMap.id (crossing X.data Y.data (x ⊗ₜ[ℂ] y))
    simp only [TensorProduct.map_tmul,LinearMap.id_apply,crossing_apply,map_sum,lin,f.property.1]
  braiding_naturality_left {X Y} f Z := by
    apply eq_of_lin
    apply TensorProduct.ext'
    intro x z
    change crossing Y.data Z.data (TensorProduct.map (lin f) LinearMap.id (x ⊗ₜ[ℂ] z)) =
      TensorProduct.map LinearMap.id (lin f) (crossing X.data Z.data (x ⊗ₜ[ℂ] z))
    simp only [TensorProduct.map_tmul,LinearMap.id_apply,crossing_apply,map_sum,lin,f.property.2]
  hexagon_forward X Y Z := by
    apply eq_of_lin
    apply TensorProduct.ext_threefold
    intro x y z
    exact (LinearEquiv.eq_symm_apply (TensorProduct.assoc ℂ Y.carrier Z.carrier X.carrier)).mp
      (DoubleModule.hexagon_left X.data Y.data Z.data x (X.mem x) y (Y.mem y) z (Z.mem z))
  hexagon_reverse X Y Z := by
    apply eq_of_lin
    apply TensorProduct.ext_threefold'
    intro x y z
    exact (LinearEquiv.symm_apply_eq (TensorProduct.assoc ℂ Z.carrier X.carrier Y.carrier)).mpr
      (DoubleModule.hexagon_right X.data Y.data Z.data x y z (Z.mem z))

end DoubleRep
end
end WeylLib.Topo
