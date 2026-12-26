import WeylLib.DoubleModulesReconstruct
import WeylLib.DoubleModulesInflate

/-! Induction from H-equivariant sections. -/
namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct MonObj
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B : BoundaryData G}

namespace Hecke

variable (Y : Hecke B)

/-- Sections of the bundle associated to the H-space over G/H. -/
def sections : Submodule ℂ (G → Y.X.V) where
  carrier := {s | ∀ (g : G) (h : B.H), s (g*h.val) = Y.act h (s g)}
  zero_mem' := by intro g h; exact (map_zero _).symm
  add_mem' := by
    intro v w hv hw g h
    simp only [Pi.add_apply,hv g h,hw g h,map_add]
  smul_mem' := by
    intro z v hv g h
    simp only [Pi.smul_apply,hv g h,map_smul]

def bundle : DoubleModule G (G → Y.X.V) where
  space := Y.sections
  grade := (Electric.inflate Y.X).data.grade
  act := (Electric.inflate Y.X).data.act
  grade_mem := by
    intro a s hs g h
    change Y.X.op (source a (g*h.val)) (s (g*h.val)) = Y.act h (Y.X.op (source a g) (s g))
    rw [source_mul,hs g h,Y.covariance]
  act_mem := by
    intro t s hs g h
    change s (t*(g*h.val)) = Y.act h (s (t*g))
    rw [← mul_assoc,hs (t*g) h]
  total v _ := (Electric.inflate Y.X).data.total v ((Electric.inflate Y.X).mem v)
  orthogonal a b v _ := (Electric.inflate Y.X).data.orthogonal a b v ((Electric.inflate Y.X).mem v)
  identity v _ := (Electric.inflate Y.X).data.identity v ((Electric.inflate Y.X).mem v)
  product t u v _ := (Electric.inflate Y.X).data.product t u v ((Electric.inflate Y.X).mem v)
  covariance a t v _ := (Electric.inflate Y.X).data.covariance a t v ((Electric.inflate Y.X).mem v)

abbrev induced := ofSpace Y.bundle

def fiberwise (x : B.V) : Module.End ℂ Y.sections where
  toFun s := ⟨fun g => Y.rho (B.A.X.data.act g x) (s.val g),by
    intro g h
    dsimp only
    erw [show s.val (g*h.val) = _ from s.property g h,Y.equivariant,
      B.A.X.data.product _ _ _ (B.A.X.mem _)]⟩
  map_add' s t := Subtype.ext (funext (fun g => map_add _ _ _))
  map_smul' z s := Subtype.ext (funext (fun g => map_smul _ _ _))

def op : B.V →ₗ[ℂ] Module.End ℂ Y.sections where
  toFun := Y.fiberwise
  map_add' x y := by
    apply LinearMap.ext
    intro s
    apply Subtype.ext
    funext g
    change Y.rho (B.A.X.data.act g (x+y)) _ =
      Y.rho (B.A.X.data.act g x) _ + Y.rho (B.A.X.data.act g y) _
    erw [map_add,map_add]
    rfl
  map_smul' z x := by
    apply LinearMap.ext
    intro s
    apply Subtype.ext
    funext g
    change Y.rho (B.A.X.data.act g (z • x)) _ = z • Y.rho (B.A.X.data.act g x) _
    erw [map_smul,map_smul]
    rfl

theorem op_apply (x : B.V) (s : Y.sections) (g : G) :
    (Y.op x s).val g = Y.rho (B.A.X.data.act g x) (s.val g) := rfl

theorem op_grade (x : B.H) (t a : G) (s : Y.sections) :
    Y.induced.data.grade a (Y.op (B.basis x t) s) =
    Y.op (B.basis x t) (Y.induced.data.grade ((source x.val t)⁻¹*a) s) := by
  apply Subtype.ext
  funext g
  change Y.X.op (source a g) ((Y.op (B.basis x t) s).val g) = (Y.op _ _).val g
  erw [op_apply,op_apply,B.act,Y.grade]
  have e : (source x.val (t*g))⁻¹ * source a g = source ((source x.val t)⁻¹*a) g := by
    erw [source_mul]
    unfold source
    group
  erw [e]
  rfl

theorem op_act (t : G) (x : B.V) (s : Y.sections) :
    Y.op (B.A.X.data.act t x) (Y.induced.data.act t s) = Y.induced.data.act t (Y.op x s) := by
  apply Subtype.ext
  funext g
  change (Y.op _ _).val g = (Y.op x s).val (t*g)
  erw [op_apply,op_apply,B.A.X.data.product _ _ _ (B.A.X.mem _)]
  rfl

def action : B.A.X ⊗ Y.induced ⟶ Y.induced :=
  ⟨TensorProduct.lift Y.op,by
    intro a
    let p := DoubleModule.pairGrade B.A.X.data Y.induced.data a
    change ∀ s, (TensorProduct.lift Y.op).comp p s = ((Y.induced.data.grade a).comp (TensorProduct.lift Y.op)) s
    apply LinearMap.congr_fun
    apply TensorProduct.ext'
    intro u s
    let l := TensorProduct.lift Y.op
    have e : (l.comp p).comp ((TensorProduct.mk ℂ B.V Y.sections).flip s) =
        (Y.induced.data.grade a).comp (Y.op.flip s) := by
      apply B.ext
      intro x t
      change l (DoubleModule.pairGrade _ _ a (B.basis x t ⊗ₜ[ℂ] s)) =
          Y.induced.data.grade a (Y.op (B.basis x t) s)
      exact (congrArg l (free_grade Y.induced x t a s)).trans (Y.op_grade x t a s).symm
    exact LinearMap.congr_fun e u,by
    intro t
    let p := TensorProduct.map (B.A.X.data.act t) (Y.induced.data.act t)
    change ∀ s, (TensorProduct.lift Y.op).comp p s = ((Y.induced.data.act t).comp (TensorProduct.lift Y.op)) s
    apply LinearMap.congr_fun
    apply TensorProduct.ext'
    intro x s
    exact Y.op_act t x s⟩

theorem op_one (s : Y.sections) : Y.op (lin η[B.A.X] (1 : ℂ)) s = s := by
  apply Subtype.ext
  funext g
  have e : B.A.X.data.act g (lin η[B.A.X] (1 : ℂ)) = lin η[B.A.X] (1 : ℂ) :=
    ((η[B.A.X]).property.2 g (1 : ℂ)).symm
  erw [op_apply,e,Y.unital]

theorem op_mul (x y : B.V) (s : Y.sections) :
    Y.op (lin μ[B.A.X] (x ⊗ₜ[ℂ] y)) s = Y.op x (Y.op y s) := by
  apply Subtype.ext
  funext g
  have e : B.A.X.data.act g (lin μ[B.A.X] (x ⊗ₜ[ℂ] y)) =
      lin μ[B.A.X] (B.A.X.data.act g x ⊗ₜ[ℂ] B.A.X.data.act g y) :=
    ((μ[B.A.X]).property.2 g (x ⊗ₜ[ℂ] y)).symm
  erw [op_apply,op_apply,op_apply,e,Y.assoc]

def induce : B.Modules where
  X := Y.induced
  mod := {
    smul := Y.action
    one_smul := by
      apply eq_of_lin
      apply TensorProduct.ext'
      intro z s
      change ℂ at z
      change Y.sections at s
      change Y.op (lin η[B.A.X] z) s = z • s
      have e : lin η[B.A.X] z = z • lin η[B.A.X] (1 : ℂ) := by rw [← map_smul,smul_eq_mul,mul_one]
      erw [e,map_smul,LinearMap.smul_apply,op_one]
    mul_smul := by
      apply eq_of_lin
      apply TensorProduct.ext_threefold
      intro x y s
      exact Y.op_mul x y s }

end Hecke
end
end WeylLib.Topo.DoubleRep.BoundaryData
