import WeylLib.DoubleAlgebra
import WeylLib.ModuleStructure

/-! Internal subgroup-boundary modules viewed through the action of their
homogeneous channel basis. -/
namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory MonObj
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
variable {B : BoundaryData G} (M : B.Modules)

abbrev operation : B.V →ₗ[ℂ] Module.End ℂ M.X.carrier :=
  TensorProduct.curry (lin γ[B.A.X,M.X])

def actOn (x : B.H) (g : G) := operation M (B.basis x g)

theorem operation_mul (x y : B.V) (v : M.X.carrier) :
    operation M x (operation M y v) =
    operation M (lin μ[B.A.X] (x ⊗ₜ[ℂ] y)) v :=
  congrArg (fun f => lin f ((x ⊗ₜ[ℂ] y) ⊗ₜ[ℂ] v))
    (ModObj.mul_smul_self B.A.X M.X).symm

theorem operation_one (v : M.X.carrier) :
    operation M (lin η[B.A.X] (1 : ℂ)) v = v := by
  have e := congrArg (fun f => lin f ((1 : ℂ) ⊗ₜ[ℂ] v)) (ModObj.one_smul_self B.A.X M.X)
  exact e.trans (one_smul ℂ v)

theorem actOn_mul (x y : B.H) (g : G) (v : M.X.carrier) :
    actOn M x g (actOn M y g v) = (B.ω x y : ℂ) • actOn M (x*y) g v := by
  unfold actOn
  rw [operation_mul, product,map_smul]
  rfl

theorem actOn_grade (x : B.H) (g a : G) (v : M.X.carrier) :
    M.X.data.grade a (actOn M x g v) =
      actOn M x g (M.X.data.grade ((source x.val g)⁻¹*a) v) := by
  have e := (γ[B.A.X,M.X]).property.1 a (B.basis x g ⊗ₜ[ℂ] v)
  change lin γ[B.A.X,M.X]
    (DoubleModule.pairGrade B.A.X.data M.X.data a (B.basis x g ⊗ₜ[ℂ] v)) = _ at e
  rw [DoubleModule.pairGrade, LinearMap.sum_apply,
    Finset.sum_eq_single_of_mem (source x.val g) (Finset.mem_univ _)] at e
  · erw [TensorProduct.map_tmul, grade, ite_eq_left rfl] at e
    exact e.symm
  · intro b _ hb
    erw [TensorProduct.map_tmul,grade,ite_eq_right (Ne.symm hb),TensorProduct.zero_tmul]

theorem actOn_covariant (x : B.H) (g t : G) (v : M.X.carrier) :
    M.X.data.act t (actOn M x g v) = actOn M x (g*t) (M.X.data.act t v) := by
  have e := (γ[B.A.X,M.X]).property.2 t (B.basis x g ⊗ₜ[ℂ] v)
  change lin γ[B.A.X,M.X] (TensorProduct.map (B.A.X.data.act t) (M.X.data.act t)
    (B.basis x g ⊗ₜ[ℂ] v)) = _ at e
  erw [TensorProduct.map_tmul,act] at e
  exact e.symm

variable {M} {N : B.Modules}

theorem actOn_natural (f : M ⟶ N) (x : B.H) (g : G) (v : M.X.carrier) :
    lin f.hom (actOn M x g v) = actOn N x g (lin f.hom v) :=
  congrArg (fun h => lin h (B.basis x g ⊗ₜ[ℂ] v)) f.isModHom.smul_hom

def moduleMap (f : M.X ⟶ N.X)
    (h : ∀ x g v, lin f (actOn M x g v) = actOn N x g (lin f v)) : M ⟶ N :=
  Mod.Hom.mk' f (by
    apply eq_of_lin
    apply TensorProduct.ext'
    intro u v
    have e : (lin f).comp ((operation M).flip v) =
        (operation N).flip (lin f v) :=
      B.ext (fun x g => h x g v)
    exact LinearMap.congr_fun e u)


theorem free_op (X : DoubleRep G) (x y : B.V) (v : X.carrier) :
    operation (B.A.freeObj X) x (y ⊗ₜ[ℂ] v) =
      lin μ[B.A.X] (x ⊗ₜ[ℂ] y) ⊗ₜ[ℂ] v := rfl

theorem free_act (X : DoubleRep G) (x : B.H) (g t : G) (v : X.carrier) :
    (B.A.freeObj X).X.data.act t (B.basis x g ⊗ₜ[ℂ] v) =
      B.basis x (g*t) ⊗ₜ[ℂ] X.data.act t v := by
  change TensorProduct.map (B.A.X.data.act t) (X.data.act t) _ = _
  erw [TensorProduct.map_tmul,act]
  rfl

theorem free_grade (X : DoubleRep G) (x : B.H) (g a : G) (v : X.carrier) :
    (B.A.freeObj X).X.data.grade a (B.basis x g ⊗ₜ[ℂ] v) =
      B.basis x g ⊗ₜ[ℂ] X.data.grade ((source x.val g)⁻¹*a) v := by
  change DoubleModule.pairGrade B.A.X.data X.data a _ = _
  rw [DoubleModule.pairGrade, LinearMap.sum_apply,
    Finset.sum_eq_single_of_mem (source x.val g) (Finset.mem_univ _)]
  · erw [TensorProduct.map_tmul,grade,ite_eq_left rfl]
    rfl
  · intro b _ hb
    erw [TensorProduct.map_tmul,grade,ite_eq_right (Ne.symm hb),TensorProduct.zero_tmul]

end
end WeylLib.Topo.DoubleRep.BoundaryData
