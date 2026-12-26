import WeylLib.DoubleModulesMagnetic
import WeylLib.DoubleModulesInflate

namespace WeylLib.Topo.DoubleRep.BoundaryData.Magnetic
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct MonObj
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
variable (B : BoundaryData G) (X : RepG G)

abbrev F := B.A.freeObj (inflate X)

/-- The normalized trace of one diagonal orbit. -/
def average : B.V →ₗ[ℂ] ℂ where
  toFun y := (Fintype.card G : ℂ)⁻¹ * ∑ g : G, y.val (1,1,g) (1,1,g)
  map_add' := by intros; simp [Finset.sum_add_distrib,mul_add]
  map_smul' := by
    intros
    simp [← Finset.mul_sum,mul_left_comm]

abbrev unit : B.V := lin η[B.A.X] (1 : ℂ)

theorem average_unit : average B (unit B) = 1 := by
  change (Fintype.card G : ℂ)⁻¹ * ∑ g : G, (unit B).val (1,1,g) (1,1,g) = 1
  rw [show (unit B).val = 1 from B.unit_eval]
  simp [Fintype.card_ne_zero]

theorem average_act (a : G) (y : B.V) :
    average B (B.A.X.data.act a y) = average B y := by
  change (Fintype.card G : ℂ)⁻¹ * ∑ g : G, rightAction B.H a y.val (1,1,g) (1,1,g) =
    (Fintype.card G : ℂ)⁻¹ * ∑ g : G, y.val (1,1,g) (1,1,g)
  exact congrArg ((Fintype.card G : ℂ)⁻¹ * ·)
    (Equiv.sum_comp (Equiv.mulRight a⁻¹) (fun g : G => y.val (1,1,g) (1,1,g)))

def inject : X.V →ₗ[ℂ] (F B X).X.carrier := TensorProduct.mk ℂ B.V X.V (unit B)

def evaluate : (F B X).X.carrier →ₗ[ℂ] X.V :=
  TensorProduct.lift ((LinearMap.lsmul ℂ X.V).comp (average B))

theorem act_tensor (a : G) (y : B.V) (v : X.V) :
    (F B X).X.data.act a (y ⊗ₜ[ℂ] v) = B.A.X.data.act a y ⊗ₜ[ℂ] X.op a v := rfl

theorem inject_mem (v : X.V) : inject B X v ∈ B.magnetic.space (F B X) := by
  have g (a : G) : B.A.X.data.grade a (unit B) = if a = 1 then unit B else 0 := by
    have h := (η[B.A.X]).property.1 a (1 : ℂ)
    change lin η[B.A.X] ((if a = 1 then (LinearMap.id : Module.End ℂ ℂ) else 0) 1) = _ at h
    rw [grade_scalar] at h
    split <;> rename_i e
    · rw [ite_eq_left e] at h; exact h.symm
    · rw [ite_eq_right e,map_zero] at h; exact h.symm
  change DoubleModule.pairGrade B.A.X.data (inflate X).data 1 (unit B ⊗ₜ[ℂ] v) = _
  rw [DoubleModule.pairGrade, LinearMap.sum_apply,
    Finset.sum_eq_single_of_mem 1 (Finset.mem_univ _)]
  · erw [TensorProduct.map_tmul,g,ite_eq_left rfl,inv_one,one_mul]
    have e : (inflate X).data.grade 1 v = v := by
      change (if (1 : G) = 1 then (LinearMap.id : Module.End ℂ X.V) else 0) v = v
      rw [ite_eq_left rfl]; rfl
    erw [e]
    rfl
  · intro b _ hb
    erw [TensorProduct.map_tmul,g,ite_eq_right hb,TensorProduct.zero_tmul]

def inclusion : X ⟶ B.magnetic.functor.obj (F B X) :=
  ⟨(inject B X).codRestrict _ (inject_mem B X), by
    intro a v
    apply Subtype.ext
    change unit B ⊗ₜ[ℂ] X.op a v = (F B X).X.data.act a (unit B ⊗ₜ[ℂ] v)
    have e : B.A.X.data.act a (unit B) = unit B := ((η[B.A.X]).property.2 a (1 : ℂ)).symm
    rw [act_tensor,e]
    rfl⟩

theorem eval_act (a : G) (x : (F B X).X.carrier) :
    evaluate B X ((F B X).X.data.act a x) = X.op a (evaluate B X x) := by
  change B.V ⊗[ℂ] X.V at x
  induction x using TensorProduct.inductionOn with
  | add u v hu hv => erw [map_add,map_add,map_add,hu,hv,map_add]
  | tmul y v =>
    change average B (B.A.X.data.act a y) • X.op a v = X.op a (average B y • v)
    rw [average_act,map_smul]

variable {B} (all : ∀ g : G, g ∈ B.H)

include all in
theorem essSurj : B.magnetic.functor.EssSurj where
  mem_essImage Y := by
    let := full all
    let := faithful all
    let r : B.magnetic.functor.obj (F B Y) ⟶ Y :=
      ⟨(evaluate B Y).comp (B.magnetic.space (F B Y)).subtype,
        fun a v => eval_act B Y a v.val⟩
    refine B.magnetic.dense Y (inclusion B Y) r ?_
    apply Sector.Hom.ext
    apply LinearMap.ext
    intro v
    change average B (unit B) • v = v
    rw [average_unit,one_smul]

/-- All modules over the whole-group boundary are recovered from right
representations. No restriction on the normalized subgroup cocycle is needed. -/
def equivalence : B.Modules ≌ RepG G :=
  letI : B.magnetic.functor.IsEquivalence := ⟨faithful all, full all, essSurj all⟩
  B.magnetic.functor.asEquivalence

end
end WeylLib.Topo.DoubleRep.BoundaryData.Magnetic
