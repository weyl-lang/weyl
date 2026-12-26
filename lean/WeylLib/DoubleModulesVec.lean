import WeylLib.DoubleModulesElectric
import WeylLib.DoubleModulesInflate

namespace WeylLib.Topo.DoubleRep.BoundaryData.Electric
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
variable (B : BoundaryData G) (X : VecG G)

abbrev F := B.A.freeObj (inflate X)

def inject : X.V →ₗ[ℂ] (F B X).X.carrier :=
  (TensorProduct.mk ℂ B.V (G → X.V) (B.basis 1 1)).comp (LinearMap.single ℂ (fun _ : G => X.V) (1 : G))

def evaluate : (F B X).X.carrier →ₗ[ℂ] X.V :=
  TensorProduct.lift ({
    toFun := fun y => (y.val 1 1) • LinearMap.proj (1 : G)
    map_add' := by intros; simp [add_smul]
    map_smul' := by intros; simp [smul_smul]
  } : B.V →ₗ[ℂ] (G → X.V) →ₗ[ℂ] X.V)

theorem inject_mem (x : X.V) : inject B X x ∈ B.electric.space (F B X) := by
  change operation (B.A.freeObj (inflate X)) (B.basis 1 1)
    (B.basis 1 1 ⊗ₜ[ℂ] (Pi.single 1 x : G → X.V)) = _
  erw [free_op,product,B.normalized,Units.val_one,one_smul,one_mul]
  rfl

def inclusion : X ⟶ B.electric.functor.obj (F B X) :=
  ⟨(inject B X).codRestrict _ (inject_mem B X), by
    intro a v
    apply Subtype.ext
    change B.basis 1 1 ⊗ₜ[ℂ] (Pi.single 1 (X.op a v) : G → X.V) =
      (B.A.freeObj (inflate X)).X.data.grade a
        (B.basis 1 1 ⊗ₜ[ℂ] (Pi.single 1 v : G → X.V))
    erw [free_grade]
    simp only [Subgroup.coe_one,source,inv_one,one_mul,mul_one]
    erw [inject_grade]
    rfl⟩

variable {B} (triv : ∀ x : B.H, x = 1)

include triv in
theorem eval_grade (a : G) (x : (F B X).X.carrier) :
    evaluate B X ((F B X).X.data.grade a x) = X.op a (evaluate B X x) := by
  change B.V ⊗[ℂ] (G → X.V) at x
  induction x using TensorProduct.inductionOn with
  | add u v hu hv => erw [map_add,map_add,map_add,hu,hv,map_add]
  | tmul y v =>
    let t := (TensorProduct.mk ℂ B.V (G → X.V)).flip v
    have eq : ((evaluate B X).comp ((F B X).X.data.grade a)).comp t =
        ((X.op a).comp (evaluate B X)).comp t := by
      apply B.ext
      intro b g
      rw [triv b]
      change evaluate B X ((F B X).X.data.grade a (B.basis 1 g ⊗ₜ[ℂ] v)) =
        X.op a (evaluate B X (B.basis 1 g ⊗ₜ[ℂ] v))
      erw [free_grade]
      simp only [Subgroup.coe_one,source,inv_one,mul_one,inv_mul_cancel,one_mul]
      change (B.basis 1 g).val 1 1 • ((inflate X).data.grade a v : G → X.V) 1 =
        X.op a ((B.basis 1 g).val 1 1 • v 1)
      rw [evaluate_grade,map_smul]
    exact LinearMap.congr_fun eq y

include triv in
theorem essSurj : B.electric.functor.EssSurj where
  mem_essImage Y := by
    let := full triv
    let := faithful triv
    let r : B.electric.functor.obj (F B Y) ⟶ Y :=
      ⟨(evaluate B Y).comp (B.electric.space (F B Y)).subtype,
        fun a v => eval_grade Y triv a v.val⟩
    refine B.electric.dense Y (inclusion B Y) r ?_
    apply Sector.Hom.ext
    apply LinearMap.ext
    intro v
    change (B.basis 1 1).val 1 1 • (Pi.single 1 v : G → Y.V) 1 = v
    have e := representative_entry _ _ B.cocycle (fun g : G => g⁻¹)
      (transversal triv) (1,1) (1,1)
    have unit : (B.basis 1 1).val 1 1 = 1 := by
      simp only [representative,inv_one,ite_true,B.normalized,Units.val_one] at e
      exact e
    rw [unit, Pi.single_eq_same, one_smul]

/-- The category of all modules over the trivial-subgroup algebra, including
arbitrary sums and all morphisms, is equivalent to G-graded vector spaces. -/
def equivalence : B.Modules ≌ VecG G :=
  letI : B.electric.functor.IsEquivalence := ⟨faithful triv, full triv, essSurj triv⟩
  B.electric.functor.asEquivalence

end
end WeylLib.Topo.DoubleRep.BoundaryData.Electric
