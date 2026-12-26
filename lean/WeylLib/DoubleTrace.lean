import WeylLib.ModularTrace
import WeylLib.DoubleBoundary
import WeylLib.DoubleSymbols

/-!
# Link traces in the untwisted double

The weighted trace on simple blocks agrees with the ordinary trace on the
underlying vector space. Computing that ordinary trace with the explicit
braiding identifies the inverse Hopf link and kink with character formulas.
-/
namespace WeylLib.Topo.DoubleRep
open CategoryTheory MonoidalCategory ModularCategory DoubleModule
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {X Y : DoubleRep G}

/-- The positive-dimension trace of a double morphism is the trace of its
underlying linear map. -/
theorem linkTrace_eq (f : X ⟶ X) :
    linkTrace f = LinearMap.trace ℂ X.carrier (lin f) :=
  linkTrace_of_dimension (dimension G) (fun _ => rfl) f

private theorem flip_trace {V : Type} [AddCommGroup V] [Module ℂ V] [FiniteDimensional ℂ V]
    (f g : Module.End ℂ V) :
    LinearMap.trace ℂ _ ((TensorProduct.map f g).comp (TensorProduct.comm ℂ V V).toLinearMap) =
      LinearMap.trace ℂ V (f.comp g) := by
  let b := Module.finBasis ℂ V
  rw [LinearMap.trace_eq_matrix_trace ℂ (b.tensorProduct b), LinearMap.trace_eq_matrix_trace ℂ b,
    LinearMap.toMatrix_comp _ b _, Matrix.trace, Matrix.trace, Fintype.sum_prod_type]
  simp only [Matrix.diag_apply,Matrix.mul_apply,LinearMap.toMatrix_apply,
    Module.Basis.tensorProduct_apply,LinearMap.comp_apply,LinearEquiv.coe_coe,TensorProduct.comm_tmul,
    TensorProduct.map_tmul,Module.Basis.tensorProduct_repr_tmul_apply,smul_eq_mul]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => mul_comm _ _

theorem kink_trace (X : DoubleRep G) :
    linkTrace (β_ X X).hom = ∑ a, character X a a := by
  rw [linkTrace_eq]
  change LinearMap.trace ℂ _ (crossing X.data X.data) = _
  rw [crossing,map_sum]
  exact Finset.sum_congr rfl fun a _ =>
    (flip_trace _ _).trans (LinearMap.trace_comp_comm' _ _)

theorem inverse_hopf_trace (X Y : DoubleRep G) :
    linkTrace ((β_ Y X).inv ≫ (β_ X Y).inv) =
    ∑ a : G, ∑ b : G, character X a b⁻¹ * character Y b a⁻¹ := by
  rw [linkTrace_eq]
  have op : (uncross X.data Y.data).comp (uncross Y.data X.data) =
      ∑ a : G, ∑ b : G, TensorProduct.map
        ((X.data.act b⁻¹).comp (X.data.grade a)) ((Y.data.grade b).comp (Y.data.act a⁻¹)) := by
    apply TensorProduct.ext'
    intro x y
    simp only [LinearMap.comp_apply,uncross_apply,map_sum,LinearMap.sum_apply,TensorProduct.map_tmul]
  change LinearMap.trace ℂ _ ((uncross X.data Y.data).comp (uncross Y.data X.data)) = _
  rw [op,map_sum]
  apply Finset.sum_congr rfl
  intro a _
  rw [map_sum]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [LinearMap.trace_tensorProduct',LinearMap.trace_comp_comm' (Y.data.act a⁻¹)]
  rfl

theorem tensor_character (X Y : DoubleRep G) (a t : G) :
    character (X ⊗ Y) a t = ∑ b : G, character X b t * character Y (b⁻¹ * a) t := by
  have op : ((X ⊗ Y).data.act t).comp ((X ⊗ Y).data.grade a) =
      ∑ b : G, TensorProduct.map ((X.data.act t).comp (X.data.grade b))
        ((Y.data.act t).comp (Y.data.grade (b⁻¹ * a))) := by
    apply TensorProduct.ext'
    intro x y
    change TensorProduct.map _ _ (pairGrade X.data Y.data a (x ⊗ₜ[ℂ] y)) = _
    simp only [pairGrade, LinearMap.sum_apply, map_sum, TensorProduct.map_tmul,LinearMap.comp_apply]
  unfold character
  rw [op,map_sum]
  exact Finset.sum_congr rfl fun _ _ => LinearMap.trace_tensorProduct' _ _

/-- Numerical data in the convention of the inverse Hopf link, with S
multiplied by the group order. -/
structure TraceTable (G I : Type) where
  χ : I → G → G → ℂ
  d : I → ℕ
  S : I → I → ℂ
  T : I → ℂ
  N : I → I → I → ℕ

namespace TraceTable
variable {I : Type} [Fintype I] [DecidableEq I] (D : TraceTable G I)

abbrev SimpleLabel (G : Type) [Group G] [Fintype G] [DecidableEq G] :=
  Fin (modular (G := G)).rank

abbrev simpleObject (i : SimpleLabel G) := modular.representative i

/-- A complete labelling by simple objects, including agreement of character,
dimension, spin, inverse Hopf link and every fusion multiplicity. -/
structure Realization where
  labels : I ≃ SimpleLabel G
  character_eq : ∀ i a t, character (simpleObject (labels i)) a t = D.χ i a t
  dim_eq : ∀ i, modular.fpdim (simpleObject (labels i)) = D.d i
  S_eq : ∀ i j, inverseLinkS (labels i) (labels j) = D.S i j
  T_eq : ∀ i, linkT (labels i) = D.T i
  spin_eq : ∀ i, modular.twist.hom.app (simpleObject (labels i)) = D.T i • 𝟙 _
  fusion_eq : ∀ i j k, Module.finrank ℂ
    (simpleObject (labels k) ⟶ simpleObject (labels i) ⊗ simpleObject (labels j)) = D.N i j k
  orthogonal : ∀ i j, ∑ p : G × G, D.χ i p.1 p.2⁻¹ * D.χ j p.1 p.2 =
    if i = j then (Fintype.card G : ℂ) else 0
  support : ∀ i a t, ¬ Commute a t → D.χ i a t = 0

end TraceTable

end
end WeylLib.Topo.DoubleRep
