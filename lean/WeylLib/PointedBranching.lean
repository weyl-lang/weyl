import WeylLib.SimpleModule
import WeylLib.PointedCondensation
import WeylLib.TwistedBoundaryLines

/-! Explicit branching for modules in the center. The free module on
a bulk line is simple, and two such modules agree exactly on cosets. -/
namespace WeylLib.Pointed
open CategoryTheory MonoidalCategory Limits Cohomology Cohomology.Graded Topo
open scoped Classical
noncomputable section
variable {q : ℕ} [NeZero q] {I B : Type}

private def translateHom (H : Subgroup (Lattice q)) (a b : Lattice q) :
    (line a ⟶ GroupAlgebra.carrier H ⊗ line b) ≃ₗ[ℂ]
      (line (a*b⁻¹) ⟶ GroupAlgebra.carrier H) where
  toFun f := {
    mat := fun _ h => f.mat () (h,())
    preserves := fun _ h n => mul_inv_eq_iff_eq_mul.mpr (f.preserves () (h,()) n) }
  invFun f := {
    mat := fun _ j => f.mat () j.1
    preserves := fun _ j n => mul_inv_eq_iff_eq_mul.mp (f.preserves () j.1 n) }
  left_inv f := Map.ext (by rintro ⟨⟩ ⟨_,⟨⟩⟩; rfl)
  right_inv f := Map.ext (by rintro ⟨⟩ _; rfl)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

namespace Chart.Support
variable {C : Chart q I} {v : I → ℕ} (S : C.Support v)

abbrev free (a : Lattice q) := S.algebra.freeObj (charge a).obj

theorem free_rank (a b : Lattice q) :
    Module.finrank ℂ (S.free a ⟶ S.free b) =
      if S.orbit.π a = S.orbit.π b then 1 else 0 := by
  let H := S.subgroup
  refine (S.algebra.freeHomLinear (charge a).obj (S.free b)).finrank_eq.trans ?_
  refine (Linear.homCongr ℂ (Iso.refl (Realize.obj (line a)))
    (Realize.tensorIso (GroupAlgebra.carrier H) (line b))).finrank_eq.trans ?_
  refine (Realize.hom (line a) (GroupAlgebra.carrier H ⊗ line b)).finrank_eq.symm.trans ?_
  refine (translateHom H a b).finrank_eq.trans ?_
  refine (Realize.hom (line (a*b⁻¹)) (GroupAlgebra.carrier H)).finrank_eq.trans ?_
  refine (GroupAlgebra.multiplicity H (a*b⁻¹)).trans ?_
  have e : a*b⁻¹ ∈ H ↔ S.orbit.π a = S.orbit.π b := by
    rw [← mul_inv_eq_one,← map_inv,← map_mul]
    exact (QuotientGroup.eq_one_iff _).symm
  simp only [e]

instance free_simple (a : Lattice q) : Simple (S.free a) :=
  CondensableAlgebra.simple_of_rank _ _ ((S.free_rank a a).trans (ite_eq_left rfl))

theorem free_iso (a b : Lattice q) :
    Nonempty (S.free a ≅ S.free b) ↔ S.orbit.π a = S.orbit.π b := by
  let : HasKernels S.algebra.Modules := Split.kernels S.algebra.inner_inverse
  rw [← finrank_hom_simple_simple_eq_one_iff ℂ,S.free_rank]
  simp

theorem exhaustive (M : S.algebra.Modules) [Simple M] :
    ∃ a, Nonempty (M ≅ S.free a) := by
  exact CondensableAlgebra.free_exhaustive S.algebra.toCondensableAlgebra (fun a => (charge a).obj)
    (fun Y _ => Pointed.exhaustive Y) S.free_simple M

variable {S} {b : I → B} {m : B → B → B} [DecidableEq B]

/-- The columns simultaneously label all simple modules and the lines
of the twisted orbit category. The Hom spaces here are taken in the
actual module category of the center. -/
theorem branching (T : S.Branch b m) (branches : I → B → ℕ) (fusion : B → B → B → ℕ)
    (hb : ∀ i x, branches i x = if b i = x then 1 else 0)
    (hf : ∀ x y z, fusion x y z = if m x y = z then 1 else 0) :
    let X := fun x => S.free (C.c (T.rep x))
    let Y := fun x => TwistedDouble.line S.orbit.twist (T.labels x)
    (∀ x, Simple (X x)) ∧
    (∀ M : S.algebra.Modules, Simple M → ∃ x, Nonempty (M ≅ X x)) ∧
    (∀ x y, Nonempty (X x ≅ X y) ↔ x = y) ∧
    (∀ i x, Module.finrank ℂ (S.free (C.c i) ⟶ X x) = branches i x) ∧
    (∀ x y z, Module.finrank ℂ (Y x ⊗ Y y ⟶ Y z) = fusion x y z) := by
  intro X Y
  refine ⟨fun x => S.free_simple _,?_,?_,?_,?_⟩
  · intro M _
    obtain ⟨a,⟨e⟩⟩ := S.exhaustive M
    obtain ⟨x,h⟩ := T.labels.surjective (S.orbit.π a)
    exact ⟨x,⟨e ≪≫ ((S.free_iso _ _).mpr h.symm).some⟩⟩
  · exact fun x y => (S.free_iso _ _).trans T.labels.injective.eq_iff
  · intro i x
    rw [S.free_rank,hb,← T.image]
    change (if T.labels (b i) = T.labels x then 1 else 0) = _
    simp
  · intro x y z
    rw [hf,TwistedDouble.Electric.line_fusion,← T.product]
    simp

end Chart.Support
end
end WeylLib.Pointed
