import WeylLib.DoubleAlgebra
import WeylLib.DoubleLiftTrace
import Mathlib.LinearAlgebra.Dimension.OrzechProperty

/-!
# A finite presentation of the actual boundary algebra

Index the channels by a transversal and a subgroup element. Every vector
is a linear combination of these channels. The dimension formula makes
them a basis, so an intertwiner can be constructed directly on them.
-/
namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory MonObj
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B C : BoundaryData G} {n : ℕ}

/-- In the channel indexed by i, g i is the inverse coset representative
and x i is the internal subgroup element. The code is a total table with
no conditions imposed outside the subgroup. -/
structure Channels (B : BoundaryData G) (n : ℕ) where
  x : Fin n → G
  g : Fin n → G
  code : G → G → Fin n
  member : ∀ i, x i ∈ B.H
  card : n = Fintype.card G
  cover : ∀ a, a ∈ B.H → ∀ t, let i := code a t
    t * (g i)⁻¹ ∈ B.H ∧ source a (t * (g i)⁻¹) = x i
  apart : ∀ i j, g i ≠ g j → g i * (g j)⁻¹ ∉ B.H
  closed : ∀ i j, g i = g j → let k := code (x i * x j) (g i)
    g k = g i ∧ x k = x i * x j

namespace Channels

variable (P : B.Channels n)

def elt (i : Fin n) : B.H := ⟨P.x i,P.member i⟩

def vec (i : Fin n) : B.V := B.basis (P.elt i) (P.g i)

def deg (i : Fin n) := source (P.x i) (P.g i)
def move (i : Fin n) (t : G) := P.code (P.x i) (P.g i * t)
def mul (i j : Fin n) := P.code (P.x i * P.x j) (P.g i)

def correction (a : B.H) (t : G) : B.H :=
  ⟨t * (P.g (P.code a t))⁻¹,(P.cover a a.property t).1⟩

lemma reduce (a : B.H) (t : G) :
    B.basis a t = (phase B.ω a (P.correction a t) : ℂ) • P.vec (P.code a t) := by
  have h := B.shift a (P.correction a t) (P.g (P.code a t))
  rw [show (P.correction a t).val * P.g (P.code a t) = t from inv_mul_cancel_right _ _,
    show source a (P.correction a t) = P.elt (P.code a t) from
      Subtype.ext (P.cover a a.property t).2] at h
  exact h

lemma spans : ⊤ ≤ Submodule.span ℂ (Set.range P.vec) := by
  rintro ⟨v,hv⟩ hvtop
  clear hvtop
  induction hv using Submodule.span_induction with
  | mem u hu =>
    obtain ⟨⟨a,t⟩,rfl⟩ := hu
    change B.basis a t ∈ _
    rw [P.reduce]
    exact Submodule.smul_mem _ _ (Submodule.subset_span ⟨_,rfl⟩)
  | zero => exact Submodule.zero_mem _
  | add _ _ _ _ ha hb => exact Submodule.add_mem _ ha hb
  | smul c _ _ ha => exact Submodule.smul_mem _ c ha

lemma dimension (B : BoundaryData G) : Module.finrank ℂ B.V = Fintype.card G := by
  classical
  let := Fintype.ofFinite (G ⧸ B.H)
  exact channel_dimension B.H B.ω B.cocycle Quotient.out (transversal B.H)

def basis : Module.Basis (Fin n) ℂ B.V :=
  basisOfTopLeSpanOfCardEqFinrank P.vec P.spans
    ((Fintype.card_fin n).trans (P.card.trans (dimension B).symm))

@[simp] lemma basis_eq (i : Fin n) : P.basis i = P.vec i := by simp [basis]

lemma grade (i : Fin n) (a : G) :
    B.A.X.data.grade a (P.vec i) = if P.deg i = a then P.vec i else 0 :=
  B.grade _ _ _

lemma homogeneous (i : Fin n) : B.A.X.data.grade (P.deg i) (P.vec i) = P.vec i :=
  (P.grade _ _).trans (ite_eq_left rfl)

def factor (i : Fin n) (t : G) : ℂ :=
  phase B.ω (P.elt i) (P.correction (P.elt i) (P.g i * t))

lemma act (i : Fin n) (t : G) :
    B.A.X.data.act t (P.vec i) = P.factor i t • P.vec (P.move i t) := by
  rw [vec,B.act,P.reduce]
  rfl

lemma product (i j : Fin n) :
    lin μ[B.A.X] (P.vec i ⊗ₜ[ℂ] P.vec j) =
      if P.g i = P.g j then (B.ω (P.elt i) (P.elt j) : ℂ) • P.vec (P.mul i j) else 0 := by
  split
  next eq =>
    have table := P.closed i j eq
    have h : P.elt (P.mul i j) = P.elt i * P.elt j := Subtype.ext table.2
    unfold vec
    rw [← eq,B.product,h,show P.g (P.mul i j) = P.g i from table.1]
  next ne =>
    apply Subtype.ext
    rw [B.prod_eval]
    apply separate_cosets _ _ B.cocycle
    intro k e
    apply P.apart i j ne
    rw [e,mul_inv_cancel_right]
    exact k.property

lemma ext {V : Type} [AddCommGroup V] [Module ℂ V] {f g : B.V →ₗ[ℂ] V}
    (h : ∀ i, f (P.vec i) = g (P.vec i)) : f = g := P.basis.ext (by simpa using h)

lemma tensor_ext {V : Type} [AddCommGroup V] [Module ℂ V] {f g : B.V ⊗[ℂ] B.V →ₗ[ℂ] V}
    (h : ∀ i j, f (P.vec i ⊗ₜ[ℂ] P.vec j) = g (P.vec i ⊗ₜ[ℂ] P.vec j)) : f = g := by
  apply (P.basis.tensorProduct P.basis).ext
  rintro ⟨i,j⟩
  simpa [Module.Basis.tensorProduct_apply] using h i j

end Channels

/-- Surjective multiplicative isomorphisms preserve the unit. -/
def algebraIso {X Y : Mon (DoubleRep G)} (e : X.X ≅ Y.X)
    (mul : μ[X.X] ≫ e.hom = (e.hom ⊗ₘ e.hom) ≫ μ[Y.X]) : X ≅ Y := by
  refine Mon.mkIso e ?_ mul
  have left : (η[X.X] ≫ e.hom) ▷ Y.X ≫ μ[Y.X] = (λ_ Y.X).hom := by
    apply (cancel_epi ((𝟙_ (DoubleRep G)) ◁ e.hom)).mp
    rw [← Category.assoc,← MonoidalCategory.tensorHom_def',
      show ((η[X.X] ≫ e.hom) ⊗ₘ e.hom) = η[X.X] ▷ X.X ≫ (e.hom ⊗ₘ e.hom) by
        rw [← tensorHom_id, tensorHom_comp_tensorHom, Category.id_comp],
      Category.assoc,← mul,← Category.assoc,MonObj.one_mul,leftUnitor_naturality]
  apply (cancel_epi (λ_ (𝟙_ (DoubleRep G))).hom).mp
  calc
    _ = ((η[X.X] ≫ e.hom) ⊗ₘ η[Y.X]) ≫ μ[Y.X] := by
      rw [MonoidalCategory.tensorHom_def, Category.assoc, MonObj.mul_one, rightUnitor_naturality, unitors_equal]
    _ = _ := by rw [MonoidalCategory.tensorHom_def', Category.assoc, left, leftUnitor_naturality]

end
end WeylLib.Topo.DoubleRep.BoundaryData
