import WeylLib.DoubleCornerBasis

/-!
# Classification of Lagrangian algebras in the untwisted double

The stabilizer of a primitive neutral idempotent and multiplication on
the homogeneous corner recover a subgroup boundary. The isomorphism
intertwines the grading, action, multiplication and unit.
-/
namespace WeylLib.Topo.DoubleRep
open CategoryTheory MonoidalCategory MonObj
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]

namespace BoundaryData
variable (B : BoundaryData G)

def channelBasis : Module.Basis ((G ⧸ B.H) × B.H) ℂ B.V := by
  classical
  let := Fintype.ofFinite (G ⧸ B.H)
  exact (Module.Basis.span
    (representative_independent B.H B.ω B.cocycle Quotient.out (transversal B.H))).map
      (LinearEquiv.ofEq _ _ (representative_span B.H B.ω B.cocycle Quotient.out (transversal B.H)))

theorem channelBasis_apply (z : (G ⧸ B.H) × B.H) :
    B.channelBasis z = B.basis z.2 z.1.out⁻¹ := by
  apply Subtype.ext
  unfold channelBasis
  rw [Module.Basis.map_apply]
  classical
  let := Fintype.ofFinite (G ⧸ B.H)
  exact Module.Basis.coe_span_apply (representative_independent B.H B.ω B.cocycle Quotient.out (transversal B.H)) z

end BoundaryData

namespace Corner.Primitive
variable {A : LagrangianAlgebra (DoubleRep G)} {p : A.X.carrier} (h : Primitive A p)
local notation "K" => h.stabilizer
local notation "U" => A.X.data.act
local notation "M" => Corner.mul A

def identify : A.X.carrier ≃ₗ[ℂ] h.data.V :=
  h.basis.equiv h.data.channelBasis (Equiv.refl _)

theorem identify_basis (z : (G ⧸ K) × K) :
    h.identify (h.basis z) = h.data.basis z.2 z.1.out⁻¹ := by
  exact (h.basis.equiv_apply z h.data.channelBasis (Equiv.refl _)).trans (h.data.channelBasis_apply z)

theorem identify_translate (x : K) (t : G) :
    h.identify (U t (h.vector x)) = h.data.basis x t := by
  obtain ⟨⟨i,k⟩,e⟩ := (transversal K).surjective t⁻¹
  change i.out * k.val = t⁻¹ at e
  have eq : t = (k⁻¹ : K).val * i.out⁻¹ := by rw [Subgroup.coe_inv,← mul_inv_rev,e,inv_inv]
  rw [eq,← A.X.data.product _ _ _ (A.X.mem _),h.shift,map_smul,map_smul]
  have b := h.identify_basis (i,source x k⁻¹)
  rw [h.basis_apply,orbit] at b
  rw [b]
  exact (h.data.shift x k⁻¹ i.out⁻¹).symm

def iso : A.X ≅ h.data.A.X := isoOfEquiv h.identify (by
  apply maps_of_comp
  · intro a
    apply h.basis.ext
    rintro ⟨i,x⟩
    change h.identify (A.X.data.grade a (h.basis (i,x))) =
      h.data.A.X.data.grade a (h.identify (h.basis (i,x)))
    refine Eq.trans ?_ (congrArg (h.data.A.X.data.grade a) (h.identify_basis (i,x)).symm)
    refine Eq.trans ?_ (h.data.grade x a i.out⁻¹).symm
    have e := graded A (h.line x).grade i.out⁻¹
    have eq := A.X.data.orthogonal a (source x.val i.out⁻¹) (A.X.mem _)
      (x := U i.out⁻¹ (h.vector x))
    rw [e] at eq
    rw [h.basis_apply,orbit]
    dsimp only
    rw [eq]
    split
    · rename_i he
      rw [h.identify_translate,ite_eq_left he.symm]
    · rename_i he
      rw [map_zero,ite_eq_right (Ne.symm he)]
  · intro t
    apply h.basis.ext
    rintro ⟨i,x⟩
    change h.identify (U t (h.basis (i,x))) = h.data.A.X.data.act t (h.identify (h.basis (i,x)))
    refine Eq.trans ?_ (congrArg (h.data.A.X.data.act t) (h.identify_basis (i,x)).symm)
    refine Eq.trans ?_ (h.data.act x i.out⁻¹ t).symm
    rw [h.basis_apply,orbit]
    dsimp only
    rw [A.X.data.product _ _ _ (A.X.mem _),h.identify_translate])

private theorem coset_ne {i j : G ⧸ K} (ne : i ≠ j) (k : K) :
    i.out⁻¹ ≠ k.val * j.out⁻¹ := by
  intro e
  have a : i.out = j.out * (k⁻¹ : K).val := by rw [Subgroup.coe_inv,← inv_inj,e,
    mul_inv_rev,inv_inv]
  apply ne
  exact (Quotient.out_eq' i).symm.trans ((congrArg (fun g : G => (↑g : G ⧸ K)) a).trans
    ((QuotientGroup.mk_mul_of_mem j.out (k⁻¹ : K).property).trans (Quotient.out_eq' j)))

private theorem disjoint {i j : G ⧸ K} (ne : i ≠ j) (x y : K) :
    M (U i.out⁻¹ (h.vector x)) (U j.out⁻¹ (h.vector y)) = 0 := by
  have diff : U i.out⁻¹ p ≠ U j.out⁻¹ p := by
    intro e
    have mem : i.out⁻¹ * j.out ∈ h.stabilizer := by
      change U (i.out⁻¹ * j.out) p = p
      rw [← A.X.data.product _ _ _ (A.X.mem _),e,act_inv]
    exact h.coset_ne ne ⟨_,mem⟩ (by simp [_root_.mul_assoc])
  have left : M (U i.out⁻¹ (h.vector x)) (U i.out⁻¹ p) = U i.out⁻¹ (h.vector x) := by
    rw [← act_mul,central A h.grade,(h.line _).fixed]
  have right : M (U j.out⁻¹ p) (U j.out⁻¹ (h.vector y)) = U j.out⁻¹ (h.vector y) := by
    rw [← act_mul,(h.line _).fixed]
  rw [← left,← right,assoc,← assoc A (U i.out⁻¹ p),
    (h.act _).orthogonal (h.act _) diff,map_zero,LinearMap.zero_apply,map_zero]

theorem identify_product :
    μ[A.X] ≫ h.iso.hom = (h.iso.hom ⊗ₘ h.iso.hom) ≫ μ[h.data.A.X] := by
  apply eq_of_lin
  apply (h.basis.tensorProduct h.basis).ext
  rintro ⟨⟨i,x⟩,⟨j,y⟩⟩
  rw [Module.Basis.tensorProduct_apply]
  change h.identify (M (h.basis (i,x)) (h.basis (j,y))) = lin μ[h.data.A.X]
    (TensorProduct.map h.identify.toLinearMap h.identify.toLinearMap
      (h.basis (i,x) ⊗ₜ[ℂ] h.basis (j,y)))
  rw [TensorProduct.map_tmul,LinearEquiv.coe_coe,
    h.identify_basis,h.identify_basis,h.basis_apply,h.basis_apply,orbit,orbit]
  dsimp only
  by_cases eq : i = j
  · subst j
    rw [← act_mul,h.product,map_smul,map_smul,h.identify_translate]
    exact (h.data.product x y i.out⁻¹).symm
  · rw [h.disjoint eq,map_zero]
    apply Subtype.ext
    exact ((h.data.prod_eval (h.data.basis x i.out⁻¹) (h.data.basis y j.out⁻¹)).trans
      (separate_cosets h.data.H h.data.ω h.data.cocycle x y _ _ (h.coset_ne eq))).symm

private theorem monoid_of_product {D : LagrangianAlgebra (DoubleRep G)}
    (e : A.X ≅ D.X) (prod : μ[A.X] ≫ e.hom = (e.hom ⊗ₘ e.hom) ≫ μ[D.X]) :
    IsMonHom e.hom := by
  refine ⟨?_,prod⟩
  let x := lin e.inv (unitVec D)
  have hx : lin e.hom x = unitVec D := congrArg (fun f => lin f (unitVec D)) e.inv_hom_id
  have eq := congrArg (fun f => lin f (unitVec A ⊗ₜ[ℂ] x)) prod
  change lin e.hom (M (unitVec A) x) = lin μ[D.X]
    (TensorProduct.map (lin e.hom) (lin e.hom) (unitVec A ⊗ₜ[ℂ] x)) at eq
  rw [TensorProduct.map_tmul,unit_mul,hx] at eq
  have one : lin (η[A.X] ≫ e.hom) (1 : ℂ) = lin η[D.X] (1 : ℂ) :=
    (mul_unit D (lin e.hom (unitVec A))).symm.trans eq.symm
  apply hom_ext
  intro (c : ℂ)
  have rel := congrArg (c • ·) one
  change c • lin (η[A.X] ≫ e.hom) (1 : ℂ) = c • lin η[D.X] (1 : ℂ) at rel
  rw [← map_smul,← map_smul] at rel
  change lin (η[A.X] ≫ e.hom) (c * 1) = lin η[D.X] (c * 1) at rel
  rwa [_root_.mul_one] at rel

theorem monoid_iso : IsMonHom h.iso.hom :=
  monoid_of_product (A := A) (D := h.data.A) h.iso h.identify_product

end Corner.Primitive

/-- Every Lagrangian algebra of the untwisted double is a subgroup
boundary for some normalized two-cocycle. -/
theorem classification (A : LagrangianAlgebra (DoubleRep G)) :
    ∃ B : BoundaryData G, ∃ e : A.X ≅ B.A.X, IsMonHom e.hom := by
  obtain ⟨p,h⟩ := Corner.exists_primitive A
  exact ⟨h.data,h.iso,h.monoid_iso⟩

end
end WeylLib.Topo.DoubleRep
