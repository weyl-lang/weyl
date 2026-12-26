import Mathlib.LinearAlgebra.Dimension.OrzechProperty
import WeylLib.DoubleCorner
import WeylLib.DoubleAlgebra

/-!
# From a primitive corner to a subgroup and a normalized cocycle

The translates of at most one vector per stabilizer degree span the
algebra. Maximal dimension makes these vectors a basis, so no stabilizer
degree can be absent. Multiplication gives the cocycle and braided
commutativity recovers the action on that basis.
-/
namespace WeylLib.Topo.DoubleRep.Corner
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
  {A : LagrangianAlgebra (DoubleRep G)}

theorem dimension (A : LagrangianAlgebra (DoubleRep G)) :
    Module.finrank ℂ A.X.carrier = Fintype.card G := by
  have eq := A.maximal
  rw [(fiber G).regular.global_dimension inferInstance] at eq
  change (Module.finrank ℂ A.X.carrier : ℝ)^2 = (Module.finrank ℂ (G × G → ℂ) : ℝ) at eq
  simp [Fintype.card_prod,← sq] at eq
  exact_mod_cast eq

namespace Primitive
variable {p : A.X.carrier} (h : Primitive A p)
local notation "V" => A.X.carrier
local notation "P" => A.X.data.grade
local notation "U" => A.X.data.act
local notation "M" => mul A
local notation "K" => h.stabilizer

private theorem pick (x : K) :
    ∃ v : V, Line A p x.val v ∧ (x = 1 → v = p) ∧
      ∀ y, Line A p x.val y → ∃ c : ℂ, y = c • v := by
  by_cases hx : x = 1
  · subst x
    have hp : Line A p 1 p := ⟨h.grade,h.idem⟩
    exact ⟨p,hp,fun _ => rfl,fun _ hy => hp.proportional h hy h.ne⟩
  by_cases e : ∃ v : V, Line A p x.val v ∧ v ≠ 0
  · obtain ⟨v,hv,ne⟩ := e
    exact ⟨v,hv,fun z => (hx z).elim,fun _ hy => hv.proportional h hy ne⟩
  push Not at e
  exact ⟨0,⟨map_zero _,map_zero _⟩,fun z => (hx z).elim,fun y hy => ⟨0,by rw [e _ hy,zero_smul]⟩⟩

def vector (x : K) : V := (h.pick x).choose

theorem line (x : K) : Line A p x.val (h.vector x) := (h.pick x).choose_spec.1

theorem vec_one : h.vector 1 = p := (h.pick 1).choose_spec.2.1 rfl

def orbit (z : (G ⧸ K) × K) := U z.1.out⁻¹ (h.vector z.2)

theorem spans : ⊤ ≤ Submodule.span ℂ (Set.range h.orbit) := by
  let W := Submodule.span ℂ (Set.range h.orbit)
  have one (i : G ⧸ K) (y : V) : U i.out⁻¹ (M p y) ∈ W := by
    rw [← A.X.data.total y (A.X.mem _),map_sum,map_sum]
    apply W.sum_mem
    intro g _
    let x := M p (P g y)
    have hx : Line A p g x := by
      constructor
      · dsimp only [x]
        rw [grade_mul A h.grade,inv_one,one_mul,A.X.data.orthogonal _ _ _ (A.X.mem _),ite_eq_left rfl]
      · dsimp only [x]; rw [← assoc,h.idem]
    change U i.out⁻¹ x ∈ W
    by_cases ne : x = 0
    · rw [ne,map_zero]; exact W.zero_mem
    let k : K := ⟨g,hx.support h ne⟩
    obtain ⟨c,hc⟩ := (h.pick k).choose_spec.2.2 x hx
    rw [hc,map_smul]
    exact W.smul_mem _ (Submodule.subset_span ⟨(i,k),rfl⟩)
  intro v _
  apply generates A h.grade h.ne W _ v
  intro y t
  obtain ⟨⟨i,k⟩,e⟩ := (transversal K).surjective t⁻¹
  change i.out * k.val = t⁻¹ at e
  have ehr : U t p = U i.out⁻¹ p := by
    have a := congrArg Inv.inv e
    rw [mul_inv_rev, inv_inv] at a
    rw [← a,← A.X.data.product _ _ p (A.X.mem _),show U k.val⁻¹ p = p from h.stabilizer.inv_mem k.property]
  have hyp := one i (U i.out y)
  rw [act_mul,show U i.out⁻¹ (U i.out y) = y by simpa using act_inv A i.out⁻¹ y] at hyp
  rw [ehr,central A (h.act _).grade]
  exact hyp

def basis : Module.Basis ((G ⧸ K) × K) ℂ V := by
  classical
  letI := Fintype.ofFinite (G ⧸ K)
  exact basisOfTopLeSpanOfCardEqFinrank h.orbit h.spans
    ((Fintype.card_congr (Equiv.ofBijective _ (transversal K))).trans (dimension A).symm)

theorem basis_apply (z : (G ⧸ K) × K) : h.basis z = h.orbit z := by simp [basis]

theorem vector_ne (k : K) : h.vector k ≠ 0 := by
  intro e
  apply h.basis.ne_zero ((↑(1 : G) : G ⧸ K), k)
  rw [h.basis_apply,orbit]
  dsimp only
  rw [e,map_zero]

private theorem scalar (x y : K) :
    ∃ c : ℂˣ, M (h.vector x) (h.vector y) = (c : ℂ) • h.vector (x*y) := by
  obtain ⟨c,hc⟩ := (h.line (x*y)).proportional h ((h.line x).mul_line (h.line y)) (h.vector_ne _)
  have nz := (h.line x).product_ne h (h.line y) (h.vector_ne _) (h.vector_ne _)
  exact ⟨Units.mk0 c (fun e => nz (by rw [hc,e,zero_smul])),hc⟩

def cocycle (x y : K) := (h.scalar x y).choose

theorem product (x y : K) :
    M (h.vector x) (h.vector y) = (h.cocycle x y : ℂ) • h.vector (x*y) :=
  (h.scalar x y).choose_spec

theorem normalized (x : K) : h.cocycle 1 x = 1 := by
  have eq := h.product 1 x
  rw [h.vec_one,(h.line x).fixed,one_mul] at eq
  exact Units.ext (smul_left_injective ℂ (h.vector_ne x) (eq.symm.trans (one_smul ℂ _).symm))

theorem law (x y z : K) :
    h.cocycle x y * h.cocycle (x*y) z = h.cocycle y z * h.cocycle x (y*z) := by
  have eq := assoc A (h.vector x) (h.vector y) (h.vector z)
  rw [h.product,h.product y,map_smul,LinearMap.smul_apply,map_smul,
    h.product,h.product,mul_assoc,smul_smul,smul_smul] at eq
  exact Units.ext (smul_left_injective ℂ (h.vector_ne _) eq)

def data : BoundaryData G := by
  classical
  exact ⟨K,h.cocycle,h.law,h.normalized⟩

theorem shift (x t : K) :
    U t.val (h.vector x) = (phase h.cocycle x t : ℂ) • h.vector (source x t) := by
  let y := U t.val (h.vector x)
  have fix : M p y = y := by
    have e := congrArg (U t.val) (h.line x).fixed
    rw [act_mul,show U t.val p = p from t.property] at e
    exact e
  have eq := braid A (h.line t).grade (h.vector x)
  rw [h.product] at eq
  have mulEq : M (h.vector t) y =
      M (h.vector t) ((phase h.cocycle x t : ℂ) • h.vector (source x t)) := by
    rw [← show (h.cocycle x t : ℂ) • h.vector (x*t) = M (h.vector t) y from eq,
      map_smul,h.product,smul_smul,phase,Units.val_div_eq_div_val,
      div_mul_cancel₀ _ (Units.ne_zero _),show t * source x t = x*t by simp [source,mul_assoc]]
  obtain ⟨w,_,hw⟩ := (h.line t).dual h (h.vector_ne t)
  apply_fun (M w) at mulEq
  rw [← assoc,← assoc,hw,fix,map_smul,(h.line _).fixed] at mulEq
  exact mulEq

end Primitive
end
end WeylLib.Topo.DoubleRep.Corner
