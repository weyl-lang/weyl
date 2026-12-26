import WeylLib.DoubleObstruction
import Mathlib.LinearAlgebra.Eigenspace.Triangularizable

/-!
# The neutral component of a Lagrangian algebra in a double

A common eigenvector of neutral multiplication determines a primitive
central idempotent. Its translates span the neutral component. The
regular-module splitting forces the pairing between opposite degrees
to be nondegenerate.
-/
namespace WeylLib.Topo.DoubleRep.Corner
open CategoryTheory MonoidalCategory MonObj
open WeylLib.Ribbon.Loop
open scoped TensorProduct
noncomputable section

private theorem eigen {V : Type} [AddCommGroup V] [Module ℂ V] [FiniteDimensional ℂ V]
    {I : Type} (L : I → Module.End ℂ V) (W : Submodule ℂ V)
    (nz : W ≠ ⊥) (stable : ∀ i, ∀ x ∈ W, L i x ∈ W)
    (comm : ∀ i j x, L i (L j x) = L j (L i x)) :
    ∃ x ∈ W, x ≠ 0 ∧ ∀ i, ∃ c : ℂ, L i x = c • x := by
  let P (U : Submodule ℂ V) := U ≤ W ∧ U ≠ ⊥ ∧ ∀ i, ∀ x ∈ U, L i x ∈ U
  obtain ⟨U,⟨le,nzU,inv⟩,minU⟩ := exists_minimalFor_of_wellFoundedLT P
    (fun U => Module.finrank ℂ U) ⟨W,le_rfl,nz,stable⟩
  have : Nontrivial U := Submodule.nontrivial_iff_ne_bot.mpr nzU
  obtain ⟨x,hx,hne⟩ := Submodule.exists_mem_ne_zero_of_ne_bot nzU
  refine ⟨x,le hx,hne,fun i => ?_⟩
  let f := (L i).restrict (fun {x} h => inv i x h)
  obtain ⟨c,hc⟩ := Module.End.exists_eigenvalue f
  let D := U ⊓ (L i).eigenspace c
  have hd : P D := by
    refine ⟨le_trans inf_le_left le,?_,?_⟩
    · obtain ⟨y,hy,ne⟩ := hc.exists_hasEigenvector
      have mem : y.val ∈ D :=
        ⟨y.property,Module.End.mem_eigenspace_iff.mpr (congrArg Subtype.val
          (Module.End.mem_eigenspace_iff.mp hy))⟩
      intro eq
      rw [eq] at mem
      exact ne (Subtype.ext ((Submodule.mem_bot ℂ).mp mem))
    · intro j y hy
      refine ⟨inv _ _ hy.1,Module.End.mem_eigenspace_iff.mpr ?_⟩
      rw [comm,Module.End.mem_eigenspace_iff.mp hy.2,map_smul]
  have eq : D = U := by
    by_contra ne
    have lt := Submodule.finrank_lt_finrank_of_lt (lt_of_le_of_ne (show D ≤ U from inf_le_left) ne)
    exact lt.not_ge (minU hd lt.le)
  have h : x ∈ D := eq.symm ▸ hx
  exact ⟨c,Module.End.mem_eigenspace_iff.mp h.2⟩

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
  (A : LagrangianAlgebra (DoubleRep G))

abbrev mul : A.X.carrier →ₗ[ℂ] Module.End ℂ A.X.carrier := TensorProduct.curry (lin μ[A.X])
abbrev unitVec := lin η[A.X] (1 : ℂ)
local notation "V" => A.X.carrier
local notation "P" => A.X.data.grade
local notation "U" => A.X.data.act
local notation "M" => mul A

theorem assoc (x y z : V) : M (M x y) z = M x (M y z) :=
  congrArg (fun f => lin f ((x ⊗ₜ[ℂ] y) ⊗ₜ[ℂ] z)) (MonObj.mul_assoc A.X)

theorem unit_mul (x : V) : M (unitVec A) x = x :=
  (congrArg (fun f => lin f ((1 : ℂ) ⊗ₜ[ℂ] x)) (MonObj.one_mul A.X)).trans (one_smul ℂ x)

theorem mul_unit (x : V) : M x (unitVec A) = x :=
  (congrArg (fun f => lin f (x ⊗ₜ[ℂ] (1 : ℂ))) (MonObj.mul_one A.X)).trans (one_smul ℂ x)

theorem unit_ne : unitVec A ≠ 0 := by
  intro h
  apply A.toCondensableAlgebra.unit_ne_zero
  apply hom_ext
  intro (x : ℂ)
  change lin η[A.X] (x : ℂ) = 0
  have eq := map_smul (lin η[A.X]) (x : ℂ) (1 : ℂ)
  change lin η[A.X] ((x : ℂ) * 1) = (x : ℂ) • unitVec A at eq
  rw [_root_.mul_one,h,smul_zero] at eq
  exact eq

theorem unit_grade : P 1 (unitVec A) = unitVec A := by
  have h := (η[A.X]).property.1 1 (1 : ℂ)
  change lin η[A.X] ((if (1 : G) = 1 then (LinearMap.id : Module.End ℂ ℂ) else 0) 1) = _ at h
  rw [ite_eq_left rfl] at h
  exact h.symm

theorem act_mul (t : G) (x y : V) : U t (M x y) = M (U t x) (U t y) := by
  have h := (μ[A.X]).property.2 t (x ⊗ₜ[ℂ] y)
  change lin μ[A.X] (TensorProduct.map (U t) (U t) (x ⊗ₜ[ℂ] y)) = _ at h
  erw [TensorProduct.map_tmul] at h
  exact h.symm

theorem act_inv (t : G) (x : V) : U t (U t⁻¹ x) = x := by
  rw [A.X.data.product _ _ x (A.X.mem _),inv_mul_cancel,A.X.data.identity _ (A.X.mem _)]

theorem act_ne (t : G) {x : V} (h : x ≠ 0) : U t x ≠ 0 := by
  intro e
  have c := act_inv A t⁻¹ x
  rw [inv_inv,e,map_zero] at c
  exact h c.symm

theorem graded {g : G} {x : V} (hx : P g x = x) (t : G) :
    P (source g t) (U t x) = U t x := by
  rw [A.X.data.covariance _ _ x (A.X.mem _),hx]

theorem braid {g : G} {x : V} (hx : P g x = x) (y : V) : M y x = M x (U g y) := by
  have h := congrArg (fun f => lin f (y ⊗ₜ[ℂ] x)) (IsCommMonObj.mul_comm A.X)
  change lin μ[A.X] (DoubleModule.crossing A.X.data A.X.data (y ⊗ₜ[ℂ] x)) = _ at h
  have e := DoubleModule.cross_grade A.X.data A.X.data y x (A.X.mem x) g
  rw [hx] at e
  rw [e] at h
  exact h.symm

theorem central {x : V} (hx : P 1 x = x) (y : V) : M y x = M x y := by
  rw [braid A hx,A.X.data.identity _ (A.X.mem _)]

theorem grade_mul {g : G} {x : V} (hx : P g x = x) (y : V) (a : G) :
    P a (M x y) = M x (P (g⁻¹*a) y) := by
  have h := (μ[A.X]).property.1 a (x ⊗ₜ[ℂ] y)
  change lin μ[A.X] (DoubleModule.pairGrade A.X.data A.X.data a (x ⊗ₜ[ℂ] y)) = _ at h
  rw [DoubleModule.pairGrade,LinearMap.sum_apply,Finset.sum_eq_single_of_mem g (Finset.mem_univ _)] at h
  · erw [TensorProduct.map_tmul,hx] at h
    exact h.symm
  · intro b _ ne
    have e := A.X.data.orthogonal b g x (A.X.mem _)
    rw [hx,ite_eq_right ne] at e
    erw [TensorProduct.map_tmul,e,TensorProduct.zero_tmul]

theorem mul_grade {g h : G} {x y : V} (hx : P g x = x) (hy : P h y = y) :
    P (g*h) (M x y) = M x y := by rw [grade_mul A hx, inv_mul_cancel_left,hy]

theorem grade_mul_right {g : G} {x : V} (hx : P g x = x) (y : V) (a : G) :
    P a (M y x) = M (P (a*g⁻¹) y) x := by
  have h := (μ[A.X]).property.1 a (y ⊗ₜ[ℂ] x)
  change lin μ[A.X] (DoubleModule.pairGrade A.X.data A.X.data a (y ⊗ₜ[ℂ] x)) = _ at h
  rw [DoubleModule.pairGrade,LinearMap.sum_apply,
    Finset.sum_eq_single_of_mem (a*g⁻¹) (Finset.mem_univ _)] at h
  · erw [TensorProduct.map_tmul, mul_inv_rev, inv_inv,_root_.mul_assoc,inv_mul_cancel,
      _root_.mul_one,hx] at h
    exact h.symm
  · intro b _ ne
    have bad : b⁻¹ * a ≠ g := fun e => ne (by rw [← e]; group)
    have e := A.X.data.orthogonal (b⁻¹*a) g x (A.X.mem _)
    rw [hx,ite_eq_right bad] at e
    erw [TensorProduct.map_tmul,e,TensorProduct.tmul_zero]

/-- The orbit of any nonzero homogeneous vector generates the algebra
as a left ideal. -/
theorem generates {g : G} {x : V} (hx : P g x = x) (ne : x ≠ 0)
    (W : Submodule ℂ V) (base : ∀ y t, M y (U t x) ∈ W) (v : V) : v ∈ W := by
  let z : A.X.data.space := ⟨x,A.X.mem _⟩
  let f : reg G ⟶ A.X := ⟨A.X.data.extend z,(A.X.data.extend_mem z).2⟩
  have hf : f ≠ 0 := by
    intro eq
    have ev : A.X.value f = x :=
      congrArg Subtype.val (A.X.data.evaluation.apply_symm_apply z)
    exact ne (ev.symm.trans (by rw [eq,map_zero]))
  obtain ⟨s,hs⟩ := A.toCondensableAlgebra.generates hf
  have all (a : V ⊗[ℂ] DoubleModule.RegularSpace G) : lin (A.X ◁ f ≫ μ[A.X]) a ∈ W := by
    induction a using TensorProduct.inductionOn with
    | add _ _ ha hb => rw [map_add]; exact W.add_mem ha hb
    | tmul y b =>
      change lin μ[A.X] (TensorProduct.map LinearMap.id (lin f) (y ⊗ₜ[ℂ] b)) ∈ W
      rw [TensorProduct.map_tmul]
      change M y (∑ p : G × G, b p • U p.2 (P p.1 x)) ∈ W
      rw [map_sum]
      apply W.sum_mem
      intro p _
      have e := A.X.data.orthogonal p.1 g x (A.X.mem _)
      rw [hx] at e
      rw [e]
      split
      · rw [map_smul]; exact W.smul_mem _ (base y _)
      · simp
  have h := all (lin s v)
  change lin (s ≫ A.X ◁ f ≫ μ[A.X]) v ∈ W at h
  rwa [hs,lin_id] at h

theorem neutral_act {x : V} (hx : P 1 x = x) (t : G) : P 1 (U t x) = U t x := by
  simpa [source] using graded A hx t

theorem opposite {g : G} {x : V} (hx : P g x = x) (ne : x ≠ 0) :
    ∃ y, P g⁻¹ y = y ∧ M y x ≠ 0 := by
  by_contra! bad
  apply unit_ne A
  rw [← unit_grade A]
  apply (LinearMap.mem_ker (f := P 1)).mp
  apply generates A hx ne
  intro y t
  apply LinearMap.mem_ker.mpr
  have h : P 1 (M (U t⁻¹ y) x) = 0 := by
    rw [grade_mul_right A hx, _root_.one_mul,bad _]
    rw [A.X.data.orthogonal _ _ _ (A.X.mem _),ite_eq_left rfl]
  have e := A.X.data.covariance 1 t (M (U t⁻¹ y) x) (A.X.mem _)
  rw [h,map_zero,act_mul,act_inv,show source 1 t = 1 by simp [source]] at e
  exact e

structure Primitive (p : V) : Prop where
  grade : P 1 p = p
  ne : p ≠ 0
  idem : M p p = p
  simple : ∀ y, P 1 y = y → ∃ c : ℂ, M y p = c • p

theorem exists_primitive : ∃ p, Primitive A p := by
  let W := (P 1).eigenspace 1
  have mem (x : V) : x ∈ W ↔ P 1 x = x := by simp [W]
  have nz : W ≠ ⊥ := by
    intro e
    have h := (mem _).mpr (unit_grade A)
    rw [e] at h
    exact unit_ne A ((Submodule.mem_bot ℂ).mp h)
  obtain ⟨x,hx,ne,scalar⟩ := eigen (fun i : W => M i.val) W nz
    (fun i x h => (mem _).mpr (by
      simpa using mul_grade A ((mem _).mp i.property) ((mem _).mp h)))
    (fun i j x => by rw [← assoc,← assoc A j.val, central A ((mem _).mp j.property)])
  have gx := (mem x).mp hx
  have eig (y : V) (hy : P 1 y = y) := scalar ⟨y,(mem _).mpr hy⟩
  have nn : M x x ≠ 0 := by
    intro nil
    have zero (t : G) : M (U t x) x = 0 := by
      obtain ⟨c,hc⟩ := eig _ (neutral_act A gx t)
      have sq := congrArg (U t) nil
      rw [act_mul,map_zero] at sq
      have e := assoc A (U t x) (U t x) x
      rw [sq,map_zero,LinearMap.zero_apply,hc,map_smul,hc,smul_smul] at e
      have hz := (smul_eq_zero.mp e.symm).resolve_right ne
      rw [hc,mul_self_eq_zero.mp hz,zero_smul]
    have h := generates A gx ne (M x).ker (by
      intro y t
      apply LinearMap.mem_ker.mpr
      rw [← assoc,← central A gx y,assoc,central A (neutral_act A gx t),zero,map_zero])
      (unitVec A)
    rw [LinearMap.mem_ker,mul_unit] at h
    exact ne h
  obtain ⟨c,hc⟩ := eig x gx
  have nc : c ≠ 0 := fun e => nn (hc.trans (by rw [e,zero_smul]))
  refine ⟨c⁻¹ • x,by rw [map_smul,gx],smul_ne_zero (inv_ne_zero nc) ne,?_,?_⟩
  · rw [map_smul,map_smul,LinearMap.smul_apply,hc,inv_smul_smul₀ nc]
  · intro y hy
    obtain ⟨d,hd⟩ := eig y hy
    exact ⟨d,by rw [map_smul,hd,smul_comm]⟩

variable {A} {p : A.X.carrier} (h : Primitive A p)
namespace Primitive

include h

theorem act (t : G) : Primitive A (U t p) := by
  refine ⟨neutral_act A h.grade t,act_ne A t h.ne,by rw [← act_mul,h.idem],?_⟩
  intro y hy
  obtain ⟨c,hc⟩ := h.simple _ (neutral_act A hy t⁻¹)
  apply_fun (U t) at hc
  rw [act_mul,act_inv,map_smul] at hc
  exact ⟨c,hc⟩

theorem orthogonal {q : V} (k : Primitive A q) (ne : q ≠ p) : M q p = 0 := by
  obtain ⟨c,hc⟩ := h.simple q k.grade
  obtain ⟨d,hd⟩ := k.simple p h.grade
  rw [central A k.grade] at hd
  by_contra nz
  have eq : c = 1 := by
    apply smul_left_injective ℂ nz
    dsimp only
    rw [one_smul,← map_smul,← hc,← assoc,k.idem]
  have ed : d = 1 := by
    apply smul_left_injective ℂ nz
    dsimp only
    rw [one_smul,central A h.grade,← map_smul,← hd,
      central A h.grade q,← assoc,h.idem]
  exact ne (by rw [eq,one_smul] at hc; rw [ed,one_smul] at hd; exact hd.symm.trans hc)

def stabilizer (_h : Primitive A p) : Subgroup G where
  carrier := {t | U t p = p}
  one_mem' := A.X.data.identity p (A.X.mem _)
  mul_mem' {t u} ht hu := by
    change U (t*u) p = p
    rw [← A.X.data.product t u p (A.X.mem _),show U t p = p from ht]
    exact hu
  inv_mem' {t} ht := by
    have e := act_inv A t⁻¹ p
    rw [inv_inv,show U t p = p from ht] at e
    exact e

end Primitive

structure Line (A : LagrangianAlgebra (DoubleRep G)) (p : A.X.carrier) (g : G) (x : A.X.carrier) :
    Prop where
  grade : A.X.data.grade g x = x
  fixed : mul A p x = x

namespace Line
variable {g b : G} {x y : A.X.carrier}

theorem mul_line (hx : Line A p g x) (hy : Line A p b y) : Line A p (g*b) (M x y) :=
  ⟨mul_grade A hx.grade hy.grade,by rw [← assoc,hx.fixed]⟩

include h in
theorem support (hx : Line A p g x) (ne : x ≠ 0) : g ∈ h.stabilizer := by
  change U g p = p
  by_contra bad
  have e := braid A hx.grade p
  rw [hx.fixed] at e
  apply ne
  calc
    x = M x (U g p) := e
    _ = M (M x p) (U g p) := by rw [central A h.grade,hx.fixed]
    _ = 0 := by rw [assoc,central A (h.act g).grade,h.orthogonal (h.act g) bad,map_zero]

include h in
theorem dual (hx : Line A p g x) (ne : x ≠ 0) :
    ∃ y, P g⁻¹ y = y ∧ M y x = p := by
  obtain ⟨y,hy,nz⟩ := opposite A hx.grade ne
  have e : P 1 (M y x) = M y x := by simpa using mul_grade A hy hx.grade
  obtain ⟨c,hc⟩ := h.simple _ e
  rw [assoc,central A h.grade,hx.fixed] at hc
  have cn : c ≠ 0 := fun k => nz (by rw [hc,k,zero_smul])
  exact ⟨c⁻¹ • y,by rw [map_smul,hy],by rw [map_smul,LinearMap.smul_apply,hc,inv_smul_smul₀ cn]⟩

include h in
theorem product_ne (hx : Line A p g x) (hy : Line A p b y) (nx : x ≠ 0) (ny : y ≠ 0) :
    M x y ≠ 0 := by
  obtain ⟨z,_,e⟩ := hx.dual h nx
  intro bad
  have eq := assoc A z x y
  rw [e,hy.fixed,bad,map_zero] at eq
  exact ny eq

include h in
theorem proportional (hx : Line A p g x) (hy : Line A p g y) (nx : x ≠ 0) :
    ∃ c : ℂ, y = c • x := by
  obtain ⟨z,hz,e⟩ := hx.dual h nx
  let w := U g z
  have hw : P g⁻¹ w = w := by simpa [source] using graded A hz g
  have eq : M x w = p := (braid A hx.grade z).symm.trans e
  have neutral : P 1 (M w y) = M w y := by simpa using mul_grade A hw hy.grade
  obtain ⟨c,hc⟩ := h.simple _ neutral
  rw [assoc,central A h.grade,hy.fixed] at hc
  exact ⟨c,by rw [← hy.fixed,← eq,assoc,hc,map_smul,central A h.grade,hx.fixed]⟩

end Line
end
end WeylLib.Topo.DoubleRep.Corner
