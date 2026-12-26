import WeylLib.DoubleModulesCorner

namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct MonObj
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]

/-- Restrict to degree one, with the original right G-action. -/
def magnetic (B : BoundaryData G) : Corner B .magnetic where
  proj M := M.X.data.grade 1
  op M := M.X.data.act
  idem M v := (M.X.data.orthogonal 1 1 _ (M.X.mem v)).trans (ite_eq_left rfl)
  comm M a v := by simpa [source] using M.X.data.covariance 1 a v (M.X.mem v)
  laws M := ⟨fun v => M.X.data.identity _ (M.X.mem v),
    fun a b v => M.X.data.product a b v (M.X.mem v)⟩
  natural f := f.hom.property.1 _
  op_nat f := f.hom.property.2

namespace Magnetic
variable {B : BoundaryData G} (all : ∀ x : G, x ∈ B.H)
  (M : B.Modules) {N : B.Modules}

abbrev shiftBy (g : G) := actOn M (⟨g,all g⟩ : B.H) 1
abbrev phaseOf (g h : G) := B.ω ⟨g,all g⟩ ⟨h,all h⟩

theorem product (g h : G) (v : M.X.carrier) :
    shiftBy all M g (shiftBy all M h v) = (phaseOf all g h : ℂ) • shiftBy all M (g*h) v :=
  actOn_mul M _ _ _ v

theorem grade (g a : G) (v : M.X.carrier) :
    M.X.data.grade a (shiftBy all M g v) = shiftBy all M g (M.X.data.grade (g⁻¹*a) v) := by
  simpa only [source,inv_one,one_mul,mul_one] using
    actOn_grade M (⟨g,all g⟩ : B.H) 1 a v

theorem shift_one (v : M.X.carrier) : shiftBy all M 1 v = v := by
  let rep : Unit → G := fun _ => 1
  have cosets : Function.Bijective (fun p : Unit × B.H => rep p.1 * p.2.val) := by
    constructor
    · rintro ⟨_,a⟩ ⟨_,b⟩ h
      exact Prod.ext rfl (Subtype.ext (mul_left_cancel h))
    · exact fun g => ⟨((),⟨g,all g⟩),one_mul g⟩
  have e : B.basis 1 1 = lin η[B.A.X] (1 : ℂ) := by
    apply Subtype.ext
    rw [unit_eval]
    simpa [basis,rep] using block_unit _ _ B.cocycle rep cosets B.normalized
  change operation M (B.basis 1 1) v = _
  rw [e]
  exact operation_one M v

/-- Every homogeneous component comes from the neutral one. -/
theorem generated (W : Type) [AddCommGroup W] [Module ℂ W]
    (u v : M.X.carrier →ₗ[ℂ] W)
    (base : ∀ g w, M.X.data.grade 1 w = w → u (shiftBy all M g w) = v (shiftBy all M g w)) :
    u = v := by
  apply LinearMap.ext
  intro x
  rw [← M.X.data.total x (M.X.mem x),map_sum,map_sum]
  apply Finset.sum_congr rfl
  intro a _
  have e := base a (shiftBy all M a⁻¹ (M.X.data.grade a x)) (by
    rw [grade,inv_inv,mul_one,M.X.data.orthogonal _ _ _ (M.X.mem _),ite_eq_left rfl])
  rw [product,mul_inv_cancel,shift_one,map_smul,map_smul] at e
  exact smul_right_injective W (Units.ne_zero _) e

theorem channel (x : B.H) (g : G) (v : M.X.carrier) :
    actOn M x g v = (phase B.ω x ⟨g,all g⟩ : ℂ) • shiftBy all M (source x.val g) v := by
  have h := B.shift x ⟨g,all g⟩ 1
  rw [mul_one] at h
  unfold actOn
  rw [h,map_smul]
  rfl

variable {M}
include all in
theorem faithful : B.magnetic.functor.Faithful where
  map_injective {M N} f g e := by
    apply Mod.Hom.ext
    apply eq_of_lin
    apply generated all
    intro a x hx
    have h := B.magnetic.map_inj f g e x
    change lin f.hom (M.X.data.grade 1 x) = lin g.hom (M.X.data.grade 1 x) at h
    rw [hx] at h
    unfold shiftBy
    rw [actOn_natural,actOn_natural,h]

variable (f : B.magnetic.functor.obj M ⟶ B.magnetic.functor.obj N)

/-- Transport a neutral map along the homogeneous, projectively invertible
channels. The inverse coefficient is essential for twisted subgroup algebras. -/
def lift : M.X.carrier →ₗ[ℂ] N.X.carrier :=
  ∑ a : G, ((phaseOf all a⁻¹ a : ℂ)⁻¹) •
    (shiftBy all N a).comp ((B.magnetic.extendByZero f).comp (shiftBy all M a⁻¹))

theorem component (a : G) (v : M.X.carrier) (hv : M.X.data.grade 1 v = v) :
    lift all f (shiftBy all M a v) = shiftBy all N a (B.magnetic.extendByZero f v) := by
  rw [lift,LinearMap.sum_apply,Finset.sum_eq_single_of_mem a (Finset.mem_univ _)]
  · rw [LinearMap.smul_apply,LinearMap.comp_apply,LinearMap.comp_apply,product,inv_mul_cancel,
      shift_one,map_smul,map_smul,inv_smul_smul₀ (Units.ne_zero _)]
  · intro t _ ht
    have ne : a⁻¹*t ≠ 1 := fun e => ht (inv_mul_eq_one.mp e).symm
    have z : M.X.data.grade (a⁻¹*t) v = 0 := by
      simpa only [hv,ite_eq_right ne] using M.X.data.orthogonal (a⁻¹*t) 1 v (M.X.mem v)
    rw [LinearMap.smul_apply,LinearMap.comp_apply,LinearMap.comp_apply,
        ← B.magnetic.right f]
    change _ • shiftBy all N t (B.magnetic.extendByZero f (M.X.data.grade 1 _)) = _
    rw [grade,inv_inv,mul_one,grade,z,map_zero,
      map_zero,map_zero,map_zero,smul_zero]

theorem grade_comm (a : G) (v : M.X.carrier) :
    lift all f (M.X.data.grade a v) = N.X.data.grade a (lift all f v) := by
  refine LinearMap.congr_fun (generated all M N.X.carrier
    ((lift all f).comp (M.X.data.grade a)) ((N.X.data.grade a).comp (lift all f)) ?_) v
  intro g w hw
  have hw' : N.X.data.grade 1 (B.magnetic.extendByZero f w) =
      B.magnetic.extendByZero f w := B.magnetic.left f w
  have eq := M.X.data.orthogonal (g⁻¹*a) 1 w (M.X.mem _)
  have eq' := N.X.data.orthogonal (g⁻¹*a) 1 (B.magnetic.extendByZero f w) (N.X.mem _)
  rw [hw] at eq
  rw [hw'] at eq'
  rw [LinearMap.comp_apply,LinearMap.comp_apply,component all f g w hw,grade,grade,eq,eq']
  split
  · exact component all f g w hw
  · simp

theorem shift_comm (g : G) (v : M.X.carrier) :
    lift all f (shiftBy all M g v) = shiftBy all N g (lift all f v) := by
  refine LinearMap.congr_fun (generated all M N.X.carrier
    ((lift all f).comp (shiftBy all M g)) ((shiftBy all N g).comp (lift all f)) ?_) v
  intro a w hw
  rw [LinearMap.comp_apply,LinearMap.comp_apply,product,map_smul,component all f _ w hw,
    component all f _ w hw,product]

theorem conjugate (g a : G) (v : M.X.carrier) :
    M.X.data.act a (shiftBy all M g v) =
      (phase B.ω ⟨g,all g⟩ ⟨a,all a⟩ : ℂ) •
        shiftBy all M (source g a) (M.X.data.act a v) := by
  unfold shiftBy
  rw [actOn_covariant,one_mul,channel all]

theorem act_comm (a : G) (v : M.X.carrier) :
    lift all f (M.X.data.act a v) = N.X.data.act a (lift all f v) := by
  refine LinearMap.congr_fun (generated all M N.X.carrier
    ((lift all f).comp (M.X.data.act a)) ((N.X.data.act a).comp (lift all f)) ?_) v
  intro g w hw
  have hw' : M.X.data.grade 1 (M.X.data.act a w) = M.X.data.act a w := by
    have e := B.magnetic.comm M a w
    change M.X.data.grade 1 _ = M.X.data.act a (M.X.data.grade 1 _) at e
    rwa [hw] at e
  have eq : B.magnetic.extendByZero f (M.X.data.act a w) =
      N.X.data.act a (B.magnetic.extendByZero f w) := B.magnetic.intertwines f a w
  rw [LinearMap.comp_apply,LinearMap.comp_apply,component all f _ w hw,conjugate all,
    conjugate all,map_smul,component all f _ _ hw',eq]

include all in
theorem full : B.magnetic.functor.Full where
  map_surjective {M N} f := by
    let g : M.X ⟶ N.X := ⟨lift all f,grade_comm all f,act_comm all f⟩
    let l : M ⟶ N := moduleMap g (fun x a v => by
      change lift all f (actOn M x a v) = actOn N x a (lift all f v)
      rw [channel all M x a,channel all N x a,map_smul,shift_comm])
    refine ⟨l,B.magnetic.map_eq f l (fun v => ?_)⟩
    have e := component all f 1 (B.magnetic.proj M v) (B.magnetic.idem M _)
    rw [shift_one,shift_one,B.magnetic.right] at e
    exact e

end Magnetic
end
end WeylLib.Topo.DoubleRep.BoundaryData
