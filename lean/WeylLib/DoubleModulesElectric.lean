import WeylLib.DoubleModulesCorner

namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory MonObj
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]

/-- Restrict to the summand of the identity coset and keep its G-grading. -/
def electric (B : BoundaryData G) : Corner B .electric where
  proj M := actOn M 1 1
  op M := M.X.data.grade
  idem M v := by rw [actOn_mul, B.normalized,Units.val_one,one_smul,_root_.one_mul]
  comm M a v := by simpa [source] using (actOn_grade M 1 1 a v).symm
  laws M := ⟨fun v => M.X.data.total _ (M.X.mem v),
    fun a b v => M.X.data.orthogonal a b v (M.X.mem v)⟩
  natural f := actOn_natural f _ _
  op_nat f := f.hom.property.1

namespace Electric
variable {B : BoundaryData G} (triv : ∀ x : B.H, x = 1)
  (M : B.Modules) {N : B.Modules}

include triv in
omit [Fintype G] [DecidableEq G] in
theorem transversal :
    Function.Bijective (fun p : G × B.H => p.1⁻¹ * p.2.val) := by
  constructor
  · rintro ⟨x,a⟩ ⟨y,b⟩ h
    simpa [triv a,triv b] using h
  · exact fun g => ⟨(g⁻¹,1), by simp⟩

include triv in
theorem sum_id (v : M.X.carrier) : ∑ g, actOn M 1 g v = v := by
  have u : ∑ g : G, B.basis 1 g = lin η[B.A.X] (1 : ℂ) := by
    apply Subtype.ext
    rw [Submodule.coe_sum,B.unit_eval]
    simpa only [basis,inv_inv] using
      block_unit _ _ B.cocycle (fun g : G => g⁻¹) (transversal triv) B.normalized
  unfold actOn
  rw [← LinearMap.sum_apply,← map_sum,u,operation_one]

include triv in
theorem project (g t : G) (v : M.X.carrier) :
    actOn M 1 g (actOn M 1 t v) = if g = t then actOn M 1 t v else 0 := by
  split
  · next h => rw [h,actOn_mul,B.normalized,Units.val_one,one_smul,_root_.one_mul]
  · next h =>
    have z : lin μ[B.A.X] (B.basis 1 g ⊗ₜ[ℂ] B.basis 1 t) = (0 : B.V) := by
      apply Subtype.ext
      rw [prod_eval]
      simpa only [basis,inv_inv,Submodule.coe_zero] using
        different_blocks _ _ B.cocycle (fun g : G => g⁻¹) (transversal triv) h 1 1
    unfold actOn
    rw [operation_mul,z,map_zero,LinearMap.zero_apply]

variable {M}
include triv in
theorem faithful : B.electric.functor.Faithful where
  map_injective {M N} f g e := by
    apply Mod.Hom.ext
    apply hom_ext
    intro v
    rw [← sum_id triv M v,map_sum,map_sum]
    refine Finset.sum_congr rfl (fun a _ => ?_)
    have eq := B.electric.map_inj f g e (M.X.data.act a⁻¹ v)
    change lin f.hom (actOn M 1 1 _) = lin g.hom (actOn M 1 1 _) at eq
    have h := congrArg (N.X.data.act a) eq
    have move (l : M ⟶ N) (x : M.X.carrier) :
        N.X.data.act a (lin l.hom x) = lin l.hom (M.X.data.act a x) := (l.hom.property.2 _ _).symm
    rw [move,move,actOn_covariant,_root_.one_mul,M.X.data.product _ _ _ (M.X.mem _),
      inv_mul_cancel,M.X.data.identity _ (M.X.mem _)] at h
    exact h

variable (f : B.electric.functor.obj M ⟶ B.electric.functor.obj N)

def lift : M.X.carrier →ₗ[ℂ] N.X.carrier :=
  ∑ a : G, (N.X.data.act a).comp ((B.electric.extendByZero f).comp (M.X.data.act a⁻¹))

theorem lift_apply (v : M.X.carrier) : lift f v =
    ∑ a, N.X.data.act a (B.electric.extendByZero f (M.X.data.act a⁻¹ v)) := by
  simp only [lift, LinearMap.sum_apply,LinearMap.comp_apply]

theorem grade (a : G) (v : M.X.carrier) :
    lift f (M.X.data.grade a v) = N.X.data.grade a (lift f v) := by
  rw [lift_apply,lift_apply,map_sum]
  apply Finset.sum_congr rfl
  intro t _
  have eq : ∀ b x, B.electric.extendByZero f (M.X.data.grade b x) =
      N.X.data.grade b (B.electric.extendByZero f x) := B.electric.intertwines f
  rw [← M.X.data.covariance a t⁻¹ _ (M.X.mem v),eq,
    ← N.X.data.covariance _ t _ (N.X.mem _),← source_mul,inv_mul_cancel]
  simp [source]

theorem action (a : G) (v : M.X.carrier) :
    lift f (M.X.data.act a v) = N.X.data.act a (lift f v) := by
  rw [lift_apply,lift_apply,map_sum]
  apply Fintype.sum_equiv (Equiv.mulRight a⁻¹)
  intro t
  simp only [Equiv.coe_mulRight,M.X.data.product _ _ _ (M.X.mem _),
    N.X.data.product _ _ _ (N.X.mem _),mul_inv_rev,inv_inv,inv_mul_cancel_right]

include triv in
theorem component (a : G) (v : M.X.carrier) :
    lift f (actOn M 1 a v) =
    N.X.data.act a (B.electric.extendByZero f (M.X.data.act a⁻¹ v)) := by
  rw [lift_apply,Finset.sum_eq_single_of_mem a (Finset.mem_univ _)]
  · rw [actOn_covariant,mul_inv_cancel]
    exact congrArg (N.X.data.act a) (B.electric.right f _)
  · intro t _ ht
    have h : 1 ≠ a*t⁻¹ := fun e => ht (mul_inv_eq_one.mp e.symm).symm
    rw [actOn_covariant,← B.electric.right f]
    change N.X.data.act t (B.electric.extendByZero f (actOn M 1 1 _)) = _
    rw [project triv,ite_eq_right h,map_zero,map_zero]

include triv in
theorem component' (a : G) (v : M.X.carrier) :
    actOn N 1 a (lift f v) =
    N.X.data.act a (B.electric.extendByZero f (M.X.data.act a⁻¹ v)) := by
  have h (t : G) (w : M.X.carrier) :
      N.X.data.act t (B.electric.extendByZero f w) =
        actOn N 1 t (N.X.data.act t (B.electric.extendByZero f w)) := by
    have e := B.electric.left f w
    change actOn N 1 1 _ = _ at e
    exact (congrArg (N.X.data.act t) e).symm.trans (by rw [actOn_covariant,_root_.one_mul])
  rw [lift_apply,map_sum,Finset.sum_eq_single_of_mem a (Finset.mem_univ _)]
  · exact (h _ _).symm
  · intro t _ ht
    rw [h t,project triv,ite_eq_right (Ne.symm ht)]

include triv in
theorem full : B.electric.functor.Full where
  map_surjective {M N} f := by
    let g : M.X ⟶ N.X := ⟨lift f,grade f,action f⟩
    let l : M ⟶ N := moduleMap g (fun x a v => by
      rw [triv x]
      exact (component triv f a v).trans (component' triv f a v).symm)
    refine ⟨l,B.electric.map_eq f l (fun v => ?_)⟩
    change lift f (actOn M 1 1 v) = _
    rw [component triv,inv_one,M.X.data.identity _ (M.X.mem _),N.X.data.identity _ (N.X.mem _)]

end Electric
end
end WeylLib.Topo.DoubleRep.BoundaryData
