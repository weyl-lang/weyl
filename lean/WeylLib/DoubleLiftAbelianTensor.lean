import WeylLib.DoubleLiftAbelianFunctor

/-! Tensorators on joint eigenspaces. The pentagon and braided square on the
supplied coefficients imply coherence on all double modules. -/
namespace WeylLib.Topo.DoubleRep.Spectrum
open CategoryTheory MonoidalCategory DoubleModule
open WeylLib.Ribbon.Loop
open scoped TensorProduct
noncomputable section

variable {G I : Type} [Group G] [Fintype G] [DecidableEq G] [Fintype I]
  {S : Spectrum G I} {X Y : DoubleRep G} {i j : I} {x : X.carrier} {y : Y.carrier}

lemma Eigen.pair (h : S.Eigen X i x) (k : S.Eigen Y j y) :
    S.Eigen (DoubleRep.pair X Y) (S.prod i j) (x ⊗ₜ[ℂ] y) := by
  constructor
  · rw [S.degree]
    exact (pairGrade_apply X.data Y.data (X.mem x) (Y.mem y) h.grade k.grade _).trans (ite_eq_left rfl)
  · intro t
    change TensorProduct.map (X.data.act t) (Y.data.act t) (x ⊗ₜ[ℂ] y) = _
    rw [TensorProduct.map_tmul,h.act,k.act,← TensorProduct.smul_tmul',TensorProduct.tmul_smul,
      smul_smul,S.tensor]

lemma Eigen.cross (h : S.Eigen X i x) (k : S.Eigen Y j y) :
    crossing X.data Y.data (x ⊗ₜ[ℂ] y) = S.phase i (S.flux j) • (y ⊗ₜ[ℂ] x) := by
  rw [(crossing_degree X.data Y.data x (X.mem _) y (Y.mem _) _ _ h.grade k.grade).1,
    h.act,TensorProduct.tmul_smul]

lemma unitEigen (S : Spectrum G I) (x : ℂ) : S.Eigen (DoubleRep.unit G) S.unit x := by
  constructor
  · rw [S.zero.1]
    change (if (1:G) = 1 then (LinearMap.id : Module.End ℂ ℂ) else 0) x = x
    simp
  · intro t
    rw [S.zero.2,one_smul]
    rfl

lemma pair_ext (S : Spectrum G I) (X Y : DoubleRep G) {V : Type} [AddCommGroup V] [Module ℂ V]
    {f g : X.carrier ⊗[ℂ] Y.carrier →ₗ[ℂ] V}
    (h : ∀ i j x y, S.Eigen X i x → S.Eigen Y j y → f (x ⊗ₜ[ℂ] y) = g (x ⊗ₜ[ℂ] y)) :
    f = g := by
  apply TensorProduct.ext'
  intro x y
  rw [← S.total X x,← S.total Y y,TensorProduct.sum_tmul,map_sum,map_sum]
  apply Finset.sum_congr rfl
  intro a _
  rw [TensorProduct.tmul_sum,map_sum,map_sum]
  exact Finset.sum_congr rfl fun b _ => h a b _ _ (S.project X a x) (S.project Y b y)

structure Lift (S : Spectrum G I) where
  p : Equiv.Perm I
  vacuum : p S.unit = S.unit
  mul : ∀ i j, p (S.prod i j) = S.prod (p i) (p j)
  J : I → I → ℂ
  ne : ∀ i j, J i j ≠ 0
  left : ∀ i, J S.unit i = 1
  right : ∀ i, J i S.unit = 1
  pentagon : ∀ i j k, J i j * J (S.prod i j) k = J j k * J i (S.prod j k)
  square : ∀ i j, J i j * S.phase i (S.flux j) = S.phase (p i) (S.flux (p j)) * J j i

variable [DecidableEq I]

def join (S : Spectrum G I) (X Y : DoubleRep G) (J : I → I → ℂ) :
    Module.End ℂ (X.carrier ⊗[ℂ] Y.carrier) :=
  ∑ i, ∑ j, J i j • TensorProduct.map (S.proj X i) (S.proj Y j)

lemma join_apply (J : I → I → ℂ) (h : S.Eigen X i x) (k : S.Eigen Y j y) :
    S.join X Y J (x ⊗ₜ[ℂ] y) = J i j • (x ⊗ₜ[ℂ] y) := by
  simp only [join,LinearMap.sum_apply,LinearMap.smul_apply,TensorProduct.map_tmul,h.proj,k.proj]
  rw [Finset.sum_eq_single_of_mem i (Finset.mem_univ _)]
  · rw [Finset.sum_eq_single_of_mem j (Finset.mem_univ _)]
    · simp
    · intro a _ ne
      simp [ne]
  · intro a _ ne
    simp [ne]

namespace Lift
variable (L : S.Lift)

abbrev functor := S.regrade L.p

def tensorator (X Y : DoubleRep G) : pair (S.obj L.p X) (S.obj L.p Y) ≅ S.obj L.p (pair X Y) :=
  isoOfEquiv (LinearEquiv.ofLinearMap (S.join X Y L.J) (S.join X Y fun i j => (L.J i j)⁻¹)
    (by
      apply S.pair_ext X Y
      intro i j x y h k
      rw [LinearMap.comp_apply,join_apply _ h k,map_smul,join_apply _ h k]
      simp [L.ne])
    (by
      apply S.pair_ext X Y
      intro i j x y h k
      rw [LinearMap.comp_apply,join_apply _ h k,map_smul,join_apply _ h k]
      simp [L.ne])) (by
    let A := pair (S.obj L.p X) (S.obj L.p Y)
    let B := S.obj L.p (pair X Y)
    constructor
    · intro a
      suffices (S.join X Y L.J).comp (A.data.grade a) = (B.data.grade a).comp (S.join X Y L.J)
        from fun t => LinearMap.congr_fun this t
      apply S.pair_ext X Y
      intro i j x y h k
      have d := (S.eigen_obj L.p h).pair (S.eigen_obj L.p k)
      have e := S.eigen_obj L.p (h.pair k)
      rw [LinearMap.comp_apply,LinearMap.comp_apply,join_apply _ h k,map_smul]
      erw [d.deg,e.deg,L.mul]
      split <;> simp [join_apply _ h k]
    · intro a
      suffices (S.join X Y L.J).comp (A.data.act a) = (B.data.act a).comp (S.join X Y L.J)
        from fun t => LinearMap.congr_fun this t
      apply S.pair_ext X Y
      intro i j x y h k
      have d := (S.eigen_obj L.p h).pair (S.eigen_obj L.p k)
      have e := S.eigen_obj L.p (h.pair k)
      rw [LinearMap.comp_apply,LinearMap.comp_apply,join_apply _ h k,map_smul]
      erw [d.act,e.act,L.mul]
      rw [map_smul,join_apply _ h k,smul_comm])

def epsilon : DoubleRep.unit G ≅ S.obj L.p (DoubleRep.unit G) :=
  isoOfEquiv (LinearEquiv.refl ℂ ℂ) (by
    constructor
    · intro a x
      have h := S.unitEigen x
      exact (h.deg a).trans ((by rw [L.vacuum] : (if a = S.flux S.unit then x else 0) =
        (if a = S.flux (L.p S.unit) then x else 0)).trans ((S.eigen_obj L.p h).deg a).symm)
    · intro t x
      have h := S.unitEigen x
      exact (h.act t).trans ((by rw [L.vacuum] : S.phase S.unit t • x =
        S.phase (L.p S.unit) t • x).trans ((S.eigen_obj L.p h).act t).symm))

end Lift
end
end WeylLib.Topo.DoubleRep.Spectrum
