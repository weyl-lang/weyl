import WeylLib.DoubleLiftAbelianTensor

namespace WeylLib.Topo.DoubleRep.Spectrum.Lift
open CategoryTheory MonoidalCategory DoubleModule
open WeylLib.Ribbon.Loop
open scoped TensorProduct
noncomputable section
variable {G I : Type} [Group G] [Fintype G] [DecidableEq G] [Fintype I] [DecidableEq I]
  {S : Spectrum G I} (L : S.Lift)

lemma join_assoc (X Y Z : DoubleRep G) :
    (TensorProduct.assoc ℂ X.carrier Y.carrier Z.carrier).toLinearMap.comp
      ((S.join (pair X Y) Z L.J).comp (TensorProduct.map (S.join X Y L.J) LinearMap.id)) =
    (S.join X (pair Y Z) L.J).comp ((TensorProduct.map LinearMap.id (S.join Y Z L.J)).comp
      (TensorProduct.assoc ℂ X.carrier Y.carrier Z.carrier).toLinearMap) := by
  apply TensorProduct.ext_threefold
  intro x y z
  rw [← S.total X x,← S.total Y y,← S.total Z z]
  simp only [TensorProduct.sum_tmul,TensorProduct.tmul_sum,map_sum]
  apply Finset.sum_congr rfl
  intro k _
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_congr rfl
  intro i _
  have h := S.project X i x
  have l := S.project Y j y
  have m := S.project Z k z
  simp only [LinearMap.comp_apply,TensorProduct.map_tmul,LinearMap.id_apply,
    LinearEquiv.coe_coe,TensorProduct.assoc_tmul]
  rw [join_apply _ h l,join_apply _ l m,← TensorProduct.smul_tmul',TensorProduct.tmul_smul,
    map_smul,map_smul,map_smul,join_apply _ (h.pair l) m,join_apply _ h (l.pair m)]
  simp [smul_smul,L.pentagon]

def monoidal : L.functor.CoreMonoidal where
  εIso := L.epsilon
  μIso := L.tensorator
  μIso_hom_natural_left {X Y} f Z := by
    apply eq_of_lin
    apply S.pair_ext X Z
    intro i j x z h k
    change S.join Y Z L.J (TensorProduct.map (lin f) LinearMap.id (x ⊗ₜ[ℂ] z)) =
      TensorProduct.map (lin f) LinearMap.id (S.join X Z L.J (x ⊗ₜ[ℂ] z))
    simp only [TensorProduct.map_tmul,LinearMap.id_apply,join_apply _ (h.map f) k,
      join_apply _ h k,map_smul]
  μIso_hom_natural_right {X Y} Z f := by
    apply eq_of_lin
    apply S.pair_ext Z X
    intro i j z x h k
    change S.join Z Y L.J (TensorProduct.map LinearMap.id (lin f) (z ⊗ₜ[ℂ] x)) =
      TensorProduct.map LinearMap.id (lin f) (S.join Z X L.J (z ⊗ₜ[ℂ] x))
    simp only [TensorProduct.map_tmul,LinearMap.id_apply,join_apply _ h (k.map f),
      join_apply _ h k,map_smul]
  associativity X Y Z := eq_of_lin (L.join_assoc X Y Z)
  left_unitality X := by
    apply eq_of_lin
    apply S.pair_ext (DoubleRep.unit G) X
    intro i j c x _ h
    change (TensorProduct.lid ℂ X.carrier) (c ⊗ₜ[ℂ] x) =
      (TensorProduct.lid ℂ X.carrier) (S.join (DoubleRep.unit G) X L.J (c ⊗ₜ[ℂ] x))
    rw [join_apply _ (S.unitEigen c) h,L.left,one_smul]
  right_unitality X := by
    apply eq_of_lin
    apply S.pair_ext X (DoubleRep.unit G)
    intro i j x c h _
    change (TensorProduct.rid ℂ X.carrier) (x ⊗ₜ[ℂ] c) =
      (TensorProduct.rid ℂ X.carrier) (S.join X (DoubleRep.unit G) L.J (x ⊗ₜ[ℂ] c))
    rw [join_apply _ h (S.unitEigen c),L.right,one_smul]

instance : L.functor.Monoidal := L.monoidal.toMonoidal

instance : L.functor.Braided where
  braided X Y := by
    apply eq_of_lin
    apply S.pair_ext X Y
    intro i j x y h k
    change crossing X.data Y.data (S.join X Y L.J (x ⊗ₜ[ℂ] y)) =
      S.join Y X L.J (crossing (S.obj L.p X).data (S.obj L.p Y).data (x ⊗ₜ[ℂ] y))
    rw [join_apply _ h k,map_smul,h.cross k,
      (S.eigen_obj L.p h).cross (S.eigen_obj L.p k),map_smul,join_apply _ k h,
      smul_smul,smul_smul,L.square]

theorem braidedLift : Nonempty L.functor.Braided ∧ L.functor.IsEquivalence ∧
    L.functor.Linear ℂ := ⟨⟨inferInstance⟩,inferInstance,inferInstance⟩

end
end WeylLib.Topo.DoubleRep.Spectrum.Lift
