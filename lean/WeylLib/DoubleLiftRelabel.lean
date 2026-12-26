import WeylLib.DoubleCategory

/-!
# Symmetries induced by group automorphisms

Transport the grading and the action together. All tensorators are
identities on the underlying vector spaces.
-/
namespace WeylLib.Topo.DoubleRep.Relabel
open CategoryTheory MonoidalCategory DoubleModule
open WeylLib.Ribbon.Loop
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] (e : G ≃* G)

abbrev obj (X : DoubleRep G) : DoubleRep G where
  carrier := X.carrier
  data := {
    space := ⊤
    grade := fun a => X.data.grade (e.symm a)
    act := fun t => X.data.act (e.symm t)
    grade_mem := by simp
    act_mem := by simp
    total := by
      intro x _
      exact (e.symm.toEquiv.sum_comp (fun a => X.data.grade a x)).trans (X.data.total _ (X.mem _))
    orthogonal := by
      intro a b x _
      rw [X.data.orthogonal _ _ _ (X.mem _)]
      simp
    identity := by
      intro x _
      rw [map_one,X.data.identity _ (X.mem _)]
    product := by
      intro a b x _
      rw [map_mul,X.data.product _ _ _ (X.mem _)]
    covariance := by
      intro a t x _
      rw [show e.symm (source a t) = source (e.symm a) (e.symm t) by simp [source],
        X.data.covariance _ _ _ (X.mem _)] }
  full := rfl

abbrev functor : DoubleRep G ⥤ DoubleRep G where
  obj := obj e
  map f := ⟨f.val,fun a => f.property.1 (e.symm a),fun a => f.property.2 (e.symm a)⟩
  map_id _ := rfl
  map_comp _ _ := rfl

instance : (functor e).Additive where map_add := by intros; rfl
instance : (functor e).Linear ℂ where map_smul := by intros; rfl

def cancel : functor e ⋙ functor e.symm ≅ 𝟭 _ :=
  NatIso.ofComponents (fun X => isoOfEquiv (LinearEquiv.refl ℂ X.carrier) (by
    constructor
    · intro b x
      change X.data.grade (e.symm (e b)) x = X.data.grade b x
      rw [e.symm_apply_apply]
    · intro t x
      change X.data.act (e.symm (e t)) x = X.data.act t x
      rw [e.symm_apply_apply])) (by intro X Y f; apply eq_of_lin; rfl)

instance : (functor e).IsEquivalence :=
  (CategoryTheory.Equivalence.mk (functor e) (functor e.symm) (cancel e).symm
    (cancel e.symm)).isEquivalence_functor

def vacuumIso : unit G ≅ obj e (unit G) :=
  isoOfEquiv (LinearEquiv.refl ℂ ℂ) (by
    constructor
    · intro b x
      change (if b = 1 then (LinearMap.id : Module.End ℂ ℂ) else 0) x =
        (if e.symm b = 1 then (LinearMap.id : Module.End ℂ ℂ) else 0) x
      simp
    · intros; rfl)

def tensorator (X Y : DoubleRep G) : pair (obj e X) (obj e Y) ≅ obj e (pair X Y) :=
  isoOfEquiv (LinearEquiv.refl ℂ (X.carrier ⊗[ℂ] Y.carrier)) (by
    apply maps_of_comp
    · intro b
      change (∑ a, TensorProduct.map (X.data.grade (e.symm a)) (Y.data.grade (e.symm (a⁻¹*b)))) =
        ∑ a, TensorProduct.map (X.data.grade a) (Y.data.grade (a⁻¹ * e.symm b))
      apply Fintype.sum_equiv e.symm.toEquiv
      intro a
      simp
    · intros; rfl)

def monoidal : (functor e).CoreMonoidal where
  εIso := vacuumIso e
  μIso := tensorator e
  μIso_hom_natural_left {_ _} _ _ := by apply eq_of_lin; rfl
  μIso_hom_natural_right {_ _} _ _ := by apply eq_of_lin; rfl
  associativity X Y Z := by
    apply eq_of_lin
    apply TensorProduct.ext_threefold
    intros
    rfl
  left_unitality X := by apply eq_of_lin; apply TensorProduct.ext'; intros; rfl
  right_unitality X := by apply eq_of_lin; apply TensorProduct.ext'; intros; rfl

instance : (functor e).Monoidal := (monoidal e).toMonoidal

instance : (functor e).Braided where
  braided X Y := by
    apply eq_of_lin
    change crossing X.data Y.data = crossing (obj e X).data (obj e Y).data
    symm
    exact e.symm.toEquiv.sum_comp (fun b =>
      (TensorProduct.map (Y.data.grade b) (X.data.act b)).comp
        (TensorProduct.comm ℂ X.carrier Y.carrier).toLinearMap)

end
end WeylLib.Topo.DoubleRep.Relabel
