import WeylLib.DoubleModulesCorner

/-! Ordinary graded tensor product and diagonal tensor product of representations. -/
namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct MonObj
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B : BoundaryData G}

namespace Sector
variable {k : Endpoint}

def underlying (k : Endpoint) (G : Type) [Group G] [Fintype G] [DecidableEq G] :
    Sector k G ⥤ ModuleCat ℂ where
  obj X := ModuleCat.of ℂ X.V
  map f := ModuleCat.ofHom f.map
  map_id _ := rfl
  map_comp _ _ := rfl

instance : (underlying k G).Faithful where
  map_injective e := Hom.ext (congrArg (fun f => f.hom) e)

def iso {X Y : Sector k G} (e : X.V ≃ₗ[ℂ] Y.V)
    (h : ∀ a v, e (X.op a v) = Y.op a (e v)) : X ≅ Y where
  hom := ⟨e.toLinearMap,h⟩
  inv := ⟨e.symm.toLinearMap,by
    intro a v
    apply e.injective
    change e (e.symm _) = e (X.op a (e.symm v))
    rw [e.apply_symm_apply,h,e.apply_symm_apply]⟩
  hom_inv_id := Hom.ext (LinearMap.ext (fun v => e.symm_apply_apply v))
  inv_hom_id := Hom.ext (LinearMap.ext (fun v => e.apply_symm_apply v))

def tensorOp (k : Endpoint) {V W : Type} [AddCommGroup V] [Module ℂ V]
    [AddCommGroup W] [Module ℂ W] (u : G → Module.End ℂ V) (v : G → Module.End ℂ W)
    (a : G) : Module.End ℂ (V ⊗[ℂ] W) :=
  match k with
  | .electric => ∑ b, TensorProduct.map (u b) (v (b⁻¹*a))
  | .magnetic => TensorProduct.map (u a) (v a)

abbrev pair (X Y : Sector k G) : Sector k G where
  V := X.V ⊗[ℂ] Y.V
  op := tensorOp k X.op Y.op
  laws := by
    cases k
    · constructor
      · intro t
        rw [← LinearMap.sum_apply]
        suffices (∑ a, tensorOp .electric X.op Y.op a) = LinearMap.id by rw [this]; rfl
        apply TensorProduct.ext'
        intro x y
        simp only [tensorOp,LinearMap.sum_apply,TensorProduct.map_tmul]
        rw [Finset.sum_comm]
        have h (b : G) : ∑ a, Y.op (b⁻¹*a) y = y :=
          (Equiv.sum_comp (Equiv.mulLeft b⁻¹) (fun a => Y.op a y)).trans (Y.laws.1 y)
        simp only [← TensorProduct.tmul_sum,h,← TensorProduct.sum_tmul,X.laws.1]
        rfl
      · intro a b t
        let p := tensorOp .electric X.op Y.op
        suffices (p a).comp (p b) = if a=b then p b else 0 by
          have e := LinearMap.congr_fun this t
          split at e <;> split <;> first | exact e | contradiction
        apply TensorProduct.ext'
        intro x y
        simp only [p,tensorOp,LinearMap.comp_apply,map_sum,LinearMap.sum_apply,TensorProduct.map_tmul]
        split
        · subst b
          simp only [LinearMap.sum_apply,TensorProduct.map_tmul]
          apply Finset.sum_congr rfl
          intro i _
          rw [Finset.sum_eq_single_of_mem i (Finset.mem_univ _)]
          · simp [X.laws.2,Y.laws.2]
          · intro j _ h
            simp [X.laws.2,h]
        · next h =>
          simp only [LinearMap.zero_apply]
          apply Finset.sum_eq_zero
          intro i _
          apply Finset.sum_eq_zero
          intro j _
          by_cases e : j=i
          · subst j; simp [Y.laws.2,h]
          · simp [X.laws.2,e]
    · constructor
      · intro t
        suffices tensorOp .magnetic X.op Y.op 1 = LinearMap.id by rw [this]; rfl
        apply TensorProduct.ext'
        simp [tensorOp,X.laws.1,Y.laws.1]
      · intro a b t
        let p := tensorOp .magnetic X.op Y.op
        suffices (p b).comp (p a) = p (a*b) from LinearMap.congr_fun this t
        apply TensorProduct.ext'
        simp [p,tensorOp,X.laws.2,Y.laws.2]

def unitOp (k : Endpoint) (a : G) : Module.End ℂ ℂ :=
  match k with
  | .electric => if a = 1 then LinearMap.id else 0
  | .magnetic => LinearMap.id

abbrev scalar (k : Endpoint) (G : Type) [Group G] [Fintype G] [DecidableEq G] : Sector k G where
  V := ℂ
  op := unitOp k
  laws := by
    cases k
    · exact ⟨fun x => (DoubleRep.unit G).data.total x (by simp [DoubleRep.unit]),
        fun a b x => (DoubleRep.unit G).data.orthogonal a b x (by simp [DoubleRep.unit])⟩
    · exact ⟨fun _ => rfl, fun _ _ _ => rfl⟩

theorem intertwine {X Y T : Sector k G} (f : (pair X Y).V →ₗ[ℂ] T.V)
    (h : ∀ a x y, f ((pair X Y).op a (x ⊗ₜ[ℂ] y)) = T.op a (f (x ⊗ₜ[ℂ] y))) :
    ∀ a t, f ((pair X Y).op a t) = T.op a (f t) := by
  intro a
  exact LinearMap.congr_fun (show f.comp ((pair X Y).op a) = (T.op a).comp f from
    TensorProduct.ext' (h a))

def pairHom {X Y Z T : Sector k G} (f : X ⟶ Y) (g : Z ⟶ T) : pair X Z ⟶ pair Y T :=
  ⟨TensorProduct.map f.map g.map,intertwine (X := X) (Y := Z) (T := pair Y T) _ (by
    intro a x z
    cases k <;> simp [pair,tensorOp,TensorProduct.map_tmul,LinearMap.sum_apply,f.comm,g.comm])⟩

def left (X : Sector k G) : pair (scalar k G) X ≅ X :=
  iso (TensorProduct.lid ℂ X.V) (intertwine _ (by
    intro a c x
    cases k <;> simp [pair,scalar,tensorOp,unitOp,grade_scalar,LinearMap.sum_apply,
      TensorProduct.ite_tmul]))

def right (X : Sector k G) : pair X (scalar k G) ≅ X :=
  iso (TensorProduct.rid ℂ X.V) (intertwine _ (by
    intro a x c
    cases k <;> simp [pair,scalar,tensorOp,unitOp,LinearMap.sum_apply,inv_mul_eq_one]
    rw [Finset.sum_eq_single_of_mem a (Finset.mem_univ _)]
    · simp
    · intro b _ h; simp [h]))

def associate (X Y Z : Sector k G) : pair (pair X Y) Z ≅ pair X (pair Y Z) :=
  iso (TensorProduct.assoc ℂ X.V Y.V Z.V) (by
    intro a
    let e := (TensorProduct.assoc ℂ X.V Y.V Z.V).toLinearMap
    change ∀ t, (e.comp ((pair (pair X Y) Z).op a)) t = (((pair X (pair Y Z)).op a).comp e) t
    apply LinearMap.congr_fun
    apply TensorProduct.ext_threefold
    intro x y z
    cases k
    · simp only [e,pair,tensorOp,LinearMap.comp_apply,LinearEquiv.coe_coe,
        LinearMap.sum_apply,TensorProduct.map_tmul,TensorProduct.sum_tmul,TensorProduct.tmul_sum,
        map_sum,TensorProduct.assoc_tmul]
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro b _
      apply Fintype.sum_equiv (Equiv.mulLeft b).symm
      intro t
      simp [mul_assoc]
    · rfl)

instance : MonoidalCategoryStruct (Sector k G) where
  tensorObj := pair
  tensorHom f g := pairHom f g
  whiskerLeft X {_ _} f := pairHom (𝟙 X) f
  whiskerRight f Y := pairHom f (𝟙 Y)
  tensorUnit := scalar k G
  associator := associate
  leftUnitor := left
  rightUnitor := right

def transportData (k : Endpoint) (G : Type) [Group G] [Fintype G] [DecidableEq G] :
    Monoidal.InducingFunctorData (underlying k G) where
  μIso X Y := Iso.refl ((underlying k G).obj X ⊗ (underlying k G).obj Y)
  εIso := Iso.refl (𝟙_ (ModuleCat ℂ))
  whiskerLeft_eq := by intros; simp; rfl
  whiskerRight_eq := by intros; simp; rfl
  tensorHom_eq := by intros; simp; rfl
  associator_eq := by
    intros
    apply ModuleCat.hom_ext
    apply TensorProduct.ext_threefold
    intros
    rfl
  leftUnitor_eq := by
    intros
    apply ModuleCat.hom_ext
    apply TensorProduct.ext'
    intros
    rfl
  rightUnitor_eq := by
    intros
    apply ModuleCat.hom_ext
    apply TensorProduct.ext'
    intros
    rfl

instance : MonoidalCategory (Sector k G) :=
  Monoidal.induced (underlying k G) (transportData k G)

end Sector
end
end WeylLib.Topo.DoubleRep.BoundaryData
