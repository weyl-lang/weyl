import WeylLib.DoubleFusion

namespace WeylLib.Topo.DoubleRep

open CategoryTheory MonoidalCategory
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
  (X Y : DoubleRep G)

def regMaps : (reg G ⟶ X) ≃ₗ[ℂ] X.data.fromRegular where
  toFun f := ⟨lin f,fun x => X.mem (lin f x),f.property⟩
  invFun f := ⟨f.val,f.property.2⟩
  left_inv _ := rfl
  right_inv _ := rfl
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

def value : (reg G ⟶ X) ≃ₗ[ℂ] X.carrier :=
  (X.regMaps.trans X.data.evaluation).trans
    (LinearEquiv.ofBijective X.data.space.subtype
      ⟨Subtype.val_injective,fun x => ⟨⟨x,X.mem x⟩,rfl⟩⟩)

theorem value_comp {X Y : DoubleRep G} (x : reg G ⟶ X) (f : X ⟶ Y) :
    Y.value (x ≫ f) = lin f (X.value x) := rfl

def tensorValue : ((reg G ⟶ X) ⊗[ℂ] (reg G ⟶ Y)) ≃ₗ[ℂ] (reg G ⟶ X ⊗ Y) :=
  (TensorProduct.congr X.value Y.value).trans (value (X ⊗ Y)).symm

theorem pureValue {X Y : DoubleRep G} (x : reg G ⟶ X) (y : reg G ⟶ Y) :
    (X ⊗ Y).value (tensorValue X Y (x ⊗ₜ[ℂ] y)) = X.value x ⊗ₜ[ℂ] Y.value y :=
  (value (X ⊗ Y)).apply_symm_apply _

def vacuum (G : Type) [Group G] [Fintype G] [DecidableEq G] : reg G ⟶ unit G :=
  (value (unit G)).symm 1

theorem value_vac : value (unit G) (vacuum G) = (1 : ℂ) :=
  (value (unit G)).apply_symm_apply _

def fiber (G : Type) [Group G] [Fintype G] [DecidableEq G] : Fiber (reg G) where
  generates i := by
    let F := (inferInstance : FusionCategory (DoubleRep G))
    let T := F.representative i
    have : Simple T := F.simple i
    exact (value T).finrank_eq.symm ▸ dim_pos T
  vac := vacuum G
  vac_ne := by
    intro h
    have e := value_vac (G := G)
    rw [show vacuum G = 0 from h,map_zero] at e
    exact zero_ne_one e
  tensor := tensorValue
  left {X Y Z} x y f := by
    apply (value _).injective
    rw [value_comp,pureValue,pureValue,value_comp]
    rfl
  right {X Y Z} x y f := by
    apply (value _).injective
    rw [value_comp,pureValue,pureValue,value_comp]
    rfl
  assoc {X Y Z} x y z := by
    apply (value _).injective
    rw [value_comp,pureValue,pureValue,pureValue,pureValue]
    rfl
  unit_left {X} x := by
    apply X.value.injective
    rw [value_comp,pureValue]
    change value (unit G) (vacuum G) • X.value x = X.value x
    rw [value_vac,one_smul]
  unit_right {X} x := by
    apply X.value.injective
    rw [value_comp,pureValue]
    change value (unit G) (vacuum G) • X.value x = X.value x
    rw [value_vac,one_smul]

variable {V : Type} [AddCommGroup V] [Module ℂ V]
  (A : DoubleModule G V)

def embed : A.space ⊗[ℂ] A.space →ₗ[ℂ] V ⊗[ℂ] V :=
  TensorProduct.map A.space.subtype A.space.subtype

theorem embedding : Function.Injective (embed A) := by
  obtain ⟨r,h⟩ := A.space.subtype.exists_leftInverse_of_injective A.space.ker_subtype
  apply Function.LeftInverse.injective (g := TensorProduct.map r r)
  intro z
  induction z using TensorProduct.inductionOn with
  | tmul x y =>
    have e (x : A.space) : r x.val = x := LinearMap.congr_fun h x
    change r x.val ⊗ₜ[ℂ] r y.val = _
    rw [e,e]
  | add _ _ hu hv => rw [map_add,map_add,hu,hv]

theorem embedRange : DoubleModule.pureSpace A A ≤ LinearMap.range (embed A) := by
  apply Submodule.span_le.mpr
  rintro _ ⟨x,hx,y,hy,rfl⟩
  exact ⟨⟨x,hx⟩ ⊗ₜ[ℂ] (⟨y,hy⟩ : A.space),rfl⟩

theorem embedMap (p : Module.End ℂ V) (h : ∀ x ∈ A.space, p x ∈ A.space)
    (z : A.space ⊗[ℂ] A.space) :
    embed A (TensorProduct.map (p.restrict h) (p.restrict h) z) =
      TensorProduct.map p p (embed A z) := by
  induction z using TensorProduct.inductionOn with
  | tmul _ _ => rfl
  | add _ _ hu hv => rw [map_add,map_add,map_add,map_add,hu,hv]

theorem embedGrade (g : G) (z : A.space ⊗[ℂ] A.space) :
    embed A (DoubleModule.pairGrade A.onSpace A.onSpace g z) =
      DoubleModule.pairGrade A A g (embed A z) := by
  simp only [DoubleModule.pairGrade,LinearMap.sum_apply,map_sum]
  apply Finset.sum_congr rfl
  intro a _
  induction z using TensorProduct.inductionOn with
  | tmul _ _ => rfl
  | add _ _ hu hv => rw [map_add,map_add,map_add,map_add,hu,hv]

variable [FiniteDimensional ℂ V]

theorem productLift (m : V →ₗ[ℂ] V →ₗ[ℂ] V) (hm : A.bilinear m) :
    ∃ f : pair (ofSpace A) (ofSpace A) ⟶ ofSpace A, ∀ x y : A.space,
      (lin f (x ⊗ₜ[ℂ] y)).val = m x.val y.val := by
  let p := (TensorProduct.lift m).comp (embed A)
  have into (z : A.space ⊗[ℂ] A.space) : p z ∈ A.space := by
    induction z using TensorProduct.inductionOn with
    | tmul x y => exact (hm _ x.property _ y.property).1
    | add _ _ hu hv => rw [map_add]; exact A.space.add_mem hu hv
  refine ⟨⟨p.codRestrict A.space into,?_,?_⟩,fun _ _ => rfl⟩
  · intro g z
    apply Subtype.ext
    change p (DoubleModule.pairGrade A.onSpace A.onSpace g z) = A.grade g (p z)
    refine DoubleModule.pure_induction A.onSpace A.onSpace
      (fun v => p (DoubleModule.pairGrade A.onSpace A.onSpace g v) = A.grade g (p v))
      ?_ ?_ ?_ ?_ z ((pair (ofSpace A) (ofSpace A)).mem z)
    · intro x hx y hy a b ha hb
      rw [DoubleModule.pairGrade_apply _ _ hx hy ha hb]
      have e : A.grade (a*b) (p (x ⊗ₜ[ℂ] y)) = p (x ⊗ₜ[ℂ] y) :=
        (hm _ x.property _ y.property).2.1 a b (congrArg Subtype.val ha) (congrArg Subtype.val hb)
      have k := A.orthogonal g (a*b) _ (into (x ⊗ₜ[ℂ] y))
      rw [e] at k
      rw [k]; split <;> simp
    · simp
    · intro _ _ hu hv; rw [map_add,map_add,map_add,map_add,hu,hv]
    · intro _ _ hu; rw [map_smul,map_smul,map_smul,map_smul,hu]
  · intro t z
    apply Subtype.ext
    change A.space ⊗[ℂ] A.space at z
    change p (TensorProduct.map (A.onSpace.act t) (A.onSpace.act t) z) = A.act t (p z)
    induction z using TensorProduct.inductionOn with
    | tmul x y => exact ((hm _ x.property _ y.property).2.2 t).symm
    | add _ _ hu hv => rw [map_add,map_add,map_add,map_add,hu,hv]

variable (ortho : ∀ a b x, A.grade a (A.grade b x) = if a = b then A.grade b x else 0)

include ortho in
omit [FiniteDimensional ℂ V] in
theorem tensorGrade (d : V →ₗ[ℂ] V ⊗[ℂ] V) (hd : A.tensorMap d) (g : G) (x : A.space) :
    d (A.grade g x.val) = DoubleModule.pairGrade A A g (d x.val) := by
  have aux (a : G) : DoubleModule.pairGrade A A g (d (A.grade a x.val)) =
      if g = a then d (A.grade a x.val) else 0 := by
    have h := (hd _ (A.grade_mem a _ x.property)).2.1 a
      ((ortho a a _).trans (ite_eq_left rfl))
    generalize d (A.grade a x.val) = w at h ⊢
    induction h using Submodule.span_induction with
    | zero => simp
    | add _ _ _ _ hu hv => rw [map_add,hu,hv]; split <;> simp
    | smul _ _ _ hu => rw [map_smul,hu]; split <;> simp
    | mem _ h =>
      obtain ⟨b,y,z,hy,hz,rfl⟩ := h
      have l (u : G) : A.grade u y = if u = b then y else 0 := by
        simpa only [hy] using ortho u b y
      have r : A.grade (b⁻¹*g) z = if g = a then z else 0 := by
        simpa only [hz,mul_right_inj] using ortho (b⁻¹*g) (b⁻¹*a) z
      rw [DoubleModule.pairGrade,LinearMap.sum_apply,
        Finset.sum_eq_single_of_mem b (Finset.mem_univ _)]
      · rw [TensorProduct.map_tmul,hy,r]; split <;> simp
      · intro u _ ne; rw [TensorProduct.map_tmul,l,ite_eq_right ne,TensorProduct.zero_tmul]
  conv => rhs; rw [← A.total _ x.property,map_sum,map_sum]
  simp [aux]

include ortho in
theorem tensorLift (d : V →ₗ[ℂ] V ⊗[ℂ] V) (hd : A.tensorMap d) :
    ∃ f : ofSpace A ⟶ pair (ofSpace A) (ofSpace A), ∀ x : A.space, embed A (lin f x) = d x.val := by
  let e := LinearEquiv.ofInjective (embed A) (embedding A)
  let p := e.symm.toLinearMap.comp ((d.comp A.space.subtype).codRestrict
    (LinearMap.range (embed A)) (fun x => embedRange A (hd _ x.property).1))
  have fact (x : A.space) : embed A (p x) = d x.val :=
    congrArg Subtype.val (e.apply_symm_apply ⟨d x.val,embedRange A (hd _ x.property).1⟩)
  refine ⟨⟨p,?_,?_⟩,fact⟩
  · intro g x
    change ↥A.space at x
    apply embedding A
    change embed A (p (A.onSpace.grade g x)) = embed A (DoubleModule.pairGrade A.onSpace A.onSpace g (p x))
    rw [fact,embedGrade,fact]
    exact tensorGrade A ortho d hd g x
  · intro t x
    change ↥A.space at x
    apply embedding A
    change embed A (p (A.onSpace.act t x)) = embed A
      (TensorProduct.map ((A.act t).restrict (A.act_mem t)) ((A.act t).restrict (A.act_mem t)) (p x))
    rw [fact,embedMap,fact]
    exact ((hd _ x.property).2.2 t).symm

omit [FiniteDimensional ℂ V] in
theorem embedCross (x y : A.space) :
    embed A (A.onSpace.crossing A.onSpace (x ⊗ₜ[ℂ] y)) =
      ∑ a, A.grade a y.val ⊗ₜ[ℂ] A.act a x.val := by
  rw [DoubleModule.crossing_apply,map_sum]
  rfl

def realization (orth : ∀ a b x, A.grade a (A.grade b x) = if a = b then A.grade b x else 0) :
    DoubleRealization (fiber G) A where
  X := ofSpace A
  coord := value (ofSpace A)
  pair := (embed A).comp (value (ofSpace A ⊗ ofSpace A)).toLinearMap
  inj := (embedding A).comp (value _).injective
  pure x y := by
    change embed A (value _ (tensorValue _ _ (x ⊗ₜ[ℂ] y))) = _
    rw [pureValue]
    rfl
  braid x y := by
    change embed A (value _ (tensorValue _ _ (x ⊗ₜ[ℂ] y) ≫ (β_ _ _).hom)) = _
    rw [value_comp,pureValue]
    change embed A (A.onSpace.crossing A.onSpace (value _ x ⊗ₜ[ℂ] value _ y)) = _
    exact embedCross A _ _
  invariant f := by
    change unit G ⟶ ofSpace A at f
    change A.Fixed (value _ (vacuum G ≫ f)).val
    rw [value_comp,value_vac]
    refine ⟨(lin f 1).property,?_,?_⟩
    · have h := f.property.1 1 1
      change lin f ((if (1 : G) = 1 then (LinearMap.id : Module.End ℂ ℂ) else 0) 1) = _ at h
      rw [ite_eq_left rfl] at h
      exact congrArg Subtype.val h.symm
    · intro t
      exact congrArg Subtype.val (f.property.2 t 1).symm
  liftUnit x h := by
    let v : A.space := ⟨x,h.1⟩
    let f := fromUnit (Y := ofSpace A) v
      ⟨(ofSpace A).mem v,Subtype.ext h.2.1,fun t => Subtype.ext (h.2.2 t)⟩
    refine ⟨f,?_⟩
    change (value _ (vacuum G ≫ f)).val = x
    rw [value_comp,value_vac]
    exact congrArg Subtype.val (one_smul ℂ v)
  liftProduct m hm := by
    obtain ⟨f,h⟩ := productLift A m hm
    refine ⟨f,fun x y => ?_⟩
    change (value _ (tensorValue _ _ (x ⊗ₜ[ℂ] y) ≫ f)).val = _
    rw [value_comp,pureValue]
    exact h _ _
  liftTensor d hd := by
    obtain ⟨f,h⟩ := tensorLift A orth d hd
    exact ⟨f,fun x => h (value _ x)⟩

end
end WeylLib.Topo.DoubleRep
