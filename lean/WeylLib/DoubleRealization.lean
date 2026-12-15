import WeylLib.BoundaryAlgebra

namespace WeylLib.Topo

open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct

universe v u w

variable {G : Type w} [Group G] [Fintype G] [DecidableEq G]
  {V : Type w} [AddCommGroup V] [Module ℂ V]

structure DoubleModule (G V : Type w) [Group G] [Fintype G] [DecidableEq G]
    [AddCommGroup V] [Module ℂ V] where
  space : Submodule ℂ V
  grade : G → Module.End ℂ V
  act : G → Module.End ℂ V
  grade_mem : ∀ a, ∀ x ∈ space, grade a x ∈ space
  act_mem : ∀ t, ∀ x ∈ space, act t x ∈ space
  total : ∀ x ∈ space, ∑ a, grade a x = x
  orthogonal : ∀ a b, ∀ x ∈ space, grade a (grade b x) = if a = b then grade b x else 0
  identity : ∀ x ∈ space, act 1 x = x
  product : ∀ t u, ∀ x ∈ space, act u (act t x) = act (t*u) x
  covariance : ∀ a t, ∀ x ∈ space, grade (source a t) (act t x) = act t (grade a x)

namespace DoubleModule

variable (W : DoubleModule G V)

def Fixed (x : V) : Prop := x ∈ W.space ∧ W.grade 1 x = x ∧ ∀ t, W.act t x = x

def bilinear (m : V →ₗ[ℂ] V →ₗ[ℂ] V) : Prop :=
  ∀ x ∈ W.space, ∀ y ∈ W.space, m x y ∈ W.space ∧
    (∀ a b, W.grade a x = x → W.grade b y = y → W.grade (a*b) (m x y) = m x y) ∧
    ∀ t, W.act t (m x y) = m (W.act t x) (W.act t y)

def tensorMap (d : V →ₗ[ℂ] V ⊗[ℂ] V) : Prop :=
  ∀ x ∈ W.space,
    d x ∈ Submodule.span ℂ {z | ∃ y ∈ W.space, ∃ u ∈ W.space, z = y ⊗ₜ[ℂ] u} ∧
    (∀ a, W.grade a x = x → d x ∈ Submodule.span ℂ
      {z | ∃ b : G, ∃ y u, W.grade b y = y ∧ W.grade (b⁻¹*a) u = u ∧ z = y ⊗ₜ[ℂ] u}) ∧
    ∀ t, TensorProduct.map (W.act t) (W.act t) (d x) = d (W.act t x)

variable (H : Subgroup G) [Fintype H] (ω : H → H → ℂˣ)
    (c : ∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d))

noncomputable def channels : DoubleModule G (LocalOp H) where
  space := channelSpace H ω
  grade := flux H
  act := rightAction H
  grade_mem a X hx := by
    induction hx using Submodule.span_induction with
    | zero => simp
    | add _ _ _ _ ha hb => rw [map_add]; exact Submodule.add_mem _ ha hb
    | smul _ _ _ ha => rw [map_smul]; exact Submodule.smul_mem _ _ ha
    | mem _ h =>
      obtain ⟨⟨x,g⟩,rfl⟩ := h
      rw [flux_channel H ω c]
      split
      · exact Submodule.subset_span ⟨(x,g),rfl⟩
      · exact Submodule.zero_mem _
  act_mem t X hx := by
    induction hx using Submodule.span_induction with
    | zero => simp
    | add _ _ _ _ ha hb => rw [map_add]; exact Submodule.add_mem _ ha hb
    | smul _ _ _ ha => rw [map_smul]; exact Submodule.smul_mem _ _ ha
    | mem _ h =>
      obtain ⟨⟨x,g⟩,rfl⟩ := h
      rw [right_channel H ω c]
      exact Submodule.subset_span ⟨(x,g*t),rfl⟩
  total X _ := by
    ext q p
    simp [Matrix.sum_apply,flux_apply,mask]
  orthogonal a b X _ := by
    ext q p
    by_cases e : source (q.1.val*p.1.val⁻¹) p.2.2 = b
    · subst b
      by_cases h : a = source (q.1.val*p.1.val⁻¹) p.2.2
      · subst a
        simp [flux_apply,mask]
      · rw [ite_eq_right h]
        simp [flux_apply,mask,Ne.symm h]
    · by_cases h : a = b
      · subst a
        simp [flux_apply,mask,e]
      · rw [ite_eq_right h]
        simp [flux_apply,mask,e]
  identity X _ := by
    ext q p
    simp [right_apply,rightShift]
  product t u X _ := right_mul H t u X
  covariance a t X hx := flux_covariant H ω c X hx a t

include c in
theorem channels_unit (norm : ∀ x, ω 1 x = 1) : (channels H ω c).Fixed 1 := by
  refine ⟨channel_unit H ω c norm,?_,?_⟩
  · change flux H 1 1 = 1
    rw [endpoint_unit H ω norm,map_sum]
    simp [flux_endpoint,source]
  · intro t
    change rightAction H t 1 = 1
    rw [endpoint_unit H ω norm,map_sum]
    simp only [right_endpoint]
    exact Equiv.sum_comp (Equiv.mulRight t) (endpoint H ω 1)

include c in
theorem channels_product : (channels H ω c).bilinear (LinearMap.mul ℂ (LocalOp H)) := by
  intro x hx y hy
  refine ⟨channel_product H ω c _ _ hx hy,?_,fun t => right_product H x y t⟩
  intro a b ha hb
  change flux H a x = x at ha
  change flux H b y = y at hb
  have h := flux_product H ω c x y hy a b
  rw [ha,hb] at h
  exact h

variable {K : Type*} [Fintype K] (rep : K → G)

noncomputable def splitLinear : LocalOp H →ₗ[ℂ] LocalOp H ⊗[ℂ] LocalOp H where
  toFun := split H ω rep
  map_add' := by intros; rw [split,TensorProduct.tmul_add,mul_add]; rfl
  map_smul' := by intros; rw [split,TensorProduct.tmul_smul,mul_smul_comm]; rfl

include c in
theorem channels_split (norm : ∀ x, ω 1 x = 1)
    (cosets : Function.Bijective (fun p : K × H => rep p.1 * p.2.val)) :
    (channels H ω c).tensorMap (splitLinear H ω rep) :=
  fun x hx => ⟨split_mem H ω c rep x hx,split_degree H ω c rep x hx,
    split_equivariant H ω c rep cosets norm x⟩

end DoubleModule

variable {C : Type u} [F : FusionCategory.{v} C] [BraidedCategory C] {R : C}

structure DoubleRealization (D : Fiber R) (W : DoubleModule G V) where
  X : C
  coord : (R ⟶ X) ≃ₗ[ℂ] W.space
  pair : (R ⟶ X ⊗ X) →ₗ[ℂ] V ⊗[ℂ] V
  inj : Function.Injective pair
  pure : ∀ x y, pair (D.tensor X X (x ⊗ₜ[ℂ] y)) = (coord x).val ⊗ₜ[ℂ] (coord y).val
  braid : ∀ x y, pair (D.tensor X X (x ⊗ₜ[ℂ] y) ≫ (β_ X X).hom) =
    ∑ a : G, W.grade a (coord y).val ⊗ₜ[ℂ] W.act a (coord x).val
  invariant : ∀ f : 𝟙_ C ⟶ X, W.Fixed (coord (D.vac ≫ f)).val
  liftUnit : ∀ x, W.Fixed x → ∃ f : 𝟙_ C ⟶ X, (coord (D.vac ≫ f)).val = x
  liftProduct : ∀ m, W.bilinear m → ∃ f : X ⊗ X ⟶ X, ∀ x y,
    (coord (D.tensor X X (x ⊗ₜ[ℂ] y) ≫ f)).val = m (coord x).val (coord y).val
  liftTensor : ∀ d, W.tensorMap d → ∃ f : X ⟶ X ⊗ X, ∀ x,
    pair (x ≫ f) = d (coord x).val

namespace DoubleRealization

variable {D : Fiber R} (H : Subgroup G) [Fintype H] (ω : H → H → ℂˣ)
  (c : ∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d))
  (norm : ∀ x, ω 1 x = 1)
  {K : Type*} [Fintype K] (rep : K → G)
  (cosets : Function.Bijective (fun p : K × H => rep p.1 * p.2.val))
  (size : Module.finrank ℂ (R ⟶ R) = Fintype.card G ^ 2)
  (M : DoubleRealization D (DoubleModule.channels H ω c))

noncomputable def model : ChannelModel D H ω rep where
  X := M.X
  size := size
  coord := M.coord
  pair := M.pair
  inj := M.inj
  pure := M.pure
  unit := (M.liftUnit 1 (DoubleModule.channels_unit H ω c norm)).choose
  prod := (M.liftProduct _ (DoubleModule.channels_product H ω c)).choose
  sectionMap := (M.liftTensor _ (DoubleModule.channels_split H ω c rep norm cosets)).choose
  unit_eval := (M.liftUnit 1 (DoubleModule.channels_unit H ω c norm)).choose_spec
  prod_eval := (M.liftProduct _ (DoubleModule.channels_product H ω c)).choose_spec
  section_eval := (M.liftTensor _ (DoubleModule.channels_split H ω c rep norm cosets)).choose_spec
  braid := M.braid
  neutral f := (M.invariant f).2.1
  invariant f := (M.invariant f).2.2

noncomputable def boundary (closed : IsAlgClosed ℂ) : LagrangianAlgebra C :=
  (model H ω c norm rep cosets size M).lagrangian c norm cosets closed

end DoubleRealization
end WeylLib.Topo
