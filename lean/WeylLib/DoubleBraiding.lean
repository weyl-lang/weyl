import WeylLib.DoubleRegular

namespace WeylLib.Topo.DoubleModule

open WeylLib.Ribbon.Loop
open scoped TensorProduct

universe w
variable {G : Type w} [Group G] [Fintype G] [DecidableEq G]
  {V W : Type w} [AddCommGroup V] [Module ℂ V] [AddCommGroup W] [Module ℂ W]
  (A : DoubleModule G V) (B : DoubleModule G W)

noncomputable def crossing : V ⊗[ℂ] W →ₗ[ℂ] W ⊗[ℂ] V :=
  ∑ b : G, (TensorProduct.map (B.grade b) (A.act b)).comp (TensorProduct.comm ℂ V W).toLinearMap

noncomputable def uncross : W ⊗[ℂ] V →ₗ[ℂ] V ⊗[ℂ] W :=
  ∑ b : G, (TensorProduct.map (A.act b⁻¹) (B.grade b)).comp (TensorProduct.comm ℂ W V).toLinearMap

theorem crossing_apply (x : V) (y : W) :
    crossing A B (x ⊗ₜ[ℂ] y) = ∑ b, B.grade b y ⊗ₜ[ℂ] A.act b x := by
  simp [crossing,LinearMap.sum_apply]

theorem uncross_apply (x : V) (y : W) :
    uncross A B (y ⊗ₜ[ℂ] x) = ∑ b, A.act b⁻¹ x ⊗ₜ[ℂ] B.grade b y := by
  simp [uncross,LinearMap.sum_apply]

theorem cross_grade (x : V) (y : W) (hy : y ∈ B.space) (b : G) :
    crossing A B (x ⊗ₜ[ℂ] B.grade b y) = B.grade b y ⊗ₜ[ℂ] A.act b x := by
  rw [crossing_apply,Finset.sum_eq_single_of_mem b (Finset.mem_univ _)]
  · rw [B.orthogonal b b y hy,ite_eq_left rfl]
  · intro a _ ne
    rw [B.orthogonal a b y hy,ite_eq_right ne,TensorProduct.zero_tmul]

theorem uncross_grade (x : V) (y : W) (hy : y ∈ B.space) (b : G) :
    uncross A B (B.grade b y ⊗ₜ[ℂ] x) = A.act b⁻¹ x ⊗ₜ[ℂ] B.grade b y := by
  rw [uncross_apply,Finset.sum_eq_single_of_mem b (Finset.mem_univ _)]
  · rw [B.orthogonal b b y hy,ite_eq_left rfl]
  · intro a _ ne
    rw [B.orthogonal a b y hy,ite_eq_right ne,TensorProduct.tmul_zero]

theorem crossing_inverse (x : V) (hx : x ∈ A.space) (y : W) (hy : y ∈ B.space) :
    uncross A B (crossing A B (x ⊗ₜ[ℂ] y)) = x ⊗ₜ[ℂ] y ∧
      crossing A B (uncross A B (y ⊗ₜ[ℂ] x)) = y ⊗ₜ[ℂ] x := by
  constructor
  · rw [crossing_apply,map_sum]
    simp only [uncross_grade A B _ y hy,A.product _ _ x hx,mul_inv_cancel,A.identity x hx,
      ← TensorProduct.tmul_sum,B.total y hy]
  · rw [uncross_apply,map_sum]
    simp only [cross_grade A B _ y hy,A.product _ _ x hx,inv_mul_cancel,A.identity x hx,
      ← TensorProduct.sum_tmul,B.total y hy]

theorem crossing_equivariant (x : V) (hx : x ∈ A.space) (y : W) (hy : y ∈ B.space) (t : G) :
    crossing A B (A.act t x ⊗ₜ[ℂ] B.act t y) =
      TensorProduct.map (B.act t) (A.act t) (crossing A B (x ⊗ₜ[ℂ] y)) := by
  rw [crossing_apply,crossing_apply,map_sum]
  let e := (Equiv.mulLeft t⁻¹).trans (Equiv.mulRight t)
  conv => lhs; rw [← Equiv.sum_comp e]
  apply Finset.sum_congr rfl
  intro b _
  rw [show e b = source b t from rfl,B.covariance b t y hy,TensorProduct.map_tmul,
    A.product _ _ x hx,A.product _ _ x hx,show t * source b t = b*t by simp [source,mul_assoc]]

theorem crossing_degree (x : V) (hx : x ∈ A.space) (y : W) (hy : y ∈ B.space)
    (a b : G) (ha : A.grade a x = x) (hb : B.grade b y = y) :
    crossing A B (x ⊗ₜ[ℂ] y) = y ⊗ₜ[ℂ] A.act b x ∧
      A.grade (source a b) (A.act b x) = A.act b x ∧ b * source a b = a*b := by
  have e := cross_grade A B x y hy b
  rw [hb] at e
  exact ⟨e,by rw [A.covariance a b x hx,ha],by simp [source,mul_assoc]⟩

def pureSpace := Submodule.span ℂ
  {z : V ⊗[ℂ] W | ∃ x ∈ A.space, ∃ y ∈ B.space, z = x ⊗ₜ[ℂ] y}

theorem pure_mem {x : V} {y : W} (hx : x ∈ A.space) (hy : y ∈ B.space) :
    x ⊗ₜ[ℂ] y ∈ pureSpace A B := Submodule.subset_span ⟨x,hx,y,hy,rfl⟩

theorem pure_induction (P : V ⊗[ℂ] W → Prop)
    (base : ∀ x ∈ A.space, ∀ y ∈ B.space, ∀ a b : G, A.grade a x = x → B.grade b y = y →
      P (x ⊗ₜ[ℂ] y))
    (zero : P 0) (add : ∀ z v, P z → P v → P (z+v)) (smul : ∀ d : ℂ, ∀ z, P z → P (d • z))
    (z : V ⊗[ℂ] W) (hz : z ∈ pureSpace A B) : P z := by
  have sum (f : G → V ⊗[ℂ] W) (h : ∀ a, P (f a)) : P (∑ a, f a) := by
    exact Finset.sum_induction f P (fun _ _ hx hy => add _ _ hx hy) zero (fun a _ => h a)
  induction hz using Submodule.span_induction with
  | zero => exact zero
  | add _ _ _ _ ha hb => exact add _ _ ha hb
  | smul _ _ _ ha => exact smul _ _ ha
  | mem _ h =>
    obtain ⟨x,hx,y,hy,rfl⟩ := h
    rw [← A.total x hx,← B.total y hy,TensorProduct.sum_tmul]
    apply sum
    intro a
    rw [TensorProduct.tmul_sum]
    apply sum
    intro b
    exact base _ (A.grade_mem a x hx) _ (B.grade_mem b y hy) a b
      ((A.orthogonal _ _ x hx).trans (ite_eq_left rfl))
      ((B.orthogonal _ _ y hy).trans (ite_eq_left rfl))

noncomputable def pairGrade (g : G) :=
  ∑ a : G, TensorProduct.map (A.grade a) (B.grade (a⁻¹*g))

theorem pairGrade_apply {x : V} {y : W} (hx : x ∈ A.space) (hy : y ∈ B.space)
    {a b : G} (ha : A.grade a x = x) (hb : B.grade b y = y) (g : G) :
    pairGrade A B g (x ⊗ₜ[ℂ] y) = if g = a*b then x ⊗ₜ[ℂ] y else 0 := by
  have left (u : G) : A.grade u x = if u = a then x else 0 := by
    simpa only [ha] using A.orthogonal u a x hx
  have right (u : G) : B.grade u y = if u = b then y else 0 := by
    simpa only [hb] using B.orthogonal u b y hy
  rw [pairGrade,LinearMap.sum_apply,Finset.sum_eq_single_of_mem a (Finset.mem_univ _)]
  · rw [TensorProduct.map_tmul,ha,right]
    simp only [inv_mul_eq_iff_eq_mul]
    split <;> simp
  · intro u _ ne
    rw [TensorProduct.map_tmul,left,ite_eq_right ne,TensorProduct.zero_tmul]

noncomputable def tensor : DoubleModule G (V ⊗[ℂ] W) where
  space := pureSpace A B
  grade := pairGrade A B
  act t := TensorProduct.map (A.act t) (B.act t)
  grade_mem g z hz := by
    refine pure_induction A B (fun z => pairGrade A B g z ∈ pureSpace A B) ?_ ?_ ?_ ?_ z hz
    · intro x hx y hy a b ha hb
      rw [pairGrade_apply A B hx hy ha hb]
      split
      · exact pure_mem A B hx hy
      · exact Submodule.zero_mem _
    · simp
    · intro _ _ ha hb; rw [map_add]; exact Submodule.add_mem _ ha hb
    · intro _ _ ha; rw [map_smul]; exact Submodule.smul_mem _ _ ha
  act_mem t z hz := by
    refine pure_induction A B (fun z => TensorProduct.map (A.act t) (B.act t) z ∈ pureSpace A B) ?_ ?_ ?_ ?_ z hz
    · intro x hx y hy _ _ _ _
      rw [TensorProduct.map_tmul]
      exact pure_mem A B (A.act_mem t _ hx) (B.act_mem t _ hy)
    · simp
    · intro _ _ ha hb; rw [map_add]; exact Submodule.add_mem _ ha hb
    · intro _ _ ha; rw [map_smul]; exact Submodule.smul_mem _ _ ha
  total z hz := by
    refine pure_induction A B (fun z => ∑ g, pairGrade A B g z = z) ?_ ?_ ?_ ?_ z hz
    · intro x hx y hy a b ha hb; simp [pairGrade_apply A B hx hy ha hb]
    · simp
    · intro _ _ ha hb; simp [Finset.sum_add_distrib,ha,hb]
    · intro _ _ ha; simp [← Finset.smul_sum,ha]
  orthogonal g h z hz := by
    refine pure_induction A B (fun z => pairGrade A B g (pairGrade A B h z) = if g = h then pairGrade A B h z else 0) ?_ ?_ ?_ ?_ z hz
    · intro x hx y hy a b ha hb
      by_cases e : h = a*b
      · subst h
        rw [pairGrade_apply A B hx hy ha hb,ite_eq_left rfl,pairGrade_apply A B hx hy ha hb]
      · rw [pairGrade_apply A B hx hy ha hb,ite_eq_right e,map_zero]
        split <;> rfl
    · simp
    · intro _ _ ha hb; rw [map_add,map_add,ha,hb]; split <;> simp
    · intro _ _ ha; rw [map_smul,map_smul,ha]; split <;> simp
  identity z hz := by
    refine pure_induction A B (fun z => TensorProduct.map (A.act 1) (B.act 1) z = z) ?_ ?_ ?_ ?_ z hz
    · intro x hx y hy _ _ _ _; rw [TensorProduct.map_tmul,A.identity x hx,B.identity y hy]
    · simp
    · intro _ _ ha hb; rw [map_add,ha,hb]
    · intro _ _ ha; rw [map_smul,ha]
  product s t z hz := by
    refine pure_induction A B (fun z => TensorProduct.map (A.act t) (B.act t) (TensorProduct.map (A.act s) (B.act s) z) = TensorProduct.map (A.act (s*t)) (B.act (s*t)) z) ?_ ?_ ?_ ?_ z hz
    · intro x hx y hy _ _ _ _
      simp only [TensorProduct.map_tmul,A.product _ _ x hx,B.product _ _ y hy]
    · simp
    · intro _ _ ha hb; rw [map_add,map_add,map_add,ha,hb]
    · intro _ _ ha; rw [map_smul,map_smul,map_smul,ha]
  covariance g t z hz := by
    refine pure_induction A B (fun z => pairGrade A B (source g t) (TensorProduct.map (A.act t) (B.act t) z) = TensorProduct.map (A.act t) (B.act t) (pairGrade A B g z)) ?_ ?_ ?_ ?_ z hz
    · intro x hx y hy a b ha hb
      have l := A.covariance a t x hx
      have r := B.covariance b t y hy
      rw [ha] at l
      rw [hb] at r
      rw [TensorProduct.map_tmul,pairGrade_apply A B (A.act_mem t x hx) (B.act_mem t y hy) l r,
        pairGrade_apply A B hx hy ha hb]
      have eq : source g t = source a t * source b t ↔ g = a*b := by
        simp [source,mul_assoc]
        rw [← mul_assoc,mul_right_cancel_iff]
      simp only [eq]
      split <;> simp
    · simp
    · intro _ _ ha hb; rw [map_add,map_add,map_add,map_add,ha,hb]
    · intro _ _ ha; rw [map_smul,map_smul,map_smul,map_smul,ha]

theorem braid_morphism (z : V ⊗[ℂ] W) (hz : z ∈ (tensor A B).space) :
    crossing A B z ∈ (tensor B A).space ∧
    (∀ g, crossing A B ((tensor A B).grade g z) = (tensor B A).grade g (crossing A B z)) ∧
    (∀ t, crossing A B ((tensor A B).act t z) = (tensor B A).act t (crossing A B z)) ∧
    uncross A B (crossing A B z) = z := by
  refine pure_induction A B (fun v => crossing A B v ∈ pureSpace B A ∧
    (∀ g, crossing A B (pairGrade A B g v) = pairGrade B A g (crossing A B v)) ∧
    (∀ t, crossing A B (TensorProduct.map (A.act t) (B.act t) v) =
      TensorProduct.map (B.act t) (A.act t) (crossing A B v)) ∧
    uncross A B (crossing A B v) = v) ?_ ?_ ?_ ?_ z hz
  · intro x hx y hy a b ha hb
    obtain ⟨e,l,r⟩ := crossing_degree A B x hx y hy a b ha hb
    refine ⟨?_,?_,crossing_equivariant A B x hx y hy,(crossing_inverse A B x hx y hy).1⟩
    · rw [e]
      exact pure_mem B A hy (A.act_mem b x hx)
    · intro g
      rw [pairGrade_apply A B hx hy ha hb,e,pairGrade_apply B A hy (A.act_mem b x hx) hb l,r]
      split <;> simp [e]
  · simp
  · rintro v w ⟨hv,gv,tv,iv⟩ ⟨hw,gw,tw,iw⟩
    simp only [map_add,gv,gw,tv,tw,iv,iw]
    exact ⟨Submodule.add_mem _ hv hw,fun _ => trivial,fun _ => trivial,trivial⟩
  · rintro d v ⟨hv,gv,tv,iv⟩
    simp only [map_smul,gv,tv,iv]
    exact ⟨Submodule.smul_mem _ d hv,fun _ => trivial,fun _ => trivial,trivial⟩

noncomputable def twist : Module.End ℂ V :=
  ∑ a : G, (A.act a).comp (A.grade a)

theorem twist_grade (x : V) (hx : x ∈ A.space) {a : G} (ha : A.grade a x = x) :
    twist A x = A.act a x := by
  rw [twist,LinearMap.sum_apply,Finset.sum_eq_single_of_mem a (Finset.mem_univ _)]
  · rw [LinearMap.comp_apply,ha]
  · intro b _ ne
    have e := A.orthogonal b a x hx
    rw [ha,ite_eq_right ne] at e
    rw [LinearMap.comp_apply,e,map_zero]

variable {Z : Type w} [AddCommGroup Z] [Module ℂ Z] (C : DoubleModule G Z)

theorem hexagon_left (x : V) (hx : x ∈ A.space) (y : W) (hy : y ∈ B.space)
    (z : Z) (hz : z ∈ C.space) :
    crossing A (tensor B C) (x ⊗ₜ[ℂ] (y ⊗ₜ[ℂ] z)) =
      (TensorProduct.assoc ℂ W Z V).symm
        (TensorProduct.map LinearMap.id (crossing A C)
          (TensorProduct.assoc ℂ W V Z (crossing A B (x ⊗ₜ[ℂ] y) ⊗ₜ[ℂ] z))) := by
  have pure (b d : G) :
      crossing A (tensor B C) (x ⊗ₜ[ℂ] (B.grade b y ⊗ₜ[ℂ] C.grade d z)) =
        (TensorProduct.assoc ℂ W Z V).symm
          (TensorProduct.map LinearMap.id (crossing A C)
            (TensorProduct.assoc ℂ W V Z
              (crossing A B (x ⊗ₜ[ℂ] B.grade b y) ⊗ₜ[ℂ] C.grade d z))) := by
    have by' := B.grade_mem b y hy
    have cz := C.grade_mem d z hz
    have grade : (tensor B C).grade (b*d) (B.grade b y ⊗ₜ[ℂ] C.grade d z) =
        B.grade b y ⊗ₜ[ℂ] C.grade d z :=
      (pairGrade_apply B C by' cz ((B.orthogonal b b y hy).trans (ite_eq_left rfl))
        ((C.orthogonal d d z hz).trans (ite_eq_left rfl)) _).trans (ite_eq_left rfl)
    have e := cross_grade A (tensor B C) x _ (pure_mem B C by' cz) (b*d)
    rw [grade] at e
    rw [e,cross_grade A B x y hy b,TensorProduct.assoc_tmul,TensorProduct.map_tmul,
      cross_grade A C _ z hz d,TensorProduct.assoc_symm_tmul,A.product _ _ x hx]
    rfl
  rw [← B.total y hy,← C.total z hz]
  simp only [TensorProduct.sum_tmul,TensorProduct.tmul_sum,map_sum]
  exact Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun d _ => pure d b

theorem hexagon_right (x : V) (y : W) (z : Z) (hz : z ∈ C.space) :
    crossing (tensor A B) C ((x ⊗ₜ[ℂ] y) ⊗ₜ[ℂ] z) =
      TensorProduct.assoc ℂ Z V W
        (TensorProduct.map (crossing A C) LinearMap.id
          ((TensorProduct.assoc ℂ V Z W).symm (x ⊗ₜ[ℂ] crossing B C (y ⊗ₜ[ℂ] z)))) := by
  rw [← C.total z hz]
  simp only [TensorProduct.tmul_sum,map_sum]
  apply Finset.sum_congr rfl
  intro d _
  rw [cross_grade _ C _ z hz d,cross_grade B C _ z hz d,TensorProduct.assoc_symm_tmul,
    TensorProduct.map_tmul,cross_grade A C _ z hz d,TensorProduct.assoc_tmul]
  exact congrArg (fun v => C.grade d z ⊗ₜ[ℂ] v) (TensorProduct.map_tmul _ _ _ _)

end WeylLib.Topo.DoubleModule
