import WeylLib.DoubleRealization

namespace WeylLib.Topo.DoubleModule

open WeylLib.Ribbon.Loop

universe w
variable (G : Type w) [Group G] [Fintype G] [DecidableEq G]

abbrev RegularSpace := G × G → ℂ

noncomputable def projection (a : G) : Module.End ℂ (RegularSpace G) where
  toFun f p := if source p.1 p.2 = a then f p else 0
  map_add' := by intros; funext p; simp; split <;> simp
  map_smul' := by intros; funext p; simp

noncomputable def translation (t : G) : Module.End ℂ (RegularSpace G) where
  toFun f p := f (p.1,p.2*t⁻¹)
  map_add' := by intros; rfl
  map_smul' := by intros; rfl

omit [Fintype G] in
theorem project_apply (a : G) (f : RegularSpace G) (p : G × G) :
    projection G a f p = if source p.1 p.2 = a then f p else 0 := rfl

omit [Fintype G] [DecidableEq G] in
theorem translate_apply (t : G) (f : RegularSpace G) (p : G × G) :
    translation G t f p = f (p.1,p.2*t⁻¹) := rfl

noncomputable def regular : DoubleModule G (RegularSpace G) where
  space := ⊤
  grade := projection G
  act := translation G
  grade_mem := by simp
  act_mem := by simp
  total f _ := by funext p; simp [Finset.sum_apply,project_apply]
  orthogonal a b f _ := by
    funext p
    by_cases h : a = b
    · subst b
      by_cases e : source p.1 p.2 = a <;> simp [project_apply,e]
    · rw [ite_eq_right h,project_apply,project_apply]
      split_ifs with e k <;> first | rfl | exact False.elim (h (e.symm.trans k))
  identity f _ := by funext p; simp [translate_apply]
  product t u f _ := by funext p; simp [translate_apply,mul_assoc]
  covariance a t f _ := by
    funext p
    simp only [translate_apply,project_apply]
    have e : source p.1 (p.2*t⁻¹) = a ↔ source p.1 p.2 = source a t := by
      rw [source_mul]
      constructor
      · intro h
        rw [← h,← source_mul]
        simp [source]
      · intro h
        rw [h,← source_mul]
        simp [source]
    simp only [e]

noncomputable def seed : RegularSpace G := fun p => if p.2 = 1 then 1 else 0

noncomputable def ket (p : G × G) : RegularSpace G := fun q => if q = p then 1 else 0

omit [Fintype G] in
theorem ket_from_seed (p : G × G) :
    translation G p.2 (projection G p.1 (seed G)) = ket G p := by
  obtain ⟨a,t⟩ := p
  funext ⟨b,u⟩
  by_cases e : u = t
  · subst u
    simp [translate_apply,project_apply,seed,ket,source]
  · simp [translate_apply,project_apply,seed,ket,mul_inv_eq_one,e]

variable {G} {V : Type w} [AddCommGroup V] [Module ℂ V] (W : DoubleModule G V)

noncomputable def fromRegular : Submodule ℂ (RegularSpace G →ₗ[ℂ] V) where
  carrier := {f | (∀ x, f x ∈ W.space) ∧ (∀ a x, f (projection G a x) = W.grade a (f x)) ∧
    ∀ t x, f (translation G t x) = W.act t (f x)}
  zero_mem' := by simp
  add_mem' := by
    intro f g hf hg
    exact ⟨fun x => W.space.add_mem (hf.1 x) (hg.1 x),
      fun a x => by simp [hf.2.1,hg.2.1],fun t x => by simp [hf.2.2,hg.2.2]⟩
  smul_mem' := by
    intro d f hf
    exact ⟨fun x => W.space.smul_mem d (hf.1 x),
      fun a x => by simp [hf.2.1],fun t x => by simp [hf.2.2]⟩

noncomputable def extend (v : W.space) : RegularSpace G →ₗ[ℂ] V where
  toFun x := ∑ p : G × G, x p • W.act p.2 (W.grade p.1 v.val)
  map_add' := by intros; simp [add_smul,Finset.sum_add_distrib]
  map_smul' := by intros; simp [Finset.smul_sum,mul_smul]

theorem extend_apply (v : W.space) (x : RegularSpace G) :
    extend W v x = ∑ p : G × G, x p • W.act p.2 (W.grade p.1 v.val) := rfl

theorem extend_mem (v : W.space) : extend W v ∈ fromRegular W := by
  refine ⟨fun x => ?_,fun a x => ?_,fun t x => ?_⟩
  · rw [extend_apply]
    exact W.space.sum_mem fun p _ =>
      W.space.smul_mem _ (W.act_mem _ _ (W.grade_mem _ _ v.property))
  · rw [extend_apply,extend_apply,map_sum]
    apply Finset.sum_congr rfl
    intro p _
    rw [project_apply,map_smul]
    have h := W.covariance (source a p.2⁻¹) p.2 _ (W.grade_mem p.1 _ v.property)
    rw [← source_mul,inv_mul_cancel,show source a 1 = a by simp [source],
      W.orthogonal _ _ _ v.property] at h
    have eq : source a p.2⁻¹ = p.1 ↔ source p.1 p.2 = a := by
      constructor
      · intro e
        rw [← e,← source_mul]
        simp [source]
      · intro e
        rw [← e,← source_mul]
        simp [source]
    simp only [h,eq]
    split <;> simp
  · simp only [extend_apply,translate_apply,map_sum,map_smul]
    rw [Fintype.sum_prod_type,Fintype.sum_prod_type]
    apply Finset.sum_congr rfl
    intro a _
    conv => lhs; rw [← Equiv.sum_comp (Equiv.mulRight t)]
    apply Finset.sum_congr rfl
    intro b _
    rw [show Equiv.mulRight t b = b*t from rfl,mul_inv_cancel_right,
      W.product _ _ _ (W.grade_mem _ _ v.property)]

noncomputable def evaluation : fromRegular W ≃ₗ[ℂ] W.space where
  toFun f := ⟨f.val (seed G),f.property.1 _⟩
  invFun v := ⟨extend W v,extend_mem W v⟩
  left_inv f := by
    apply Subtype.ext
    apply LinearMap.ext
    intro x
    change extend W _ x = f.val x
    rw [extend_apply]
    have e (p : G × G) : W.act p.2 (W.grade p.1 (f.val (seed G))) = f.val (ket G p) := by
      rw [← f.property.2.1,← f.property.2.2,ket_from_seed]
    simp only [e,← map_smul,← map_sum]
    apply congrArg f.val
    funext p
    simp [Finset.sum_apply,ket]
  right_inv v := by
    apply Subtype.ext
    change extend W v (seed G) = v.val
    rw [extend_apply,Fintype.sum_prod_type]
    simp only [seed,ite_smul,one_smul,zero_smul,Finset.sum_ite_eq',Finset.mem_univ,ite_true]
    exact (Finset.sum_congr rfl (fun a _ => W.identity _ (W.grade_mem a _ v.property))).trans
      (W.total _ v.property)
  map_add' := by intros; rfl
  map_smul' := by intros; rfl

theorem end_dimension (G : Type w) [Group G] [Fintype G] [DecidableEq G] :
    Module.finrank ℂ (fromRegular (regular G)) = Fintype.card G ^ 2 := by
  rw [(evaluation (regular G)).finrank_eq]
  change Module.finrank ℂ (⊤ : Submodule ℂ (RegularSpace G)) = _
  simp [RegularSpace,Fintype.card_prod,sq]


structure Stable (U : Submodule ℂ V) : Prop where
  sub : U ≤ W.space
  graded : ∀ a, ∀ x ∈ U, W.grade a x ∈ U
  acted : ∀ t, ∀ x ∈ U, W.act t x ∈ U

variable {U : Submodule ℂ V} (h : W.Stable U)

noncomputable def reynolds (p : Module.End ℂ V) : Module.End ℂ V :=
  (Fintype.card G : ℂ)⁻¹ • ∑ t : G, (W.act t⁻¹).comp (p.comp (W.act t))

noncomputable def diagonal (q : Module.End ℂ V) : Module.End ℂ V :=
  ∑ a : G, (W.grade a).comp (q.comp (W.grade a))

theorem reynolds_apply (p : Module.End ℂ V) (x : V) :
    W.reynolds p x = (Fintype.card G : ℂ)⁻¹ • ∑ t : G, W.act t⁻¹ (p (W.act t x)) := by
  simp [reynolds,LinearMap.sum_apply]

theorem diagonal_apply (p : Module.End ℂ V) (x : V) :
    W.diagonal p x = ∑ a : G, W.grade a (p (W.grade a x)) := by
  simp [diagonal,LinearMap.sum_apply]

theorem reynolds_commutes (p : Module.End ℂ V) (hp : ∀ x, p x ∈ W.space)
    (s : G) (x : V) (hx : x ∈ W.space) :
    W.reynolds p (W.act s x) = W.act s (W.reynolds p x) := by
  rw [reynolds_apply,reynolds_apply,map_smul,map_sum]
  apply congrArg (_ • ·)
  conv => rhs; rw [← Equiv.sum_comp (Equiv.mulLeft s)]
  apply Finset.sum_congr rfl
  intro t _
  rw [W.product s t x hx,show Equiv.mulLeft s t = s*t from rfl,
    W.product _ s _ (hp _),mul_inv_rev,inv_mul_cancel_right]

theorem diagonal_commutes (p : Module.End ℂ V) (hp : ∀ x, p x ∈ W.space)
    (s : G) (x : V) (hx : x ∈ W.space) :
    W.diagonal p (W.grade s x) = W.grade s (W.diagonal p x) := by
  rw [diagonal_apply,diagonal_apply,map_sum]
  apply Finset.sum_congr rfl
  intro a _
  rw [W.orthogonal _ _ _ hx,W.orthogonal _ _ _ (hp _)]
  by_cases e : a = s
  · subst a; simp
  · simp [e,Ne.symm e]

theorem diagonal_equivariant (q : Module.End ℂ V) (hq : ∀ x, q x ∈ W.space)
    (comm : ∀ s, ∀ x ∈ W.space, q (W.act s x) = W.act s (q x))
    (s : G) (x : V) (hx : x ∈ W.space) :
    W.diagonal q (W.act s x) = W.act s (W.diagonal q x) := by
  rw [diagonal_apply,diagonal_apply,map_sum]
  let e := (Equiv.mulLeft s⁻¹).trans (Equiv.mulRight s)
  conv => lhs; rw [← Equiv.sum_comp e]
  apply Finset.sum_congr rfl
  intro a _
  rw [show e a = source a s from rfl,W.covariance _ _ x hx,comm _ _ (W.grade_mem _ _ hx),
    W.covariance _ _ _ (hq _)]

include h in
theorem equivariant_projection :
    ∃ p : Module.End ℂ V, (∀ x, p x ∈ U) ∧ (∀ x ∈ U, p x = x) ∧
      (∀ a, ∀ x ∈ W.space, p (W.grade a x) = W.grade a (p x)) ∧
      ∀ t, ∀ x ∈ W.space, p (W.act t x) = W.act t (p x) := by
  obtain ⟨r,hr⟩ := U.subtype.exists_leftInverse_of_injective U.ker_subtype
  let p := U.subtype.comp r
  have retract (x : V) (hx : x ∈ U) : p x = x := by
    have e := LinearMap.congr_fun hr (⟨x,hx⟩ : U)
    exact congrArg Subtype.val e
  have range (x : V) : W.reynolds p x ∈ U := by
    rw [reynolds_apply]
    exact U.smul_mem _ (U.sum_mem (fun t _ => h.acted _ _ (r _).property))
  have fixed (x : V) (hx : x ∈ U) : W.reynolds p x = x := by
    have e (t : G) : W.act t⁻¹ (p (W.act t x)) = x := by
      rw [retract _ (h.acted t x hx),W.product _ _ _ (h.sub hx),mul_inv_cancel,W.identity x (h.sub hx)]
    rw [reynolds_apply]
    simp only [e,Finset.sum_const,Finset.card_univ]
    rw [← Nat.cast_smul_eq_nsmul ℂ,smul_smul,inv_mul_cancel₀
      (Nat.cast_ne_zero.mpr Fintype.card_ne_zero : (Fintype.card G : ℂ) ≠ 0),one_smul]
  refine ⟨W.diagonal (W.reynolds p),?_,?_,W.diagonal_commutes _ (fun x => h.sub (range x)),
    W.diagonal_equivariant _ (fun x => h.sub (range x))
      (W.reynolds_commutes p (fun x => h.sub (r x).property))⟩
  · intro x
    rw [diagonal_apply]
    exact U.sum_mem (fun a _ => h.graded _ _ (range _))
  · intro x hx
    rw [diagonal_apply]
    refine Eq.trans ?_ (W.total x (h.sub hx))
    simp only [fixed _ (h.graded _ _ hx),W.orthogonal _ _ _ (h.sub hx),ite_true]

include h in
theorem invariant_complement :
    ∃ T : Submodule ℂ V, W.Stable T ∧ Disjoint U T ∧ U ⊔ T = W.space := by
  obtain ⟨p,into,fix,grade,act⟩ := W.equivariant_projection h
  let T := W.space ⊓ LinearMap.ker p
  refine ⟨T,⟨inf_le_left,?_,?_⟩,Submodule.disjoint_def.mpr ?_,le_antisymm
    (sup_le h.sub inf_le_left) ?_⟩
  · intro a x hx
    exact ⟨W.grade_mem a _ hx.1,LinearMap.mem_ker.mpr
      (by rw [grade _ _ hx.1,LinearMap.mem_ker.mp hx.2,map_zero])⟩
  · intro t x hx
    exact ⟨W.act_mem t _ hx.1,LinearMap.mem_ker.mpr
      (by rw [act _ _ hx.1,LinearMap.mem_ker.mp hx.2,map_zero])⟩
  · intro x hu ht
    exact (fix x hu).symm.trans (LinearMap.mem_ker.mp ht.2)
  · intro x hx
    exact Submodule.mem_sup.mpr ⟨p x,into x,x - p x,
      ⟨W.space.sub_mem hx (h.sub (into x)),LinearMap.mem_ker.mpr
        (by rw [map_sub,fix _ (into _),sub_self])⟩,add_sub_cancel _ _⟩


def Simple (U : Submodule ℂ V) : Prop :=
  W.Stable U ∧ U ≠ ⊥ ∧ ∀ T, W.Stable T → T ≤ U → T = ⊥ ∨ T = U

def Decomposed (U : Submodule ℂ V) : Prop :=
  ∃ (ι : Type) (_ : Fintype ι) (S : ι → Submodule ℂ V),
    (∀ i, W.Simple (S i)) ∧ (⨆ i, S i) = U ∧
      ∑ i, Module.finrank ℂ (S i) = Module.finrank ℂ U

variable [FiniteDimensional ℂ V]

theorem combine {A B : Submodule ℂ V} (apart : Disjoint A B)
    (d₁ : W.Decomposed A) (d₂ : W.Decomposed B) : W.Decomposed (A ⊔ B) := by
  obtain ⟨ι,fi,S,hs,spanS,dimS⟩ := d₁
  obtain ⟨κ,fk,T,ht,spanT,dimT⟩ := d₂
  refine ⟨ι ⊕ κ,inferInstance,Sum.elim S T,?_,?_,?_⟩
  · rintro (i|j)
    · exact hs i
    · exact ht j
  · rw [iSup_sum]
    simp [spanS,spanT]
  · have dim := Submodule.finrank_sup_add_finrank_inf_eq A B
    rw [apart.eq_bot] at dim
    rw [Fintype.sum_sum_type]
    exact (congrArg₂ (· + ·) dimS dimT).trans (by simpa using dim.symm)

include h in
theorem decompose : W.Decomposed U := by
  classical
  suffices ∀ n : ℕ, ∀ T, W.Stable T → Module.finrank ℂ T ≤ n → W.Decomposed T from
    this _ U h le_rfl
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro T st dim
    by_cases zero : T = ⊥
    · subst T
      exact ⟨Empty,inferInstance,fun i => Empty.elim i,fun i => Empty.elim i,by simp,by simp⟩
    by_cases simple : ∀ A, W.Stable A → A ≤ T → A = ⊥ ∨ A = T
    · exact ⟨Unit,inferInstance,fun _ => T,fun _ => ⟨st,zero,simple⟩,by simp,by simp⟩
    push Not at simple
    obtain ⟨A,sa,sub,ne,proper⟩ := simple
    obtain ⟨B,sb,apart,span⟩ := W.invariant_complement sa
    have stable : W.Stable (B ⊓ T) :=
      ⟨inf_le_left.trans sb.sub,fun a x hx => ⟨sb.graded a x hx.1,st.graded a x hx.2⟩,
        fun t x hx => ⟨sb.acted t x hx.1,st.acted t x hx.2⟩⟩
    have small : B ⊓ T < T := by
      apply lt_of_le_of_ne inf_le_right
      intro e
      have l : T ≤ B := e ▸ (show B ⊓ T ≤ B from inf_le_left)
      exact ne (le_bot_iff.mp ((le_inf le_rfl (sub.trans l)).trans apart.le_bot))
    have sum : A ⊔ B ⊓ T = T := by
      rw [← sup_inf_assoc_of_le B sub,span,inf_eq_right.mpr st.sub]
    have da := ih _ (lt_of_lt_of_le (Submodule.finrank_lt_finrank_of_lt
      (lt_of_le_of_ne sub proper)) dim) A sa le_rfl
    have db := ih _ (lt_of_lt_of_le (Submodule.finrank_lt_finrank_of_lt small) dim)
      (B ⊓ T) stable le_rfl
    exact sum ▸ W.combine (apart.mono_right inf_le_left) da db

theorem semisimple : W.Decomposed W.space :=
  W.decompose ⟨le_rfl,W.grade_mem,W.act_mem⟩


omit [FiniteDimensional ℂ V] in
theorem regular_surjects {T : Submodule ℂ V} (stable : W.Stable T)
    {ι : Type} (S : ι → Submodule ℂ (RegularSpace G)) (span : (⨆ i, S i) = ⊤)
    (x : V) (hx : x ∈ T) (ne : x ≠ 0) :
    ∃ f : W.fromRegular, (∀ y, f.val y ∈ T) ∧ ∃ i, S i ⊓ LinearMap.ker f.val ≠ S i := by
  let v : W.space := ⟨x,stable.sub hx⟩
  let f := (W.evaluation).symm v
  have val : f.val (seed G) = x := congrArg Subtype.val (W.evaluation.apply_symm_apply v)
  refine ⟨f,?_,?_⟩
  · intro y
    change W.extend v y ∈ T
    rw [extend_apply]
    exact T.sum_mem (fun p _ => T.smul_mem _ (stable.acted _ _ (stable.graded _ _ hx)))
  · by_contra! all
    have h : (⊤ : Submodule ℂ (RegularSpace G)) ≤ LinearMap.ker f.val := by
      rw [← span]
      exact iSup_le fun i => inf_eq_left.mp (all i)
    exact ne (val.symm.trans (LinearMap.mem_ker.mp (h Submodule.mem_top)))

omit [FiniteDimensional ℂ V] in
theorem simple_appears {T : Submodule ℂ V} (simple : W.Simple T)
    {ι : Type} (S : ι → Submodule ℂ (RegularSpace G))
    (simples : ∀ i, (regular G).Simple (S i)) (span : (⨆ i, S i) = ⊤) :
    ∃ i, ∃ f : W.fromRegular, S i ⊓ LinearMap.ker f.val = ⊥ ∧ (S i).map f.val = T := by
  obtain ⟨x,hx,ne⟩ := Submodule.exists_mem_ne_zero_of_ne_bot simple.2.1
  obtain ⟨f,into,i,proper⟩ := W.regular_surjects simple.1 S span x hx ne
  have st := (simples i).1
  have ker : (regular G).Stable (S i ⊓ LinearMap.ker f.val) := by
    refine ⟨inf_le_left.trans st.sub,?_,?_⟩
    · intro a y hy
      refine ⟨st.graded a y hy.1,LinearMap.mem_ker.mpr ?_⟩
      change f.val (projection G a y) = 0
      rw [f.property.2.1,LinearMap.mem_ker.mp hy.2,map_zero]
    · intro t y hy
      refine ⟨st.acted t y hy.1,LinearMap.mem_ker.mpr ?_⟩
      change f.val (translation G t y) = 0
      rw [f.property.2.2,LinearMap.mem_ker.mp hy.2,map_zero]
  have sub : (S i).map f.val ≤ T := by
    rintro _ ⟨y,_,rfl⟩
    exact into y
  have img : W.Stable ((S i).map f.val) := by
    refine ⟨sub.trans simple.1.sub,?_,?_⟩
    · rintro a _ ⟨y,hy,rfl⟩
      exact ⟨_,st.graded a y hy,f.property.2.1 a y⟩
    · rintro t _ ⟨y,hy,rfl⟩
      exact ⟨_,st.acted t y hy,f.property.2.2 t y⟩
  refine ⟨i,f,((simples i).2.2 _ ker inf_le_left).resolve_right proper,?_⟩
  apply (simple.2.2 _ img sub).resolve_left
  intro h
  apply proper
  apply inf_eq_left.mpr
  intro y hy
  have hy' : f.val y ∈ (S i).map f.val := ⟨y,hy,rfl⟩
  rw [h] at hy'
  exact LinearMap.mem_ker.mpr (by simpa using hy')

theorem finite_simples (G : Type w) [Group G] [Fintype G] [DecidableEq G] :
    ∃ (ι : Type) (_ : Fintype ι) (S : ι → Submodule ℂ (RegularSpace G)),
      (∀ i, (regular G).Simple (S i)) ∧
      ∀ (V : Type w) [AddCommGroup V] [Module ℂ V] (M : DoubleModule G V)
        (T : Submodule ℂ V), M.Simple T →
        ∃ i, ∃ f : M.fromRegular, S i ⊓ LinearMap.ker f.val = ⊥ ∧ (S i).map f.val = T := by
  obtain ⟨ι,fi,S,simples,span,_⟩ := (regular G).semisimple
  exact ⟨ι,fi,S,simples,fun _ _ _ M _ h => M.simple_appears h S simples span⟩

end WeylLib.Topo.DoubleModule

namespace WeylLib.Topo.DoubleRealization

open CategoryTheory
universe u v w

variable {G : Type w} [Group G] [Fintype G] [DecidableEq G]
  {C : Type u} [F : FusionCategory.{v} C] [BraidedCategory C] {R : C} {D : Fiber R}

noncomputable def fromRegular (H : Subgroup G) [Fintype H] (ω : H → H → ℂˣ)
    (c : ∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d))
    (norm : ∀ x, ω 1 x = 1) {K : Type*} [Fintype K] (rep : K → G)
    (cosets : Function.Bijective (fun p : K × H => rep p.1 * p.2.val))
    (reg : (R ⟶ R) ≃ₗ[ℂ] DoubleModule.fromRegular (DoubleModule.regular G))
    (M : DoubleRealization D (DoubleModule.channels H ω c))
    (closed : IsAlgClosed ℂ) : LagrangianAlgebra C :=
  boundary H ω c norm rep cosets (reg.finrank_eq.trans (DoubleModule.end_dimension G)) M closed

end WeylLib.Topo.DoubleRealization
