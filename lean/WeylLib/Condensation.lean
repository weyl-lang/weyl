import WeylLib.Twisted
import Mathlib.RingTheory.TensorProduct.Basic

namespace WeylLib.Ribbon.Loop.EdgePair

variable {G : Type*} [Group G] (H : Subgroup G) (ω : H → H → ℂˣ)
  [Fintype H] [Fintype G] [DecidableEq G]

abbrev LocalOp := Matrix (Site H) (Site H) ℂ

noncomputable def endpointSpace : Submodule ℂ (LocalOp H) :=
  Submodule.span ℂ (Set.range (fun z : H × G => endpoint H ω z.1 z.2))

noncomputable def channelSpace : Submodule ℂ (LocalOp H) :=
  Submodule.span ℂ (Set.range (fun z : H × G => channel H ω z.1 z.2))

omit [Fintype G] [Fintype H] in
theorem preserves_dotted {X : LocalOp H} (hx : X ∈ endpointSpace H ω)
    (p q : Site H) (ne : q.2.1 ≠ p.2.1) : X q p = 0 := by
  induction hx using Submodule.span_induction with
  | mem x h =>
    obtain ⟨⟨k,g⟩,rfl⟩ := h
    have h : q ≠ (k*p.1,p.2) := fun e => ne (by rw [e])
    simp [endpoint,h]
  | zero => rfl
  | add _ _ _ _ ha hb => simp [ha,hb]
  | smul _ _ _ ha => simp [ha]

theorem resolve_vertex {X : LocalOp H} (hx : X ∈ endpointSpace H ω)
    (comm : Commute (projector H ω) X) (k : H) : Commute (vertex H ω k) X := by
  have support (t : H) (q p : Site H) (ne : q.2.1 ≠ t*p.2.1) :
      (vertex H ω t * X) q p = 0 ∧ (X * vertex H ω t) q p = 0 := by
    constructor <;> rw [Matrix.mul_apply] <;> apply Finset.sum_eq_zero <;> intro r _
    · by_cases e : r.2.1 = p.2.1
      · have h : q ≠ move H t r := fun eq => ne (by rw [eq]; simp [move,e])
        simp [vertex,h]
      · rw [preserves_dotted H ω hx p r e,mul_zero]
    · by_cases e : r = move H t p
      · subst r
        rw [preserves_dotted H ω hx _ q ne,zero_mul]
      · simp [vertex,e]
  have sums := comm.eq
  unfold projector at sums
  rw [smul_mul_assoc,mul_smul_comm,Finset.sum_mul,Finset.mul_sum] at sums
  have eq := smul_right_injective (LocalOp H)
    (inv_ne_zero (Nat.cast_ne_zero.mpr Fintype.card_ne_zero : (Fintype.card H : ℂ) ≠ 0)) sums
  ext q p
  by_cases e : q.2.1 = k*p.2.1
  · have h := congrFun (congrFun eq q) p
    have ne (t : H) (ht : t ≠ k) : q.2.1 ≠ t*p.2.1 :=
      fun f => ht (mul_right_cancel (f.symm.trans e))
    rw [Matrix.sum_apply,Matrix.sum_apply,Finset.sum_eq_single_of_mem k (Finset.mem_univ _)
      (fun t _ ht => (support t q p (ne t ht)).1),Finset.sum_eq_single_of_mem k (Finset.mem_univ _)
      (fun t _ ht => (support t q p (ne t ht)).2)] at h
    exact h
  · exact (support k q p e).1.trans (support k q p e).2.symm

noncomputable def conjugateSum (X : LocalOp H) :=
  ∑ k : H, vertex H ω k * X * vertex H ω k⁻¹

theorem conjugate_mem {X : LocalOp H} (hx : X ∈ endpointSpace H ω) :
    conjugateSum H ω X ∈ channelSpace H ω := by
  induction hx using Submodule.span_induction with
  | mem x h =>
    obtain ⟨z,rfl⟩ := h
    exact Submodule.subset_span ⟨z,rfl⟩
  | zero => simp [conjugateSum]
  | add _ _ _ _ ha hb =>
    simp only [conjugateSum,mul_add,add_mul,Finset.sum_add_distrib]
    exact Submodule.add_mem _ ha hb
  | smul a _ _ ha =>
    simp only [conjugateSum,mul_smul_comm,smul_mul_assoc,← Finset.smul_sum]
    exact Submodule.smul_mem _ a ha

variable (c : ∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d))

include c in
omit [Fintype H] [Fintype G] in
theorem vertex_one : vertex H ω 1 = 1 := by
  have id (a : H) : ω 1 a = ω 1 1 := by
    have h := c 1 1 a
    simp only [one_mul] at h
    exact (mul_right_cancel h).symm
  ext q p
  simp [vertex,move,weight,id p.1,id p.2.1,Matrix.one_apply]

include c in
theorem channel_complete (X : LocalOp H) :
    X ∈ channelSpace H ω ↔ X ∈ endpointSpace H ω ∧ Commute (projector H ω) X := by
  constructor
  · intro h
    induction h using Submodule.span_induction with
    | mem x hx =>
      obtain ⟨⟨k,g⟩,rfl⟩ := hx
      refine ⟨?_,channel_projector H ω c k g⟩
      dsimp only
      rw [channel_expansion H ω c]
      apply Submodule.sum_mem
      intro t _
      apply Submodule.smul_mem
      exact Submodule.subset_span ⟨(source k t⁻¹,t.val*g),rfl⟩
    | zero => exact ⟨Submodule.zero_mem _,Commute.zero_right _⟩
    | add _ _ _ _ ha hb => exact ⟨Submodule.add_mem _ ha.1 hb.1,ha.2.add_right hb.2⟩
    | smul a _ _ ha =>
      refine ⟨Submodule.smul_mem _ a ha.1,?_⟩
      unfold Commute SemiconjBy
      rw [mul_smul_comm,smul_mul_assoc,ha.2.eq]
  · rintro ⟨hx,comm⟩
    have fixed (k : H) : vertex H ω k * X * vertex H ω k⁻¹ = X := by
      rw [(resolve_vertex H ω hx comm k).eq,mul_assoc,vertex_mul H ω c,mul_inv_cancel,
        vertex_one H ω c,mul_one]
    have h := Submodule.smul_mem (channelSpace H ω) (Fintype.card H : ℂ)⁻¹
      (conjugate_mem H ω hx)
    simp only [conjugateSum,fixed,Finset.sum_const,Finset.card_univ] at h
    rw [← Nat.cast_smul_eq_nsmul ℂ,smul_smul,inv_mul_cancel₀
      (Nat.cast_ne_zero.mpr Fintype.card_ne_zero : (Fintype.card H : ℂ) ≠ 0),one_smul] at h
    exact h

include c in
theorem channel_shift (x t : H) (g : G) :
    channel H ω x (t.val*g) =
      (phase ω x t : ℂ) • channel H ω (source x t) g := by
  rw [channel_expansion H ω c,channel_expansion H ω c,Finset.smul_sum]
  refine Eq.trans ?_ (Equiv.sum_comp (Equiv.mulRight t)
    (fun k : H => (phase ω x t : ℂ) • ((phase ω (source x t) k⁻¹ : ℂ) •
      endpoint H ω (source (source x t) k⁻¹) (k.val*g))))
  apply Finset.sum_congr rfl
  intro k _
  rw [show Equiv.mulRight t k = k*t from rfl,smul_smul,← Units.val_mul,
    ← phase_transport ω c,← source_mul,mul_inv_rev,mul_inv_cancel_left,
    Subgroup.coe_mul,mul_assoc]

variable {R : Type*} (rep : R → G)
  (cosets : Function.Bijective (fun p : R × H => rep p.1 * p.2.val))

noncomputable def representative (z : R × H) := channel H ω z.2 (rep z.1)⁻¹

include c cosets in
theorem representative_span :
    Submodule.span ℂ (Set.range (representative H ω rep)) = channelSpace H ω := by
  apply le_antisymm
  · apply Submodule.span_le.mpr
    rintro _ ⟨⟨i,x⟩,rfl⟩
    exact Submodule.subset_span ⟨(x,(rep i)⁻¹),rfl⟩
  · apply Submodule.span_le.mpr
    rintro _ ⟨⟨x,g⟩,rfl⟩
    obtain ⟨⟨i,t⟩,e⟩ := cosets.surjective g⁻¹
    change rep i * t.val = g⁻¹ at e
    have eq : g = (t⁻¹ : H).val * (rep i)⁻¹ := by rw [Subgroup.coe_inv,← mul_inv_rev,e,inv_inv]
    dsimp only
    rw [eq,channel_shift H ω c]
    exact Submodule.smul_mem _ _ (Submodule.subset_span ⟨(i,source x t⁻¹),rfl⟩)

open scoped Classical in
include c cosets in
theorem representative_entry (z w : R × H) :
    representative H ω rep z (w.2,1,(rep w.1)⁻¹) (1,1,(rep w.1)⁻¹) =
      if w = z then (ω z.2 1 : ℂ) else 0 := by
  classical
  obtain ⟨i,x⟩ := z
  obtain ⟨j,y⟩ := w
  by_cases e : j = i
  · subst j
    simp [representative,channel_entry H ω c]
  · have ne (k : H) : (rep j)⁻¹ ≠ k.val * (rep i)⁻¹ := by
      intro h
      apply e
      have eq : (j,(1 : H)) = (i,k⁻¹) := by
        apply cosets.injective
        change rep j * (1 : H).val = rep i * (k⁻¹ : H).val
        simpa using congrArg Inv.inv h
      exact congrArg Prod.fst eq
    simp [representative,channel_expansion H ω c,Matrix.sum_apply,endpoint,ne,e]

include c cosets in
theorem representative_independent [Fintype R] :
    LinearIndependent ℂ (representative H ω rep) := by
  classical
  apply Fintype.linearIndependent_iff.mpr
  intro f hf w
  have e := congrFun (congrFun hf (w.2,1,(rep w.1)⁻¹)) (1,1,(rep w.1)⁻¹)
  simp only [Matrix.sum_apply,Matrix.smul_apply,representative_entry H ω c rep cosets,
    smul_eq_mul,mul_ite,mul_zero,Finset.sum_ite_eq,Finset.mem_univ,ite_true,Matrix.zero_apply] at e
  exact (mul_eq_zero.mp e).resolve_right (Units.ne_zero _)

include c in
theorem compression_injective {X : LocalOp H} (hx : X ∈ endpointSpace H ω)
    (zero : X * projector H ω = 0) : X = 0 := by
  unfold projector at zero
  rw [mul_smul_comm,Finset.mul_sum] at zero
  have eq := smul_right_injective (LocalOp H)
    (inv_ne_zero (Nat.cast_ne_zero.mpr Fintype.card_ne_zero : (Fintype.card H : ℂ) ≠ 0))
    (zero.trans (smul_zero _).symm)
  ext q p
  by_cases e : q.2.1 = p.2.1
  · have h := congrFun (congrFun eq q) p
    rw [Matrix.sum_apply,Finset.sum_eq_single_of_mem 1 (Finset.mem_univ _),
      vertex_one H ω c,mul_one] at h
    · exact h
    · intro t _ ht
      rw [Matrix.mul_apply]
      apply Finset.sum_eq_zero
      intro r _
      by_cases b : r = move H t p
      · subst r
        have ne : q.2.1 ≠ (move H t p).2.1 :=
          fun f => ht (mul_right_cancel (show t*p.2.1 = 1*p.2.1 by rw [one_mul]; exact f.symm.trans e))
        rw [preserves_dotted H ω hx _ q ne,zero_mul]
      · simp [vertex,b]
  · exact preserves_dotted H ω hx p q e

def rightShift (t : G) (p : Site H) : Site H := (p.1,p.2.1,p.2.2*t⁻¹)

noncomputable def rightAction (t : G) : LocalOp H →ₗ[ℂ] LocalOp H where
  toFun X q p := X (rightShift H t q) (rightShift H t p)
  map_add' := by intros; rfl
  map_smul' := by intros; rfl

omit [Fintype H] [Fintype G] [DecidableEq G] in
theorem right_apply (t : G) (X : LocalOp H) (q p : Site H) :
    rightAction H t X q p = X (rightShift H t q) (rightShift H t p) := rfl

noncomputable def mask (a : G) (X : LocalOp H) : LocalOp H :=
  fun q p => if source (q.1.val*p.1.val⁻¹) p.2.2 = a then X q p else 0

noncomputable def flux (a : G) : LocalOp H →ₗ[ℂ] LocalOp H where
  toFun := mask H a
  map_add' := by
    intros
    ext q p
    simp only [Matrix.add_apply,mask]
    split <;> simp
  map_smul' := by
    intros
    ext q p
    simp only [Matrix.smul_apply,mask,RingHom.id_apply]
    split <;> simp

omit [Fintype H] [Fintype G] in
theorem flux_apply (a : G) (X : LocalOp H) : flux H a X = mask H a X := rfl

omit [Fintype H] [Fintype G] [DecidableEq G] in
theorem right_mul (t u : G) (X : LocalOp H) :
    rightAction H u (rightAction H t X) = rightAction H (t*u) X := by
  ext q p
  simp [right_apply,rightShift,mul_assoc]

omit [Fintype H] [Fintype G] in
theorem right_endpoint (t : G) (x : H) (g : G) :
    rightAction H t (endpoint H ω x g) = endpoint H ω x (g*t) := by
  ext q p
  obtain ⟨i,j,h⟩ := q
  obtain ⟨_,_,_⟩ := p
  simp [right_apply,rightShift,endpoint,mul_inv_eq_iff_eq_mul]

omit [Fintype H] [Fintype G] in
theorem flux_endpoint (a : G) (x : H) (g : G) :
    flux H a (endpoint H ω x g) =
      if source x.val g = a then endpoint H ω x g else 0 := by
  ext q p
  by_cases e : q = (x*p.1,p.2)
  · subst q
    by_cases h : p.2.2 = g
    · subst g
      split_ifs <;> simp_all [flux_apply,mask,endpoint]
    · split_ifs <;> simp [flux_apply,mask,endpoint,h]
  · split_ifs <;> simp [flux_apply,mask,endpoint,e]

include c in
theorem right_channel (t : G) (x : H) (g : G) :
    rightAction H t (channel H ω x g) = channel H ω x (g*t) := by
  simp only [channel_expansion H ω c,map_sum,map_smul,right_endpoint,mul_assoc]

include c in
theorem flux_channel (a : G) (x : H) (g : G) :
    flux H a (channel H ω x g) =
      if source x.val g = a then channel H ω x g else 0 := by
  have eq (k : H) : source (source x k⁻¹).val (k.val*g) = source x.val g := by
    simp [source,mul_assoc]
  split <;> rename_i h <;>
    simp [channel_expansion H ω c,flux_endpoint,eq,h]

noncomputable def doubleAction (a t : G) := (rightAction H t).comp (flux H a)

include c in
theorem flux_closed (a : G) :
    channelSpace H ω ≤ (channelSpace H ω).comap (flux H a) := by
  apply Submodule.span_le.mpr
  rintro _ ⟨⟨x,g⟩,rfl⟩
  change flux H a (channel H ω x g) ∈ channelSpace H ω
  rw [flux_channel H ω c]
  split
  · exact Submodule.subset_span ⟨(x,g),rfl⟩
  · exact Submodule.zero_mem _

include c in
theorem right_closed (t : G) :
    channelSpace H ω ≤ (channelSpace H ω).comap (rightAction H t) := by
  apply Submodule.span_le.mpr
  rintro _ ⟨⟨x,g⟩,rfl⟩
  change rightAction H t (channel H ω x g) ∈ channelSpace H ω
  rw [right_channel H ω c]
  exact Submodule.subset_span ⟨(x,g*t),rfl⟩

include c in
theorem double_closed (a t : G) {X : LocalOp H} (hx : X ∈ channelSpace H ω) :
    doubleAction H a t X ∈ channelSpace H ω :=
  right_closed H ω c t (show flux H a X ∈ channelSpace H ω from flux_closed H ω c a hx)

noncomputable def coefficient (w : R × H) (X : LocalOp H) : ℂ :=
  X (w.2,1,(rep w.1)⁻¹) (1,1,(rep w.1)⁻¹) / (ω w.2 1 : ℂ)

noncomputable def channelMatrix (a t : G) : Matrix (R × H) (R × H) ℂ :=
  fun w z => coefficient H ω rep w (doubleAction H a t (representative H ω rep z))

include c cosets in
theorem coordinates [Fintype R] (X : LocalOp H) (hx : X ∈ channelSpace H ω) :
    ∑ w, coefficient H ω rep w X • representative H ω rep w = X := by
  classical
  rw [← representative_span H ω c rep cosets] at hx
  induction hx using Submodule.span_induction with
  | mem x h =>
    obtain ⟨z,rfl⟩ := h
    rw [Finset.sum_eq_single_of_mem z (Finset.mem_univ _)]
    · simp [coefficient,representative_entry H ω c rep cosets,Units.ne_zero]
    · intro w _ ne
      simp [coefficient,representative_entry H ω c rep cosets,ne]
  | zero => simp [coefficient]
  | add _ _ _ _ ha hb =>
    simp only [coefficient,Matrix.add_apply,add_div,add_smul,Finset.sum_add_distrib]
    exact congrArg₂ (· + ·) ha hb
  | smul d _ _ ha =>
    simp only [coefficient,Matrix.smul_apply,smul_eq_mul,mul_div_assoc,mul_smul,← Finset.smul_sum]
    exact congrArg (d • ·) ha

include c cosets in
theorem compressed_action [Fintype R] (a t : G) (z : R × H) :
    ∑ w, channelMatrix H ω rep a t w z • restricted H ω w.2 (rep w.1)⁻¹ =
      doubleAction H a t (representative H ω rep z) * projector H ω := by
  have hx : representative H ω rep z ∈ channelSpace H ω :=
    Submodule.subset_span ⟨(z.2,(rep z.1)⁻¹),rfl⟩
  have e := congrArg (· * projector H ω)
    (coordinates H ω c rep cosets _ (double_closed H ω c a t hx))
  simp only [Finset.sum_mul,smul_mul_assoc] at e
  exact e


include c cosets in
theorem channel_dimension [Fintype R] :
    Module.finrank ℂ (channelSpace H ω) = Fintype.card G := by
  rw [← representative_span H ω c rep cosets]
  exact (Module.finrank_eq_card_basis
    (Module.Basis.span (representative_independent H ω c rep cosets))).trans
    (Fintype.card_congr (Equiv.ofBijective _ cosets))

include c in
theorem separate_cosets (x y : H) (g h : G) (ne : ∀ k : H, g ≠ k.val*h) :
    channel H ω x g * channel H ω y h = 0 := by
  have disjoint : endpoint H ω x g * channel H ω y h = 0 := by
    rw [channel_expansion H ω c,Finset.mul_sum]
    apply Finset.sum_eq_zero
    intro k _
    rw [mul_smul_comm,endpoint_mul H ω c,ite_eq_right (ne k),smul_zero]
  conv => lhs; lhs; unfold channel
  rw [Finset.sum_mul]
  apply Finset.sum_eq_zero
  intro k _
  rw [mul_assoc,(channel_commute H ω c y h k⁻¹).eq,← mul_assoc,
    mul_assoc (vertex H ω k),disjoint,mul_zero,zero_mul]

include c in
theorem channel_product (X Y : LocalOp H) (hx : X ∈ channelSpace H ω)
    (hy : Y ∈ channelSpace H ω) : X * Y ∈ channelSpace H ω := by
  induction hx using Submodule.span_induction with
  | zero => simp
  | add _ _ _ _ ha hb => rw [add_mul]; exact Submodule.add_mem _ ha hb
  | smul a _ _ ha => rw [smul_mul_assoc]; exact Submodule.smul_mem _ a ha
  | mem _ hx =>
    obtain ⟨⟨x,g⟩,rfl⟩ := hx
    induction hy using Submodule.span_induction with
    | zero => simp
    | add _ _ _ _ ha hb => rw [mul_add]; exact Submodule.add_mem _ ha hb
    | smul a _ _ ha => rw [mul_smul_comm]; exact Submodule.smul_mem _ a ha
    | mem _ hy =>
      obtain ⟨⟨y,h⟩,rfl⟩ := hy
      dsimp only
      by_cases e : ∃ k : H, g = k.val*h
      · obtain ⟨k,rfl⟩ := e
        rw [channel_shift H ω c,smul_mul_assoc,channel_mul H ω c]
        apply Submodule.smul_mem
        apply Submodule.smul_mem
        exact Submodule.subset_span ⟨(source x k*y,h),rfl⟩
      · rw [separate_cosets H ω c x y g h (not_exists.mp e)]
        exact Submodule.zero_mem _

include c in
theorem braided (X : LocalOp H) (hx : X ∈ channelSpace H ω) (y : H) (h : G) :
    X * channel H ω y h = channel H ω y h * rightAction H (source y.val h) X := by
  induction hx using Submodule.span_induction with
  | zero => simp
  | add _ _ _ _ ha hb => rw [add_mul,map_add,mul_add,ha,hb]
  | smul _ _ _ ha => rw [smul_mul_assoc,map_smul,mul_smul_comm,ha]
  | mem _ hx =>
    obtain ⟨⟨x,g⟩,rfl⟩ := hx
    dsimp only
    by_cases e : ∃ k : H, g = k.val*h
    · obtain ⟨k,rfl⟩ := e
      have eq (z : H) : channel H ω z h * channel H ω y h =
          channel H ω y h * rightAction H (source y.val h) (channel H ω z h) := by
        rw [right_channel H ω c,show h * source y.val h = y.val*h by simp [source,mul_assoc],
          channel_shift H ω c,mul_smul_comm,channel_mul H ω c,channel_mul H ω c,
          smul_smul,phase,Units.val_div_eq_div_val,div_mul_cancel₀ _ (Units.ne_zero _),
          show y * source z y = z*y by simp [source,mul_assoc]]
      rw [channel_shift H ω c,smul_mul_assoc,map_smul,mul_smul_comm,eq]
    · rw [right_channel H ω c,separate_cosets H ω c x y g h (not_exists.mp e)]
      symm
      apply separate_cosets H ω c
      intro k eq
      apply e
      refine ⟨k⁻¹*y⁻¹,?_⟩
      have r := inv_mul_eq_iff_eq_mul.mpr eq
      rw [Subgroup.coe_mul,Subgroup.coe_inv,Subgroup.coe_inv,mul_assoc]
      have s : g = k.val⁻¹*h*(source y.val h)⁻¹ := by rw [r,mul_inv_cancel_right]
      rw [s]
      simp [source,mul_assoc]

include c in
theorem braided_homogeneous (X Y : LocalOp H) (hx : X ∈ channelSpace H ω)
    (hy : Y ∈ channelSpace H ω) (a : G) :
    X * flux H a Y = flux H a Y * rightAction H a X := by
  induction hy using Submodule.span_induction with
  | zero => simp
  | add _ _ _ _ ha hb => rw [map_add,mul_add,add_mul,ha,hb]
  | smul _ _ _ ha => rw [map_smul,mul_smul_comm,smul_mul_assoc,ha]
  | mem _ h =>
    obtain ⟨⟨y,g⟩,rfl⟩ := h
    dsimp only
    rw [flux_channel H ω c]
    split
    · next e => rw [← e,braided H ω c X hx]
    · simp


variable (norm : ∀ x, ω 1 x = 1)

include norm in
omit [Fintype H] in
theorem endpoint_unit : (1 : LocalOp H) = ∑ g : G, endpoint H ω 1 g := by
  ext q p
  simp [Matrix.sum_apply,endpoint,norm,Matrix.one_apply]

include c norm in
theorem channel_unit : (1 : LocalOp H) ∈ channelSpace H ω := by
  rw [channel_complete H ω c]
  refine ⟨?_,Commute.one_right _⟩
  rw [endpoint_unit H ω norm]
  exact Submodule.sum_mem _ (fun g _ => Submodule.subset_span ⟨(1,g),rfl⟩)

include norm in
omit [Fintype H] [Fintype G] in
theorem neutral_diagonal {X : LocalOp H} (hx : X ∈ endpointSpace H ω) (q p : Site H) :
    flux H 1 X q p = if q = p then X (1,1,p.2.2) (1,1,p.2.2) else 0 := by
  induction hx using Submodule.span_induction with
  | zero => simp
  | add _ _ _ _ ha hb => rw [map_add,Matrix.add_apply,ha,hb]; split <;> simp
  | smul _ _ _ ha => rw [map_smul,Matrix.smul_apply,ha]; split <;> simp
  | mem _ h =>
    obtain ⟨⟨x,g⟩,rfl⟩ := h
    have e : source x.val g = 1 ↔ x = 1 := by
      rw [source,mul_eq_one_iff_eq_inv,inv_mul_eq_iff_eq_mul,mul_inv_cancel]
      exact ⟨fun h => Subtype.ext h,fun h => by rw [h]; rfl⟩
    dsimp only
    simp only [flux_endpoint,e]
    by_cases r : x = 1
    · subst x
      simp [endpoint,norm]
      split_ifs <;> simp
    · have ne : (1 : H) ≠ x := Ne.symm r
      simp [endpoint,r,ne]

include c norm in
theorem connected {X : LocalOp H} (hx : X ∈ channelSpace H ω)
    (neutral : flux H 1 X = X) (invariant : ∀ t : G, rightAction H t X = X) :
    X = X 1 1 • (1 : LocalOp H) := by
  ext q p
  have e := neutral_diagonal H ω norm ((channel_complete H ω c X).mp hx).1 q p
  rw [neutral] at e
  have h := congrFun (congrFun (invariant p.2.2⁻¹) 1) 1
  simp only [right_apply,rightShift,inv_inv,Prod.fst_one,Prod.snd_one,one_mul] at h
  rw [e,h,Matrix.smul_apply,Matrix.one_apply]
  split <;> simp

include c cosets in
theorem different_blocks {i j : R} (ne : i ≠ j) (x y : H) :
    channel H ω x (rep i)⁻¹ * channel H ω y (rep j)⁻¹ = 0 := by
  apply separate_cosets H ω c
  intro k eq
  have h : (i,(1 : H)) = (j,k⁻¹) := by
    apply cosets.injective
    change rep i * (1 : H).val = rep j * (k⁻¹ : H).val
    simpa using congrArg Inv.inv eq
  exact ne (congrArg Prod.fst h)

include c norm cosets in
theorem block_unit [Fintype R] : ∑ i, channel H ω 1 (rep i)⁻¹ = 1 := by
  classical
  suffices ∀ X ∈ channelSpace H ω, (∑ i, channel H ω 1 (rep i)⁻¹) * X = X by
    simpa using this 1 (channel_unit H ω c norm)
  intro X hx
  rw [← representative_span H ω c rep cosets] at hx
  induction hx using Submodule.span_induction with
  | zero => rw [mul_zero]
  | add _ _ _ _ ha hb => rw [mul_add,ha,hb]
  | smul _ _ _ ha => rw [mul_smul_comm,ha]
  | mem _ h =>
    obtain ⟨⟨i,x⟩,rfl⟩ := h
    change _ * channel H ω x (rep i)⁻¹ = _
    rw [Finset.sum_mul,Finset.sum_eq_single_of_mem i (Finset.mem_univ _)
      (fun j _ ne => different_blocks H ω c rep cosets ne 1 x),channel_mul H ω c,norm,
      Units.val_one,one_smul,one_mul]
    rfl


open scoped TensorProduct

noncomputable def blockTensor (g : G) : LocalOp H ⊗[ℂ] LocalOp H :=
  ∑ x : H, (ω x x⁻¹ : ℂ)⁻¹ •
    (channel H ω x g ⊗ₜ[ℂ] channel H ω x⁻¹ g)

noncomputable def separability [Fintype R] : LocalOp H ⊗[ℂ] LocalOp H :=
  (Fintype.card H : ℂ)⁻¹ • ∑ i, blockTensor H ω (rep i)⁻¹

noncomputable def multiply : LocalOp H ⊗[ℂ] LocalOp H →ₗ[ℂ] LocalOp H :=
  TensorProduct.lift (LinearMap.mul ℂ (LocalOp H))

include c in
theorem balance_block (g : G) (k : H) :
    (channel H ω k g ⊗ₜ[ℂ] (1 : LocalOp H)) * blockTensor H ω g =
      blockTensor H ω g * ((1 : LocalOp H) ⊗ₜ[ℂ] channel H ω k g) := by
  unfold blockTensor
  rw [Finset.mul_sum,Finset.sum_mul]
  conv => rhs; rw [← Equiv.sum_comp (Equiv.mulLeft k)]
  apply Finset.sum_congr rfl
  intro x _
  have h : (ω x x⁻¹ : ℂ)⁻¹ * (ω k x : ℂ) =
      (ω (k*x) (k*x)⁻¹ : ℂ)⁻¹ * (ω (k*x)⁻¹ k : ℂ) := by
    have b := c (k*x) (k*x)⁻¹ k
    rw [mul_inv_cancel,show (k*x)⁻¹*k = x⁻¹ by simp] at b
    have d := c k x x⁻¹
    rw [mul_inv_cancel] at d
    have e := c k 1 k
    rw [mul_one,one_mul] at e
    rw [mul_right_cancel e] at d
    apply_fun Units.val at b d
    simp only [Units.val_mul] at b d
    field_simp
    apply mul_right_cancel₀ (Units.ne_zero (ω 1 k))
    linear_combination (ω k x : ℂ) * b + (ω (k*x)⁻¹ k : ℂ) * d
  simp only [show Equiv.mulLeft k x = k*x from rfl,mul_smul_comm,smul_mul_assoc,
    Algebra.TensorProduct.tmul_mul_tmul,one_mul,mul_one,channel_mul H ω c,
    ← TensorProduct.smul_tmul',TensorProduct.tmul_smul,smul_smul,h]
  rw [show (k*x)⁻¹*k = x⁻¹ by simp]

include c cosets in
theorem balance [Fintype R] (X : LocalOp H) (hx : X ∈ channelSpace H ω) :
    (X ⊗ₜ[ℂ] (1 : LocalOp H)) * separability H ω rep =
      separability H ω rep * ((1 : LocalOp H) ⊗ₜ[ℂ] X) := by
  rw [← representative_span H ω c rep cosets] at hx
  induction hx using Submodule.span_induction with
  | zero => simp
  | add _ _ _ _ ha hb => rw [TensorProduct.add_tmul,TensorProduct.tmul_add,add_mul,mul_add,ha,hb]
  | smul _ _ _ ha =>
    rw [← TensorProduct.smul_tmul',TensorProduct.tmul_smul,smul_mul_assoc,mul_smul_comm,ha]
  | mem _ h =>
    obtain ⟨⟨i,k⟩,rfl⟩ := h
    simp only [representative,separability,mul_smul_comm,smul_mul_assoc,Finset.mul_sum,Finset.sum_mul]
    apply congrArg (_ • ·)
    apply Finset.sum_congr rfl
    intro j _
    by_cases e : i = j
    · subst j
      exact balance_block H ω c _ _
    · simp only [blockTensor,Finset.mul_sum,Finset.sum_mul,mul_smul_comm,smul_mul_assoc,
        Algebra.TensorProduct.tmul_mul_tmul,different_blocks H ω c rep cosets e,
        different_blocks H ω c rep cosets (Ne.symm e),TensorProduct.zero_tmul,
        TensorProduct.tmul_zero,smul_zero,Finset.sum_const_zero]

noncomputable def split [Fintype R] (X : LocalOp H) :=
  separability H ω rep * ((1 : LocalOp H) ⊗ₜ[ℂ] X)

include c norm cosets in
theorem split_id [Fintype R] (X : LocalOp H) :
    multiply H (split H ω rep X) = X := by
  have contract (g : G) (x : H) :
      multiply H ((ω x x⁻¹ : ℂ)⁻¹ • ((channel H ω x g ⊗ₜ[ℂ] channel H ω x⁻¹ g) *
        ((1 : LocalOp H) ⊗ₜ[ℂ] X))) = channel H ω 1 g * X := by
    rw [map_smul,Algebra.TensorProduct.tmul_mul_tmul,mul_one]
    change (ω x x⁻¹ : ℂ)⁻¹ • (channel H ω x g * (channel H ω x⁻¹ g * X)) = _
    rw [← mul_assoc,channel_mul H ω c,mul_inv_cancel,smul_mul_assoc,smul_smul,
      inv_mul_cancel₀ (Units.ne_zero _),one_smul]
  simp only [split,separability,blockTensor,smul_mul_assoc,Finset.sum_mul]
  rw [map_smul,map_sum]
  simp only [map_sum,contract,Finset.sum_const,Finset.card_univ,← Finset.smul_sum,← Finset.sum_mul,
    block_unit H ω c rep cosets norm,one_mul]
  rw [← Nat.cast_smul_eq_nsmul ℂ,smul_smul,inv_mul_cancel₀
    (Nat.cast_ne_zero.mpr Fintype.card_ne_zero : (Fintype.card H : ℂ) ≠ 0),one_smul]

include c cosets in
theorem split_left [Fintype R] (X Y : LocalOp H) (hx : X ∈ channelSpace H ω) :
    split H ω rep (X*Y) = (X ⊗ₜ[ℂ] (1 : LocalOp H)) * split H ω rep Y := by
  rw [split,split,← mul_assoc,balance H ω c rep cosets X hx,mul_assoc,
    Algebra.TensorProduct.tmul_mul_tmul,one_mul]

theorem split_right [Fintype R] (X Y : LocalOp H) :
    split H ω rep (X*Y) = split H ω rep X * ((1 : LocalOp H) ⊗ₜ[ℂ] Y) := by
  rw [split,split,mul_assoc,Algebra.TensorProduct.tmul_mul_tmul,one_mul]


include c in
theorem split_mem [Fintype R] (X : LocalOp H) (hx : X ∈ channelSpace H ω) :
    split H ω rep X ∈ Submodule.span ℂ
      {Z | ∃ A ∈ channelSpace H ω, ∃ B ∈ channelSpace H ω, Z = A ⊗ₜ[ℂ] B} := by
  simp only [split,separability,blockTensor,smul_mul_assoc,Finset.sum_mul,
    Algebra.TensorProduct.tmul_mul_tmul,mul_one]
  apply Submodule.smul_mem
  apply Submodule.sum_mem
  intro i _
  apply Submodule.sum_mem
  intro x _
  apply Submodule.smul_mem
  apply Submodule.subset_span
  refine ⟨_,Submodule.subset_span ⟨(x,(rep i)⁻¹),rfl⟩,_,?_,rfl⟩
  exact channel_product H ω c _ _ (Submodule.subset_span ⟨(x⁻¹,(rep i)⁻¹),rfl⟩) hx

include c in
theorem flux_covariant (X : LocalOp H) (hx : X ∈ channelSpace H ω) (a t : G) :
    flux H (source a t) (rightAction H t X) = rightAction H t (flux H a X) := by
  induction hx using Submodule.span_induction with
  | zero => simp
  | add _ _ _ _ ha hb => rw [map_add,map_add,map_add,map_add,ha,hb]
  | smul _ _ _ ha => rw [map_smul,map_smul,map_smul,map_smul,ha]
  | mem _ h =>
    obtain ⟨⟨y,g⟩,rfl⟩ := h
    dsimp only
    have eq : source y.val (g*t) = source a t ↔ source y.val g = a := by
      rw [source_mul]
      simp [source]
    rw [right_channel H ω c,flux_channel H ω c,flux_channel H ω c]
    simp only [eq]
    split <;> simp [right_channel H ω c]

include c in
theorem flux_product (X Y : LocalOp H)
    (hy : Y ∈ channelSpace H ω) (a b : G) :
    flux H (a*b) (flux H a X * flux H b Y) = flux H a X * flux H b Y := by
  have sparse {Z : LocalOp H} (hz : Z ∈ channelSpace H ω) (p q : Site H)
      (ne : q.2.2 ≠ p.2.2) : Z q p = 0 := by
    have h := ((channel_complete H ω c Z).mp hz).1
    clear hz
    induction h using Submodule.span_induction with
    | mem _ h =>
      obtain ⟨⟨x,g⟩,rfl⟩ := h
      have e : q ≠ (x*p.1,p.2) := fun e => ne (by rw [e])
      simp [endpoint,e]
    | zero => rfl
    | add _ _ _ _ ha hb => simp [ha,hb]
    | smul _ _ _ ha => simp [ha]
  ext q p
  rw [flux_apply]
  by_cases e : source (q.1.val*p.1.val⁻¹) p.2.2 = a*b
  · simp [mask,e]
  simp only [mask,ite_eq_right e,Matrix.mul_apply]
  symm
  apply Finset.sum_eq_zero
  intro r _
  rw [flux_apply,flux_apply]
  by_cases h : r.2.2 = p.2.2
  · simp only [mask,h]
    split_ifs with l m <;> simp
    exact False.elim (e (by rw [← l,← m]; simp [source,mul_assoc]))
  · simp [mask,sparse hy p r h]


include c norm in
theorem inverse_pair (x k : H) :
    (ω x x⁻¹ : ℂ) = (phase ω x k : ℂ) * (phase ω x⁻¹ k : ℂ) *
      (ω (source x k) (source x k)⁻¹ : ℂ) := by
  have e := channel_mul H ω c x x⁻¹ (k.val * 1)
  have h : phase ω 1 k = 1 := by
    rw [phase_commute ω (Commute.one_left k),norm]
    have v := c k 1 k
    rw [mul_one,one_mul] at v
    rw [mul_right_cancel v,norm,div_self']
  simp only [mul_inv_cancel,channel_shift H ω c _ k 1,h,Units.val_one,one_smul,
    show source (1 : H) k = 1 by simp [source],
    show source x⁻¹ k = (source x k)⁻¹ by simp [source,mul_assoc],smul_mul_assoc,mul_smul_comm,
    channel_mul H ω c,smul_smul,← mul_assoc] at e
  rw [mul_comm (phase ω x k : ℂ)]
  apply smul_left_injective ℂ (channel_ne_zero H ω c 1 1)
  exact e.symm

include c norm in
theorem block_shift (g : G) (k : H) :
    blockTensor H ω (k.val*g) = blockTensor H ω g := by
  let e := (Equiv.mulLeft k⁻¹).trans (Equiv.mulRight k)
  unfold blockTensor
  conv => rhs; rw [← Equiv.sum_comp e]
  apply Finset.sum_congr rfl
  intro x _
  rw [channel_shift H ω c,channel_shift H ω c,show e x = source x k by rfl,
    show source x⁻¹ k = (source x k)⁻¹ by simp [source,mul_assoc],
    ← TensorProduct.smul_tmul',TensorProduct.tmul_smul,smul_smul,smul_smul,
    inverse_pair H ω c norm x k]
  congr 1
  field_simp

include c norm cosets in
theorem all_blocks [Fintype R] :
    ∑ g : G, blockTensor H ω g =
      (Fintype.card H : ℂ) • ∑ i, blockTensor H ω (rep i)⁻¹ := by
  let e := (Equiv.ofBijective _ cosets).trans (Equiv.inv G)
  have ev (i : R) (k : H) : e (i,k) = (k⁻¹ : H).val * (rep i)⁻¹ := by
    change (rep i * k.val)⁻¹ = _
    rw [mul_inv_rev,Subgroup.coe_inv]
  rw [← Equiv.sum_comp e,Fintype.sum_prod_type]
  simp only [ev,block_shift H ω c norm,Finset.sum_const,Finset.card_univ,
    Nat.cast_smul_eq_nsmul,Finset.smul_sum]

omit [DecidableEq G] in
theorem right_product (X Y : LocalOp H) (t : G) :
    rightAction H t (X * Y) = rightAction H t X * rightAction H t Y := by
  let e : Equiv.Perm (Site H) :=
    { toFun := rightShift H t
      invFun := rightShift H t⁻¹
      left_inv := by intro p; simp [rightShift]
      right_inv := by intro p; simp [rightShift] }
  ext q p
  rw [right_apply,Matrix.mul_apply,Matrix.mul_apply]
  exact (Equiv.sum_comp e (fun r => X (rightShift H t q) r * Y r (rightShift H t p))).symm

include c norm cosets in
theorem split_equivariant [Fintype R] (X : LocalOp H) (t : G) :
    TensorProduct.map (rightAction H t) (rightAction H t) (split H ω rep X) =
      split H ω rep (rightAction H t X) := by
  have e : separability H ω rep =
      (Fintype.card H : ℂ)⁻¹ • ((Fintype.card H : ℂ)⁻¹ • ∑ g : G, blockTensor H ω g) := by
    rw [all_blocks H ω c rep cosets norm,smul_smul (Fintype.card H : ℂ)⁻¹ (Fintype.card H : ℂ),
      inv_mul_cancel₀ (Nat.cast_ne_zero.mpr Fintype.card_ne_zero : (Fintype.card H : ℂ) ≠ 0),
      one_smul]
    rfl
  simp only [split,e,blockTensor,smul_mul_assoc,Finset.sum_mul,Algebra.TensorProduct.tmul_mul_tmul,
    mul_one,map_smul,map_sum,TensorProduct.map_tmul,right_product,right_channel H ω c]
  apply congrArg ((Fintype.card H : ℂ)⁻¹ • ·)
  apply congrArg ((Fintype.card H : ℂ)⁻¹ • ·)
  conv => rhs; rw [← Equiv.sum_comp (Equiv.mulRight t)]
  rfl


include c in
theorem split_degree [Fintype R] (X : LocalOp H) (hx : X ∈ channelSpace H ω)
    (a : G) (ha : flux H a X = X) :
    split H ω rep X ∈ Submodule.span ℂ
      {Z | ∃ b : G, ∃ A B : LocalOp H, flux H b A = A ∧ flux H (b⁻¹*a) B = B ∧
        Z = A ⊗ₜ[ℂ] B} := by
  simp only [split,separability,blockTensor,smul_mul_assoc,Finset.sum_mul,
    Algebra.TensorProduct.tmul_mul_tmul,mul_one]
  apply Submodule.smul_mem
  apply Submodule.sum_mem
  intro i _
  apply Submodule.sum_mem
  intro x _
  apply Submodule.smul_mem
  apply Submodule.subset_span
  let g := (rep i)⁻¹
  refine ⟨source x.val g,channel H ω x g,channel H ω x⁻¹ g * X,?_,?_,rfl⟩
  · rw [flux_channel H ω c,ite_eq_left rfl]
  · have e := flux_product H ω c (channel H ω x⁻¹ g) X hx (source x.val g)⁻¹ a
    rw [ha,flux_channel H ω c,show source (x⁻¹ : H).val g = (source x.val g)⁻¹ by
      simp [source,mul_assoc],ite_eq_left rfl] at e
    exact e

include c norm cosets in
theorem split_independent [Fintype R] {S : Type*} [Fintype S] (other : S → G)
    (cover : Function.Bijective (fun p : S × H => other p.1 * p.2.val)) (X : LocalOp H) :
    split H ω rep X = split H ω other X := by
  have eq := (all_blocks H ω c rep cosets norm).symm.trans (all_blocks H ω c other cover norm)
  have e := smul_right_injective (LocalOp H ⊗[ℂ] LocalOp H)
    (Nat.cast_ne_zero.mpr Fintype.card_ne_zero : (Fintype.card H : ℂ) ≠ 0) eq
  rw [split,split,separability,separability,e]

variable [DecidablePred (· ∈ H)]

open scoped Classical in
noncomputable def fixedWeight (x : H) (b : G) : ℂ :=
  if h : b ∈ H then
    if Commute x (⟨b,h⟩ : H) then (ω x ⟨b,h⟩ / ω ⟨b,h⟩ x : ℂˣ) else 0
  else 0

include c in
theorem diagonal_weight (x : H) (i : R) (t : G) :
    coefficient H ω rep (i,x) (channel H ω x ((rep i)⁻¹*t)) =
      fixedWeight H ω x (source t (rep i)) := by
  classical
  by_cases h : source t (rep i) ∈ H
  · let k : H := ⟨source t (rep i),h⟩
    have rel : (rep i)⁻¹*t = k.val * (rep i)⁻¹ := by simp [k,source,mul_assoc]
    rw [rel,channel_shift H ω c]
    unfold coefficient
    simp only [Matrix.smul_apply,smul_eq_mul,channel_entry H ω c]
    rw [fixedWeight,dite_eq_left h]
    by_cases e : Commute x k
    · rw [source_fixed.mpr e,phase_commute ω e,ite_eq_left rfl,mul_div_cancel_right₀ _
        (Units.ne_zero _)]
      exact (ite_eq_left e).symm
    · rw [ite_eq_right (Ne.symm (mt source_fixed.mp e)),mul_zero,zero_div]
      exact (ite_eq_right e).symm
  · have ne (k : H) : (rep i)⁻¹ ≠ k.val * ((rep i)⁻¹*t) := by
      intro eq
      apply h
      have m : source t (rep i) = k.val⁻¹ := by
        rw [source,← inv_mul_eq_iff_eq_mul.mpr eq,mul_assoc,inv_mul_cancel,mul_one]
      rw [m]
      exact H.inv_mem k.property
    simp [coefficient,channel_expansion H ω c,Matrix.sum_apply,endpoint,ne,fixedWeight,h]

include c in
theorem diagonal_channel (x : H) (i : R) (a t : G) :
    channelMatrix H ω rep a t (i,x) (i,x) =
      if x.val = source a (rep i) then fixedWeight H ω x (source t (rep i)) else 0 := by
  have eq : source x.val (rep i)⁻¹ = a ↔ x.val = source a (rep i) := by
    rw [source,source,inv_inv,mul_inv_eq_iff_eq_mul,mul_assoc (rep i)⁻¹,eq_inv_mul_iff_mul_eq]
  simp only [channelMatrix,representative,doubleAction,LinearMap.comp_apply,flux_channel H ω c,eq]
  split
  · rw [right_channel H ω c,diagonal_weight H ω c rep]
  · simp [coefficient]

noncomputable def inducedValue (a t : G) : ℂ :=
  if h : a ∈ H then fixedWeight H ω ⟨a,h⟩ t else 0

include c in
theorem induced_trace [Fintype R] (a t : G) :
    (channelMatrix H ω rep a t).trace =
      ∑ i, inducedValue H ω (source a (rep i)) (source t (rep i)) := by
  rw [Matrix.trace,Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Matrix.diag_apply,diagonal_channel H ω c rep]
  by_cases h : source a (rep i) ∈ H
  · rw [Finset.sum_eq_single_of_mem (⟨source a (rep i),h⟩ : H) (Finset.mem_univ _)]
    · simp [inducedValue,h]
    · intro x _ ne
      exact ite_eq_right (fun e => ne (Subtype.ext e))
  · have ne (x : H) : x.val ≠ source a (rep i) := fun e => h (e ▸ x.property)
    simp [ne,inducedValue,h]

end WeylLib.Ribbon.Loop.EdgePair
