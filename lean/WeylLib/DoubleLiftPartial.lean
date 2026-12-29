import WeylLib.DoubleLift

/-!
# Partial electric-magnetic duality along an abelian normal subgroup

Let G = A ⋊ L with A abelian, and let β be a nondegenerate symmetric
bicharacter on A that is invariant under conjugation by G. The projection
G → L is given as an idempotent endomorphism, whose kernel is A. The Fourier
transform along A then gives a braided autoequivalence of DoubleRep G.
The complement L may be nonabelian.
-/

namespace WeylLib.Topo.DoubleRep

open CategoryTheory WeylLib.Ribbon.Loop
noncomputable section

/-- A splitting of G over an abelian kernel, with an invariant nondegenerate
symmetric pairing of the kernel. Values of β outside the kernel are unused. -/
structure Pairing (G : Type) [Group G] where
  proj : G →* G
  idem : ∀ a, proj (proj a) = proj a
  comm : ∀ a b, proj a = 1 → proj b = 1 → a * b = b * a
  β : G → G → ℂˣ
  mul : ∀ a b c, proj a = 1 → proj b = 1 → proj c = 1 → β (a * b) c = β a c * β b c
  symm : ∀ a b, proj a = 1 → proj b = 1 → β a b = β b a
  invariant : ∀ a b t, proj a = 1 → proj b = 1 → β (source a t) (source b t) = β a b
  nondegenerate : ∀ a, proj a = 1 → (∀ c, proj c = 1 → β a c = 1) → a = 1

namespace Pairing
variable {G : Type} [Group G] (D : Pairing G)

/-- Kernel component in the form l * a. -/
def key (x : G) : G := (D.proj x)⁻¹ * x

/-- Kernel component in the form a * l. -/
def left (x : G) : G := x * (D.proj x)⁻¹

/-- The phase in the pullback action. -/
def phase (x t : G) : ℂ := D.β (D.key x) (D.left t)

@[simp] lemma proj_key (x : G) : D.proj (D.key x) = 1 := by simp [key,D.idem]
@[simp] lemma proj_left (x : G) : D.proj (D.left x) = 1 := by simp [left,D.idem]

lemma one_left {c : G} (h : D.proj c = 1) : D.β 1 c = 1 := by
  simpa using D.mul 1 1 c (map_one _) (map_one _) h

lemma one_right {c : G} (h : D.proj c = 1) : D.β c 1 = 1 := by
  rw [D.symm _ _ h (map_one _),D.one_left h]

lemma mul_right {a b c : G} (ha : D.proj a = 1) (hb : D.proj b = 1) (hc : D.proj c = 1) :
    D.β a (b * c) = D.β a b * D.β a c := by
  rw [D.symm _ _ ha (by simp [hb,hc]),D.mul _ _ _ hb hc ha,D.symm _ _ hb ha,D.symm _ _ hc ha]

lemma inv_right {a b : G} (ha : D.proj a = 1) (hb : D.proj b = 1) :
    D.β a b⁻¹ = (D.β a b)⁻¹ := by
  apply eq_inv_of_mul_eq_one_left
  rw [← D.mul_right ha (by simp [hb]) hb,inv_mul_cancel,D.one_right ha]

lemma inv_left {a b : G} (ha : D.proj a = 1) (hb : D.proj b = 1) :
    D.β a⁻¹ b = (D.β a b)⁻¹ := by
  rw [D.symm _ _ (by simp [ha]) hb,D.inv_right hb ha,D.symm _ _ hb ha]

lemma transfer {a b : G} (t : G) (ha : D.proj a = 1) (hb : D.proj b = 1) :
    D.β (source a t) b = D.β a (t * b * t⁻¹) := by
  rw [← D.invariant a (t * b * t⁻¹) t ha (by simp [hb])]
  congr 1
  simp [source,mul_assoc]

variable [Fintype G] [DecidableEq G]

/-- Order of the kernel. -/
def size : ℕ := Fintype.card {c // D.proj c = 1}

/-- Coefficient of a right translation in the new degree projector. -/
def P (a b u : G) : ℂ :=
  if D.proj a = D.proj b ∧ D.proj u = 1 then (D.β (D.left b) u⁻¹ : ℂ) / D.size else 0

lemma size_ne : (D.size : ℂ) ≠ 0 := by
  have : Nonempty {c // D.proj c = 1} := ⟨⟨1,map_one _⟩⟩
  exact Nat.cast_ne_zero.mpr Fintype.card_ne_zero

/-- Orthogonality of the characters of the kernel. -/
lemma sum_kernel {w : G} (hw : D.proj w = 1) :
    (∑ c, if D.proj c = 1 then (D.β c w : ℂ) else 0) = if w = 1 then (D.size : ℂ) else 0 := by
  split_ifs with e
  · subst e
    rw [size,Fintype.card_subtype,Finset.card_filter,Nat.cast_sum]
    apply Finset.sum_congr rfl
    intro c _
    split_ifs with h <;> simp [D.one_right,h]
  · obtain ⟨c,hc,ne⟩ : ∃ c, D.proj c = 1 ∧ D.β c w ≠ 1 := by
      by_contra! all
      exact e (D.nondegenerate w hw fun c hc => (D.symm _ _ hw hc).trans (all c hc))
    set S := ∑ c, if D.proj c = 1 then (D.β c w : ℂ) else 0 with hS
    have shift : S = D.β c w * S := by
      conv_lhs => rw [hS,← Equiv.sum_comp (Equiv.mulLeft c)]
      rw [hS,Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro x _
      by_cases hx : D.proj x = 1
      · simp [hc,hx,D.mul c x w hc hx hw]
      · simp [hc,hx]
    have zero : ((D.β c w : ℂ) - 1) * S = 0 := by rw [sub_mul,← shift,one_mul,sub_self]
    exact (mul_eq_zero.mp zero).resolve_left
      (sub_ne_zero.mpr fun h => ne (Units.ext h))

/-- The same sum over a coset of the kernel. -/
lemma sum_fiber (a : G) {w : G} (hw : D.proj w = 1) :
    (∑ b, if D.proj a = D.proj b then (D.β (D.left b) w : ℂ) else 0) =
      if w = 1 then (D.size : ℂ) else 0 := by
  rw [← D.sum_kernel hw,← Equiv.sum_comp (Equiv.mulRight (D.proj a))]
  apply Finset.sum_congr rfl
  intro c _
  by_cases h : D.proj c = 1 <;> simp [left,D.idem,h]

/-- Reduce a sum over degrees to the character sum on one coset. -/
lemma collect (a : G) {w : G} (hw : D.proj w = 1) (f : G → ℂ) (r : ℂ)
    (h : ∀ b, f b = if D.proj a = D.proj b then (D.β (D.left b) w : ℂ) * (r / D.size) else 0) :
    ∑ b, f b = if w = 1 then r else 0 := by
  simp only [h,← ite_zero_mul,← Finset.sum_mul,D.sum_fiber a hw]
  split_ifs
  · field_simp [D.size_ne]
  · simp

lemma total (a u : G) : ∑ b, D.P a b u = if u = 1 then 1 else 0 := by
  by_cases hu : D.proj u = 1
  · rw [D.collect a (w := u⁻¹) (by simp [hu]) _ 1 (by
      intro b
      by_cases hb : D.proj a = D.proj b
      · rw [P,ite_eq_left ⟨hb,hu⟩,ite_eq_left hb]; ring
      · rw [P,ite_eq_right fun e => hb e.1,ite_eq_right hb])]
    simp only [inv_eq_one]
  · rw [Finset.sum_eq_zero (fun b _ => by simp [P,hu]),ite_eq_right (by rintro rfl; simp at hu)]

lemma vacuum (b : G) : ∑ u, D.P 1 b u = if b = 1 then 1 else 0 := by
  by_cases hb : D.proj b = 1
  · have hw : D.proj b⁻¹ = 1 := by simp [hb]
    rw [D.collect 1 (w := b⁻¹) hw _ 1 (by
      intro u
      by_cases hu : D.proj u = 1
      · have eb : D.left b = b := by simp [left,hb]
        have eu : D.left u = u := by simp [left,hu]
        rw [P,map_one,ite_eq_left ⟨hb.symm,hu⟩,ite_eq_left hu.symm,eb,eu,
          D.inv_right hb hu,D.inv_right hu hb,D.symm b u hb hu]
        ring
      · simp [P,hu,Ne.symm hu])]
    simp
  · rw [Finset.sum_eq_zero (fun u _ => by simp [P,Ne.symm hb]),ite_eq_right (by rintro rfl; simp at hb)]

lemma twiceGrade (a b : G) :
    ∑ u, D.P a b u * D.phase a u = if b = source a (D.proj a) then 1 else 0 := by
  by_cases hb : D.proj a = D.proj b
  · have hl := D.proj_left b
    have hk := D.proj_key a
    rw [D.collect 1 (w := (D.left b)⁻¹ * D.key a) (by simp) _ 1 (by
      intro u
      by_cases hu : D.proj u = 1
      · have e : D.left u = u := by simp [left,hu]
        simp only [P,phase,hb,hu,map_one,e,and_self,ite_true,D.inv_right hl hu,
          D.mul_right hu (show D.proj (D.left b)⁻¹ = 1 by simp) hk,D.inv_right hu hl,
          D.symm u _ hu hl,D.symm u _ hu hk,Units.val_mul]
        ring
      · simp [P,hu,Ne.symm hu])]
    congr 1
    rw [inv_mul_eq_one,left,key,source,← hb,mul_inv_eq_iff_eq_mul]
  · rw [Finset.sum_eq_zero (fun u _ => by simp [P,hb]),ite_eq_right (by
      rintro rfl; simp [source,D.idem] at hb)]

lemma twiceAct (a t u : G) : ∑ c, D.P a c u * D.phase c t =
    if u = D.proj a * (t * (D.proj t)⁻¹) * (D.proj a)⁻¹ then 1 else 0 := by
  by_cases hu : D.proj u = 1
  · rw [D.collect a (w := u⁻¹ * (D.proj a * D.left t * (D.proj a)⁻¹)) (by simp [hu]) _ 1 (by
      intro c
      by_cases hc : D.proj a = D.proj c
      · have e : D.key c = source (D.left c) (D.proj a) := by
          simp [key,left,source,hc,mul_assoc]
        have hl := D.proj_left c
        simp only [P,phase,hc,hu,and_self,ite_true]
        rw [← hc,e,D.transfer _ hl (D.proj_left t),
          D.mul_right (b := u⁻¹) hl (by simp [hu]) (by simp),Units.val_mul]
        ring
      · simp [P,hc])]
    congr 1
    rw [inv_mul_eq_one,left]
  · rw [Finset.sum_eq_zero (fun c _ => by simp [P,hu]),ite_eq_right (by
      rintro rfl; simp [D.idem] at hu)]

lemma crossing (a b u : G) : ∑ c, D.P b c u * D.phase a c = if u = D.key a then 1 else 0 := by
  by_cases hu : D.proj u = 1
  · have hk := D.proj_key a
    rw [D.collect b (w := u⁻¹ * D.key a) (by simp [hu]) _ 1 (by
      intro c
      by_cases hc : D.proj b = D.proj c
      · have hl := D.proj_left c
        simp only [P,phase,hc,hu,and_self,ite_true]
        rw [D.mul_right hl (by simp [hu]) hk,D.symm (D.key a) _ hk hl,Units.val_mul]
        ring
      · simp [P,hc])]
    congr 1
    rw [inv_mul_eq_one]
  · rw [Finset.sum_eq_zero (fun c _ => by simp [P,hu]),ite_eq_right (by rintro rfl; simp at hu)]

omit [Fintype G] [DecidableEq G] in
lemma proj_source {t : G} (a : G) (h : D.proj t = 1) : D.proj (source a t) = D.proj a := by
  simp [source,h]

omit [Fintype G] [DecidableEq G] in
lemma left_injective {a b : G} (h : D.proj a = D.proj b) (e : D.left a = D.left b) : a = b := by
  rw [left,left,h] at e
  exact mul_right_cancel e

lemma P_of {a b u : G} (h : D.proj a = D.proj b) (hu : D.proj u = 1) :
    D.P a b u = (D.β (D.left b) u⁻¹ : ℂ) / D.size := ite_eq_left ⟨h,hu⟩

lemma P_degree {a b u : G} (h : D.proj a ≠ D.proj b) : D.P a b u = 0 :=
  ite_eq_right fun e => h e.1

lemma P_shift {a b u : G} (h : D.proj u ≠ 1) : D.P a b u = 0 :=
  ite_eq_right fun e => h e.2

lemma orthogonal (a b c u : G) :
    ∑ t, D.P a b t * D.P (source a t) c (t⁻¹ * u) = if c = b then D.P a b u else 0 := by
  have lb := D.proj_left b
  have lc := D.proj_left c
  by_cases hb : D.proj a = D.proj b
  · by_cases hc : D.proj a = D.proj c
    · rw [D.collect 1 (w := (D.left b)⁻¹ * D.left c) (by simp) _ (D.P a c u) (by
        intro t
        by_cases ht : D.proj t = 1
        · have et : D.left t = t := by simp [left,ht]
          rw [map_one,ite_eq_left ht.symm,et,D.P_of hb ht]
          by_cases hu : D.proj u = 1
          · rw [D.P_of ((D.proj_source a ht).trans hc) (by simp [ht,hu]),D.P_of hc hu,
              mul_inv_rev,inv_inv,D.mul_right lc (by simp [hu]) ht,D.inv_right lb ht,
              D.mul_right ht (by simp) lc,D.inv_right ht lb,D.symm t _ ht lb,D.symm t _ ht lc,
              Units.val_mul,Units.val_mul]
            ring
          · rw [D.P_shift hu,D.P_shift (by simpa [ht] using hu)]
            simp
        · rw [D.P_shift ht,map_one,ite_eq_right (Ne.symm ht),zero_mul])]
      have same : (D.left b)⁻¹ * D.left c = 1 ↔ c = b := by
        rw [inv_mul_eq_one]
        exact ⟨fun e => D.left_injective (hc.symm.trans hb) e.symm,fun e => by rw [e]⟩
      simp only [same]
      split_ifs with e
      · rw [e]
      · rfl
    · have zero (t : G) : D.P a b t * D.P (source a t) c (t⁻¹ * u) = 0 := by
        by_cases ht : D.proj t = 1
        · rw [D.P_degree (a := source a t) (by rwa [D.proj_source a ht]),mul_zero]
        · rw [D.P_shift ht,zero_mul]
      simp only [zero,Finset.sum_const_zero]
      rw [ite_eq_right]
      rintro rfl
      exact hc hb
  · simp [D.P_degree hb]

omit [Fintype G] [DecidableEq G] in
lemma key_source {w : G} (a : G) (hw : D.proj w = 1) :
    D.key (source a w) = source w⁻¹ (D.proj a) * D.key a * w := by
  rw [key,D.proj_source a hw]
  simp [key,source,mul_assoc]

omit [Fintype G] [DecidableEq G] in
lemma left_source (b t : G) : D.left (source b t) =
    source ((D.left t)⁻¹ * D.left b * (D.proj b * D.left t * (D.proj b)⁻¹)) (D.proj t) := by
  simp [left,source,mul_assoc]

lemma covariance (a b t u : G) :
    D.phase a t * D.P (source a (D.proj t)) (source b t) u =
      D.P a b (D.proj t * u * (D.proj t)⁻¹) *
        D.phase (source a (D.proj t * u * (D.proj t)⁻¹)) t := by
  by_cases hu : D.proj u = 1
  · by_cases hb : D.proj a = D.proj b
    · have lt := D.proj_left t
      have lb := D.proj_left b
      have ka := D.proj_key a
      have hw : D.proj (D.proj t * u * (D.proj t)⁻¹) = 1 := by simp [hu]
      have hc : D.proj (D.proj b * D.left t * (D.proj b)⁻¹) = 1 := by simp
      rw [D.P_of (by simp [source,D.idem,hb]) hu,D.P_of hb hw,phase,phase,left_source,
        D.transfer _ (by simp) (by simp [hu]),D.key_source a hw,
        show D.proj t * u⁻¹ * (D.proj t)⁻¹ = (D.proj t * u * (D.proj t)⁻¹)⁻¹ by
          simp [mul_assoc]]
      generalize D.proj t * u * (D.proj t)⁻¹ = w at hw ⊢
      have hi : D.proj w⁻¹ = 1 := by simp [hw]
      have hs : D.proj (source w⁻¹ (D.proj a)) = 1 := by simp [source,hw]
      rw [D.mul _ _ _ (by simp) hc hi,D.mul _ _ _ (by simp) lb hi,D.inv_left lt hi,
        D.inv_right lt hw,inv_inv,D.mul _ _ _ (by simp [hs]) hw lt,D.mul _ _ _ hs ka lt,
        D.transfer _ hi lt,hb,D.symm w _ hw lt,D.symm w⁻¹ _ hi hc]
      simp only [Units.val_mul]
      ring
    · rw [D.P_degree hb,D.P_degree (by simpa [source,D.idem] using hb)]
      simp
  · rw [D.P_shift hu,D.P_shift (by simpa [D.idem,conj_eq_one_iff] using hu)]
    simp

omit [Fintype G] [DecidableEq G] in
lemma phase_product (a t u : G) :
    D.phase a t * D.phase (source a (D.proj t)) u = D.phase a (t * u) := by
  have ek : D.key (source a (D.proj t)) = source (D.key a) (D.proj t) := by
    simp [key,source,D.idem,mul_assoc]
  have el : D.left (t * u) = D.left t * (D.proj t * D.left u * (D.proj t)⁻¹) := by
    simp [left,mul_assoc]
  rw [phase,phase,phase,ek,el,D.transfer _ (D.proj_key a) (D.proj_left u),
    D.mul_right (D.proj_key a) (D.proj_left t) (by simp),Units.val_mul]

omit [Fintype G] [DecidableEq G] in
lemma key_tensor (a b : G) : D.key (a * source b (D.key a)) = D.key b * D.key a := by
  have h : D.proj (source b (D.key a)) = D.proj b := D.proj_source b (D.proj_key a)
  rw [key,map_mul,h]
  simp [key,source,mul_assoc]

omit [Fintype G] [DecidableEq G] in
lemma phase_tensor (a b t : G) :
    D.phase (a * source b (D.key a)) t = D.phase a t * D.phase b t := by
  rw [phase,phase,phase,D.key_tensor,D.mul _ _ _ (D.proj_key b) (D.proj_key a) (D.proj_left t),
    mul_comm,Units.val_mul]

omit [Fintype G] [DecidableEq G] in
/-- The condition on the second translation in the product of two projectors. -/
lemma tensor_shift (a : G) {u v : G} (hu : D.proj u = 1) :
    u⁻¹ * (D.proj a * v⁻¹ * (D.proj a)⁻¹)⁻¹ = 1 ↔ v = D.key a * u * (D.key (source a u))⁻¹ := by
  have e : D.key a * u * (D.key (source a u))⁻¹ = (D.proj a)⁻¹ * u * D.proj a := by
    rw [key,key,D.proj_source a hu]
    simp [source,mul_assoc]
  rw [e,inv_mul_eq_one]
  constructor
  · intro eq; rw [eq]; simp [mul_assoc]
  · intro eq; rw [eq]; simp [mul_assoc]

lemma tensorGrade (a b h u v : G) :
    ∑ c, D.P a c u * D.P b (c⁻¹ * h) v =
      if v = D.key a * u * (D.key (source a u))⁻¹ then
        D.P (a * source b (D.key a)) h u else 0 := by
  by_cases hu : D.proj u = 1
  · by_cases hv : D.proj v = 1
    · by_cases hb : D.proj b = (D.proj a)⁻¹ * D.proj h
      · have lh := D.proj_left h
        have hw : D.proj (D.proj a * v⁻¹ * (D.proj a)⁻¹) = 1 := by simp [hv]
        rw [D.collect a (w := u⁻¹ * (D.proj a * v⁻¹ * (D.proj a)⁻¹)⁻¹) (by simp [hu,hv]) _
          ((D.β (D.left h) (D.proj a * v⁻¹ * (D.proj a)⁻¹) : ℂ) / D.size) (by
            intro c
            by_cases hc : D.proj a = D.proj c
            · have lc := D.proj_left c
              have e : D.left (c⁻¹ * h) = source ((D.left c)⁻¹ * D.left h) (D.proj a) := by
                simp [left,source,hc,mul_assoc]
              rw [D.P_of hc hu,D.P_of (by simp [hb,hc]) hv,ite_eq_left hc,e,
                D.transfer _ (by simp) (by simp [hv]),D.mul _ _ _ (by simp) lh hw,
                D.inv_left lc hw,D.mul_right (b := u⁻¹) lc (by simp [hu]) (by simp [hv]),
                D.inv_right lc hw,
                Units.val_mul,Units.val_mul]
              ring
            · rw [D.P_degree hc,ite_eq_right hc,zero_mul])]
        have same := D.tensor_shift a (v := v) hu
        simp only [same]
        split_ifs with e
        · rw [D.P_of (by simp [source,hb]) hu]
          have eq := same.mpr e
          rw [inv_mul_eq_one] at eq
          rw [eq,inv_inv]
        · rfl
      · have zero (c : G) : D.P a c u * D.P b (c⁻¹ * h) v = 0 := by
          by_cases hc : D.proj a = D.proj c
          · rw [D.P_degree (a := b) (by simpa [hc] using hb),mul_zero]
          · rw [D.P_degree hc,zero_mul]
        simp only [zero,Finset.sum_const_zero]
        rw [D.P_degree (by simpa [source,eq_inv_mul_iff_mul_eq] using hb),ite_self]
    · have zero (c : G) : D.P a c u * D.P b (c⁻¹ * h) v = 0 := by rw [D.P_shift hv,mul_zero]
      simp only [zero,Finset.sum_const_zero]
      rw [ite_eq_right]
      rintro rfl
      simp [hu] at hv
  · simp [D.P_shift hu]

/-- The braided lift of a splitting with an invariant pairing. -/
def lift : FourierLift G where
  key := D.key
  proj := D.proj
  phase := D.phase
  P := D.P
  split a := by simp [key]
  stable a t := by simp [source]
  idem := D.idem
  unitKey := by simp [key]
  unitPhase t := by simp [phase,key,D.one_left]
  neutral a t := by simp [phase,left,D.idem,D.one_right]
  sector a b u h := by
    by_contra bad
    exact h (ite_eq_right fun e => bad ⟨e.2,e.1.symm⟩)
  constant a c h b u := by simp only [P,h]
  total := D.total
  orthogonal := D.orthogonal
  product := D.phase_product
  covariance := D.covariance
  vacuum := D.vacuum
  twiceGrade := D.twiceGrade
  twiceAct := D.twiceAct
  pentagon := D.key_tensor
  tensorAct := D.phase_tensor
  keyAct a t := by simp [key,source,D.idem,mul_assoc]
  tensorGrade := D.tensorGrade
  crossing := D.crossing

/-- Every split abelian normal subgroup with an invariant nondegenerate
symmetric pairing gives a braided autoequivalence. -/
theorem braided : D.lift.functor.IsEquivalence ∧ Nonempty D.lift.functor.Braided :=
  ⟨inferInstance,⟨inferInstance⟩⟩

end Pairing
end
end WeylLib.Topo.DoubleRep
