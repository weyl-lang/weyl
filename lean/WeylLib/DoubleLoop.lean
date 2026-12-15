import WeylLib.DoubleBoundary

namespace WeylLib.Ribbon.Loop

open EdgePair WeylLib.Topo.DoubleRep
noncomputable section

variable {G : Type} [Group G] (H : Subgroup G) [DecidablePred (· ∈ H)]

def supported (P : Ribbon H ℂ) : Ribbon G ℂ := fun p =>
  if h : p.1 ∈ H ∧ p.2 ∈ H then P (⟨_,h.1⟩,⟨_,h.2⟩) else 0

theorem supported_apply (P : Ribbon H ℂ) (x t : H) :
    supported H P (x.val,t.val) = P (x,t) := by simp [supported,x.property,t.property]

theorem supported_zero (P : Ribbon H ℂ) {x t : G} (h : ¬ (x ∈ H ∧ t ∈ H)) :
    supported H P (x,t) = 0 := dite_eq_right h

theorem supported_star (P : Ribbon H ℂ) :
    adjoint (supported H P) = supported H (adjoint P) := by
  funext ⟨x,t⟩
  by_cases h : x ∈ H ∧ t ∈ H
  · obtain ⟨hx,ht⟩ := h
    let y : H := ⟨x,hx⟩
    let s : H := ⟨t,ht⟩
    change star (supported H P ((source y s).val,(s⁻¹).val)) = _
    rw [supported_apply,supported_apply H _ y s]
    rfl
  · have ne : ¬ (source x t ∈ H ∧ t⁻¹ ∈ H) := by
      rintro ⟨a,b⟩
      have k := H.inv_mem b
      rw [inv_inv] at k
      have v := H.mul_mem (H.mul_mem k a) b
      simp [source,mul_assoc] at v
      exact h ⟨v,k⟩
    simp only [adjoint,supported_zero H _ h,supported_zero H _ ne,star_zero]

theorem supported_shear (P : Ribbon H ℂ) : T (supported H P) = supported H (T P) := by
  funext ⟨x,t⟩
  by_cases h : x ∈ H ∧ t ∈ H
  · let y : H := ⟨x,h.1⟩
    let s : H := ⟨t,h.2⟩
    change supported H P (y.val,(y⁻¹*s).val) = supported H (T P) (y.val,s.val)
    rw [supported_apply,supported_apply]; rfl
  · have ne : ¬ (x ∈ H ∧ x⁻¹*t ∈ H) := fun k =>
      h ⟨k.1,by simpa using H.mul_mem k.1 k.2⟩
    exact (supported_zero H P ne).trans (supported_zero H (T P) h).symm

theorem supported_turn (P : Ribbon H ℂ) : S (supported H P) = supported H (S P) := by
  funext ⟨x,t⟩
  by_cases h : x ∈ H ∧ t ∈ H
  · let y : H := ⟨x,h.1⟩
    let s : H := ⟨t,h.2⟩
    change supported H P ((s⁻¹).val,y.val) = supported H (S P) (y.val,s.val)
    rw [supported_apply,supported_apply]; rfl
  · have ne : ¬ (t⁻¹ ∈ H ∧ x ∈ H) := fun k => h ⟨k.2,H.inv_mem_iff.mp k.1⟩
    exact (supported_zero H P ne).trans (supported_zero H (S P) h).symm

variable [Fintype G] [Fintype H]

theorem supported_sum (P : Ribbon H ℂ) (x : G) (f : G → ℂ) :
    ∑ u, supported H P (x,u) * f u = ∑ u : H, supported H P (x,u.val) * f u.val := by
  symm
  refine Fintype.sum_of_injective Subtype.val Subtype.val_injective _ _ ?_ (fun _ => rfl)
  intro u h
  rw [supported_zero H P (fun k => h ⟨⟨u,k.2⟩,rfl⟩),zero_mul]

theorem supported_product (P Q : Ribbon H ℂ) :
    compose (supported H P) (supported H Q) = supported H (compose P Q) := by
  funext ⟨x,t⟩
  change (∑ u, supported H P (x,u) * supported H Q (source x u,u⁻¹*t)) = _
  rw [supported_sum]
  by_cases h : x ∈ H ∧ t ∈ H
  · let y : H := ⟨x,h.1⟩
    let s : H := ⟨t,h.2⟩
    rw [supported_apply H _ y s]
    apply Finset.sum_congr rfl
    intro u _
    exact congrArg₂ (· * ·) (supported_apply H P y u)
      (supported_apply H Q (source y u) (u⁻¹*s))
  · rw [supported_zero H _ h]
    apply Finset.sum_eq_zero
    intro u _
    by_cases hx : x ∈ H
    · have ne : ¬ (source x u.val ∈ H ∧ u.val⁻¹*t ∈ H) :=
        fun k => h ⟨hx,by simpa using H.mul_mem u.property k.2⟩
      rw [supported_zero H Q ne,mul_zero]
    · rw [supported_zero H P (fun k => hx k.1),zero_mul]

variable [DecidableEq G] (ω : H → H → ℂˣ)
  (c : ∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d))
  (norm : ∀ x, ω 1 x = 1)
  (u : ∀ x t, ‖(ω x t : ℂ)‖ = 1)

def loopElement := supported H (average (phase ω))

include c in
theorem loop_vacuum : compose (loopElement H ω) vacuum = vacuum := by
  funext ⟨x,t⟩
  change (∑ v, supported H (average (phase ω)) (x,v) * vacuum (source x v,v⁻¹*t)) = _
  rw [supported_sum]
  have id (v : G) : source x v = 1 ↔ x = 1 := by
    rw [source,mul_eq_one_iff_eq_inv,inv_mul_eq_iff_eq_mul,mul_inv_cancel]
  by_cases h : x = 1
  · subst x
    have e (v : H) : phase ω 1 v = 1 := by
      have k := c v 1 v
      rw [one_mul,mul_one] at k
      rw [phase_commute ω (Commute.one_left v),mul_right_cancel k,div_self']
    have a (v : H) : supported H (average (phase ω)) (1,v.val) = 1 / (Fintype.card H : ℂ) := by
      change supported H _ ((1 : H).val,v.val) = _
      rw [supported_apply]
      simp [average,e]
    simp only [a,vacuum,id,ite_true,Finset.sum_const,Finset.card_univ,nsmul_eq_mul]
    have ne : (Fintype.card H : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
    field_simp
  · simp [vacuum,id,h]

include c u in
theorem loop_laws :
    let P := loopElement H ω
    compose P P = P ∧ adjoint P = P ∧ compose P vacuum = vacuum ∧
    T P = P ∧ S (ground P) = ground P := by
  have eq (x : H) : ω 1 x = ω x 1 := by
    have k := c x 1 x
    rw [one_mul,mul_one] at k
    exact (mul_right_cancel k).symm
  obtain ⟨idem,star',_,shear,turn⟩ := cocycle_projection ω c eq u
  refine ⟨?_,?_,loop_vacuum H ω c,?_,?_⟩
  · rw [loopElement,supported_product,idem]
  · rw [loopElement,supported_star,star']
  · rw [loopElement,supported_shear,shear]
  · rw [← ground_turn,loopElement,supported_turn]
    funext ⟨x,t⟩
    simp only [ground]
    split
    · next h =>
      apply congrArg (· / (Fintype.card G : ℂ))
      apply Finset.sum_congr rfl
      intro v _
      by_cases hv : source x v ∈ H ∧ source t v ∈ H
      · let a : H := ⟨_,hv.1⟩
        let b : H := ⟨_,hv.2⟩
        have comm : Commute a b := by
          apply Subtype.ext
          simpa [a,b,source,MulAut.conj_apply] using
            ((show Commute x t from h).map (MulAut.conj v⁻¹)).eq
        exact (supported_apply H _ a b).trans ((turn a b comm).trans (supported_apply H _ a b).symm)
      · exact (supported_zero H _ hv).trans (supported_zero H _ hv).symm
    · rfl

omit [Fintype G] [Fintype H] [DecidableEq G] [DecidablePred (· ∈ H)] in
theorem source_mem (x : G) (h : H) : source x h.val ∈ H ↔ x ∈ H := by
  constructor
  · intro hx
    have e := H.mul_mem (H.mul_mem h.property hx) (H.inv_mem h.property)
    simpa [source,mul_assoc] using e
  · intro hx
    exact H.mul_mem (H.mul_mem (H.inv_mem h.property) hx) h.property

include c in
omit [Fintype G] [DecidableEq G] in
theorem orbit_sum (x t : G) (comm : Commute x t) :
    ∑ h : H, loopElement H ω (source x h.val,source t h.val) = inducedValue H ω x t := by
  classical
  by_cases e : x ∈ H ∧ t ∈ H
  · let a : H := ⟨x,e.1⟩
    let b : H := ⟨t,e.2⟩
    have ab : Commute a b := Subtype.ext comm.eq
    have term (h : H) :
        loopElement H ω (source x h.val,source t h.val) = average (phase ω) (a,b) := by
      exact (supported_apply H _ (source a h) (source b h)).trans
        (congrArg (fun z : ℂˣ => (z : ℂ) / (Fintype.card H : ℂ))
          (transport_conjugate (phase_transport ω c) ab h))
    rw [Finset.sum_congr rfl (fun h _ => term h),Finset.sum_const,Finset.card_univ,nsmul_eq_mul]
    have ne : (Fintype.card H : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
    simp only [average,phase_commute ω ab,inducedValue,fixedWeight,dite_eq_left e.1,dite_eq_left e.2]
    split
    case isFalse h => exact (h ab).elim
    exact mul_div_cancel₀ _ ne
  · have zero (h : H) : loopElement H ω (source x h.val,source t h.val) = 0 :=
      supported_zero H _ (fun k => e ⟨(source_mem H _ h).mp k.1,(source_mem H _ h).mp k.2⟩)
    rw [Finset.sum_eq_zero (fun h _ => zero h)]
    by_cases hx : x ∈ H
    · simp [inducedValue,fixedWeight,hx,show t ∉ H from fun ht => e ⟨hx,ht⟩]
    · simp [inducedValue,hx]

include c norm in
theorem loop_character (x t : G) (comm : Commute x t) :
    bulkCharacter (loopElement H ω) x t = character (Topo.DoubleRep.boundary H ω c norm).X x t := by
  classical
  let := Fintype.ofFinite (G ⧸ H)
  let e := Equiv.ofBijective _ (transversal H)
  change (∑ g, loopElement H ω (source x g,source t g)) =
    character (ofSpace (Topo.DoubleModule.channels H ω c)) x t
  rw [← Equiv.sum_comp e,Fintype.sum_prod_type,
    character_formula H ω c Quotient.out (transversal H)]
  apply Finset.sum_congr rfl
  intro i _
  have hc : Commute (source x i.out) (source t i.out) := by
    simpa [source,MulAut.conj_apply] using comm.map (MulAut.conj i.out⁻¹)
  rw [← orbit_sum H ω c _ _ hc]
  apply Finset.sum_congr rfl
  intro h _
  simp only [show e (i,h) = i.out * h.val from rfl,source_mul]

end
end WeylLib.Ribbon.Loop
