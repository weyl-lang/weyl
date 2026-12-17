import WeylLib.Gauge
import Mathlib.GroupTheory.Abelianization.Defs
import Mathlib.GroupTheory.SpecificGroups.Quaternion
import Mathlib.GroupTheory.GroupAction.ConjAct
import Mathlib.Analysis.Normed.Ring.Finite
import Mathlib.LinearAlgebra.Trace
/-
Milestone L2, second half: the sufficiency direction of Theorem V.7
of Li–Yang–Dong, Phys. Rev. B 113, 035150 (2026) (arXiv:2504.19512) and the modular
invariance of `alt_μ`, for every abelian subgroup.

For an abelian subgroup `H` of `G` and a 2-cocycle `μ` on `H` with values in the units of
the coefficient field, `alt_μ(g, h) = μ(g, h) / μ(h, g)` is an alternating bicharacter of
`H`, and the element

  A_H^μ = 1/|H| Σ_{h₁, h₂ ∈ H} alt_μ(h₁, h₂) F[h₁, h₂]

satisfies the four consistency conditions of a gapped boundary.
-/
import WeylLib.Boundary

namespace WeylLib

namespace Ribbon

variable {G : Type*} [Group G] {k : Type*} [Field k]

/-- `β` is an alternating bicharacter on the subgroup `H`: multiplicative in each
argument, nowhere zero, and trivial on the diagonal. -/
structure AltBichar (H : Subgroup G) (β : G → G → k) : Prop where
  mul_left : ∀ x ∈ H, ∀ y ∈ H, ∀ h ∈ H, β (x * y) h = β x h * β y h
  mul_right : ∀ g ∈ H, ∀ x ∈ H, ∀ y ∈ H, β g (x * y) = β g x * β g y
  ne_zero : ∀ g ∈ H, ∀ h ∈ H, β g h ≠ 0
  diag : ∀ g ∈ H, β g g = 1

namespace AltBichar

variable {H : Subgroup G} {β : G → G → k} (hβ : AltBichar H β)
include hβ

theorem one_right {g : G} (hg : g ∈ H) : β g 1 = 1 := by
  have h := hβ.mul_right g hg 1 H.one_mem 1 H.one_mem
  rw [mul_one] at h
  have ne := hβ.ne_zero g hg 1 H.one_mem
  exact (mul_right_cancel₀ ne (by rw [one_mul]; exact h)).symm

theorem one_left {h : G} (hh : h ∈ H) : β 1 h = 1 := by
  have e := hβ.mul_left 1 H.one_mem 1 H.one_mem h hh
  rw [mul_one] at e
  have ne := hβ.ne_zero 1 H.one_mem h hh
  exact (mul_right_cancel₀ ne (by rw [one_mul]; exact e)).symm

theorem inv_right {g x : G} (hg : g ∈ H) (hx : x ∈ H) : β g x⁻¹ = (β g x)⁻¹ := by
  have h := hβ.mul_right g hg x hx x⁻¹ (H.inv_mem hx)
  rw [mul_inv_cancel, hβ.one_right hg] at h
  exact eq_inv_of_mul_eq_one_right h.symm

theorem inv_left {x h : G} (hx : x ∈ H) (hh : h ∈ H) : β x⁻¹ h = (β x h)⁻¹ := by
  have e := hβ.mul_left x hx x⁻¹ (H.inv_mem hx) h hh
  rw [mul_inv_cancel, hβ.one_left hh] at e
  exact eq_inv_of_mul_eq_one_right e.symm

/-- `β(g, h) β(h, g) = 1`: an alternating bicharacter is antisymmetric. -/
theorem swap {g h : G} (hg : g ∈ H) (hh : h ∈ H) : β g h * β h g = 1 := by
  have e := hβ.diag (g * h) (H.mul_mem hg hh)
  rw [hβ.mul_left g hg h hh _ (H.mul_mem hg hh), hβ.mul_right g hg g hg h hh,
    hβ.mul_right h hh g hg h hh, hβ.diag g hg, hβ.diag h hh] at e
  simpa using e

end AltBichar

/-- `A_H^β = 1/|H| Σ_{h₁, h₂ ∈ H} β(h₁, h₂) F[h₁, h₂]`. -/
def twisted (H : Subgroup G) [DecidablePred (· ∈ H)] [Fintype H] (β : G → G → k) : Ribbon G k :=
  fun p => if p.1 ∈ H ∧ p.2 ∈ H then β p.1 p.2 * (Fintype.card H : k)⁻¹ else 0

section conditions

variable (H : Subgroup G) [DecidablePred (· ∈ H)] [Fintype H] {β : G → G → k} (hβ : AltBichar H β)
include hβ

/-- `S[A_H^β] = A_H^β`: this is `β(h⁻¹, g) = β(g, h)`. -/
theorem twisted_S : S (twisted H β) = twisted H β := by
  funext p
  rcases p with ⟨g, h⟩
  simp only [S, twisted, H.inv_mem_iff]
  by_cases hg : g ∈ H
  · by_cases hh : h ∈ H
    · have e : β h⁻¹ g = β g h := by
        rw [hβ.inv_left hh hg]
        exact inv_eq_of_mul_eq_one_left (hβ.swap hg hh)
      simp [hg, hh, e]
    · simp [hg, hh]
  · simp [hg]

/-- `T[A_H^β] = A_H^β`: this is `β(g, g⁻¹h) = β(g, h)`. -/
theorem twisted_T : T (twisted H β) = twisted H β := by
  funext p
  rcases p with ⟨g, h⟩
  simp only [T, twisted]
  by_cases hg : g ∈ H
  · have mem : g⁻¹ * h ∈ H ↔ h ∈ H := H.mul_mem_cancel_left (H.inv_mem hg)
    by_cases hh : h ∈ H
    · have e : β g (g⁻¹ * h) = β g h := by
        rw [hβ.mul_right g hg g⁻¹ (H.inv_mem hg) h hh, hβ.inv_right hg hg, hβ.diag g hg]
        simp
      simp [hg, hh, mem, e]
    · simp [hg, hh, mem]
  · simp [hg]

variable [Fintype G] [DecidableEq G] [CharZero k]

omit [DecidableEq G] in
/-- `A_H^β A_H^β = A_H^β`. -/
theorem twisted_idempotent : mul (twisted H β) (twisted H β) = twisted H β := by
  funext p
  rcases p with ⟨g, h⟩
  show (∑ x : G, twisted H β (g, x) * twisted H β (g, x⁻¹ * h)) = twisted H β (g, h)
  by_cases hg : g ∈ H
  · by_cases hh : h ∈ H
    · have step : ∀ x : G, twisted H β (g, x) * twisted H β (g, x⁻¹ * h) =
          (if x ∈ H then β g h * ((Fintype.card H : k)⁻¹ * (Fintype.card H : k)⁻¹) else 0) := by
        intro x
        by_cases hx : x ∈ H
        · have mem : x⁻¹ * h ∈ H := H.mul_mem (H.inv_mem hx) hh
          have e : β g x * β g (x⁻¹ * h) = β g h := by
            rw [← hβ.mul_right g hg x hx _ mem, mul_inv_cancel_left]
          simp only [twisted, hg, hx, mem, and_self, ite_true]
          rw [← e]
          ring
        · simp [twisted, hx]
      rw [Finset.sum_congr rfl (fun x _ => step x), sum_mem]
      have ne := card_ne_zero (k := k) H
      simp only [twisted, hg, hh, and_self, ite_true]
      field_simp
    · have step : ∀ x : G, twisted H β (g, x) * twisted H β (g, x⁻¹ * h) = 0 := by
        intro x
        by_cases hx : x ∈ H
        · have : x⁻¹ * h ∉ H := fun m => hh ((H.mul_mem_cancel_left (H.inv_mem hx)).mp m)
          simp [twisted, this]
        · simp [twisted, hx]
      rw [Finset.sum_congr rfl (fun x _ => step x), Finset.sum_const_zero]
      simp [twisted, hh]
  · simp [twisted, hg]

/-- `A_H^β Ω = Ω`. -/
theorem twisted_vacuum : mul (twisted H β) vacuum = vacuum := by
  funext p
  rcases p with ⟨g, h⟩
  show (∑ x : G, twisted H β (g, x) * vacuum (g, x⁻¹ * h)) = vacuum (g, h)
  by_cases hg : g = 1
  · subst hg
    have step : ∀ x : G, twisted H β ((1 : G), x) * vacuum ((1 : G), x⁻¹ * h) =
        (if x ∈ H then (Fintype.card H : k)⁻¹ * (Fintype.card G : k)⁻¹ else 0) := by
      intro x
      by_cases hx : x ∈ H
      · simp [twisted, vacuum, hx, H.one_mem, hβ.one_left hx]
      · simp [twisted, hx]
    rw [Finset.sum_congr rfl (fun x _ => step x), sum_mem]
    have ne := card_ne_zero (k := k) H
    simp only [vacuum, ite_true]
    field_simp
  · simp [vacuum, hg]

theorem twisted_consistent : Consistent (twisted H β) :=
  ⟨twisted_idempotent H hβ, twisted_vacuum H hβ, twisted_S H hβ, twisted_T H hβ⟩

end conditions

section Channels

variable [Fintype G] [DecidableEq G] (H : Subgroup G) [DecidablePred (· ∈ H)] [Fintype H]
    {β : G → G → ℂ}

noncomputable def fluxChannel (β : G → G → ℂ) (i : H) : Ribbon G ℂ :=
  fun p => if p.1 = i.val then twisted H β p else 0

omit [Fintype G] in
theorem flux_sum : ∑ i : H, fluxChannel H β i = twisted H β := by
  funext p
  rw [Finset.sum_apply]
  by_cases h : p.1 ∈ H
  · rw [Finset.sum_eq_single_of_mem (⟨p.1,h⟩ : H) (Finset.mem_univ _)]
    · simp [fluxChannel]
    · intro i _ ne
      have hne : p.1 ≠ i.val := fun e => ne (Subtype.ext e.symm)
      simp [fluxChannel,hne]
  · simp [fluxChannel,twisted,h]

variable (hβ : AltBichar H β)
include hβ

theorem flux_product (i j : H) :
    mul (fluxChannel H β i) (fluxChannel H β j) = if i = j then fluxChannel H β i else 0 := by
  funext p
  by_cases hi : p.1 = i.val
  · by_cases hj : p.1 = j.val
    · have e : i = j := Subtype.ext (hi.symm.trans hj)
      subst j
      simpa [mul,fluxChannel,hi] using congrFun (twisted_idempotent H hβ) p
    · have ne : i ≠ j := fun e => hj (e ▸ hi)
      simp [ne,mul,fluxChannel,hj]
  · split <;> simp [mul,fluxChannel,hi]

theorem flux_vacuum (i : H) :
    mul (fluxChannel H β i) vacuum = if i = 1 then vacuum else 0 := by
  funext p
  by_cases hi : p.1 = i.val
  · have eq : mul (fluxChannel H β i) vacuum p = vacuum p := by
      simpa [mul,fluxChannel,hi] using congrFun (twisted_vacuum H hβ) p
    rw [eq]
    split
    · rfl
    · next ne =>
      have hn : p.1 ≠ 1 := fun e => ne (Subtype.ext (hi.symm.trans e))
      simp [vacuum,hn]
  · split
    · next e =>
      subst i
      change p.1 ≠ 1 at hi
      simp [mul,fluxChannel,vacuum,hi]
    · simp [mul,fluxChannel,hi]

omit [Fintype G] [DecidableEq G] in
theorem channel_weight (g x : G) (hg : g ∈ H) (hx : x ∈ H) :
    inner ℂ (twisted H β (g,x)) (twisted H β (g,x)) = ((Fintype.card H : ℂ)⁻¹)^2 := by
  let φ : H →* ℂ := ⟨⟨fun y => β g y.val,hβ.one_right hg⟩,
    fun a b => hβ.mul_right g hg a a.property b b.property⟩
  have phase : ‖β g x‖ = 1 :=
    (φ.isOfFinOrder (isOfFinOrder_of_finite (⟨x,hx⟩ : H))).norm_eq_one
  rw [inner_self_eq_norm_sq_to_K]
  simp [twisted,hg,hx,phase]

omit hβ in
private theorem glue_right (P : Ribbon G ℂ) (j : H) :
    inner ℂ (torusState P) (torusState (fluxChannel H β j)) =
      ∑ x : G, inner ℂ (P (j.val,x)) (twisted H β (j.val,x)) := by
  rw [PiLp.inner_apply,Fintype.sum_prod_type]
  change (∑ g : G, ∑ x : G, inner ℂ (P (g,x)) (fluxChannel H β j (g,x))) = _
  rw [Finset.sum_eq_single_of_mem j.val (Finset.mem_univ _)]
  · simp [fluxChannel]
  · intro a _ h
    simp [fluxChannel,h]

theorem flux_turn (i j : H) :
    inner ℂ (torusState (S (fluxChannel H β i))) (torusState (fluxChannel H β j)) =
      ((Fintype.card H : ℂ)⁻¹)^2 := by
  rw [glue_right,Finset.sum_eq_single_of_mem i.val⁻¹ (Finset.mem_univ _)]
  · have phase : β i.val j.val = β j.val i.val⁻¹ := by
      rw [hβ.inv_right j.property i.property]
      exact eq_inv_of_mul_eq_one_left (hβ.swap i.property j.property)
    have localEq : S (fluxChannel H β i) (j.val,i.val⁻¹) = twisted H β (j.val,i.val⁻¹) := by
      simp [S,fluxChannel,twisted,i.property,j.property,phase]
    rw [localEq]
    exact channel_weight H hβ _ _ j.property (H.inv_mem i.property)
  · intro x _ hx
    have ne : x⁻¹ ≠ i.val := fun h => hx (inv_eq_iff_eq_inv.mp h)
    simp [S,fluxChannel,ne]

theorem flux_glue (shift : G → G) (mem : ∀ a ∈ H, shift a ∈ H)
    (trivial : ∀ a ∈ H, β a (shift a) = 1) (i j : H) :
    inner ℂ (torusState (fun p => fluxChannel H β i (p.1,shift p.1*p.2))) (torusState (fluxChannel H β j)) =
      if i = j then (Fintype.card H : ℂ)⁻¹ else 0 := by
  rw [glue_right]
  by_cases eq : i = j
  · subst i
    have term (x : G) :
        inner ℂ (fluxChannel H β j (j.val,shift j.val*x)) (twisted H β (j.val,x)) =
          if x ∈ H then ((Fintype.card H : ℂ)⁻¹)^2 else 0 := by
      by_cases hx : x ∈ H
      · have phase : β j.val (shift j.val*x) = β j.val x := by
          rw [hβ.mul_right _ j.property _ (mem _ j.property) _ hx,trivial _ j.property,one_mul]
        have localEq : fluxChannel H β j (j.val,shift j.val*x) = twisted H β (j.val,x) := by
          simp [fluxChannel,twisted,j.property,hx,H.mul_mem (mem _ j.property) hx,phase]
        rw [localEq,channel_weight H hβ _ _ j.property hx]
        simp [hx]
      · simp [twisted,hx]
    rw [Finset.sum_congr rfl (fun x _ => term x),sum_mem]
    have := card_ne_zero (k := ℂ) H
    simp only [ite_true]
    field_simp
  · have ne : j.val ≠ i.val := fun h => eq (Subtype.ext h.symm)
    simp [fluxChannel,ne,eq]

theorem flux_cylinder (i j : H) :
    inner ℂ (torusState (fluxChannel H β i)) (torusState (fluxChannel H β j)) =
      if i = j then (Fintype.card H : ℂ)⁻¹ else 0 := by
  simpa only [one_mul] using flux_glue H hβ (fun _ => 1)
    (fun _ _ => H.one_mem) (fun _ ha => hβ.one_right ha) i j

theorem flux_shear (i j : H) :
    inner ℂ (torusState (T (fluxChannel H β i))) (torusState (fluxChannel H β j)) =
      if i = j then (Fintype.card H : ℂ)⁻¹ else 0 :=
  flux_glue H hβ (·⁻¹) (fun _ ha => H.inv_mem ha)
    (fun a ha => by rw [hβ.inv_right ha ha,hβ.diag a ha,inv_one]) i j

theorem flux_overlaps :
    let P := ∑ i : H, fluxChannel H β i
    ‖torusState P‖ = 1 ∧ inner ℂ (torusState (S P)) (torusState P) = 1 ∧
      inner ℂ (torusState (T P)) (torusState P) = 1 := by
  dsimp only
  have turn : S (∑ i, fluxChannel H β i) = ∑ i, S (fluxChannel H β i) := by
    funext p
    simp [S,Finset.sum_apply]
  have shear : T (∑ i, fluxChannel H β i) = ∑ i, T (fluxChannel H β i) := by
    funext p
    simp [T,Finset.sum_apply]
  have glued (Q : H → Ribbon G ℂ) : torusState (∑ i, Q i) = ∑ i, torusState (Q i) := by
    simp only [torusState,WithLp.toLp_sum]
  have hn := card_ne_zero (k := ℂ) H
  have st : inner ℂ (torusState (T (∑ i, fluxChannel H β i)))
      (torusState (∑ i, fluxChannel H β i)) = 1 := by
    rw [shear]
    simp only [glued,sum_inner,inner_sum]
    simp [flux_shear H hβ,hn]
  refine ⟨?_,?_,st⟩
  · apply (sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp
    rw [← inner_self_eq_norm_sq (𝕜 := ℂ)]
    simp only [glued,sum_inner,inner_sum]
    simp [flux_cylinder H hβ,hn]
  · rw [turn]
    simp only [glued,sum_inner,inner_sum]
    simp only [flux_turn H hβ,Finset.sum_const,Finset.card_univ,nsmul_eq_mul]
    field_simp

theorem flux_consistency : Consistent (∑ i : H, fluxChannel H β i) := by
  obtain ⟨unit,turn,shear⟩ := flux_overlaps H hβ
  obtain ⟨s,t⟩ := modular_fixed_of_overlaps _ unit turn shear
  exact ⟨condensed_projector _ (flux_product H hβ),
    condensed_vacuum _ 1 (flux_vacuum H hβ),s,t⟩

end Channels

section cocycle

/-- The cocycle identities, written additively: `alt(xy, h) = alt(x, h) + alt(y, h)`. -/
theorem alt_add_left {A : Type*} [AddCommGroup A] (H : Subgroup G) (μ : G → G → A)
    (comm : ∀ a ∈ H, ∀ b ∈ H, a * b = b * a)
    (hμ : ∀ a ∈ H, ∀ b ∈ H, ∀ c ∈ H, μ a b + μ (a * b) c = μ b c + μ a (b * c))
    {x y h : G} (hx : x ∈ H) (hy : y ∈ H) (hh : h ∈ H) :
    μ (x * y) h - μ h (x * y) = (μ x h - μ h x) + (μ y h - μ h y) := by
  have h1 := hμ x hx y hy h hh
  have h2 := hμ x hx h hh y hy
  have h3 := hμ h hh x hx y hy
  rw [comm h hh y hy] at h2
  rw [comm h hh x hx] at h3
  linear_combination (norm := abel) h1 - h2 + h3

/-- `alt(g, xy) = alt(g, x) + alt(g, y)`. -/
theorem alt_add_right {A : Type*} [AddCommGroup A] (H : Subgroup G) (μ : G → G → A)
    (comm : ∀ a ∈ H, ∀ b ∈ H, a * b = b * a)
    (hμ : ∀ a ∈ H, ∀ b ∈ H, ∀ c ∈ H, μ a b + μ (a * b) c = μ b c + μ a (b * c))
    {g x y : G} (hg : g ∈ H) (hx : x ∈ H) (hy : y ∈ H) :
    μ g (x * y) - μ (x * y) g = (μ g x - μ x g) + (μ g y - μ y g) := by
  have e := alt_add_left H μ comm hμ hx hy hg
  linear_combination (norm := abel) -e

/-- For an abelian subgroup `H` and a 2-cocycle `μ` on it, `alt_μ(g, h) = μ(g, h)/μ(h, g)`
is an alternating bicharacter. -/
theorem altBichar_of_cocycle (H : Subgroup G) (μ : G → G → kˣ)
    (comm : ∀ a ∈ H, ∀ b ∈ H, a * b = b * a)
    (hμ : ∀ a ∈ H, ∀ b ∈ H, ∀ c ∈ H, μ a b * μ (a * b) c = μ b c * μ a (b * c)) :
    AltBichar H (fun g h => ((μ g h / μ h g : kˣ) : k)) where
  mul_left x hx y hy h hh := by
    have e := alt_add_left (A := Additive kˣ) H (fun a b => Additive.ofMul (μ a b)) comm
      (fun a ha b hb c hc => congrArg Additive.ofMul (hμ a ha b hb c hc)) hx hy hh
    have e' : μ (x * y) h / μ h (x * y) = (μ x h / μ h x) * (μ y h / μ h y) := e
    simp only [e', Units.val_mul]
  mul_right g hg x hx y hy := by
    have e := alt_add_right (A := Additive kˣ) H (fun a b => Additive.ofMul (μ a b)) comm
      (fun a ha b hb c hc => congrArg Additive.ofMul (hμ a ha b hb c hc)) hg hx hy
    have e' : μ g (x * y) / μ (x * y) g = (μ g x / μ x g) * (μ g y / μ y g) := e
    simp only [e', Units.val_mul]
  ne_zero g _ h _ := Units.ne_zero _
  diag g _ := by simp

end cocycle

section FluxRank

variable [Fintype G] [DecidableEq G]

noncomputable def regularRow (f : G → ℂ) : Matrix G G ℂ :=
  Matrix.of fun i j => f (i * j⁻¹)

theorem regularRow_projection (f : G → ℂ)
    (idem : ∀ x, (∑ t, f t * f (t⁻¹*x)) = f x) :
    IsIdempotentElem (regularRow f).toLin' := by
  have eq : regularRow f * regularRow f = regularRow f := by
    ext i j
    rw [Matrix.mul_apply]
    change (∑ y, f (i*y⁻¹) * f (y*j⁻¹)) = f (i*j⁻¹)
    rw [← idem (i*j⁻¹)]
    apply Fintype.sum_equiv ((Equiv.inv G).trans (Equiv.mulLeft i))
    intro y
    simp [mul_assoc]
  change (regularRow f).toLin'.comp (regularRow f).toLin' = _
  rw [← Matrix.toLin'_mul,eq]

theorem regularRow_trace (f : G → ℂ) :
    LinearMap.trace ℂ _ (regularRow f).toLin' = (Fintype.card G : ℂ) * f 1 := by
  simp [Matrix.trace,regularRow]

theorem row_character (f : G → ℂ) (idem : ∀ x, (∑ t, f t * f (t⁻¹*x)) = f x)
    (unit : (Fintype.card G : ℂ) * f 1 = 1) (x y : G) :
    (Fintype.card G : ℂ) * f (x*y) =
      (Fintype.card G * f x) * (Fintype.card G * f y) := by
  let M := regularRow f
  let V := LinearMap.range M.toLin'
  have rank : Module.finrank ℂ V = 1 := by
    have e := ((LinearMap.isProj_range_iff_isIdempotentElem _).mpr
      (regularRow_projection f idem)).trace
    rw [regularRow_trace,unit] at e
    exact_mod_cast e.symm
  have mem (j : G) : M.col j ∈ V :=
    ⟨Pi.single j 1, by rw [Matrix.toLin'_apply, Matrix.mulVec_single_one]⟩
  have nz : (⟨M.col 1,mem 1⟩ : V) ≠ 0 := by
    intro h
    have z := congrArg (fun v : V => v.val 1) h
    have zero : f 1 = 0 := by simpa [M,regularRow,Matrix.col,Function.swap] using z
    simp [zero] at unit
  obtain ⟨c,hc⟩ := (finrank_eq_one_iff_of_ne_zero' (K := ℂ) _ nz).mp rank
    ⟨M.col y⁻¹,mem _⟩
  have eq (t : G) : c * f t = f (t*y) := by
    simpa [M,regularRow,Matrix.col,Function.swap] using congrArg (fun v : V => v.val t) hc
  have cy : (Fintype.card G : ℂ) * f y = c := by
    calc
      _ = Fintype.card G * (c * f 1) := by rw [eq,one_mul]
      _ = c * (Fintype.card G * f 1) := by ring
      _ = c := by rw [unit,mul_one]
  rw [cy,← eq]
  ring

theorem zero_flux_row {P : Ribbon G ℂ} (ok : Consistent P) {a : G} (hz : P (a,1) = 0)
    (b : G) : P (a,b) = 0 := by
  let f := fun h => P (a,h)
  have e := regularRow_projection f (fun h => congrFun ok.idempotent (a,h))
  have z := LinearMap.IsIdempotentElem.eq_zero_of_trace_eq_zero e (by rw [regularRow_trace]; simp [f,hz])
  have col := congrArg (fun m : Module.End ℂ (G → ℂ) => m (Pi.single 1 1) b) z
  simpa [Matrix.toLin'_apply, Matrix.mulVec_single_one, Matrix.col, Function.swap, regularRow, f] using col

variable (H : Subgroup G) [DecidablePred (· ∈ H)] [Fintype H]

def HasFluxSupport (P : Ribbon G ℂ) : Prop :=
  ∀ a, P (a,1) = if a ∈ H then (Fintype.card H : ℂ)⁻¹ else 0

theorem supported_alt {P : Ribbon G ℂ} (ok : Consistent P) (support : HasFluxSupport H P) :
    AltBichar H (fun a b => (Fintype.card H : ℂ) * P (a,b)) := by
  let β := fun a b => (Fintype.card H : ℂ) * P (a,b)
  have unit (a : G) (ha : a ∈ H) : β a 1 = 1 := by
    simp [β,support a,ha,card_ne_zero (k := ℂ) H]
  have turn (a b : G) : β b⁻¹ a = β a b :=
    congrArg ((Fintype.card H : ℂ) * ·) (congrFun ok.s_fixed (a,b))
  have right (a : G) (ha : a ∈ H) (x : G) (hx : x ∈ H) (y : G) (hy : y ∈ H) :
      β a (x*y) = β a x * β a y := by
    let f := fun t : H => P (a,t.val)
    have idem (z : H) : (∑ t, f t * f (t⁻¹*z)) = f z := by
      refine Eq.trans ?_ (congrFun ok.idempotent (a,z.val))
      apply Fintype.sum_of_injective Subtype.val Subtype.val_injective
      · intro t ht
        have hn : t ∉ H := fun h => ht ⟨⟨t,h⟩,rfl⟩
        have hz : P (t⁻¹,1) = 0 := by simp [support _,hn]
        have e : P (t⁻¹,a) = P (a,t) := congrFun ok.s_fixed (a,t)
        rw [← e,zero_flux_row ok hz,zero_mul]
      · intro t
        rfl
    exact row_character f idem (unit a ha) ⟨x,hx⟩ ⟨y,hy⟩
  change AltBichar H β
  refine ⟨?_,right,?_,?_⟩
  · intro x hx y hy h hh
    rw [← turn (x*y) h,right _ (H.inv_mem hh) x hx y hy,turn,turn]
  · intro x hx y hy hyz
    have e := right x hx y hy _ (H.inv_mem hy)
    rw [mul_inv_cancel,unit x hx,hyz,zero_mul] at e
    exact one_ne_zero e
  · intro a ha
    have e : P (a,a⁻¹*a) = P (a,a) := congrFun ok.t_fixed (a,a)
    rw [inv_mul_cancel] at e
    exact (congrArg ((Fintype.card H : ℂ) * ·) e.symm).trans (unit a ha)

theorem supported_reconstruction {P : Ribbon G ℂ} (ok : Consistent P)
    (support : HasFluxSupport H P) :
    twisted H (fun a b => (Fintype.card H : ℂ) * P (a,b)) = P := by
  funext ⟨a,b⟩
  by_cases ha : a ∈ H
  · by_cases hb : b ∈ H
    · simp [twisted,ha,hb,mul_right_comm,card_ne_zero (k := ℂ) H]
    · have hz : P (b⁻¹,1) = 0 := by simp [support _,hb]
      have e : P (b⁻¹,a) = P (a,b) := congrFun ok.s_fixed (a,b)
      simpa [twisted,hb] using (zero_flux_row ok hz a).symm.trans e
  · have hz : P (a,1) = 0 := by simp [support _,ha]
    simpa [twisted,ha] using (zero_flux_row ok hz b).symm

def MatchesLabel (ω : G → G → ℂˣ) (P : Ribbon G ℂ) : Prop :=
  ∀ x y, Commute x y → P (x,y) = twisted H (fun g h => ↑(ω g h / ω h g)) (x,y)

theorem label_extension_iff (ω : G → G → ℂˣ)
    (normalized : ∀ a ∈ H, ω a 1 = ω 1 a) :
    (∃ P, Consistent P ∧ MatchesLabel H ω P) ↔
      ∃ β : G → G → ℂ, AltBichar H β ∧
        ∀ x ∈ H, ∀ y ∈ H, Commute x y → β x y = ↑(ω x y / ω y x) := by
  constructor
  · rintro ⟨P,ok,matchω⟩
    have support : HasFluxSupport H P := by
      intro a
      rw [matchω a 1 (Commute.one_right a)]
      by_cases ha : a ∈ H
      · simp [twisted,ha,H.one_mem,normalized a ha]
      · simp [twisted,ha]
    refine ⟨_,supported_alt H ok support,?_⟩
    intro a ha b hb comm
    rw [matchω a b comm]
    simp [twisted,ha,hb,mul_comm (Fintype.card H : ℂ),card_ne_zero (k := ℂ) H]
  · rintro ⟨β,hβ,extendsω⟩
    refine ⟨twisted H β,twisted_consistent H hβ,?_⟩
    intro a b comm
    unfold twisted
    split
    · next h => rw [extendsω a h.1 b h.2 comm]
    · rfl

theorem vacuum_sum {P : Ribbon G ℂ} (ok : Consistent P) : ∑ x, P (1,x) = 1 := by
  have e := congrFun ok.vacuum_fixed (1,1)
  simp only [mul,vacuum,ite_true,← Finset.sum_mul] at e
  apply mul_right_cancel₀ (inv_ne_zero (Nat.cast_ne_zero.mpr Fintype.card_ne_zero :
    (Fintype.card G : ℂ) ≠ 0))
  rw [one_mul]
  exact e

omit [DecidableEq G] in
private theorem rank_support (r : G → ℕ) (mass : ∑ x, r x = Fintype.card G)
    (idem : ∀ y, ∑ x, r x * r (x⁻¹*y) = Fintype.card G * r y) :
    ∃ K : Subgroup G, ∀ x, (x ∈ K ↔ 0 < r x) ∧ (x ∈ K → r x = r 1) := by
  obtain ⟨m,_,maximal⟩ := Finset.univ.exists_max_image r Finset.univ_nonempty
  have pos : 0 < r m := by
    by_contra! h
    have hz (x) : r x = 0 := Nat.eq_zero_of_le_zero ((maximal x (Finset.mem_univ x)).trans h)
    simp [hz] at mass
    exact Fintype.card_ne_zero mass.symm
  have transfer {y} (hy : r y = r m) {x} (hx : 0 < r x) : r (x⁻¹*y) = r m := by
    have e : ∑ t, r t * r (t⁻¹*y) = ∑ t, r t * r m := by
      rw [idem,← Finset.sum_mul,mass,hy]
    exact Nat.eq_of_mul_eq_mul_left hx
      ((Finset.sum_eq_sum_iff_of_le (fun t _ =>
        Nat.mul_le_mul_left (r t) (maximal (t⁻¹*y) (Finset.mem_univ _)))).mp e x (Finset.mem_univ x))
  have one : r 1 = r m := by simpa using transfer (y := m) rfl pos
  have inv {x} (hx : 0 < r x) : r x⁻¹ = r m := by simpa using transfer one hx
  have eq {x} (hx : 0 < r x) : r x = r m := by
    simpa using inv (x := x⁻¹) (by rw [inv hx]; exact pos)
  let K : Subgroup G := {
    carrier := {x | 0 < r x}
    one_mem' := by change 0 < r 1; rw [one]; exact pos
    inv_mem' := fun {x} hx => by change 0 < r x⁻¹; rw [inv hx]; exact pos
    mul_mem' := fun {x y} hx hy => by
      have e := transfer (eq hy) (x := x⁻¹) (by rw [inv hx]; exact pos)
      rw [inv_inv] at e
      change 0 < r (x*y)
      rw [e]
      exact pos }
  exact ⟨K,fun x => ⟨Iff.rfl,fun hx => (eq hx).trans one.symm⟩⟩

open scoped Classical in
theorem flux_support {P : Ribbon G ℂ} (ok : Consistent P) :
    ∃ K : Subgroup G, HasFluxSupport K P := by
  let r := fun a => Module.finrank ℂ (LinearMap.range (regularRow (fun x => P (a,x))).toLin')
  have row (a : G) : (r a : ℂ) = (Fintype.card G : ℂ) * P (a,1) := by
    have idem := regularRow_projection (fun x => P (a,x))
      (fun h => congrFun ok.idempotent (a,h))
    exact ((LinearMap.isProj_range_iff_isIdempotentElem _).mpr idem).trace.symm.trans
      (regularRow_trace _)
  have turn (a : G) : P (1,a) = P (a,1) := by
    simpa [S] using congrFun ok.s_fixed (a,1)
  have col (a : G) : (r a : ℂ) = (Fintype.card G : ℂ) * P (1,a) := by rw [turn,row]
  have mass : ∑ x, r x = Fintype.card G := by
    apply Nat.cast_injective (R := ℂ)
    rw [Nat.cast_sum]
    simp only [col,← Finset.mul_sum,vacuum_sum ok,mul_one]
  have idem (y) : ∑ x, r x * r (x⁻¹*y) = Fintype.card G * r y := by
    apply Nat.cast_injective (R := ℂ)
    simp only [Nat.cast_sum,Nat.cast_mul,col]
    have e : ∑ x, P (1,x) * P (1,x⁻¹*y) = P (1,y) := congrFun ok.idempotent (1,y)
    rw [← e,Finset.mul_sum,Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro x _
    ring
  obtain ⟨K,hK⟩ := rank_support r mass idem
  have hn : (Fintype.card G : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have formula (x : G) : P (x,1) = if x ∈ K then P (1,1) else 0 := by
    apply mul_left_cancel₀ hn
    split
    · next h => rw [← row,← row,(hK x).2 h]
    · next h =>
      have hz := Nat.eq_zero_of_not_pos (mt (hK x).1.mpr h)
      rw [← row,hz,Nat.cast_zero,mul_zero]
  have size := vacuum_sum ok
  simp only [turn] at size
  rw [Finset.sum_congr rfl (fun x _ => formula x),sum_mem] at size
  have weight : P (1,1) = (Fintype.card K : ℂ)⁻¹ := eq_inv_of_mul_eq_one_right size
  exact ⟨K,fun a => (formula a).trans (by rw [weight])⟩

open scoped Classical in
theorem consistent_iff_twisted (P : Ribbon G ℂ) :
    Consistent P ↔ ∃ (K : Subgroup G) (β : G → G → ℂ), AltBichar K β ∧ twisted K β = P := by
  constructor
  · intro ok
    obtain ⟨K,support⟩ := flux_support ok
    exact ⟨K,_,supported_alt K ok support,supported_reconstruction K ok support⟩
  · rintro ⟨K,β,hβ,rfl⟩
    exact twisted_consistent K hβ

noncomputable def bulkCharacter (P : Ribbon G ℂ) (g h : G) : ℂ :=
  ∑ x : G, P (x⁻¹*g*x,x⁻¹*h*x)

omit [Fintype G] [DecidableEq G] in
theorem AltBichar.conjugate {K : Subgroup G} {β : G → G → ℂ} (b : AltBichar K β)
    {x a c : G} (hx : x ∈ K) (ha : a ∈ K) (hc : c ∈ K) :
    β (x⁻¹*a*x) (x⁻¹*c*x) = β a c := by
  have hi := K.inv_mem hx
  have hy := K.mul_mem (K.mul_mem hi hc) hx
  rw [b.mul_left _ (K.mul_mem hi ha) _ hx _ hy,b.mul_left _ hi _ ha _ hy,
    b.inv_left hx hy,mul_right_comm,inv_mul_cancel₀ (b.ne_zero _ hx _ hy),one_mul,
    b.mul_right _ ha _ (K.mul_mem hi hc) _ hx,b.mul_right _ ha _ hi _ hc,
    b.inv_right ha hx,mul_right_comm,inv_mul_cancel₀ (b.ne_zero _ ha _ hx),one_mul]

open scoped Classical in
theorem full_bulk_label {P : Ribbon G ℂ} (ok : Consistent P) (ω : G → G → ℂˣ)
    (character : ∀ a b, Commute a b → bulkCharacter P a b = ↑(ω a b / ω b a)) :
    MatchesLabel ⊤ ω P := by
  obtain ⟨K,β,hβ,rfl⟩ := (consistent_iff_twisted P).mp ok
  have mass := character 1 1 (Commute.refl _)
  simp [bulkCharacter,twisted,K.one_mem,hβ.diag 1 K.one_mem] at mass
  have card : Fintype.card K = Fintype.card G := by
    apply Nat.cast_injective (R := ℂ)
    have hn := card_ne_zero (k := ℂ) K
    exact (mul_right_cancel₀ (inv_ne_zero hn) ((mul_inv_cancel₀ hn).trans mass.symm))
  have top : K = ⊤ := Subgroup.eq_top_of_card_eq K (by
    simpa only [Nat.card_eq_fintype_card] using card)
  subst K
  intro a b comm
  have h := character a b comm
  have inv (x : G) := hβ.conjugate (Subgroup.mem_top x)
    (Subgroup.mem_top a) (Subgroup.mem_top b)
  have eval (γ : G → G → ℂ) (x y : G) :
      twisted ⊤ γ (x,y) = γ x y * (Fintype.card G : ℂ)⁻¹ := by
    rw [← card]
    unfold twisted
    split
    · rfl
    · next hn => exact (hn ⟨Subgroup.mem_top x,Subgroup.mem_top y⟩).elim
  simp only [bulkCharacter,eval,inv,Finset.sum_const,Finset.card_univ,nsmul_eq_mul] at h
  rw [eval,eval,← h]
  have hn : (Fintype.card G : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  field_simp

omit [DecidableEq G] [Fintype G] in
theorem twisted_conjugate {β : G → G → ℂ} (hβ : AltBichar H β)
    {x : G} (hx : x ∈ H) (a c : G) :
    twisted H β (x⁻¹*a*x,x⁻¹*c*x) = twisted H β (a,c) := by
  have mem (g : G) : x⁻¹*g*x ∈ H ↔ g ∈ H :=
    (H.mul_mem_cancel_right hx).trans (H.mul_mem_cancel_left (H.inv_mem hx))
  simp only [twisted,mem]
  split
  · next h => rw [hβ.conjugate hx h.1 h.2]
  · rfl

omit [DecidableEq G] in
theorem induced_character {β : G → G → ℂ} (hβ : AltBichar H β)
    {R : Type*} [Fintype R] (rep : R → G)
    (cosets : Function.Bijective (fun p : R × H => rep p.1 * p.2.val))
    (a b : G) :
    bulkCharacter (twisted H β) a b =
      ∑ i, if (rep i)⁻¹*a*rep i ∈ H ∧ (rep i)⁻¹*b*rep i ∈ H then
        β ((rep i)⁻¹*a*rep i) ((rep i)⁻¹*b*rep i) else 0 := by
  let e := Equiv.ofBijective _ cosets
  unfold bulkCharacter
  rw [← Equiv.sum_comp e,Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro i _
  have fixed (t : H) :
      twisted H β ((e (i,t))⁻¹*a*e (i,t),(e (i,t))⁻¹*b*e (i,t)) =
      twisted H β ((rep i)⁻¹*a*rep i,(rep i)⁻¹*b*rep i) := by
    have val : e (i,t) = rep i * t.val := rfl
    rw [val]
    simpa only [mul_inv_rev,mul_assoc] using twisted_conjugate H hβ t.property
      ((rep i)⁻¹*a*rep i) ((rep i)⁻¹*b*rep i)
  rw [Finset.sum_congr rfl (fun t _ => fixed t),Finset.sum_const,Finset.card_univ,nsmul_eq_mul]
  unfold twisted
  split
  · have := card_ne_zero (k := ℂ) H
    field_simp
  · exact mul_zero _

theorem induced_solution {β : G → G → ℂ} (hβ : AltBichar H β)
    (ω : G → G → ℂˣ)
    (agrees : ∀ x ∈ H, ∀ y ∈ H, Commute x y → β x y = ↑(ω x y / ω y x))
    {R : Type*} [Fintype R] (rep : R → G)
    (cosets : Function.Bijective (fun p : R × H => rep p.1 * p.2.val)) :
    let P := ∑ i : H, fluxChannel H β i
    Consistent P ∧ ∀ a b, Commute a b → bulkCharacter P a b =
      ∑ i, if (rep i)⁻¹*a*rep i ∈ H ∧ (rep i)⁻¹*b*rep i ∈ H then
        ↑(ω ((rep i)⁻¹*a*rep i) ((rep i)⁻¹*b*rep i) /
          ω ((rep i)⁻¹*b*rep i) ((rep i)⁻¹*a*rep i)) else 0 := by
  refine ⟨flux_consistency H hβ,?_⟩
  intro a b comm
  rw [flux_sum,induced_character H hβ rep cosets]
  apply Finset.sum_congr rfl
  intro i _
  split
  · next h =>
    apply agrees _ h.1 _ h.2
    simpa [MulAut.conj_apply] using comm.map (MulAut.conj (rep i)⁻¹)
  · rfl

open scoped Classical in
theorem bulk_solution_iff (χ : G → G → ℂ) :
    (∃ P, Consistent P ∧ ∀ a b, Commute a b → bulkCharacter P a b = χ a b) ↔
      ∃ (K : Subgroup G) (β : G → G → ℂ), AltBichar K β ∧
        ∀ a b, Commute a b → bulkCharacter (twisted K β) a b = χ a b := by
  constructor
  · rintro ⟨P,ok,character⟩
    obtain ⟨K,β,hβ,rfl⟩ := (consistent_iff_twisted P).mp ok
    exact ⟨K,β,hβ,character⟩
  · rintro ⟨K,β,hβ,character⟩
    refine ⟨_,flux_consistency K hβ,?_⟩
    rw [flux_sum]
    exact character

end FluxRank

section Paper

variable [Fintype G]

structure PaperEquations (B : G → G → ℂ) : Prop where
  nonzero : ∀ x y, B x y ≠ 0
  convolution : ∀ x y, (∑ t : G, B x t * B x (t⁻¹ * y)) = Fintype.card G * B x y
  normalized : ∀ x, B 1 x = 1 ∧ B x 1 = 1
  modular : ∀ x y, B x y = B y x⁻¹ ∧ B x y = B x (x * y)

theorem paperEquations_iff (B : G → G → ℂ) :
    PaperEquations B ↔ AltBichar ⊤ B := by
  classical
  have mem (x : G) : x ∈ (⊤ : Subgroup G) := Subgroup.mem_top _
  constructor
  · intro ok
    have n : (Fintype.card G : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
    have right (x y z : G) : B x (y*z) = B x y * B x z := by
      let f (t : G) := B x t / Fintype.card G
      have scale (t : G) : Fintype.card G * f t = B x t := by
        unfold f
        field_simp
      have idem (t : G) : (∑ u, f u * f (u⁻¹*t)) = f t := by
        simp only [f, div_mul_div_comm, ← Finset.sum_div, ok.convolution]
        field_simp
      simpa only [scale] using row_character f idem ((scale 1).trans (ok.normalized x).2) y z
    have turn (x y : G) : B y⁻¹ x = B x y := by
      simpa using (ok.modular y⁻¹ x).1
    refine ⟨?_, fun x _ y _ z _ => right x y z, fun x _ y _ => ok.nonzero x y, ?_⟩
    · intro x _ y _ z _
      rw [← turn (x*y) z, right, turn, turn]
    · intro x _
      simpa [(ok.normalized x).2] using (ok.modular x 1).2.symm
  · intro b
    refine ⟨fun x y => b.ne_zero x (mem x) y (mem y), ?_,
      fun x => ⟨b.one_left (mem x), b.one_right (mem x)⟩, ?_⟩
    · intro x y
      have term (t : G) : B x t * B x (t⁻¹*y) = B x y := by
        rw [← b.mul_right x (mem x) t (mem t) _ (mem _), mul_inv_cancel_left]
      simp [term]
    · intro x y
      constructor
      · rw [b.inv_right (mem y) (mem x)]
        exact eq_inv_of_mul_eq_one_left (b.swap (mem x) (mem y))
      · rw [b.mul_right x (mem x) x (mem x) y (mem y), b.diag x (mem x), one_mul]

end Paper

theorem AltBichar.descend {B : G → G → ℂ} (b : AltBichar ⊤ B) :
    ∃! C : Group.Abelianization G → Group.Abelianization G → ℂ,
      AltBichar ⊤ C ∧ ∀ x y, C (Group.Abelianization.of x) (Group.Abelianization.of y) = B x y := by
  classical
  have mem (x : G) : x ∈ (⊤ : Subgroup G) := Subgroup.mem_top _
  let row (x : G) : G →* ℂˣ :=
    { toFun := fun y => Units.mk0 (B x y) (b.ne_zero x (mem x) y (mem y))
      map_one' := Units.ext (b.one_right (mem x))
      map_mul' := fun y z => Units.ext (b.mul_right x (mem x) y (mem y) z (mem z)) }
  let col (y : G) : G →* ℂˣ :=
    { toFun := fun x => Units.mk0 (B x y) (b.ne_zero x (mem x) y (mem y))
      map_one' := Units.ext (b.one_left (mem y))
      map_mul' := fun x z => Units.ext (b.mul_left x (mem x) z (mem z) y (mem y)) }
  obtain ⟨rep, hr⟩ := Function.surjective_iff_hasRightInverse.mp (Group.Abelianization.surjective_of G)
  let C := fun x y => B (rep x) (rep y)
  have pull (x y : G) : C (Group.Abelianization.of x) (Group.Abelianization.of y) = B x y := by
    let q := Group.Abelianization.of (G := G)
    calc
      _ = (Group.Abelianization.lift (row (rep (q x))) (q (rep (q y))) : ℂ) := rfl
      _ = (Group.Abelianization.lift (row (rep (q x))) (q y) : ℂ) := by rw [show q (rep (q y)) = q y from hr _]
      _ = (Group.Abelianization.lift (col y) (q (rep (q x))) : ℂ) := rfl
      _ = (Group.Abelianization.lift (col y) (q x) : ℂ) := by rw [show q (rep (q x)) = q x from hr _]
      _ = _ := rfl
  refine ⟨C, ⟨?_,pull⟩,?_⟩
  · refine ⟨?_,?_,fun x _ y _ => b.ne_zero _ (mem _) _ (mem _),fun x _ => b.diag _ (mem _)⟩
    · intro a _ c _ d _
      obtain ⟨x,rfl⟩ := Group.Abelianization.surjective_of G a
      obtain ⟨y,rfl⟩ := Group.Abelianization.surjective_of G c
      obtain ⟨z,rfl⟩ := Group.Abelianization.surjective_of G d
      rw [← map_mul, pull, pull, pull, b.mul_left x (mem x) y (mem y) z (mem z)]
    · intro a _ c _ d _
      obtain ⟨x,rfl⟩ := Group.Abelianization.surjective_of G a
      obtain ⟨y,rfl⟩ := Group.Abelianization.surjective_of G c
      obtain ⟨z,rfl⟩ := Group.Abelianization.surjective_of G d
      rw [← map_mul, pull, pull, pull, b.mul_right x (mem x) y (mem y) z (mem z)]
  · rintro D ⟨_,hd⟩
    funext a c
    obtain ⟨x,rfl⟩ := Group.Abelianization.surjective_of G a
    obtain ⟨y,rfl⟩ := Group.Abelianization.surjective_of G c
    rw [hd,pull]

theorem AltBichar.pullback {A : Type*} [Group A] {C : A → A → ℂ} (b : AltBichar ⊤ C)
    (q : G →* A) {B : G → G → ℂ} (eq : ∀ x y, C (q x) (q y) = B x y) :
    AltBichar ⊤ B := by
  have mem (x : A) : x ∈ (⊤ : Subgroup _) := Subgroup.mem_top _
  constructor
  · intro x _ y _ z _
    rw [← eq,← eq,← eq,map_mul,b.mul_left _ (mem _) _ (mem _) _ (mem _)]
  · intro x _ y _ z _
    rw [← eq,← eq,← eq,map_mul,b.mul_right _ (mem _) _ (mem _) _ (mem _)]
  · intro x _ y _
    rw [← eq]
    exact b.ne_zero _ (mem _) _ (mem _)
  · intro x _
    rw [← eq]
    exact b.diag _ (mem _)

theorem paperEquations_iff_descent [Fintype G] (B : G → G → ℂ) :
    PaperEquations B ↔ ∃! C : Group.Abelianization G → Group.Abelianization G → ℂ,
      AltBichar ⊤ C ∧ ∀ x y, C (Group.Abelianization.of x) (Group.Abelianization.of y) = B x y := by
  rw [paperEquations_iff]
  constructor
  · exact AltBichar.descend
  · rintro ⟨C,⟨b,eq⟩,_⟩
    exact b.pullback Group.Abelianization.of eq

theorem paperEquations_on_subgroup (H : Subgroup G) [Fintype H] (β : G → G → ℂ) :
    PaperEquations (fun x y : H => β x y) ↔ AltBichar H β := by
  rw [paperEquations_iff]
  have mem (x : H) : x ∈ (⊤ : Subgroup H) := Subgroup.mem_top _
  constructor
  · intro b
    exact ⟨fun x hx y hy z hz => b.mul_left ⟨x,hx⟩ (mem _) ⟨y,hy⟩ (mem _) ⟨z,hz⟩ (mem _),
      fun x hx y hy z hz => b.mul_right ⟨x,hx⟩ (mem _) ⟨y,hy⟩ (mem _) ⟨z,hz⟩ (mem _),
      fun x hx y hy => b.ne_zero ⟨x,hx⟩ (mem _) ⟨y,hy⟩ (mem _),
      fun x hx => b.diag ⟨x,hx⟩ (mem _)⟩
  · intro b
    exact ⟨fun x _ y _ z _ => b.mul_left x x.property y y.property z z.property,
      fun x _ y _ z _ => b.mul_right x x.property y y.property z z.property,
      fun x _ y _ => b.ne_zero x x.property y y.property,
      fun x _ => b.diag x x.property⟩

open scoped Classical in
theorem consistent_iff_paper_on_support [Fintype G] [DecidableEq G] (P : Ribbon G ℂ) :
    Consistent P ↔ ∃ (H : Subgroup G) (β : G → G → ℂ),
      PaperEquations (fun x y : H => β x y) ∧ twisted H β = P := by
  simp only [paperEquations_on_subgroup, consistent_iff_twisted]

theorem label_iff_abelianization [Fintype G] [DecidableEq G]
    (H : Subgroup G) [DecidablePred (· ∈ H)] [Fintype H]
    (ω : G → G → ℂˣ) (normalized : ∀ a ∈ H, ω a 1 = ω 1 a) :
    (∃ P, Consistent P ∧ MatchesLabel H ω P) ↔
      ∃ C : Group.Abelianization H → Group.Abelianization H → ℂ, AltBichar ⊤ C ∧
        ∀ x y : H, Commute x.val y.val →
          C (Group.Abelianization.of x) (Group.Abelianization.of y) = ↑(ω x y / ω y x) := by
  rw [label_extension_iff H ω normalized]
  constructor
  · rintro ⟨β,b,matchω⟩
    obtain ⟨C,⟨hc,pull⟩,_⟩ := (paperEquations_iff_descent _).mp
      ((paperEquations_on_subgroup H β).mpr b)
    exact ⟨C,hc,fun x y comm =>
      (pull x y).trans (matchω x x.property y y.property comm)⟩
  · rintro ⟨C,b,matchω⟩
    let q := fun x : H => Group.Abelianization.of x
    let β := fun x y : G => if h : x ∈ H ∧ y ∈ H then C (q ⟨x,h.1⟩) (q ⟨y,h.2⟩) else 0
    have pull (x y : H) : β x y = C (q x) (q y) := by simp [β,x.property,y.property]
    refine ⟨β, (paperEquations_on_subgroup H β).mp ?_, ?_⟩
    · rw [paperEquations_iff]
      exact b.pullback Group.Abelianization.of (fun x y => (pull x y).symm)
    · intro x hx y hy comm
      exact (pull ⟨x,hx⟩ ⟨y,hy⟩).trans (matchω ⟨x,hx⟩ ⟨y,hy⟩ comm)

private theorem diagonal_unitary {I : Type*} [Fintype I] [DecidableEq I]
    (d : I → ℂ) (norm : ∀ i, ‖d i‖ = 1) : Matrix.diagonal d ∈ Matrix.unitaryGroup I ℂ := by
  rw [Matrix.mem_unitaryGroup_iff,Matrix.star_eq_conjTranspose]
  ext i j
  rw [Matrix.diagonal_mul,Matrix.conjTranspose_apply,Matrix.diagonal_apply,Matrix.one_apply]
  by_cases h : i = j
  · subst j
    simp [RCLike.star_def,RCLike.mul_conj,norm]
  · simp [Ne.symm h,h]

theorem twisted_regular_unitary [Fintype G] [DecidableEq G]
    (H : Subgroup G) [DecidablePred (· ∈ H)] [Fintype H]
    {β : G → G → ℂ} (b : AltBichar H β) :
    ∃ U : Matrix.unitaryGroup (G × G) ℂ, U.val * regularMatrix (boundary H) =
      regularMatrix (twisted H β) * U.val := by
  classical
  let q := fun x : G => (↑(x⁻¹) : G ⧸ H)
  let r := fun x : G => (q x).out
  have hmem (x : G) : x * r x ∈ H := by
    have e : (↑(x⁻¹) : G ⧸ H) = ↑(r x) := (QuotientGroup.out_eq' (q x)).symm
    simpa using QuotientGroup.eq.mp e
  let d := fun p : G × G => if p.1 ∈ H then β p.1 (p.2 * r p.2) else 1
  have norm (p : G × G) : ‖d p‖ = 1 := by
    unfold d
    split
    · next h =>
      let φ : H →* ℂ := ⟨⟨fun y => β p.1 y.val,b.one_right h⟩,
        fun x y => b.mul_right p.1 h x x.property y y.property⟩
      exact (φ.isOfFinOrder (isOfFinOrder_of_finite (⟨_,hmem p.2⟩ : H))).norm_eq_one
    · exact norm_one
  refine ⟨⟨Matrix.diagonal d,diagonal_unitary d norm⟩,?_⟩
  · change Matrix.diagonal d * _ = _ * Matrix.diagonal d
    ext ⟨g,x⟩ ⟨k,y⟩
    rw [Matrix.diagonal_mul,Matrix.mul_diagonal]
    by_cases e : g = k
    · subst k
      by_cases h : g ∈ H ∧ x * y⁻¹ ∈ H
      · have eq : q x = q y := QuotientGroup.eq.mpr (by simpa using h.2)
        have hr : r x = r y := congrArg Quotient.out eq
        have prod := b.mul_right g h.1 _ h.2 _ (hmem y)
        rw [mul_assoc,inv_mul_cancel_left] at prod
        simp only [regularMatrix, twisted, boundary, d, h, and_self, ↓reduceIte, hr, prod]
        ring
      · simp [regularMatrix, twisted, boundary, h]
    · simp [regularMatrix,e]

theorem toric_paper_unique : ∃! B : ToricGroup → ToricGroup → ℂ, PaperEquations B := by
  refine ⟨fun _ _ => 1, (paperEquations_iff _).mpr ?_, ?_⟩
  · constructor <;> intros <;> simp
  · intro B h
    have b := (paperEquations_iff B).mp h
    let m : ToricGroup := Multiplicative.ofAdd 1
    have casesG : ∀ g : ToricGroup, g = 1 ∨ g = m := by decide
    funext x y
    rcases casesG x with rfl | rfl
    · exact (h.normalized y).1
    rcases casesG y with rfl | rfl
    · exact (h.normalized m).2
    · exact b.diag m (Subgroup.mem_top _)

theorem toric_no_subgroup_injection :
    ¬ ∃ f : Subgroup ToricGroup → (ToricGroup → ToricGroup → ℂ),
      Function.Injective f ∧ ∀ H, PaperEquations (f H) := by
  rintro ⟨f,inj,ok⟩
  have eq : (⊥ : Subgroup ToricGroup) = ⊤ :=
    inj (toric_paper_unique.unique (ok ⊥) (ok ⊤))
  have h : Multiplicative.ofAdd (1 : ZMod 2) ∈ (⊥ : Subgroup ToricGroup) :=
    eq.symm ▸ Subgroup.mem_top _
  exact (by decide : Multiplicative.ofAdd (1 : ZMod 2) ≠ (1 : ToricGroup))
    (Subgroup.mem_bot.mp h)

namespace Loop

def source (x t : G) : G := t⁻¹ * x * t

theorem source_mul (x t u : G) : source x (t*u) = source (source x t) u := by
  simp [source,mul_assoc]

theorem source_fixed {x t : G} : source x t = x ↔ Commute x t := by
  change t⁻¹ * x * t = x ↔ x * t = t * x
  rw [mul_assoc, inv_mul_eq_iff_eq_mul]

def compose [Fintype G] (P Q : Ribbon G ℂ) : Ribbon G ℂ :=
  fun p => ∑ t : G, P (p.1,t) * Q (source p.1 t,t⁻¹*p.2)

theorem compose_assoc [Fintype G] (P Q R : Ribbon G ℂ) :
    compose (compose P Q) R = compose P (compose Q R) := by
  funext ⟨x,h⟩
  simp only [compose, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro t _
  symm
  apply Fintype.sum_equiv (Equiv.mulLeft t)
  intro u
  simp [source_mul,mul_assoc]

theorem endpoint_support (r p q z : G) (hz : Commute r z) :
    source (p*r*p⁻¹) (p*z*q⁻¹) = q*r*q⁻¹ := by
  rw [source_mul, source_mul]
  have e : source (p*r*p⁻¹) p = r := by simp [source,mul_assoc]
  rw [e,source_fixed.mpr hz]
  simp [source]

theorem fixed_flux_product_zero [Fintype G] {x y : G} (ne : x ≠ y)
    (P Q : Ribbon G ℂ) (hp : ∀ a t, a ≠ x → P (a,t) = 0)
    (hq : ∀ a t, a ≠ y → Q (a,t) = 0) : mul P Q = 0 := by
  funext ⟨a,h⟩
  change (∑ t : G, P (a,t) * Q (a,t⁻¹*h)) = 0
  apply Finset.sum_eq_zero
  intro t _
  by_cases e : a = x
  · subst a
    rw [hq _ _ ne, mul_zero]
  · rw [hp _ _ e, zero_mul]

noncomputable def transition [DecidableEq G] (x y : G) : Ribbon G ℂ :=
  fun p => if p.1 = x ∧ source x p.2 = y then 1 else 0

theorem transition_return [Fintype G] [DecidableEq G] {x y : G}
    (ne : x ≠ y) (t : G) (ht : source x t = y) :
    mul (transition x y) (transition y x) = 0 ∧
    compose (transition x y) (transition y x) (x,1) ≠ 0 := by
  refine ⟨fixed_flux_product_zero ne _ _ (by intros; simp_all [transition])
    (by intros; simp_all [transition]),?_⟩
  let paths := Finset.univ.filter (fun u => source x u = y)
  have count : compose (transition x y) (transition y x) (x,1) = ↑paths.card := by
    have term (u : G) :
        transition x y (x,u) * transition y x (source x u,u⁻¹*1) =
          if source x u = y then 1 else 0 := by
      by_cases e : source x u = y
      · have back : source y u⁻¹ = x := by
          rw [← e,← source_mul,mul_inv_cancel]
          simp [source]
        simp [transition,e,back]
      · simp [transition,e]
    simp only [compose,term]
    rw [← Finset.sum_filter,Finset.sum_const,nsmul_eq_mul,mul_one]
  rw [count]
  exact Nat.cast_ne_zero.mpr (Finset.card_ne_zero.mpr ⟨t,Finset.mem_filter.mpr ⟨Finset.mem_univ _,ht⟩⟩)

def Transport (B : G → G → ℂˣ) : Prop :=
  ∀ x t u, B x (t*u) = B x t * B (source x t) u

noncomputable def phase (ω : G → G → ℂˣ) (x t : G) : ℂˣ :=
  ω x t / ω t (source x t)

theorem phase_commute (ω : G → G → ℂˣ) {x t : G} (h : Commute x t) :
    phase ω x t = ω x t / ω t x := by rw [phase,source_fixed.mpr h]

private theorem transport_add {A : Type*} [AddCommGroup A] (f : G → G → A)
    (c : ∀ a b d, f a b + f (a*b) d = f b d + f a (b*d)) (x t u : G) :
    f x (t*u) - f (t*u) (source x (t*u)) =
      (f x t - f t (source x t)) + (f (source x t) u - f u (source (source x t) u)) := by
  have move (a b : G) : b * source a b = a * b := by simp [source,mul_assoc]
  rw [source_mul]
  have h := c t (source x t) u
  rw [move] at h
  have k := c t u (source (source x t) u)
  rw [move] at k
  linear_combination (norm := abel) -(c x t u) + h - k

theorem phase_transport (ω : G → G → ℂˣ)
    (c : ∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d)) : Transport (phase ω) := by
  intro x t u
  exact transport_add (A := Additive ℂˣ) (fun a b => Additive.ofMul (ω a b))
    (fun a b d => congrArg Additive.ofMul (c a b d)) x t u

noncomputable def average [Fintype G] (B : G → G → ℂˣ) : Ribbon G ℂ :=
  fun p => (B p.1 p.2 : ℂ) / Fintype.card G

noncomputable def creating [Fintype G] (B : G → G → ℂˣ) : Ribbon G ℂ :=
  fun p => average B (p.2,p.1⁻¹)

theorem creating_turn [Fintype G] (B : G → G → ℂˣ) :
    S (creating B) = average B := by
  funext ⟨x,t⟩
  simp [S,creating]

theorem creating_idempotent_iff [Fintype G] {B : G → G → ℂˣ} (one : ∀ t, B 1 t = 1) :
    mul (creating B) (creating B) = creating B ↔ ∀ t x y, B (x*y) t = B x t * B y t := by
  classical
  have n : (Fintype.card G : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  constructor
  · intro h t x y
    let f (u : G) := creating B (t⁻¹,u)
    have scale (u : G) : Fintype.card G * f u = (B u t : ℂ) := by
      simp only [f,creating,average,inv_inv]
      field_simp
    have unit : Fintype.card G * f 1 = 1 := by rw [scale,one,Units.val_one]
    apply Units.ext
    simpa only [scale,Units.val_mul] using
      row_character f (fun u => congrFun h (t⁻¹,u)) unit x y
  · intro prod
    funext ⟨t,x⟩
    have term (u : G) : B u t⁻¹ * B (u⁻¹*x) t⁻¹ = B x t⁻¹ := by
      rw [← prod,mul_inv_cancel_left]
    simp only [mul,creating,average,div_mul_div_comm,← Units.val_mul,term,Finset.sum_const,
      Finset.card_univ,nsmul_eq_mul]
    field_simp

theorem average_idempotent [Fintype G] {B : G → G → ℂˣ} (ok : Transport B) :
    compose (average B) (average B) = average B := by
  funext ⟨x,h⟩
  have term (t : G) : B x t * B (source x t) (t⁻¹*h) = B x h := by
    rw [← ok, mul_inv_cancel_left]
  simp only [compose,average,div_mul_div_comm,← Units.val_mul,term,Finset.sum_const,
    Finset.card_univ,nsmul_eq_mul]
  have n : (Fintype.card G : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  field_simp

theorem Transport.identity {B : G → G → ℂˣ} (ok : Transport B) (x : G) : B x 1 = 1 := by
  have h := ok x 1 1
  rw [one_mul,show source x 1 = x by simp [source]] at h
  exact mul_left_cancel (a := B x 1) (by rw [← h,mul_one])

noncomputable def adjoint (P : Ribbon G ℂ) : Ribbon G ℂ :=
  fun p => star (P (source p.1 p.2,p.2⁻¹))

theorem average_self_adjoint [Fintype G] {B : G → G → ℂˣ} (ok : Transport B)
    (unit : ∀ x t, ‖(B x t : ℂ)‖ = 1) : adjoint (average B) = average B := by
  funext ⟨x,t⟩
  have h := ok x t t⁻¹
  rw [mul_inv_cancel,ok.identity] at h
  have rev : (B (source x t) t⁻¹ : ℂ) = star (B x t : ℂ) := by
    apply mul_left_cancel₀ (Units.ne_zero (B x t))
    rw [← Units.val_mul,← h, RCLike.star_def,RCLike.mul_conj,unit]
    simp
  simp [adjoint,average,rev]

theorem phase_shear (ω : G → G → ℂˣ) (ok : Transport (phase ω)) (x t : G) :
    phase ω x t = phase ω x (x*t) := by
  rw [ok x x t,phase_commute ω (Commute.refl x),div_self',one_mul,
    source_fixed.mpr (Commute.refl x)]

theorem phase_turn (ω : G → G → ℂˣ) (ok : Transport (phase ω))
    {x t : G} (h : Commute x t) : phase ω x t = phase ω t x⁻¹ := by
  have one := ok.identity t
  have e := ok t x x⁻¹
  rw [mul_inv_cancel,one,source_fixed.mpr h.symm,phase_commute ω h.symm] at e
  apply mul_left_cancel (a := ω t x / ω x t)
  rw [← e,phase_commute ω h,div_mul_div_cancel,div_self']

theorem phase_vacuum [Fintype G] [DecidableEq G] (ω : G → G → ℂˣ)
    (norm : ∀ x, ω 1 x = ω x 1) :
    compose (average (phase ω)) vacuum = vacuum := by
  funext ⟨x,t⟩
  by_cases e : x = 1
  · subst x
    simp [compose,average,phase,vacuum,source,norm]
  · have ne (u : G) : source x u ≠ 1 := by
      intro h
      apply e
      have k := congrArg (fun z => source z u⁻¹) h
      simpa [← source_mul,show source (1 : G) u⁻¹ = 1 by simp [source],
        show source x 1 = x by simp [source]] using k
    simp [compose,vacuum,e,ne]

theorem cocycle_projection [Fintype G] [DecidableEq G] (ω : G → G → ℂˣ)
    (c : ∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d))
    (norm : ∀ x, ω 1 x = ω x 1) (unit : ∀ x t, ‖(ω x t : ℂ)‖ = 1) :
    let P := average (phase ω)
    compose P P = P ∧ adjoint P = P ∧ compose P vacuum = vacuum ∧ T P = P ∧
    ∀ x t, Commute x t → S P (x,t) = P (x,t) := by
  have ok := phase_transport ω c
  refine ⟨average_idempotent ok,average_self_adjoint ok ?_,phase_vacuum ω norm,?_,?_⟩
  · intro x t
    simp [phase,Units.val_div_eq_div_val,unit]
  · funext ⟨x,t⟩
    have e := phase_shear ω ok x (x⁻¹*t)
    rw [mul_inv_cancel_left] at e
    simp only [T,average,e]
  · intro x t h
    have e := phase_turn ω ok h.symm.inv_left
    rw [inv_inv] at e
    simp only [S,average,e]

def Rephasing (B C : G → G → ℂˣ) : Prop :=
  ∃ d : G → ℂˣ, (∀ x, ‖(d x : ℂ)‖ = 1) ∧
    ∀ x t, B x t * d (source x t) = d x * C x t

theorem rephasing_iff {B C : G → G → ℂˣ} (b : Transport B) (c : Transport C)
    (ub : ∀ x t, ‖(B x t : ℂ)‖ = 1) (uc : ∀ x t, ‖(C x t : ℂ)‖ = 1) :
    Rephasing B C ↔ ∀ x t, Commute x t → B x t = C x t := by
  constructor
  · rintro ⟨d,_,eq⟩ x t h
    have k := eq x t
    rw [source_fixed.mpr h,mul_comm (d x)] at k
    exact mul_right_cancel k
  · intro agree
    choose r hr using (ConjClasses.exists_rep (α := G))
    have existsPath (x : G) : ∃ t, source x t = r (ConjClasses.mk x) := by
      obtain ⟨t,ht⟩ := isConj_iff.mp
        (ConjClasses.mk_eq_mk_iff_isConj.mp (hr (ConjClasses.mk x)).symm)
      exact ⟨t⁻¹,by simpa [source] using ht⟩
    choose k hk using existsPath
    let ratio := fun x t => B x t / C x t
    have law : Transport ratio := by
      intro x t u
      simp only [ratio,b x t u,c x t u,div_mul_div_comm]
    have constant (x t u : G) (same : source x t = source x u) : ratio x t = ratio x u := by
      have fixed : source x (t*u⁻¹) = x := by
        rw [source_mul,same,← source_mul,mul_inv_cancel]
        simp [source]
      have eq := law x (t*u⁻¹) u
      rw [mul_assoc,inv_mul_cancel,mul_one,fixed] at eq
      rw [eq,show ratio x (t*u⁻¹) = 1 from div_eq_one.mpr (agree _ _ (source_fixed.mp fixed)),one_mul]
    refine ⟨fun x => ratio x (k x),?_,?_⟩
    · intro x
      simp [ratio,Units.val_div_eq_div_val,ub,uc]
    · intro x t
      have same : ConjClasses.mk x = ConjClasses.mk (source x t) :=
        ConjClasses.mk_eq_mk_iff_isConj.mpr (isConj_iff.mpr ⟨t⁻¹,by simp [source]⟩)
      have eq := constant x (t*k (source x t)) (k x) (by rw [source_mul,hk,hk,← same])
      rw [law] at eq
      change B x t * ratio (source x t) (k (source x t)) = ratio x (k x) * C x t
      rw [← eq,mul_right_comm,show ratio x t * C x t = B x t from div_mul_cancel _ _]

theorem phase_rephasing_iff {ω ν : G → G → ℂˣ}
    (cω : ∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d))
    (cν : ∀ a b d, ν a b * ν (a*b) d = ν b d * ν a (b*d))
    (uω : ∀ x t, ‖(ω x t : ℂ)‖ = 1) (uν : ∀ x t, ‖(ν x t : ℂ)‖ = 1) :
    Rephasing (phase ω) (phase ν) ↔
      ∀ x t, Commute x t → ω x t / ω t x = ν x t / ν t x := by
  rw [rephasing_iff (phase_transport ω cω) (phase_transport ν cν)
    (fun x t => by simp [phase,Units.val_div_eq_div_val,uω])
    (fun x t => by simp [phase,Units.val_div_eq_div_val,uν])]
  constructor <;> intro h x t comm <;>
    simpa only [phase_commute ω comm,phase_commute ν comm] using h x t comm

theorem phase_coboundary (ω : G → G → ℂˣ)
    (d : G → ℂˣ) (unit : ∀ x, ‖(d x : ℂ)‖ = 1) :
    Rephasing (phase (fun x t => ω x t * (d x * d t / d (x*t)))) (phase ω) := by
  refine ⟨d,unit,?_⟩
  intro x t
  have move : t * source x t = x*t := by simp [source,mul_assoc]
  simp only [phase,move]
  simp only [div_eq_mul_inv,mul_inv_rev,inv_inv]
  simp [mul_comm,mul_left_comm,mul_assoc]

noncomputable def blockMatrix {I : Type*} [Fintype G] [DecidableEq G] (r : G) (rep : I → G)
    (weight : I → I → G → ℂ) (B : G → G → ℂˣ) : Matrix I I ℂ :=
  fun i j => ∑ z : G, if r*z = z*r then
    weight i j z * (B (rep i*r*(rep i)⁻¹) (rep i*z*(rep j)⁻¹) : ℂ) else 0

theorem Rephasing.block_unitary [Fintype G] [DecidableEq G]
    {B C : G → G → ℂˣ} (e : Rephasing B C)
    {I : Type*} [Fintype I] [DecidableEq I] (r : G) (rep : I → G) :
    ∃ U : Matrix.unitaryGroup I ℂ, ∀ weight : I → I → G → ℂ,
      U.val * blockMatrix r rep weight C = blockMatrix r rep weight B * U.val := by
  obtain ⟨d,unit,eq⟩ := e
  let D := fun i => (d (rep i*r*(rep i)⁻¹) : ℂ)
  have norm (i : I) : ‖D i‖ = 1 := unit _
  refine ⟨⟨Matrix.diagonal D,diagonal_unitary D norm⟩,?_⟩
  · intro w
    change Matrix.diagonal D * _ = _ * Matrix.diagonal D
    ext i j
    rw [Matrix.diagonal_mul,Matrix.mul_diagonal]
    simp only [blockMatrix,Finset.mul_sum,Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro z _
    split
    · next hz =>
      have h := eq (rep i*r*(rep i)⁻¹) (rep i*z*(rep j)⁻¹)
      rw [endpoint_support r (rep i) (rep j) z hz] at h
      have hc := congrArg Units.val h
      simp only [Units.val_mul] at hc
      unfold D
      rw [mul_left_comm, mul_assoc (w i j z),hc]
    · rw [mul_zero,zero_mul]

theorem transport_obstruction {B : G → G → ℂˣ} (ok : Transport B)
    (turn : ∀ x t, B x t = B t x⁻¹) (shear : ∀ x t, B x t = B x (x*t))
    (x t : G) : B (source x t) x = 1 := by
  have flip (a b : G) : B a b = B a⁻¹ b⁻¹ := (turn a b).trans (turn b a⁻¹)
  have eq : B x (t*x) = B x t := by
    rw [flip x (t*x),mul_inv_rev,← shear,← flip]
  exact mul_left_cancel (a := B x t) (by rw [← ok,eq,mul_one])

section Torus

variable [Fintype G] [DecidableEq G]

noncomputable def ground (P : Ribbon G ℂ) : Ribbon G ℂ :=
  fun p => if p.1*p.2 = p.2*p.1 then bulkCharacter P p.1 p.2 / Fintype.card G else 0

theorem ground_conjugate (P : Ribbon G ℂ) (x t u : G) :
    ground P (source x u,source t u) = ground P (x,t) := by
  have eq : source x u * source t u = source t u * source x u ↔ x*t = t*x := by
    simp [source,mul_assoc]
    simp [← mul_assoc]
  have e : bulkCharacter P (source x u) (source t u) = bulkCharacter P x t := by
    unfold bulkCharacter
    apply Fintype.sum_equiv (Equiv.mulLeft u)
    intro a
    simp [source,mul_assoc]
  simp only [ground,eq,e]

theorem ground_idempotent (P : Ribbon G ℂ) : ground (ground P) = ground P := by
  funext ⟨x,t⟩
  have e : bulkCharacter (ground P) x t = Fintype.card G * ground P (x,t) := by
    change (∑ u, ground P (source x u, source t u)) = _
    simp [ground_conjugate]
  change (if x*t = t*x then bulkCharacter (ground P) x t / Fintype.card G else 0) = _
  rw [e]
  split
  · have n : (Fintype.card G : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
    field_simp
  · next h => simp [ground,h]

theorem ground_turn (P : Ribbon G ℂ) : ground (S P) = S (ground P) := by
  funext ⟨x,t⟩
  have eq : t⁻¹*x = x*t⁻¹ ↔ x*t = t*x := by
    constructor
    · intro h
      simpa using (show Commute t⁻¹ x from h).symm.inv_right.eq
    · intro h
      exact (show Commute x t from h).symm.inv_left
  simp [ground,S,bulkCharacter,eq,mul_assoc]

omit [Fintype G] [DecidableEq G] in
theorem transport_conjugate {B : G → G → ℂˣ} (b : Transport B) {x t : G}
    (h : Commute x t) (u : G) : B (source x u) (source t u) = B x t := by
  have eq : u * source t u = t * u := by simp [source,mul_assoc]
  have f := congrArg (B x) eq
  rw [b x u, b x t, source_fixed.mpr h, mul_comm (B x t)] at f
  exact mul_left_cancel f

theorem ground_average {B : G → G → ℂˣ} (b : Transport B) (x t : G) :
    ground (average B) (x,t) = if x*t = t*x then average B (x,t) else 0 := by
  by_cases h : x*t = t*x
  · have e : bulkCharacter (average B) x t = Fintype.card G * average B (x,t) := by
      change (∑ u, average B (source x u, source t u)) = _
      simp [average,transport_conjugate b (show Commute x t from h)]
    simp only [ground,h,↓reduceIte,e]
    have n : (Fintype.card G : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
    field_simp
  · simp [ground,h]

theorem ground_phase_turn (ω : G → G → ℂˣ) (b : Transport (phase ω)) :
    S (ground (average (phase ω))) = ground (average (phase ω)) := by
  funext ⟨x,t⟩
  change ground _ (t⁻¹,x) = _
  rw [ground_average b,ground_average b]
  by_cases h : x*t = t*x
  · have k := (show Commute x t from h).symm.inv_left
    have e := phase_turn ω b k
    rw [inv_inv] at e
    simp [average,h,k.eq,e]
  · have k : t⁻¹*x ≠ x*t⁻¹ := by
      intro e
      apply h
      simpa using (show Commute t⁻¹ x from e).symm.inv_right.eq
    simp [k,h]

omit [DecidableEq G] in
theorem full_turn_iff (B : G → G → ℂˣ) :
    S (average B) = average B ↔ ∀ x t, B x t = B t x⁻¹ := by
  have n : (Fintype.card G : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  constructor
  · intro e x t
    have eq := congrFun e (t,x⁻¹)
    simp only [S,average,inv_inv] at eq
    exact Units.ext ((div_left_inj₀ n).mp eq)
  · intro h
    funext ⟨x,t⟩
    have e := h t⁻¹ x
    rw [inv_inv] at e
    simp [S,average,e]

theorem ground_eq_iff_rephasing {B C : G → G → ℂˣ} (b : Transport B) (c : Transport C)
    (ub : ∀ x t, ‖(B x t : ℂ)‖ = 1) (uc : ∀ x t, ‖(C x t : ℂ)‖ = 1) :
    ground (average B) = ground (average C) ↔ Rephasing B C := by
  rw [rephasing_iff b c ub uc]
  constructor
  · intro eq x t h
    have e := congrFun eq (x,t)
    rw [ground_average b,ground_average c,ite_eq_left h.eq,ite_eq_left h.eq] at e
    have n : (Fintype.card G : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
    exact Units.ext ((div_left_inj₀ n).mp e)
  · intro eq
    funext ⟨x,t⟩
    rw [ground_average b,ground_average c]
    split
    · next h => simp [average,eq x t h]
    · rfl

omit [DecidableEq G] in
theorem average_norm {B : G → G → ℂˣ} (u : ∀ x t, ‖(B x t : ℂ)‖ = 1) :
    ‖torusState (average B)‖ = 1 := by
  apply (sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp
  rw [EuclideanSpace.norm_sq_eq]
  have n : (Fintype.card G : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  simp [torusState,average,u,Fintype.card_prod]
  field_simp

omit [DecidableEq G] in
theorem creating_overlap_iff {B : G → G → ℂˣ} (u : ∀ x t, ‖(B x t : ℂ)‖ = 1) :
    inner ℂ (torusState (creating B)) (torusState (average B)) = 1 ↔
      S (average B) = average B := by
  have unit : ‖torusState (creating B)‖ = 1 :=
    average_norm (B := fun x t => B t x⁻¹) (fun x t => u t x⁻¹)
  rw [inner_eq_one_iff_of_norm_eq_one unit (average_norm u)]
  constructor
  · intro h
    have e : creating B = average B := congrArg WithLp.ofLp h
    exact (congrArg S e.symm).trans (creating_turn B)
  · intro h
    apply congrArg torusState
    funext ⟨x,t⟩
    simpa [S,creating] using (congrFun h (t,x⁻¹)).symm

end Torus

theorem mean_projector {I : Type*} [Fintype I] [Fintype G] (W : G → Matrix I I ℂ)
    (prod : ∀ t u, W t * W u = W (t*u)) (adj : ∀ t, star (W t) = W t⁻¹) :
    let A := (Fintype.card G : ℂ)⁻¹ • ∑ t, W t
    A * A = A ∧ star A = A := by
  have shift (t : G) : ∑ u, W t * W u = ∑ u, W u := by
    simp only [prod]
    exact Equiv.sum_comp (Equiv.mulLeft t) W
  have total : (∑ t, W t) * (∑ u, W u) = (Fintype.card G : ℂ) • (∑ t, W t) := by
    rw [Finset.sum_mul]
    simp only [Finset.mul_sum,shift,Finset.sum_const,Finset.card_univ,Nat.cast_smul_eq_nsmul]
  dsimp only
  constructor
  · rw [smul_mul_assoc,mul_smul_comm,total,smul_smul,smul_smul,mul_assoc,inv_mul_cancel₀
      (Nat.cast_ne_zero.mpr Fintype.card_ne_zero : (Fintype.card G : ℂ) ≠ 0),mul_one]
  · simp only [star_smul,star_inv₀,star_natCast,star_sum,
      adj]
    exact congrArg ((Fintype.card G : ℂ)⁻¹ • ·) (Equiv.sum_comp (Equiv.inv G) W)

namespace EdgePair

variable (H : Subgroup G) [DecidableEq G] [Fintype G] [Fintype H]

abbrev Site := H × H × G

variable (ω : H → H → ℂˣ)

def move (k : H) (p : Site H) : Site H := (k*p.1,k*p.2.1,k.val*p.2.2)

noncomputable def weight (k : H) (p : Site H) : ℂˣ := ω k p.1 / ω k p.2.1

noncomputable def vertex (k : H) : Matrix (Site H) (Site H) ℂ :=
  fun q p => if q = move H k p then (weight H ω k p : ℂ) else 0

noncomputable def endpoint (x : H) (g : G) : Matrix (Site H) (Site H) ℂ :=
  fun q p => if p.2.2 = g then
    if q = (x*p.1,p.2) then (ω x p.1 : ℂ) else 0 else 0

noncomputable def projector : Matrix (Site H) (Site H) ℂ :=
  (Fintype.card H : ℂ)⁻¹ • ∑ k, vertex H ω k

variable (c : ∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d))

include c in
omit [DecidableEq G] [Fintype H] [Fintype G] in
theorem weight_mul (k l : H) (p : Site H) :
    weight H ω k (move H l p) * weight H ω l p = weight H ω (k*l) p := by
  simp only [weight,move,div_mul_div_comm]
  rw [mul_comm (ω k _),mul_comm (ω k (l*p.2.1)),← c,← c,mul_div_mul_left_eq_div]

include c in
theorem vertex_mul (k l : H) :
    vertex H ω k * vertex H ω l = vertex H ω (k*l) := by
  ext q p
  have m : move H k (move H l p) = move H (k*l) p := by simp [move,mul_assoc]
  simp only [Matrix.mul_apply,vertex,mul_ite,mul_zero,Finset.sum_ite_eq',Finset.mem_univ,
    ite_true,m,ite_mul,zero_mul,← Units.val_mul,weight_mul H ω c]

include c in
omit [Fintype G] [Fintype H] in
theorem vertex_star (u : ∀ a b, ‖(ω a b : ℂ)‖ = 1) (k : H) :
    star (vertex H ω k) = vertex H ω k⁻¹ := by
  ext q p
  have e : p = move H k q ↔ q = move H k⁻¹ p := by
    constructor <;> rintro rfl <;> simp [move]
  rw [Matrix.star_eq_conjTranspose,Matrix.conjTranspose_apply]
  simp only [vertex,e]
  split
  · next h =>
    subst q
    have w := weight_mul H ω c k k⁻¹ p
    have id (x : H) : ω 1 x = ω 1 1 := by
      have h := c 1 1 x
      simp only [one_mul] at h
      exact (mul_right_cancel h).symm
    rw [mul_inv_cancel,show weight H ω 1 p = 1 by simp [weight,id p.1,id p.2.1]] at w
    apply mul_left_cancel₀ (Units.ne_zero (weight H ω k (move H k⁻¹ p)))
    rw [← Units.val_mul (weight H ω k _) (weight H ω k⁻¹ p),w,RCLike.star_def,RCLike.mul_conj]
    simp [weight,Units.val_div_eq_div_val,u]
  · simp

include c in
theorem projector_laws (u : ∀ a b, ‖(ω a b : ℂ)‖ = 1) :
    projector H ω * projector H ω = projector H ω ∧ star (projector H ω) = projector H ω :=
  mean_projector _ (vertex_mul H ω c) (vertex_star H ω c u)

include c in
theorem endpoint_mul (x y : H) (g h : G) :
    endpoint H ω x g * endpoint H ω y h =
      if g = h then (ω x y : ℂ) • endpoint H ω (x*y) h else 0 := by
  ext q p
  by_cases gh : g = h
  · subst g
    rw [ite_eq_left rfl,Matrix.smul_apply,smul_eq_mul]
    by_cases ph : p.2.2 = h
    · subst h
      simp only [Matrix.mul_apply,endpoint,ite_true,mul_ite,mul_zero,Finset.sum_ite_eq',
        Finset.mem_univ,mul_assoc,ite_mul,zero_mul,← Units.val_mul,mul_comm (ω x (y*p.1)),← c]
    · simp [Matrix.mul_apply,endpoint,ph]
  · rw [ite_eq_right gh]
    by_cases ph : p.2.2 = h
    · subst h
      simp only [Matrix.mul_apply,endpoint,ite_true,mul_ite,mul_zero,Finset.sum_ite_eq',
        Finset.mem_univ,ite_eq_right (Ne.symm gh),zero_mul,Matrix.zero_apply]
    · simp [Matrix.mul_apply,endpoint,ph]

include c in
theorem endpoint_vertex (x k : H) (g : G) :
    endpoint H ω x g * vertex H ω k =
      (phase ω x k : ℂ) • (vertex H ω k * endpoint H ω (source x k) (k.val⁻¹*g)) := by
  ext q p
  have m : k * source x k = x*k := by simp [source,mul_assoc]
  have w : ω x (k*p.1) * weight H ω k p =
      phase ω x k * (weight H ω k (source x k*p.1,p.2) * ω (source x k) p.1) := by
    simp only [weight,phase,← mul_div_assoc,div_mul_eq_mul_div]
    rw [mul_comm (ω x (k*p.1)),← c,mul_comm (ω k (source x k*p.1)),← c,m]
    simp [div_eq_mul_inv,mul_comm,mul_left_comm,mul_assoc]
  have eq : p.2.2 = k.val⁻¹*g ↔ k.val*p.2.2 = g := by
    rw [eq_inv_mul_iff_mul_eq]
  simp only [Matrix.smul_apply,smul_eq_mul,Matrix.mul_apply,endpoint,vertex,eq]
  by_cases e : k.val*p.2.2 = g
  · simp only [e,ite_true,mul_ite,mul_zero,Finset.sum_ite_eq',Finset.mem_univ]
    simp only [move,e,ite_true,← mul_assoc,m,ite_mul,zero_mul,mul_ite,mul_zero]
    split
    · rw [mul_assoc (phase ω x k : ℂ)]
      exact congrArg Units.val w
    · rfl
  · simp only [ite_eq_right e,mul_ite,mul_zero,Finset.sum_ite_eq',Finset.mem_univ,ite_true,
      Finset.sum_const_zero]
    simp [move,e]

noncomputable def channel (x : H) (g : G) : Matrix (Site H) (Site H) ℂ :=
  ∑ k : H, vertex H ω k * endpoint H ω x g * vertex H ω k⁻¹

include c in
theorem channel_commute (x : H) (g : G) (l : H) :
    Commute (vertex H ω l) (channel H ω x g) := by
  unfold Commute SemiconjBy channel
  rw [Finset.mul_sum,Finset.sum_mul,← Equiv.sum_comp (Equiv.mulLeft l)
    (fun k : H => vertex H ω k * endpoint H ω x g * vertex H ω k⁻¹ * vertex H ω l)]
  apply Finset.sum_congr rfl
  intro k _
  simp only [show Equiv.mulLeft l k = l*k from rfl,← mul_assoc,vertex_mul H ω c]
  rw [mul_assoc _ (vertex H ω (l*k)⁻¹),vertex_mul H ω c,mul_inv_rev,inv_mul_cancel_right]

include c in
theorem channel_projector (x : H) (g : G) :
    Commute (projector H ω) (channel H ω x g) := by
  unfold Commute SemiconjBy projector
  rw [smul_mul_assoc,mul_smul_comm,Finset.sum_mul,Finset.mul_sum]
  simp only [(channel_commute H ω c x g _).eq]

include c in
theorem channel_expansion (x : H) (g : G) :
    channel H ω x g = ∑ k : H, (phase ω x k⁻¹ : ℂ) •
      endpoint H ω (source x k⁻¹) (k.val*g) := by
  have id (a : H) : ω 1 a = ω 1 1 := by
    have h := c 1 1 a
    simp only [one_mul] at h
    exact (mul_right_cancel h).symm
  have v : vertex H ω 1 = 1 := by
    ext q p
    simp [vertex,move,weight,id p.1,id p.2.1,Matrix.one_apply]
  apply Finset.sum_congr rfl
  intro k _
  rw [mul_assoc,endpoint_vertex H ω c,mul_smul_comm,← mul_assoc,vertex_mul H ω c,
    mul_inv_cancel,v,one_mul,Subgroup.coe_inv,inv_inv]

omit [Fintype H] [Fintype G] [DecidableEq G] in
private theorem free_label (k : H) (g : G) (hk : k ≠ 1) : g ≠ k.val*g := by
  intro h
  apply hk
  apply Subtype.ext
  exact mul_right_cancel (show k.val*g = 1*g by rw [one_mul,h.symm])

include c in
theorem channel_entry (x y : H) (g : G) :
    channel H ω x g (y,1,g) (1,1,g) = if y = x then (ω x 1 : ℂ) else 0 := by
  rw [channel_expansion H ω c,Matrix.sum_apply,Finset.sum_eq_single (1 : H)]
  · have h := (phase_transport ω c).identity x
    simp [Matrix.smul_apply,endpoint,h,source]
  · intro k _ hk
    have ne := free_label H k g hk
    simp [Matrix.smul_apply,endpoint,ne]
  · simp

include c in
theorem channel_ne_zero (x : H) (g : G) : channel H ω x g ≠ 0 := by
  intro e
  have h := channel_entry H ω c x x g
  rw [e,Matrix.zero_apply,ite_eq_left rfl] at h
  exact Units.ne_zero _ h.symm

include c in
theorem endpoint_channel (x y : H) (g : G) :
    endpoint H ω x g * channel H ω y g = (ω x y : ℂ) • endpoint H ω (x*y) g := by
  rw [channel_expansion H ω c,Finset.mul_sum,Finset.sum_eq_single (1 : H)]
  · simp [endpoint_mul H ω c,(phase_transport ω c).identity y,source]
  · intro k _ hk
    have ne := free_label H k g hk
    rw [mul_smul_comm,endpoint_mul H ω c,ite_eq_right ne,smul_zero]
  · simp

include c in
theorem channel_mul (x y : H) (g : G) :
    channel H ω x g * channel H ω y g = (ω x y : ℂ) • channel H ω (x*y) g := by
  conv => lhs; lhs; unfold channel
  conv => rhs; rhs; unfold channel
  rw [Finset.sum_mul,Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro k _
  rw [mul_assoc,(channel_commute H ω c y g k⁻¹).eq,← mul_assoc,
    mul_assoc (vertex H ω k),endpoint_channel H ω c,mul_smul_comm,smul_mul_assoc]

include c in
theorem channel_exchange (x y : H) (g : G) (h : Commute x y) :
    channel H ω x g * channel H ω y g =
      (phase ω x y : ℂ) • (channel H ω y g * channel H ω x g) := by
  rw [channel_mul H ω c,channel_mul H ω c,phase_commute ω h,h.eq,smul_smul,
    Units.val_div_eq_div_val,div_mul_cancel₀ _ (Units.ne_zero _)]

noncomputable def restricted (x : H) (g : G) := channel H ω x g * projector H ω

include c in
theorem restricted_ne_zero (x : H) (g : G) : restricted H ω x g ≠ 0 := by
  let q : Site H := (x,1,g)
  let p : Site H := (1,1,g)
  have entry (k : H) :
      (channel H ω x g * vertex H ω k) q p =
      channel H ω x g q (move H k p) * (weight H ω k p : ℂ) := by
    simp only [Matrix.mul_apply,vertex,mul_ite,mul_zero,Finset.sum_ite_eq',
      Finset.mem_univ,ite_true]
  intro e
  have h := congrFun (congrFun e q) p
  rw [restricted,projector,mul_smul_comm,Finset.mul_sum,Matrix.smul_apply,Matrix.sum_apply,
    Finset.sum_eq_single (1 : H),entry,show move H 1 p = p by simp [move,p]] at h
  · change (Fintype.card H : ℂ)⁻¹ * (channel H ω x g (x,1,g) (1,1,g) *
      (weight H ω 1 p : ℂ)) = 0 at h
    rw [channel_entry H ω c,ite_eq_left rfl] at h
    exact mul_ne_zero (inv_ne_zero (Nat.cast_ne_zero.mpr Fintype.card_ne_zero))
      (mul_ne_zero (Units.ne_zero _) (Units.ne_zero _)) h
  · intro k _ hk
    rw [entry,channel_expansion H ω c,Matrix.sum_apply]
    have ne : (1 : H) ≠ k := Ne.symm hk
    simp [endpoint,move,p,q,ne]
  · simp

include c in
theorem restricted_mul (u : ∀ a b, ‖(ω a b : ℂ)‖ = 1) (x y : H) (g : G) :
    restricted H ω x g * restricted H ω y g = (ω x y : ℂ) • restricted H ω (x*y) g := by
  unfold restricted
  rw [mul_assoc,← mul_assoc (projector H ω),(channel_projector H ω c y g).eq,
    mul_assoc (channel H ω y g),(projector_laws H ω c u).1,← mul_assoc,
    channel_mul H ω c,smul_mul_assoc]

include c in
theorem exchange_iff (u : ∀ a b, ‖(ω a b : ℂ)‖ = 1)
    (x y : H) (g : G) (h : Commute x y) (z : ℂ) :
    restricted H ω x g * restricted H ω y g = z • (restricted H ω y g * restricted H ω x g) ↔
      z = (ω x y / ω y x : ℂˣ) := by
  rw [restricted_mul H ω c u,restricted_mul H ω c u,h.eq,smul_smul,
    Units.val_div_eq_div_val,eq_div_iff (Units.ne_zero _)]
  exact ⟨fun e => (smul_left_injective ℂ (restricted_ne_zero H ω c (y*x) g) e).symm,
    fun e => by rw [e]⟩

end EdgePair

section Lattice

open WeylLib.Gauge

variable {V E P I : Type*} [DecidableEq E] [Fintype E] [Fintype G] [DecidableEq G]
    [Fintype I] [DecidableEq V] (Λ : Lattice V E P) (base : I → V) (face : I → P)

def Based : Prop :=
  Function.Injective base ∧ ∀ i, ∃ s rest, Λ.bdy (face i) = s :: rest ∧
    ∀ v, Λ.startsAt v s ↔ v = base i

noncomputable def gate (d : G → ℂˣ) (c : E → G) : ℂ :=
  ∏ i, (d (holonomy c (Λ.bdy (face i))) : ℂ)

noncomputable def weightedVertex (B : G → G → ℂˣ) (i : I) (t : G) :
    Matrix (E → G) (E → G) ℂ :=
  Matrix.diagonal (fun c => (B (holonomy c (Λ.bdy (face i))) t : ℂ)) *
    vertexOp Λ (base i) t

omit [Fintype G] [Fintype E] [DecidableEq G] [Fintype I] in
theorem based_gauge (wf : Λ.WellFormed) (based : Based Λ base face)
    (i : I) (v : V) (t : G) (c : E → G) :
    holonomy (gauge Λ v t c) (Λ.bdy (face i)) =
      if v = base i then source (holonomy c (Λ.bdy (face i))) t
      else holonomy c (Λ.bdy (face i)) := by
  obtain ⟨s,l,h,start⟩ := based.2 i
  have closed := wf.closed v (face i)
  unfold Lattice.ClosedAt at closed
  rw [h] at closed
  rw [h]
  rw [holonomy_gauge_chain Λ v t c s l s closed]
  by_cases e : v = base i <;> simp [source,start,e]

omit [DecidableEq V] in
private theorem vertex_entry (wf : Λ.WellFormed) (v : V) (t : G) (c c' : E → G) :
    vertexOp (R := ℂ) Λ v t c c' = if c' = gauge Λ v t c then 1 else 0 := by
  have h := congrArg (fun T => T (Pi.single c' (1 : ℂ)) c)
    (toLin_vertexOp (R := ℂ) Λ (wf.simple v) t)
  simp only [Matrix.toLinAlgEquiv'_apply, Matrix.mulVec_single_one,
    LinearMap.funLeft_apply, Matrix.col_apply] at h
  rw [h, Pi.single_apply]
  simp [eq_comm]

omit [Fintype I] in
theorem weightedVertex_mul (wf : Λ.WellFormed) (based : Based Λ base face)
    {B : G → G → ℂˣ} (b : Transport B) (i : I) (t u : G) :
    weightedVertex Λ base face B i t * weightedVertex Λ base face B i u =
      weightedVertex Λ base face B i (t*u) := by
  let X := fun c : E → G => holonomy c (Λ.bdy (face i))
  let A := fun v : G => vertexOp (R := ℂ) Λ (base i) v
  let D := fun v => Matrix.diagonal (fun c => (B (X c) v : ℂ))
  let K := Matrix.diagonal (fun c => (B (source (X c) t) u : ℂ))
  have move : A t * D u = K * A t := by
    ext c c'
    simp only [D,K,A,Matrix.mul_diagonal,Matrix.diagonal_mul,vertex_entry Λ wf]
    split
    · next e => simp [e,X,based_gauge Λ base face wf based]
    · simp
  have diag : D t * K = D (t*u) := by
    simp [D,K,Matrix.diagonal_mul_diagonal,b _ t u]
  change D t * A t * (D u * A u) = D (t*u) * A (t*u)
  rw [mul_assoc,← mul_assoc (A t),move,mul_assoc K,← mul_assoc,diag]
  rw [show A t * A u = A (t*u) from vertexOp_mul Λ (wf.simple _) t u]

omit [Fintype I] in
theorem weightedVertex_star (wf : Λ.WellFormed) (based : Based Λ base face)
    {B : G → G → ℂˣ} (b : Transport B) (unit : ∀ x t, ‖(B x t : ℂ)‖ = 1) (i : I) (t : G) :
    star (weightedVertex Λ base face B i t) = weightedVertex Λ base face B i t⁻¹ := by
  have inv : weightedVertex Λ base face B i t * weightedVertex Λ base face B i t⁻¹ = 1 := by
    rw [weightedVertex_mul Λ base face wf based b, mul_inv_cancel]
    simp [weightedVertex,b.identity,vertexOp_one Λ (wf.simple _)]
  let A := vertexOp (R := ℂ) Λ (base i) t
  have ha : star A = vertexOp Λ (base i) t⁻¹ := by
    rw [← vertexOp_transpose Λ (wf.simple _), Matrix.star_eq_conjTranspose]
    ext c c'
    simp [A,Matrix.conjTranspose_apply,vertex_entry Λ wf]
  let d := fun c : E → G => (B (holonomy c (Λ.bdy (face i))) t : ℂ)
  have hd := diagonal_unitary d (fun c => unit _ _)
  rw [Matrix.mem_unitaryGroup_iff'] at hd
  have left : star (weightedVertex Λ base face B i t) * weightedVertex Λ base face B i t = 1 := by
    change star (Matrix.diagonal d * A) * (Matrix.diagonal d * A) = 1
    rw [star_mul,mul_assoc,← mul_assoc (star (Matrix.diagonal d)),hd,one_mul,ha]
    simp [A,vertexOp_mul Λ (wf.simple _),vertexOp_one Λ (wf.simple _)]
  exact left_inv_eq_right_inv left inv

noncomputable def boundaryProjector (B : G → G → ℂˣ) (i : I) :=
  (Fintype.card G : ℂ)⁻¹ • ∑ t : G, weightedVertex Λ base face B i t

omit [Fintype I] in
theorem boundaryProjector_laws (wf : Λ.WellFormed) (based : Based Λ base face)
    {B : G → G → ℂˣ} (b : Transport B) (unit : ∀ x t, ‖(B x t : ℂ)‖ = 1) (i : I) :
    let A := boundaryProjector Λ base face B i
    A * A = A ∧ star A = A := by
  let W := weightedVertex Λ base face B i
  exact mean_projector W (weightedVertex_mul Λ base face wf based b i)
    (weightedVertex_star Λ base face wf based b unit i)

theorem Rephasing.lattice_unitary (wf : Λ.WellFormed) (based : Based Λ base face)
    {B C : G → G → ℂˣ} (e : Rephasing B C) :
    ∃ U : Matrix.unitaryGroup (E → G) ℂ,
      (∀ p, Commute U.val (holProj Λ p)) ∧
      (∀ v, v ∉ Set.range base → ∀ t : G, Commute U.val (vertexOp Λ v t)) ∧
      ∀ i t, U.val * weightedVertex Λ base face C i t =
        weightedVertex Λ base face B i t * U.val := by
  classical
  obtain ⟨d,unit,eq⟩ := e
  let D := gate Λ face d
  have norm (c : E → G) : ‖D c‖ = 1 := by simp [D,gate,norm_prod,unit]
  refine ⟨⟨Matrix.diagonal D,diagonal_unitary D norm⟩,?_,?_,?_⟩
  · intro p
    change Matrix.diagonal D * holProj Λ p = holProj Λ p * Matrix.diagonal D
    simp [holProj,Matrix.diagonal_mul_diagonal,mul_comm]
  · intro v hv t
    change Matrix.diagonal D * vertexOp Λ v t = vertexOp Λ v t * Matrix.diagonal D
    have same (c : E → G) : D (gauge Λ v t c) = D c := by
      apply Finset.prod_congr rfl
      intro i _
      have ne : v ≠ base i := fun h => hv ⟨i,h.symm⟩
      rw [based_gauge Λ base face wf based i v t c, ite_eq_right ne]
    ext c c'
    rw [Matrix.diagonal_mul,Matrix.mul_diagonal,vertex_entry Λ wf]
    split
    · next h => simp [h,same]
    · simp
  · intro i t
    change Matrix.diagonal D * _ = _ * Matrix.diagonal D
    ext c c'
    simp only [weightedVertex,Matrix.diagonal_mul,Matrix.mul_diagonal,vertex_entry Λ wf]
    split
    · next h =>
      subst c'
      let f (j : I) (a : E → G) := (d (holonomy a (Λ.bdy (face j))) : ℂ)
      let c1 := gauge Λ (base i) t c
      have rest : (∏ j ∈ Finset.univ.erase i, f j c1) = ∏ j ∈ Finset.univ.erase i, f j c := by
        apply Finset.prod_congr rfl
        intro j hj
        have ne : base i ≠ base j := fun h => (Finset.mem_erase.mp hj).1 (based.1 h).symm
        simp only [f,c1,based_gauge Λ base face wf based,ite_eq_right ne]
      have decomp (a : E → G) : D a = f i a * ∏ j ∈ Finset.univ.erase i, f j a :=
        (Finset.mul_prod_erase _ (fun j => f j a) (Finset.mem_univ i)).symm
      rw [mul_one,mul_one,decomp c,decomp c1,rest]
      have h := congrArg Units.val (eq (holonomy c (Λ.bdy (face i))) t)
      simp only [Units.val_mul] at h
      simp only [f,c1,based_gauge Λ base face wf based,↓reduceIte]
      rw [mul_right_comm,← h,mul_assoc]
    · simp

theorem ground_lattice_unitary (wf : Λ.WellFormed) (based : Based Λ base face)
    {B C : G → G → ℂˣ} (b : Transport B) (c : Transport C)
    (ub : ∀ x t, ‖(B x t : ℂ)‖ = 1) (uc : ∀ x t, ‖(C x t : ℂ)‖ = 1)
    (same : ground (average B) = ground (average C)) :
    ∃ U : Matrix.unitaryGroup (E → G) ℂ,
      (∀ p, Commute U.val (holProj Λ p)) ∧
      (∀ v, v ∉ Set.range base → ∀ t : G, Commute U.val (vertexOp Λ v t)) ∧
      ∀ i, U.val * boundaryProjector Λ base face C i =
        boundaryProjector Λ base face B i * U.val := by
  obtain ⟨U,flat,bulk,terms⟩ := Rephasing.lattice_unitary Λ base face wf based
    ((ground_eq_iff_rephasing b c ub uc).mp same)
  refine ⟨U,flat,bulk,?_⟩
  intro i
  simp only [boundaryProjector,mul_smul_comm,smul_mul_assoc,Finset.mul_sum,Finset.sum_mul,terms]

end Lattice

end Loop

namespace SquareDouble

open DihedralGroup

abbrev D := DihedralGroup 4

def carry : D → D → ℤˣ
  | r i, r j | sr i, r j => if i.val + j.val < 4 then 1 else -1
  | r i, sr j | sr i, sr j => if i.val ≤ j.val then 1 else -1

noncomputable def twist (x y : D) : ℂˣ :=
  Units.map (Int.castRingHom ℂ).toMonoidHom (carry x y)

set_option maxRecDepth 8192 in
private theorem carry_laws :
    (∀ x, carry 1 x = 1 ∧ carry x 1 = 1) ∧
    (∀ x y z, carry x y * carry (x*y) z = carry y z * carry x (y*z)) := by
  decide +kernel

theorem twist_normalized (x : D) : twist 1 x = 1 ∧ twist x 1 = 1 := by
  simp [twist,(carry_laws.1 x).1,(carry_laws.1 x).2]

theorem twist_cocycle (x y z : D) :
    twist x y * twist (x*y) z = twist y z * twist x (y*z) := by
  unfold twist
  rw [← map_mul,← map_mul,carry_laws.2]

theorem twist_unitary (x y : D) : ‖(twist x y : ℂ)‖ = 1 := by
  have sign : carry x y = 1 ∨ carry x y = -1 := by
    cases x <;> cases y <;> simp only [carry] <;> split <;> simp
  rcases sign with h | h <;> simp [twist,h]

open scoped Classical in
theorem no_extension : ¬ ∃ P, Consistent P ∧ MatchesLabel ⊤ twist P := by
  rw [label_extension_iff ⊤ twist (fun a _ =>
    (twist_normalized a).2.trans (twist_normalized a).1.symm)]
  rintro ⟨β,hβ,agrees⟩
  let s : D := sr 0
  let z : D := r 2
  let t : D := r 1
  have comm : Commute s z := by change s*z = z*s; decide
  have relation : s*t = z*(t*s) := by decide
  have prod (x y : D) : β s (x*y) = β s x * β s y :=
    hβ.mul_right _ (Subgroup.mem_top _) _ (Subgroup.mem_top _) _ (Subgroup.mem_top _)
  have trivial : β s z = 1 := by
    apply mul_right_cancel₀ (hβ.ne_zero s (Subgroup.mem_top _) (t*s) (Subgroup.mem_top _))
    rw [← prod,← relation,one_mul,prod,prod,mul_comm]
  have phase := agrees s (Subgroup.mem_top _) z (Subgroup.mem_top _) comm
  have a : carry s z = 1 := by decide
  have b : carry z s = -1 := by decide
  rw [trivial] at phase
  norm_num [twist,a,b,Units.val_div_eq_div_val] at phase

theorem no_bulk_realization : ¬ ∃ P, Consistent P ∧
    ∀ a b, Commute a b → bulkCharacter P a b = ↑(twist a b / twist b a) := by
  rintro ⟨P,ok,h⟩
  exact no_extension ⟨P,ok,full_bulk_label ok twist h⟩

theorem no_paper_extension : ¬ ∃ B : D → D → ℂ, PaperEquations B ∧
    ∀ x y, Commute x y → B x y = ↑(twist x y / twist y x) := by
  classical
  rintro ⟨B,h,agrees⟩
  apply no_extension
  exact (label_extension_iff ⊤ twist (fun a _ =>
    (twist_normalized a).2.trans (twist_normalized a).1.symm)).mpr
      ⟨B,(paperEquations_iff B).mp h,fun a _ b _ => agrees a b⟩

open scoped Classical in
open Loop.EdgePair in
theorem twisted_boundary_exchange (g : D) (a : ℂ) :
    let H : Subgroup D := ⊤
    let T := fun x : D => restricted H (fun i j => twist i.val j.val) ⟨x,Subgroup.mem_top _⟩ g
    T (r 2) * T (sr 0) = a • (T (sr 0) * T (r 2)) ↔ a = -1 := by
  intro H T
  let x : H := ⟨r 2,Subgroup.mem_top _⟩
  let y : H := ⟨sr 0,Subgroup.mem_top _⟩
  have comm : Commute x y := by
    change x*y = y*x
    apply Subtype.ext
    decide
  have e := exchange_iff H (fun i j => twist i.val j.val)
    (fun i j k => twist_cocycle i.val j.val k.val) (fun i j => twist_unitary i.val j.val)
    x y g comm a
  have b : carry x.val y.val = -1 := by decide
  have d : carry y.val x.val = 1 := by decide
  norm_num [Units.val_div_eq_div_val,twist,b,d] at e
  exact e

theorem no_projective_creating_term :
    ¬ ∃ B : D → D → ℂˣ, mul (Loop.creating B) (Loop.creating B) = Loop.creating B ∧
      ∀ x t, Commute x t → B x t = twist x t / twist t x := by
  rintro ⟨B,idem,agrees⟩
  have one (t : D) : B 1 t = 1 := by
    rw [agrees 1 t (Commute.one_left t),(twist_normalized t).1,(twist_normalized t).2,div_one]
  let s : D := sr 0
  let z : D := r 2
  let t : D := r 1
  have prod := (Loop.creating_idempotent_iff one).mp idem s
  have relation : s*t = z*(t*s) := by decide
  have trivial : B z s = 1 := by
    suffices B z s * B (t*s) s = 1 * B (t*s) s from mul_right_cancel this
    rw [← prod,← relation,one_mul,prod,prod,mul_comm]
  have comm : Commute z s := by change z*s = s*z; decide
  rw [agrees z s comm,div_eq_one] at trivial
  have a : carry z s = -1 := by decide
  have b : carry s z = 1 := by decide
  norm_num [twist,a,b] at trivial

theorem no_transport_full_modular :
    ¬ ∃ B : D → D → ℂˣ, Loop.Transport B ∧
      (∀ x t, B x t = B t x⁻¹) ∧ (∀ x t, B x t = B x (x*t)) ∧
      ∀ x t, Commute x t → B x t = twist x t / twist t x := by
  rintro ⟨B,ok,turn,shear,agrees⟩
  let s : D := sr 0
  let t : D := r 1
  let y := Loop.source s t
  have comm : Commute y s := by change y*s = s*y; decide
  have e : B y s = 1 := Loop.transport_obstruction ok turn shear s t
  rw [agrees y s comm,div_eq_one] at e
  have a : carry y s = -1 := by decide
  have d : carry s y = 1 := by decide
  norm_num [twist,a,d] at e

theorem projected_but_not_full :
    let P := Loop.average (Loop.phase twist)
    S (Loop.ground P) = Loop.ground P ∧ S P ≠ P := by
  have b := Loop.phase_transport twist twist_cocycle
  refine ⟨Loop.ground_phase_turn twist b,?_⟩
  intro h
  exact no_transport_full_modular ⟨_,b,(Loop.full_turn_iff _).mp h,
    Loop.phase_shear twist b,fun _ _ => Loop.phase_commute twist⟩

theorem full_overlap_ne_one :
    let B := Loop.phase twist
    inner ℂ (torusState (Loop.creating B)) (torusState (Loop.average B)) ≠ 1 := by
  intro B
  have unit (x t : D) : ‖(B x t : ℂ)‖ = 1 := by
    simp [B,Loop.phase,Units.val_div_eq_div_val,twist_unitary]
  exact fun e => projected_but_not_full.2 ((Loop.creating_overlap_iff unit).mp e)

end SquareDouble

@[instance_reducible]
def conjAction : MulAction (ConjAct G) (Ribbon G k) where
  smul t A p := A (t⁻¹ • p.1, t⁻¹ • p.2)
  one_smul A := by
    funext ⟨g, h⟩
    show A ((1 : ConjAct G)⁻¹ • g, (1 : ConjAct G)⁻¹ • h) = A (g, h)
    simp
  mul_smul s t A := by
    funext ⟨g, h⟩
    show A ((s * t)⁻¹ • g, (s * t)⁻¹ • h) = A (t⁻¹ • (s⁻¹ • g), t⁻¹ • (s⁻¹ • h))
    simp [mul_inv_rev, mul_smul]

def innerSetoid : Setoid (Ribbon G k) :=
  letI := conjAction (G := G) (k := k)
  MulAction.orbitRel (ConjAct G) (Ribbon G k)

abbrev InnerEquivalent (A B : Ribbon G k) : Prop :=
  (innerSetoid (G := G) (k := k)).r A B

omit [Field k] in
theorem innerEquivalent_iff {A B : Ribbon G k} :
    InnerEquivalent A B ↔ ∃ t : G, ∀ g h, A (t * g * t⁻¹, t * h * t⁻¹) = B (g, h) := by
  let _ := conjAction (G := G) (k := k)
  change A ∈ MulAction.orbit (ConjAct G) B ↔ _
  constructor
  · rintro ⟨t, rfl⟩
    refine ⟨ConjAct.ofConjAct t, fun g h => ?_⟩
    show B (t⁻¹ • (ConjAct.ofConjAct t * g * (ConjAct.ofConjAct t)⁻¹),
      t⁻¹ • (ConjAct.ofConjAct t * h * (ConjAct.ofConjAct t)⁻¹)) = B (g, h)
    simp [ConjAct.smul_def, mul_assoc]
  · rintro ⟨t, h⟩
    refine ⟨ConjAct.toConjAct t, ?_⟩
    funext ⟨g, x⟩
    show B ((ConjAct.toConjAct t)⁻¹ • g, (ConjAct.toConjAct t)⁻¹ • x) = A (g, x)
    rw [← h]
    simp [ConjAct.smul_def, mul_assoc]

def relabel (e : G ≃* G) (A : Ribbon G k) : Ribbon G k := fun p => A (e p.1, e p.2)

theorem relabel_mul [Fintype G] (e : G ≃* G) (A B : Ribbon G k) :
    mul (relabel e A) (relabel e B) = relabel e (mul A B) := by
  funext ⟨g,h⟩
  simp only [relabel, mul, map_mul, map_inv]
  apply Fintype.sum_equiv e.toEquiv
  intro x
  rfl

theorem relabel_consistent [Fintype G] [DecidableEq G] (e : G ≃* G) {A : Ribbon G k}
    (d : Consistent A) : Consistent (relabel e A) where
  idempotent := by rw [relabel_mul, d.idempotent]
  vacuum_fixed := by
    have h : relabel e (vacuum : Ribbon G k) = vacuum := by funext p; simp [relabel, vacuum]
    rw [← h, relabel_mul, d.vacuum_fixed]
  s_fixed := by
    funext ⟨g,h⟩
    simpa [S, relabel] using congrFun d.s_fixed (e g, e h)
  t_fixed := by
    funext ⟨g,h⟩
    simpa [T, relabel] using congrFun d.t_fixed (e g, e h)

abbrev QEight := QuaternionGroup 2

private abbrev QuaternionCarriers := {s : Finset QEight //
  1 ∈ s ∧ (∀ a ∈ s, a⁻¹ ∈ s) ∧ (∀ a ∈ s, ∀ b ∈ s, a * b ∈ s)}

private noncomputable def quaternionSubgroups : Subgroup QEight ≃ QuaternionCarriers := by
  classical
  exact {
    toFun := fun H => ⟨H.carrier.toFinset, by simp, by simp,
      by simpa using fun a (ha : a ∈ H) b (hb : b ∈ H) => H.mul_mem ha hb⟩
    invFun := fun ⟨s, h⟩ => {
      carrier := s
      one_mem' := h.1
      inv_mem' := fun ha => h.2.1 _ ha
      mul_mem' := fun ha hb => h.2.2 _ ha _ hb }
    left_inv := fun H => by ext g; simp
    right_inv := fun ⟨s, h⟩ => by apply Subtype.ext; simp }

set_option maxRecDepth 8192 in
theorem quaternion_subgroup_count : Nat.card (Subgroup QEight) = 6 := by
  rw [Nat.card_congr quaternionSubgroups, Nat.card_eq_fintype_card]
  decide +kernel

private theorem quaternion_conj_mem (H : Subgroup QEight) (t g : QEight) :
    t * g * t⁻¹ ∈ H ↔ g ∈ H := by
  have conj : ∀ t g : QEight, t * g * t⁻¹ = g ∨ t * g * t⁻¹ = g⁻¹ := by decide +kernel
  rcases conj t g with eq | eq <;> simp [eq]

open scoped Classical in
theorem quaternion_boundary_injective (H K : Subgroup QEight) :
    InnerEquivalent (boundary (k := ℂ) H) (boundary K) ↔ H = K := by
  constructor
  · intro he
    obtain ⟨t, eq⟩ := innerEquivalent_iff.mp he
    ext g
    have h := eq g 1
    simp only [mul_one, mul_inv_cancel, boundary, Subgroup.one_mem, and_true,
      quaternion_conj_mem] at h
    by_cases hg : g ∈ H <;> by_cases kg : g ∈ K <;>
      simp_all [card_ne_zero (k := ℂ), Ne.symm (card_ne_zero (k := ℂ) K)]
  · rintro rfl
    exact innerSetoid.refl _

def quaternionSign (g h : QEight) : ℤ := if g * h = h * g then 1 else -1

def quaternionPhase : QEight → ℤˣ
  | .a i | .xa i => if i.val < 2 then 1 else -1

noncomputable def quaternionTransport (x t : QEight) : ℂˣ :=
  Units.map (Int.castRingHom ℂ).toMonoidHom (quaternionPhase x) /
    Units.map (Int.castRingHom ℂ).toMonoidHom (quaternionPhase (Loop.source x t))

theorem quaternionTransport_sign (x t : QEight) :
    (quaternionTransport x t : ℂ) = quaternionSign x t := by
  have eq : ∀ a b : QEight,
      ((quaternionPhase a / quaternionPhase (Loop.source a b) : ℤˣ) : ℤ) = quaternionSign a b := by
    decide +kernel
  unfold quaternionTransport
  rw [← map_div,← eq x t]
  rfl

theorem quaternion_rephasing : Loop.Rephasing quaternionTransport (fun _ _ => 1) := by
  refine ⟨fun x => Units.map (Int.castRingHom ℂ).toMonoidHom (quaternionPhase x),?_,?_⟩
  · intro x
    have sign : quaternionPhase x = 1 ∨ quaternionPhase x = -1 := by
      cases x <;> simp only [quaternionPhase] <;> split <;> simp
    rcases sign with h | h <;> simp [h]
  · intro x t
    simp [quaternionTransport]

def quaternionCoboundary (g h : QEight) : ℤˣ :=
  quaternionPhase g * quaternionPhase h / quaternionPhase (g * h)

theorem quaternionCoboundary_alt : ∀ g h : QEight,
    ((quaternionCoboundary g h / quaternionCoboundary h g : ℤˣ) : ℤ) = quaternionSign g h := by
  decide +kernel

private theorem quaternionSign_laws :
    (∀ a b c, quaternionSign (a * b) c = quaternionSign a c * quaternionSign b c) ∧
    (∀ a b c, quaternionSign a (b * c) = quaternionSign a b * quaternionSign a c) ∧
    (∀ a b, quaternionSign a b ≠ 0) ∧ (∀ a, quaternionSign a a = 1) := by
  decide +kernel

theorem quaternionSign_alt [CharZero k] :
    AltBichar (⊤ : Subgroup QEight) (fun g h => (quaternionSign g h : k)) where
  mul_left a _ b _ c _ := by exact_mod_cast quaternionSign_laws.1 a b c
  mul_right a _ b _ c _ := by exact_mod_cast quaternionSign_laws.2.1 a b c
  ne_zero a _ b _ := by exact_mod_cast quaternionSign_laws.2.2.1 a b
  diag a _ := by exact_mod_cast quaternionSign_laws.2.2.2 a

open scoped Classical in
noncomputable def quaternionBoundary : Ribbon QEight ℂ := twisted ⊤ (fun g h => quaternionSign g h)

open scoped Classical in
theorem quaternionBoundary_consistent : Consistent quaternionBoundary :=
  twisted_consistent _ quaternionSign_alt

open scoped Classical in
theorem quaternionBoundary_extra (H : Subgroup QEight) :
    ¬ InnerEquivalent (boundary (k := ℂ) H) quaternionBoundary := by
  intro he
  obtain ⟨t, eq⟩ := innerEquivalent_iff.mp he
  let i : QEight := QuaternionGroup.a 1
  let j : QEight := QuaternionGroup.xa 0
  have sign : quaternionSign i j = -1 := by decide
  have rhs : quaternionBoundary (i,j) = -(8 : ℂ)⁻¹ := by
    change (if _ then (quaternionSign i j : ℂ) * _ else 0) = _
    simp [Subgroup.mem_top, sign, QuaternionGroup.card]
  have positive (g h : QEight) : 0 ≤ (boundary (k := ℂ) H (g,h)).re := by
    unfold boundary
    split
    · rw [← Complex.ofReal_natCast, ← Complex.ofReal_inv, Complex.ofReal_re]
      positivity
    · simp
  have bad := positive (t * i * t⁻¹) (t * j * t⁻¹)
  rw [eq, rhs] at bad
  norm_num at bad

open scoped Classical in
theorem quaternion_unitary_not_inner :
    (∃ U : Matrix.unitaryGroup (QEight × QEight) ℂ,
      U.val * regularMatrix (boundary (⊤ : Subgroup QEight)) =
        regularMatrix quaternionBoundary * U.val) ∧
    ¬ InnerEquivalent (boundary (⊤ : Subgroup QEight)) quaternionBoundary :=
  ⟨twisted_regular_unitary _ quaternionSign_alt, quaternionBoundary_extra ⊤⟩

abbrev InnerClasses (G k : Type*) [Group G] [Fintype G] [DecidableEq G] [Field k] :=
  Quotient (Setoid.comap (Subtype.val : {A : Ribbon G k // Consistent A} → Ribbon G k) innerSetoid)

open scoped Classical in
noncomputable def quaternionClasses : Option (Subgroup QEight) → InnerClasses QEight ℂ
  | none => Quotient.mk _ ⟨quaternionBoundary, quaternionBoundary_consistent⟩
  | some H => Quotient.mk _ ⟨boundary H, boundary_consistent H⟩

open scoped Classical in
theorem quaternionClasses_injective : Function.Injective quaternionClasses := by
  intro x y h
  cases x with
  | none =>
    cases y with
    | none => rfl
    | some K =>
      have e : InnerEquivalent quaternionBoundary (boundary K) :=
        Quotient.exact (s := Setoid.comap Subtype.val innerSetoid) (a := ⟨_, quaternionBoundary_consistent⟩)
          (b := ⟨_, boundary_consistent K⟩) h
      exact (quaternionBoundary_extra K (innerSetoid.symm e)).elim
  | some H =>
    cases y with
    | none =>
      exact (quaternionBoundary_extra H
        (Quotient.exact (s := Setoid.comap Subtype.val innerSetoid) h)).elim
    | some K =>
      exact congrArg some ((quaternion_boundary_injective H K).mp
        (Quotient.exact (s := Setoid.comap Subtype.val innerSetoid) h))

theorem quaternion_no_six_label_classification : IsEmpty (InnerClasses QEight ℂ ≃ Fin 6) := by
  constructor
  intro e
  let : Fintype (Subgroup QEight) := Fintype.ofEquiv QuaternionCarriers quaternionSubgroups.symm
  have bound := Fintype.card_le_of_injective (e ∘ quaternionClasses)
    (e.injective.comp quaternionClasses_injective)
  rw [Fintype.card_option, ← Nat.card_eq_fintype_card, quaternion_subgroup_count, Fintype.card_fin] at bound
  omega

end Ribbon

end WeylLib

namespace WeylLib.Cohomology

variable {G A : Type*} [Group G] [CommGroup A]

/-- The inhomogeneous 3-cocycle identity, with trivial coefficient action. -/
def IsThreeCocycle (ω : G → G → G → A) : Prop :=
  ∀ a b c d, ω b c d * ω a (b * c) d * ω a b c =
    ω (a * b) c d * ω a b (c * d)

/-- Slant product on elements commuting with `g`. -/
def slant (ω : G → G → G → A) (g x y : G) : A :=
  ω g x y * ω x y g / ω x g y

private theorem slant_add {B : Type*} [AddCommGroup B]
    (ω : G → G → G → B)
    (hω : ∀ a b c d, ω b c d + ω a (b * c) d + ω a b c =
      ω (a * b) c d + ω a b (c * d))
    (g x y z : G) (hx : Commute g x) (hy : Commute g y) (hz : Commute g z) :
    (ω g x y + ω x y g - ω x g y) +
      (ω g (x * y) z + ω (x * y) z g - ω (x * y) g z) =
    (ω g y z + ω y z g - ω y g z) +
      (ω g x (y * z) + ω x (y * z) g - ω x g (y * z)) := by
  have h1 := hω g x y z
  have h2 := hω x g y z
  have h3 := hω x y g z
  have h4 := hω x y z g
  rw [hx.eq] at h1
  rw [hy.eq] at h2
  rw [hz.eq] at h3
  linear_combination (norm := abel) h1 - h2 + h3 - h4

/-- The slant of a 3-cocycle is a 2-cocycle on the centralizer of `g`.
Normalization is unnecessary for this identity, so normalized cocycles are included. -/
theorem slant_cocycle (ω : G → G → G → A) (hω : IsThreeCocycle ω)
    (g x y z : G) (hx : Commute g x) (hy : Commute g y) (hz : Commute g z) :
    slant ω g x y * slant ω g (x * y) z =
      slant ω g y z * slant ω g x (y * z) :=
  slant_add (B := Additive A) (fun a b c => Additive.ofMul (ω a b c))
    (fun a b c d => congrArg Additive.ofMul (hω a b c d)) g x y z hx hy hz

/-- Coboundary of a 2-cochain in the convention used by the exact kernel. -/
def coboundary (ψ : G → G → A) (a b c : G) : A :=
  ψ b c * ψ a (b * c) / (ψ (a * b) c * ψ a b)

/-- Boundary trivializations transport under coboundary shifts. -/
theorem boundary_coboundary_shift (K : Subgroup G)
    (ω : G → G → G → A) (ψ : K → K → A) (η : G → G → A)
    (h : ∀ a b c : K, ω a b c = coboundary ψ a b c) :
    ∀ a b c : K, ω a b c * coboundary η a b c =
      coboundary (fun x y : K => ψ x y * η x y) a b c := by
  intro a b c
  rw [h]
  simp only [coboundary, Subgroup.coe_mul]
  simp [div_eq_mul_inv, mul_comm, mul_left_comm, mul_assoc]

end WeylLib.Cohomology
