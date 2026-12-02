/-
Milestone L2, second half: the sufficiency direction of Theorem V.7
of arXiv:2504.19512 and the modular invariance of `alt_μ`, for every abelian subgroup.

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

end conditions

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
