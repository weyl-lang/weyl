import Mathlib.GroupTheory.SpecificGroups.Quaternion
import Mathlib.GroupTheory.GroupAction.ConjAct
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

theorem twisted_consistent : Consistent (twisted H β) :=
  ⟨twisted_idempotent H hβ, twisted_vacuum H hβ, twisted_S H hβ, twisted_T H hβ⟩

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
    toFun := fun H => ⟨H.carrier.toFinset, by simpa using H.one_mem,
      by simpa using fun a (ha : a ∈ H) => H.inv_mem ha,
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
  letI : Fintype (Subgroup QEight) := Fintype.ofEquiv QuaternionCarriers quaternionSubgroups.symm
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
