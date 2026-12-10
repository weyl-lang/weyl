/-
Lattice gauge models on `Qudit<G>`.

The Hilbert space has the configurations `E → G` of an oriented lattice as a basis.
Operators are built, as in Weyl source, from the ket-bras `|a⟩⟨b|` on one edge, sums over
the group, and ordered products over the edges out of or into a vertex.

Statements are about matrices indexed by configurations (`ketbra`), which Lean can
evaluate on a small lattice. Proofs go through the same operators as linear maps on
states `(E → G) → R` (`ketbraLin`), where an operator identity is a statement about
configurations; `toLin_ketbra` connects the two.
-/
import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.Algebra.Group.Subgroup.Basic
import Mathlib.Tactic.Group

namespace WeylLib.Gauge

open Finset

/-- An oriented lattice with a marked boundary: for every vertex, the edges that leave it
and the edges that enter it, in the order products over them are taken; for every
plaquette, the path around it as a list of steps `(edge, traversed forwards?)`.

Nothing here says the data are consistent (that an edge has one source, that a plaquette's
path is closed). Theorems that need such facts take them as hypotheses: `SimpleAt`,
`ClosedAt`, `Apart`, `Away` below. -/
structure Lattice (V E P : Type*) where
  out : V → List E
  into : V → List E
  bdy : P → List (E × Bool)
  bdyV : Set V
  bdyE : Set E

variable {V E P G R : Type*}

/-- Operators on the space spanned by the configurations `E → G`. -/
abbrev Op (E G R : Type*) [CommRing R] := Module.End R ((E → G) → R)

section ketbra

variable [DecidableEq E] [DecidableEq G] [CommRing R]

/-- `|a⟩⟨b|` on the edge `l`: `(|a⟩⟨b| ψ)(c) = [c l = a] · ψ(c with l ↦ b)`. -/
def ketbraLin (l : E) (a b : G) : Op E G R where
  toFun ψ := fun c => if c l = a then ψ (Function.update c l b) else 0
  map_add' ψ φ := by
    funext c
    by_cases h : c l = a <;> simp [h]
  map_smul' r ψ := by
    funext c
    by_cases h : c l = a <;> simp [h]

@[simp] theorem ketbraLin_apply (l : E) (a b : G) (ψ : (E → G) → R) (c : E → G) :
    ketbraLin l a b ψ c = if c l = a then ψ (Function.update c l b) else 0 := rfl

end ketbra

section shifts

variable [DecidableEq E] [Group G] [Fintype G] [DecidableEq G] [CommRing R]

/-- `Σ_h |g h⟩⟨h|` multiplies the label of `l` by `g` from the left. -/
theorem sum_ketbraLin_left_apply (l : E) (g : G) (ψ : (E → G) → R) (c : E → G) :
    (∑ h : G, ketbraLin (R := R) l (g * h) h) ψ c = ψ (Function.update c l (g⁻¹ * c l)) := by
  simp only [LinearMap.sum_apply, Finset.sum_apply, ketbraLin_apply]
  rw [Finset.sum_eq_single (g⁻¹ * c l)]
  · simp
  · intro h _ hne
    have : c l ≠ g * h := fun e => hne (by rw [e]; group)
    simp [this]
  · simp

/-- `Σ_h |h g⁻¹⟩⟨h|` multiplies the label of `l` by `g⁻¹` from the right. -/
theorem sum_ketbraLin_right_apply (l : E) (g : G) (ψ : (E → G) → R) (c : E → G) :
    (∑ h : G, ketbraLin (R := R) l (h * g⁻¹) h) ψ c = ψ (Function.update c l (c l * g)) := by
  simp only [LinearMap.sum_apply, Finset.sum_apply, ketbraLin_apply]
  rw [Finset.sum_eq_single (c l * g)]
  · simp
  · intro h _ hne
    have : c l ≠ h * g⁻¹ := fun e => hne (by rw [e]; group)
    simp [this]
  · simp

/-- `Σ_{x ∈ K} |x⟩⟨x|` projects onto the configurations whose label at `l` is in `K`. -/
theorem sum_ketbraLin_diag_apply (l : E) (K : Subgroup G) [DecidablePred (· ∈ K)]
    (ψ : (E → G) → R) (c : E → G) :
    (∑ x : G, if x ∈ K then ketbraLin (R := R) l x x else 0) ψ c = if c l ∈ K then ψ c else 0 := by
  simp only [LinearMap.sum_apply, Finset.sum_apply]
  rw [Finset.sum_eq_single (c l)]
  · by_cases h : c l ∈ K <;> simp [h]
  · intro x _ hne
    by_cases h : x ∈ K <;> simp [h, hne.symm]
  · simp

end shifts

section products

/-- The product of `f` over the edges out of `v`. -/
def prodOut {M : Type*} [Monoid M] (Λ : Lattice V E P) (v : V) (f : E → M) : M :=
  ((Λ.out v).map f).prod

/-- The product of `f` over the edges into `v`. -/
def prodInto {M : Type*} [Monoid M] (Λ : Lattice V E P) (v : V) (f : E → M) : M :=
  ((Λ.into v).map f).prod

/-- A product over the edges at a vertex commutes with whatever every factor commutes with. -/
theorem commute_prodOut {M : Type*} [Monoid M] (Λ : Lattice V E P) (v : V) (f : E → M) (b : M)
    (h : ∀ e, Commute (f e) b) : Commute (prodOut Λ v f) b := by
  apply Commute.list_prod_left
  intro x hx
  obtain ⟨e, _, rfl⟩ := List.mem_map.mp hx
  exact h e

theorem commute_prodInto {M : Type*} [Monoid M] (Λ : Lattice V E P) (v : V) (f : E → M) (b : M)
    (h : ∀ e, Commute (f e) b) : Commute (prodInto Λ v f) b := by
  apply Commute.list_prod_left
  intro x hx
  obtain ⟨e, _, rfl⟩ := List.mem_map.mp hx
  exact h e

end products

section boundary

variable [DecidableEq E] [Group G] [Fintype G] [DecidableEq G] [CommRing R]

/-- Left multiplication by an element of `K` preserves "the label at `l` is in `K`". -/
theorem left_commute_diag_lin (K : Subgroup G) [DecidablePred (· ∈ K)] {x : G} (hx : x ∈ K) (e l : E) :
    Commute (∑ h : G, ketbraLin (R := R) e (x * h) h) (∑ y : G, if y ∈ K then ketbraLin (R := R) l y y else 0) := by
  refine LinearMap.ext fun ψ => funext fun c => ?_
  simp only [mul_apply_eq_comp, sum_ketbraLin_left_apply, sum_ketbraLin_diag_apply]
  by_cases hel : e = l
  · subst hel
    have : x⁻¹ * c e ∈ K ↔ c e ∈ K := Subgroup.mul_mem_cancel_left K (K.inv_mem hx)
    by_cases hc : c e ∈ K <;> simp [hc, this]
  · simp [Function.update_of_ne (Ne.symm hel)]

/-- Right multiplication by an element of `K` preserves "the label at `l` is in `K`". -/
theorem right_commute_diag_lin (K : Subgroup G) [DecidablePred (· ∈ K)] {x : G} (hx : x ∈ K) (e l : E) :
    Commute (∑ h : G, ketbraLin (R := R) e (h * x⁻¹) h) (∑ y : G, if y ∈ K then ketbraLin (R := R) l y y else 0) := by
  refine LinearMap.ext fun ψ => funext fun c => ?_
  simp only [mul_apply_eq_comp, sum_ketbraLin_right_apply, sum_ketbraLin_diag_apply]
  by_cases hel : e = l
  · subst hel
    have : c e * x ∈ K ↔ c e ∈ K := Subgroup.mul_mem_cancel_right K hx
    by_cases hc : c e ∈ K <;> simp [hc, this]
  · simp [Function.update_of_ne (Ne.symm hel)]

end boundary

/-! ### Configurations: gauge transformations and holonomy -/

section configurations

variable [DecidableEq E] [Group G]

/-- Apply `m` to the label of the edge `l`. -/
def upd (l : E) (m : G → G) (c : E → G) : E → G := Function.update c l (m (c l))

omit [Group G] in
theorem upd_apply (l : E) (m : G → G) (c : E → G) (e : E) :
    upd l m c e = if e = l then m (c e) else c e := by
  unfold upd
  by_cases h : e = l
  · subst h; simp
  · simp [h]

omit [Group G] in
/-- Changes of the labels of two different edges commute. -/
theorem upd_comm_of_ne {e e' : E} (h : e ≠ e') (m m' : G → G) (c : E → G) :
    upd e m (upd e' m' c) = upd e' m' (upd e m c) := by
  funext x
  simp only [upd_apply]
  by_cases h1 : x = e <;> by_cases h2 : x = e' <;> simp_all

omit [Group G] in
/-- Changes of the label of one edge commute if the two maps of labels do. -/
theorem upd_comm_same (e : E) {m m' : G → G} (h : ∀ x, m (m' x) = m' (m x)) (c : E → G) :
    upd e m (upd e m' c) = upd e m' (upd e m c) := by
  funext x
  simp only [upd_apply]
  by_cases h1 : x = e <;> simp [h1, h]

/-- Apply `m` to the labels of the edges of a list, one after the other. -/
def updList (m : G → G) : List E → (E → G) → (E → G)
  | [], c => c
  | e :: es, c => updList m es (upd e m c)

omit [Group G] in
theorem updList_apply (m : G → G) : ∀ (es : List E), es.Nodup → ∀ (c : E → G) (e : E),
    updList m es c e = if e ∈ es then m (c e) else c e
  | [], _, c, e => by simp [updList]
  | a :: es, hn, c, e => by
    have hn' := List.nodup_cons.mp hn
    rw [updList, updList_apply m es hn'.2, upd_apply]
    by_cases h : e = a
    · subst h; simp [hn'.1]
    · simp [h]

/-- The gauge transformation at `v` on configurations, as `A_v^g` pulls states back along
it: an edge out of `v` is multiplied by `g⁻¹` from the left, an edge into `v` by `g` from
the right. -/
def gauge (Λ : Lattice V E P) (v : V) (g : G) (c : E → G) : E → G :=
  fun e => (if e ∈ Λ.out v then g⁻¹ else 1) * c e * (if e ∈ Λ.into v then g else 1)

/-- The group element a step of a path contributes: the label, inverted on an edge
traversed backwards. -/
def stepVal (c : E → G) (s : E × Bool) : G := if s.2 then c s.1 else (c s.1)⁻¹

/-- The holonomy of a configuration along a path: the ordered product of its steps. -/
def holonomy (c : E → G) (path : List (E × Bool)) : G := (path.map (stepVal c)).prod

/-- The step `s` starts at the vertex `v`. -/
def Lattice.startsAt (Λ : Lattice V E P) (v : V) (s : E × Bool) : Prop :=
  if s.2 then s.1 ∈ Λ.out v else s.1 ∈ Λ.into v

/-- The step `s` ends at the vertex `v`. -/
def Lattice.endsAt (Λ : Lattice V E P) (v : V) (s : E × Bool) : Prop :=
  if s.2 then s.1 ∈ Λ.into v else s.1 ∈ Λ.out v

instance (Λ : Lattice V E P) (v : V) (s : E × Bool) : Decidable (Λ.startsAt v s) := by
  unfold Lattice.startsAt; infer_instance

instance (Λ : Lattice V E P) (v : V) (s : E × Bool) : Decidable (Λ.endsAt v s) := by
  unfold Lattice.endsAt; infer_instance

/-- Along the path, a step ends at `v` exactly if the next one starts there; after the
last step comes `s0`. -/
def Lattice.chainTo (Λ : Lattice V E P) (v : V) (s0 : E × Bool) : List (E × Bool) → Prop
  | [] => True
  | [s] => (Λ.endsAt v s ↔ Λ.startsAt v s0)
  | s :: s' :: rest => (Λ.endsAt v s ↔ Λ.startsAt v s') ∧ Λ.chainTo v s0 (s' :: rest)

instance Lattice.decidableChainTo (Λ : Lattice V E P) (v : V) (s0 : E × Bool) :
    (path : List (E × Bool)) → Decidable (Λ.chainTo v s0 path)
  | [] => inferInstanceAs (Decidable True)
  | [s] => inferInstanceAs (Decidable (Λ.endsAt v s ↔ Λ.startsAt v s0))
  | s :: s' :: rest =>
    haveI := Lattice.decidableChainTo Λ v s0 (s' :: rest)
    inferInstanceAs (Decidable ((Λ.endsAt v s ↔ Λ.startsAt v s') ∧ Λ.chainTo v s0 (s' :: rest)))

/-- A path is closed as seen from `v`: it leaves `v` as often as it arrives, in turn. -/
def Lattice.closedPath (Λ : Lattice V E P) (v : V) : List (E × Bool) → Prop
  | [] => True
  | s :: rest => Λ.chainTo v s (s :: rest)

instance (Λ : Lattice V E P) (v : V) : (path : List (E × Bool)) → Decidable (Λ.closedPath v path)
  | [] => inferInstanceAs (Decidable True)
  | s :: rest => inferInstanceAs (Decidable (Λ.chainTo v s (s :: rest)))

/-- **Lattice hypothesis.** The path around the plaquette `p` is closed as seen from the
vertex `v`: each step ends at `v` exactly if the next one starts at `v`, cyclically. A
closed path in a lattice whose edges have a source and a target satisfies this at every
vertex. -/
def Lattice.ClosedAt (Λ : Lattice V E P) (v : V) (p : P) : Prop := Λ.closedPath v (Λ.bdy p)

instance (Λ : Lattice V E P) (v : V) (p : P) : Decidable (Λ.ClosedAt v p) := by
  unfold Lattice.ClosedAt; infer_instance

/-- **Lattice hypothesis.** No edge is listed twice out of `v`, or twice into `v`. -/
def Lattice.SimpleAt (Λ : Lattice V E P) (v : V) : Prop := (Λ.out v).Nodup ∧ (Λ.into v).Nodup

instance (Λ : Lattice V E P) (v : V) : Decidable (Λ.SimpleAt v) := by
  unfold Lattice.SimpleAt; infer_instance

/-- **Lattice hypothesis.** No edge leaves both `v` and `w`, and none enters both: an
edge has one source and one target. -/
def Lattice.Apart (Λ : Lattice V E P) (v w : V) : Prop :=
  (∀ e ∈ Λ.out v, e ∉ Λ.out w) ∧ (∀ e ∈ Λ.into v, e ∉ Λ.into w)

instance (Λ : Lattice V E P) (v w : V) : Decidable (Λ.Apart v w) := by
  unfold Lattice.Apart; infer_instance

/-- **Lattice hypothesis.** The edge `l` does not touch the vertex `v`. -/
def Lattice.Away (Λ : Lattice V E P) (v : V) (l : E) : Prop := l ∉ Λ.out v ∧ l ∉ Λ.into v

instance (Λ : Lattice V E P) (v : V) (l : E) : Decidable (Λ.Away v l) := by
  unfold Lattice.Away; infer_instance

/-- **Lattice hypothesis.** The data describe a lattice: no edge is listed twice at a
vertex, an edge has one source and one target, and the path around every plaquette is
closed. The Weyl kernel checks these on every lattice it computes on before a statement
that assumes them is sent to Lean. -/
structure Lattice.WellFormed (Λ : Lattice V E P) : Prop where
  simple : ∀ v, Λ.SimpleAt v
  apart : ∀ v w, v ≠ w → Λ.Apart v w
  closed : ∀ v p, Λ.ClosedAt v p

theorem stepVal_gauge (Λ : Lattice V E P) (v : V) (g : G) (c : E → G) (s : E × Bool) :
    stepVal (gauge Λ v g c) s =
      (if Λ.startsAt v s then g⁻¹ else 1) * stepVal c s * (if Λ.endsAt v s then g else 1) := by
  obtain ⟨e, b⟩ := s
  cases b
  · simp only [stepVal, gauge, Lattice.startsAt, Lattice.endsAt, Bool.false_eq_true, ↓reduceIte]
    by_cases h1 : e ∈ Λ.out v <;> by_cases h2 : e ∈ Λ.into v <;> simp [h1, h2, mul_assoc]
  · simp only [stepVal, gauge, Lattice.startsAt, Lattice.endsAt, ↓reduceIte]

theorem holonomy_gauge_chain (Λ : Lattice V E P) (v : V) (g : G) (c : E → G) (s0 : E × Bool) :
    ∀ (rest : List (E × Bool)) (s : E × Bool), Λ.chainTo v s0 (s :: rest) →
      holonomy (gauge Λ v g c) (s :: rest) =
        (if Λ.startsAt v s then g⁻¹ else 1) * holonomy c (s :: rest) * (if Λ.startsAt v s0 then g else 1)
  | [], s, h => by
    have h : Λ.endsAt v s ↔ Λ.startsAt v s0 := h
    simp only [holonomy, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one,
      stepVal_gauge]
    by_cases h1 : Λ.endsAt v s <;> simp [h1, ← h]
  | s' :: rest, s, h => by
    have h : (Λ.endsAt v s ↔ Λ.startsAt v s') ∧ Λ.chainTo v s0 (s' :: rest) := h
    have ih := holonomy_gauge_chain Λ v g c s0 rest s' h.2
    have split : ∀ d : E → G, holonomy d (s :: s' :: rest) = stepVal d s * holonomy d (s' :: rest) := by
      intro d; simp [holonomy]
    rw [split, split, ih, stepVal_gauge]
    by_cases h1 : Λ.endsAt v s
    · have h2 : Λ.startsAt v s' := h.1.mp h1
      simp [h1, h2, mul_assoc]
    · have h2 : ¬ Λ.startsAt v s' := fun x => h1 (h.1.mpr x)
      simp [h1, h2, mul_assoc]

/-- A gauge transformation at `v` conjugates the holonomy of a path that is closed as
seen from `v`; in particular it keeps a trivial holonomy trivial. -/
theorem holonomy_gauge_eq_one_iff (Λ : Lattice V E P) {v : V} {p : P} (hp : Λ.ClosedAt v p)
    (g : G) (c : E → G) :
    holonomy (gauge Λ v g c) (Λ.bdy p) = 1 ↔ holonomy c (Λ.bdy p) = 1 := by
  unfold Lattice.ClosedAt at hp
  generalize Λ.bdy p = path at hp
  cases path with
  | nil => simp [holonomy]
  | cons s rest =>
    rw [holonomy_gauge_chain Λ v g c s rest s hp]
    by_cases h : Λ.startsAt v s
    · simp only [h, ↓reduceIte]
      constructor
      · intro e
        have : holonomy c (s :: rest) = g * (g⁻¹ * holonomy c (s :: rest) * g) * g⁻¹ := by group
        rw [this, e]; group
      · intro e; rw [e]; group
    · simp [h]

end configurations

/-! ### Operators as maps of states -/

section pull

variable [CommRing R]

/-- The projector onto the configurations that satisfy `S`. -/
def diagLin (S : (E → G) → Prop) [DecidablePred S] : Op E G R where
  toFun ψ := fun c => if S c then ψ c else 0
  map_add' ψ φ := by
    funext c
    by_cases h : S c <;> simp [h]
  map_smul' r ψ := by
    funext c
    by_cases h : S c <;> simp [h]

@[simp] theorem diagLin_apply (S : (E → G) → Prop) [DecidablePred S] (ψ : (E → G) → R) (c : E → G) :
    diagLin S ψ c = if S c then ψ c else 0 := rfl

/-- Projectors onto sets of configurations commute. -/
theorem diagLin_commute (S T : (E → G) → Prop) [DecidablePred S] [DecidablePred T] :
    Commute (diagLin (R := R) S) (diagLin T) := by
  refine LinearMap.ext fun ψ => funext fun c => ?_
  simp only [mul_apply_eq_comp, diagLin_apply]
  by_cases h1 : S c <;> by_cases h2 : T c <;> simp [h1, h2]

/-- A pull-back commutes with the projector onto a set of configurations the map preserves. -/
theorem funLeft_commute_diagLin (f : (E → G) → (E → G)) (S : (E → G) → Prop) [DecidablePred S]
    (h : ∀ c, S (f c) ↔ S c) : Commute (LinearMap.funLeft R R f) (diagLin S) := by
  refine LinearMap.ext fun ψ => funext fun c => ?_
  simp only [mul_apply_eq_comp, diagLin_apply, LinearMap.funLeft_apply]
  by_cases h1 : S c <;> simp [h1, h]

end pull

section linear

variable [DecidableEq E] [Group G] [Fintype G] [DecidableEq G] [CommRing R]

theorem leftLin_eq (l : E) (g : G) :
    (∑ h : G, ketbraLin (R := R) l (g * h) h) = LinearMap.funLeft R R (upd l (g⁻¹ * ·)) :=
  LinearMap.ext fun ψ => funext fun c => sum_ketbraLin_left_apply l g ψ c

theorem rightLin_eq (l : E) (g : G) :
    (∑ h : G, ketbraLin (R := R) l (h * g⁻¹) h) = LinearMap.funLeft R R (upd l (· * g)) :=
  LinearMap.ext fun ψ => funext fun c => sum_ketbraLin_right_apply l g ψ c

theorem diagLin_eq (l : E) (K : Subgroup G) [DecidablePred (· ∈ K)] :
    (∑ x : G, if x ∈ K then ketbraLin (R := R) l x x else 0) = diagLin (fun c => c l ∈ K) :=
  LinearMap.ext fun ψ => funext fun c => sum_ketbraLin_diag_apply l K ψ c

omit [Group G] [Fintype G] [DecidableEq G] in
theorem prod_funLeft_upd (m : G → G) : ∀ es : List E,
    (es.map fun e => (LinearMap.funLeft R R (upd e m) : Op E G R)).prod =
      LinearMap.funLeft R R (updList m es)
  | [] => rfl
  | e :: es => by
    rw [List.map_cons, List.prod_cons, prod_funLeft_upd m es]
    exact (LinearMap.funLeft_comp R R _ _).symm

/-- `A_v^g` pulls a state back along the gauge transformation of configurations. -/
theorem vertexLin_eq (Λ : Lattice V E P) {v : V} (hv : Λ.SimpleAt v) (g : G) :
    prodOut Λ v (fun e => ∑ h : G, ketbraLin (R := R) e (g * h) h) *
        prodInto Λ v (fun e => ∑ h : G, ketbraLin (R := R) e (h * g⁻¹) h) =
      LinearMap.funLeft R R (gauge Λ v g) := by
  unfold prodOut prodInto
  simp only [leftLin_eq, rightLin_eq]
  rw [prod_funLeft_upd, prod_funLeft_upd, Module.End.mul_eq_comp, ← LinearMap.funLeft_comp]
  congr 1
  funext c e
  simp only [Function.comp_apply, updList_apply _ _ hv.2, updList_apply _ _ hv.1, gauge]
  by_cases h1 : e ∈ Λ.out v <;> by_cases h2 : e ∈ Λ.into v <;> simp [h1, h2]

/-- The projector onto trivial holonomy around the plaquette `p`, on states. -/
def holProjLin (Λ : Lattice V E P) (p : P) : Op E G R :=
  diagLin (fun c => holonomy c (Λ.bdy p) = 1)

end linear

section matrices

variable [Fintype E] [DecidableEq E] [Group G] [Fintype G] [DecidableEq G] [CommRing R]

/-- `|a⟩⟨b|` on the edge `l`, as a matrix indexed by configurations. -/
def ketbra (l : E) (a b : G) : Matrix (E → G) (E → G) R :=
  fun c' c => if c' l = a ∧ c = Function.update c' l b then 1 else 0

omit [Group G] in
/-- The matrix `ketbra` acts on states as `ketbraLin`. -/
theorem toLin_ketbra (l : E) (a b : G) :
    Matrix.toLinAlgEquiv' (ketbra (R := R) l a b) = ketbraLin l a b := by
  refine LinearMap.ext fun ψ => funext fun c' => ?_
  simp only [Matrix.toLinAlgEquiv'_apply, Matrix.mulVec, dotProduct, ketbra, ketbraLin_apply]
  by_cases h : c' l = a
  · simp [h]
  · simp [h]

omit [Group G] in
/-- Matrices commute if the linear maps they are do. -/
theorem commute_of_toLin {a b : Matrix (E → G) (E → G) R}
    (h : Commute (Matrix.toLinAlgEquiv' a) (Matrix.toLinAlgEquiv' b)) : Commute a b := by
  apply (Matrix.toLinAlgEquiv' (R := R) (n := E → G)).injective
  simpa only [map_mul] using h.eq

/-- Left multiplication by an element of `K` preserves "the label at `l` is in `K`". -/
theorem left_commute_diag (K : Subgroup G) [DecidablePred (· ∈ K)] {x : G} (hx : x ∈ K) (e l : E) :
    Commute (∑ h : G, ketbra (R := R) e (x * h) h) (∑ y : G, if y ∈ K then ketbra (R := R) l y y else 0) := by
  apply commute_of_toLin
  simpa only [map_sum, apply_ite, map_zero, toLin_ketbra] using left_commute_diag_lin (R := R) K hx e l

/-- Right multiplication by an element of `K` preserves "the label at `l` is in `K`". -/
theorem right_commute_diag (K : Subgroup G) [DecidablePred (· ∈ K)] {x : G} (hx : x ∈ K) (e l : E) :
    Commute (∑ h : G, ketbra (R := R) e (h * x⁻¹) h) (∑ y : G, if y ∈ K then ketbra (R := R) l y y else 0) := by
  apply commute_of_toLin
  simpa only [map_sum, apply_ite, map_zero, toLin_ketbra] using right_commute_diag_lin (R := R) K hx e l

/-! ### The terms of the quantum double model, as matrices -/

/-- `A_v^g`: the gauge transformation by `g` at `v`. -/
def vertexOp (Λ : Lattice V E P) (v : V) (g : G) : Matrix (E → G) (E → G) R :=
  prodOut Λ v (fun e => ∑ h : G, ketbra e (g * h) h) * prodInto Λ v (fun e => ∑ h : G, ketbra e (h * g⁻¹) h)

/-- `B_p`: the projector onto trivial holonomy around the plaquette `p`. -/
def holProj (Λ : Lattice V E P) (p : P) : Matrix (E → G) (E → G) R :=
  Matrix.diagonal fun c => if holonomy c (Λ.bdy p) = 1 then 1 else 0

/-- The matrix `holProj` acts on states as `holProjLin`. -/
theorem toLin_holProj (Λ : Lattice V E P) (p : P) :
    Matrix.toLinAlgEquiv' (holProj (R := R) (G := G) Λ p) = holProjLin Λ p := by
  refine LinearMap.ext fun ψ => funext fun c' => ?_
  simp only [Matrix.toLinAlgEquiv'_apply, holProj, Matrix.mulVec_diagonal, holProjLin, diagLin_apply]
  split_ifs <;> simp

theorem toLin_left (e : E) (g : G) :
    Matrix.toLinAlgEquiv' (∑ h : G, ketbra (R := R) e (g * h) h) =
      LinearMap.funLeft R R (upd e (g⁻¹ * ·)) := by
  simp only [map_sum, toLin_ketbra, leftLin_eq]

theorem toLin_right (e : E) (g : G) :
    Matrix.toLinAlgEquiv' (∑ h : G, ketbra (R := R) e (h * g⁻¹) h) =
      LinearMap.funLeft R R (upd e (· * g)) := by
  simp only [map_sum, toLin_ketbra, rightLin_eq]

theorem toLin_diag (l : E) (K : Subgroup G) [DecidablePred (· ∈ K)] :
    Matrix.toLinAlgEquiv' (∑ y : G, if y ∈ K then ketbra (R := R) l y y else 0) =
      diagLin (fun c => c l ∈ K) := by
  simp only [map_sum, apply_ite, map_zero, toLin_ketbra, diagLin_eq]

/-- The matrix `A_v^g` pulls states back along the gauge transformation of configurations. -/
theorem toLin_vertexOp (Λ : Lattice V E P) {v : V} (hv : Λ.SimpleAt v) (g : G) :
    Matrix.toLinAlgEquiv' (vertexOp (R := R) Λ v g) = LinearMap.funLeft R R (gauge Λ v g) := by
  rw [← vertexLin_eq Λ hv g]
  unfold vertexOp prodOut prodInto
  simp only [map_mul, map_list_prod, List.map_map, Function.comp_def, map_sum, toLin_ketbra]

omit [Group G] in
/-- Matrices are equal if the linear maps they are are. -/
theorem eq_of_toLin {a b : Matrix (E → G) (E → G) R}
    (h : Matrix.toLinAlgEquiv' a = Matrix.toLinAlgEquiv' b) : a = b :=
  (Matrix.toLinAlgEquiv' (R := R) (n := E → G)).injective h

omit [Fintype E] [DecidableEq E] in
/-- A product over a list commutes with whatever each of its factors commutes with. -/
theorem commute_map_prod {M : Type*} [Monoid M] (es : List E) (f : E → M) (b : M)
    (h : ∀ e ∈ es, Commute (f e) b) : Commute (es.map f).prod b := by
  apply Commute.list_prod_left
  intro x hx
  obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
  exact h e he

omit [DecidableEq G] in
/-- A sum over a subgroup commutes with whatever each of its terms commutes with. -/
theorem commute_sum_mem_left {M : Type*} [Semiring M] (K : Subgroup G) [DecidablePred (· ∈ K)]
    (f : G → M) (b : M) (h : ∀ x ∈ K, Commute (f x) b) :
    Commute (∑ x : G, if x ∈ K then f x else 0) b := by
  refine Commute.sum_left _ _ _ fun x _ => ?_
  by_cases hx : x ∈ K
  · simpa [hx] using h x hx
  · simp [hx]

theorem commute_sum_mem_right {M : Type*} [Semiring M] (K : Subgroup G) [DecidablePred (· ∈ K)]
    (f : G → M) (b : M) (h : ∀ x ∈ K, Commute b (f x)) :
    Commute b (∑ x : G, if x ∈ K then f x else 0) :=
  (commute_sum_mem_left K f b fun x hx => (h x hx).symm).symm

/-- Left multiplications on different edges commute. -/
theorem left_commute_left {e e' : E} (h : e ≠ e') (g g' : G) :
    Commute (∑ h : G, ketbra (R := R) e (g * h) h) (∑ h : G, ketbra (R := R) e' (g' * h) h) := by
  apply commute_of_toLin
  rw [toLin_left, toLin_left]
  show LinearMap.funLeft R R _ * LinearMap.funLeft R R _ =
    LinearMap.funLeft R R _ * LinearMap.funLeft R R _
  rw [Module.End.mul_eq_comp, Module.End.mul_eq_comp, ← LinearMap.funLeft_comp, ← LinearMap.funLeft_comp]
  congr 1
  funext c
  exact upd_comm_of_ne h.symm _ _ c

/-- Right multiplications on different edges commute. -/
theorem right_commute_right {e e' : E} (h : e ≠ e') (g g' : G) :
    Commute (∑ h : G, ketbra (R := R) e (h * g⁻¹) h) (∑ h : G, ketbra (R := R) e' (h * g'⁻¹) h) := by
  apply commute_of_toLin
  rw [toLin_right, toLin_right]
  show LinearMap.funLeft R R _ * LinearMap.funLeft R R _ =
    LinearMap.funLeft R R _ * LinearMap.funLeft R R _
  rw [Module.End.mul_eq_comp, Module.End.mul_eq_comp, ← LinearMap.funLeft_comp, ← LinearMap.funLeft_comp]
  congr 1
  funext c
  exact upd_comm_of_ne h.symm _ _ c

/-- A left and a right multiplication commute, on one edge or on two. -/
theorem left_commute_right (e e' : E) (g g' : G) :
    Commute (∑ h : G, ketbra (R := R) e (g * h) h) (∑ h : G, ketbra (R := R) e' (h * g'⁻¹) h) := by
  apply commute_of_toLin
  rw [toLin_left, toLin_right]
  show LinearMap.funLeft R R _ * LinearMap.funLeft R R _ =
    LinearMap.funLeft R R _ * LinearMap.funLeft R R _
  rw [Module.End.mul_eq_comp, Module.End.mul_eq_comp, ← LinearMap.funLeft_comp, ← LinearMap.funLeft_comp]
  congr 1
  funext c
  by_cases h : e = e'
  · subst h
    exact upd_comm_same e (m := (· * g')) (m' := (g⁻¹ * ·)) (fun x => mul_assoc _ _ _) c
  · exact upd_comm_of_ne (Ne.symm h) _ _ c

/-- **(c)** Gauge transformations at two vertices that share no outgoing and no incoming
edge commute. -/
theorem vertexOp_commute (Λ : Lattice V E P) {v w : V} (h : Λ.Apart v w) (g g' : G) :
    Commute (vertexOp (R := R) Λ v g) (vertexOp Λ w g') := by
  unfold vertexOp prodOut prodInto
  have oo : ∀ e ∈ Λ.out v, ∀ e' ∈ Λ.out w, e ≠ e' := fun e he e' he' x => h.1 e he (x ▸ he')
  have ii : ∀ e ∈ Λ.into v, ∀ e' ∈ Λ.into w, e ≠ e' := fun e he e' he' x => h.2 e he (x ▸ he')
  refine Commute.mul_left (Commute.mul_right ?_ ?_) (Commute.mul_right ?_ ?_)
  · exact commute_map_prod _ _ _ fun e he =>
      (commute_map_prod _ _ _ fun e' he' => (left_commute_left (oo e he e' he') g g').symm).symm
  · exact commute_map_prod _ _ _ fun e _ =>
      (commute_map_prod _ _ _ fun e' _ => (left_commute_right e e' g g').symm).symm
  · exact commute_map_prod _ _ _ fun e _ =>
      (commute_map_prod _ _ _ fun e' _ => left_commute_right e' e g' g).symm
  · exact commute_map_prod _ _ _ fun e he =>
      (commute_map_prod _ _ _ fun e' he' => (right_commute_right (ii e he e' he') g g').symm).symm

/-- **(a)** A gauge transformation at `v` commutes with the projector onto trivial holonomy
around `p`: it conjugates the holonomy. -/
theorem vertexOp_commute_holProj (Λ : Lattice V E P) {v : V} {p : P} (hv : Λ.SimpleAt v)
    (hp : Λ.ClosedAt v p) (g : G) : Commute (vertexOp (R := R) Λ v g) (holProj Λ p) := by
  apply commute_of_toLin
  rw [toLin_vertexOp Λ hv, toLin_holProj]
  exact funLeft_commute_diagLin _ _ fun c => holonomy_gauge_eq_one_iff Λ hp g c

/-- **(b)** The projectors onto trivial holonomy around two plaquettes commute. -/
theorem holProj_commute (Λ : Lattice V E P) (p q : P) :
    Commute (holProj (R := R) (G := G) Λ p) (holProj Λ q) := by
  simp only [Commute, SemiconjBy, holProj, Matrix.diagonal_mul_diagonal]
  congr 1
  funext c
  exact mul_comm _ _

/-- **(d)** The projector onto trivial holonomy commutes with "the label of `l` is in `K`". -/
theorem holProj_commute_diag (Λ : Lattice V E P) (p : P) (K : Subgroup G) [DecidablePred (· ∈ K)]
    (l : E) :
    Commute (holProj (R := R) Λ p) (∑ y : G, if y ∈ K then ketbra (R := R) l y y else 0) := by
  apply commute_of_toLin
  rw [toLin_holProj, toLin_diag]
  exact diagLin_commute _ _

/-- "The label of `l` is in `K`" and "the label of `m` is in `K'`" commute. -/
theorem diag_commute_diag (K K' : Subgroup G) [DecidablePred (· ∈ K)] [DecidablePred (· ∈ K')]
    (l m : E) :
    Commute (∑ y : G, if y ∈ K then ketbra (R := R) l y y else 0)
      (∑ y : G, if y ∈ K' then ketbra (R := R) m y y else 0) := by
  apply commute_of_toLin
  rw [toLin_diag, toLin_diag]
  exact diagLin_commute _ _

/-- A gauge transformation at `v` commutes with "the label of `l` is in `K`" for an edge
`l` that does not touch `v`. -/
theorem vertexOp_commute_diag (Λ : Lattice V E P) (K : Subgroup G) [DecidablePred (· ∈ K)]
    {v : V} {l : E} (h : Λ.Away v l) (g : G) :
    Commute (vertexOp (R := R) Λ v g) (∑ y : G, if y ∈ K then ketbra (R := R) l y y else 0) := by
  unfold vertexOp prodOut prodInto
  refine Commute.mul_left (commute_map_prod _ _ _ fun e he => ?_) (commute_map_prod _ _ _ fun e he => ?_)
  · have hne : e ≠ l := fun x => h.1 (x ▸ he)
    apply commute_of_toLin
    rw [toLin_left, toLin_diag]
    exact funLeft_commute_diagLin _ _ fun c => by simp [upd_apply, hne.symm]
  · have hne : e ≠ l := fun x => h.2 (x ▸ he)
    apply commute_of_toLin
    rw [toLin_right, toLin_diag]
    exact funLeft_commute_diagLin _ _ fun c => by simp [upd_apply, hne.symm]

/-- **(f)** A gauge transformation by an element of `K` commutes with "the label of `l` is
in `K`", wherever `l` is. -/
theorem vertexOp_commute_diag_mem (Λ : Lattice V E P) (K : Subgroup G) [DecidablePred (· ∈ K)]
    (v : V) (l : E) {x : G} (hx : x ∈ K) :
    Commute (vertexOp (R := R) Λ v x) (∑ y : G, if y ∈ K then ketbra (R := R) l y y else 0) :=
  (commute_prodOut Λ v _ _ fun e => left_commute_diag K hx e l).mul_left
    (commute_prodInto Λ v _ _ fun e => right_commute_diag K hx e l)

/-- **(e)** `g ↦ A_v^g` is multiplicative. -/
theorem vertexOp_mul (Λ : Lattice V E P) {v : V} (hv : Λ.SimpleAt v) (g h : G) :
    vertexOp (R := R) Λ v g * vertexOp Λ v h = vertexOp Λ v (g * h) := by
  apply eq_of_toLin
  rw [map_mul, toLin_vertexOp Λ hv, toLin_vertexOp Λ hv, toLin_vertexOp Λ hv,
    Module.End.mul_eq_comp, ← LinearMap.funLeft_comp]
  congr 1
  funext c e
  simp only [Function.comp_apply, gauge]
  by_cases h1 : e ∈ Λ.out v <;> by_cases h2 : e ∈ Λ.into v <;> simp [h1, h2, mul_assoc]

/-- **(e)** `A_v^1` is the identity. -/
theorem vertexOp_one (Λ : Lattice V E P) {v : V} (hv : Λ.SimpleAt v) :
    vertexOp (R := R) Λ v (1 : G) = (1 : R) • (1 : Matrix (E → G) (E → G) R) := by
  rw [one_smul]
  apply eq_of_toLin
  rw [toLin_vertexOp Λ hv, map_one]
  refine LinearMap.ext fun ψ => funext fun c => ?_
  simp only [LinearMap.funLeft_apply, one_apply_eq_self]
  congr 1
  funext e
  simp [gauge]

/-- **(e)** `A_v^g` is invertible, with inverse `A_v^{g⁻¹}`. -/
theorem vertexOp_mul_inv (Λ : Lattice V E P) {v : V} (hv : Λ.SimpleAt v) (g : G) :
    vertexOp (R := R) Λ v g * vertexOp Λ v g⁻¹ = (1 : R) • (1 : Matrix (E → G) (E → G) R) := by
  rw [vertexOp_mul Λ hv, mul_inv_cancel, vertexOp_one Λ hv]

/-- **(e)** `A_v^g` is unitary: its transpose (it has entries 0 and 1) is `A_v^{g⁻¹}`. -/
theorem vertexOp_transpose (Λ : Lattice V E P) {v : V} (hv : Λ.SimpleAt v) (g : G) :
    (vertexOp (R := R) Λ v g).transpose = vertexOp Λ v g⁻¹ := by
  have entry : ∀ (x : G) (c' c : E → G),
      vertexOp (R := R) Λ v x c' c = if c = gauge Λ v x c' then 1 else 0 := by
    intro x c' c
    have h := congrArg (fun T => T (Pi.single c (1 : R)) c') (toLin_vertexOp (R := R) Λ hv x)
    simp only [Matrix.toLinAlgEquiv'_apply, Matrix.mulVec_single_one, LinearMap.funLeft_apply] at h
    rw [Matrix.col_apply] at h
    rw [h, Pi.single_apply]
    simp [eq_comm]
  funext c c'
  rw [Matrix.transpose_apply, entry, entry]
  have key : c = gauge Λ v g c' ↔ c' = gauge Λ v g⁻¹ c := by
    constructor
    · rintro rfl
      funext e
      simp only [gauge]
      by_cases h1 : e ∈ Λ.out v <;> by_cases h2 : e ∈ Λ.into v <;> simp [h1, h2, mul_assoc]
    · rintro rfl
      funext e
      simp only [gauge]
      by_cases h1 : e ∈ Λ.out v <;> by_cases h2 : e ∈ Λ.into v <;> simp [h1, h2, mul_assoc]
  simp [key]

/-! ### Sums over the cells of a lattice -/

/-- The sum of `f` over all cells of one kind (`Σ_p B_p`). -/
def sumAll {α M : Type*} [Fintype α] [AddCommMonoid M] (f : α → M) : M := ∑ a, f a

/-- The sum of `f` over the cells in `S` (`Σ_{v ∈ ∂Λ}`). -/
def sumOn {α M : Type*} [Fintype α] [AddCommMonoid M] (S : Set α) [DecidablePred (· ∈ S)]
    (f : α → M) : M := ∑ a, if a ∈ S then f a else 0

/-- The sum of `f` over the cells outside `S` (`Σ_{v ∉ ∂Λ}`). -/
def sumOff {α M : Type*} [Fintype α] [AddCommMonoid M] (S : Set α) [DecidablePred (· ∈ S)]
    (f : α → M) : M := ∑ a, if a ∈ S then 0 else f a

end matrices

end WeylLib.Gauge
