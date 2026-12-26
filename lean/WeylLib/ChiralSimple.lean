import WeylLib.ChiralCoherence

namespace WeylLib.Chiral.Symbols
open Module
noncomputable section
variable {L : Type} [DecidableEq L]

/-- The coordinate realization of an object in a split semisimple category. -/
abbrev ofRanks (k : L → ℕ) : Family L := fun i => FGModuleCat.of ℂ (Fin (k i) → ℂ)

omit [DecidableEq L] in
@[simp] theorem rank_ofRanks (k : L → ℕ) (i : L) : finrank ℂ (ofRanks k i) = k i := by
  change finrank ℂ (Fin (k i) → ℂ) = _
  simp

abbrev point (a : L) : Family L := ofRanks fun i => if i = a then 1 else 0

/-- Every graded subspace is a subobject, and images of graded morphisms
are graded subspaces. This criterion quantifies over arbitrary spaces. -/
def Irreducible (V : Family L) :=
  (∃ i, Nontrivial (V i)) ∧
  ∀ U : ∀ i, Submodule ℂ (V i), (∃ i, Nontrivial (U i)) → ∀ i, U i = ⊤

omit [DecidableEq L] in
theorem rank_one {V : Type} [AddCommGroup V] [Module ℂ V] [Module.Finite ℂ V]
    (h : ∀ U : Submodule ℂ V, Nontrivial U → U = ⊤) [Nontrivial V] : finrank ℂ V = 1 := by
  obtain ⟨v,hv⟩ := exists_ne (0 : V)
  have h1 := finrank_span_singleton (K := ℂ) hv
  rw [h (ℂ ∙ v) ((finrank_pos_iff (R := ℂ)).mp (by rw [h1]; decide)),finrank_top] at h1
  exact h1

/-- Exhaustion and simplicity of labels, independently of any S table. -/
theorem irreducible_iff (V : Family L) :
    Irreducible V ↔ ∃ a : L, ∀ i, finrank ℂ (V i) = if i = a then 1 else 0 := by
  constructor
  · rintro ⟨⟨a,ha⟩,h⟩
    refine ⟨a,fun i => ?_⟩
    split
    · subst i
      apply rank_one
      intro U hu
      let T : ∀ j, Submodule ℂ (V j) := Function.update (fun _ => ⊥) a U
      have ht : T a = U := Function.update_self _ _ _
      rw [← ht]
      exact h T ⟨a,by rwa [ht]⟩ a
    · rename_i hi
      let T : ∀ j, Submodule ℂ (V j) := fun j => if j = a then ⊤ else ⊥
      have hh := h T ⟨a,by rw [show T a = ⊤ by simp [T]]; exact (finrank_pos_iff (R := ℂ)).mp (by rw [finrank_top]; exact finrank_pos_iff.mpr ha)⟩ i
      have hz : (⊥ : Submodule ℂ (V i)) = ⊤ := by simpa [T,hi] using hh
      rw [← finrank_top ℂ (V i), ← hz, finrank_bot]
  · rintro ⟨a,ha⟩
    refine ⟨⟨a,(finrank_pos_iff (R := ℂ)).mp (by simp [ha])⟩,?_⟩
    rintro U ⟨j,hj⟩ i
    have hp := (finrank_pos_iff (R := ℂ)).mpr hj
    have le := (U j).finrank_le
    rw [ha] at le
    split at le
    · subst j
      apply Submodule.eq_top_of_finrank_eq
      have hi := (U i).finrank_le
      rw [ha] at hi ⊢
      split
      · subst i; omega
      · rename_i hn; simp [hn] at hi; rw [hi,finrank_bot]
    · omega

theorem point_simple (a : L) : Irreducible (point a) :=
  (irreducible_iff _).mpr ⟨a,fun i => rank_ofRanks _ i⟩

variable [Fintype L] (D : Symbols L)

def size (x : L × L) := D.dim x.1 * D.dim x.2

/-- Closing the identity on a simple produces a loop of weight d. On a
direct sum the contraction is the ordinary trace on each multiplicity space. -/
def close (V : Family (L × L)) (f : ∀ i, V i →ₗ[ℂ] V i) :=
  ∑ i, D.size i * LinearMap.trace ℂ _ (f i)

omit [DecidableEq L] in
theorem close_id (V : Family (L × L)) :
    D.close V (fun _ => LinearMap.id) = ∑ i, D.size i * finrank ℂ (V i) := by
  simp [close]

theorem loop (x : L × L) :
    D.close (point x) (fun _ => LinearMap.id) = D.size x := by
  rw [close_id]
  simp [point]

abbrev paths (a b : L × L) : Family (L × L) := ofRanks fun u =>
  if D.N a.1 b.1 u.1 = true ∧ D.N a.2 b.2 u.2 = true then 1 else 0

def crossing (B : Crossing L ℂ) (a b : L × L) (u : L × L) :
    D.paths a b u →ₗ[ℂ] D.paths a b u :=
  (D.R a.1 b.1 u.1 * B a.2 b.2 u.2) • LinearMap.id

def hopf (B : Crossing L ℂ) (a b : L × L) :=
  D.close (D.paths a b) (fun u =>
    ((D.R b.1 a.1 u.1 * B b.2 a.2 u.2) • LinearMap.id).comp (D.crossing B a b u))

def kink (B : Crossing L ℂ) (a : L × L) := D.close (D.paths a a) (D.crossing B a a)

def link (R : Crossing L ℂ) (a b : L) :=
  ∑ u, D.dim u * (R a b u * R b a u)

def curl (R : Crossing L ℂ) (a : L) := ∑ u, D.dim u * R a a u

variable [Zero L] {B : Crossing L ℂ} (h : D.Ribbon B)

omit [DecidableEq L] in
include h in
theorem hopf_eq (a b : L × L) :
    D.hopf B a b = D.link D.R a.1 b.1 * D.link B a.2 b.2 := by
  unfold hopf close link
  rw [Fintype.sum_prod_type,Finset.sum_mul]
  exact Finset.sum_congr rfl fun u _ => by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun v _ => by
      simp only [crossing,LinearMap.smul_comp,LinearMap.id_comp,map_smul,
        LinearMap.trace_id,smul_eq_mul]
      simp only [paths,rank_ofRanks,size]
      cases hu : D.N a.1 b.1 u <;> cases hv : D.N a.2 b.2 v
      · simp [(h.support _ _ _ hu).1]
      · simp [(h.support _ _ _ hu).1]
      · simp [(h.support _ _ _ hv).2]
      · simp; ring

omit [DecidableEq L] in
include h in
theorem kink_eq (a : L × L) : D.kink B a = D.curl D.R a.1 * D.curl B a.2 := by
  unfold kink close curl
  rw [Fintype.sum_prod_type,Finset.sum_mul]
  exact Finset.sum_congr rfl fun u _ => by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun v _ => by
      simp only [crossing,map_smul,LinearMap.trace_id,smul_eq_mul]
      simp only [paths,rank_ofRanks,size]
      cases hu : D.N a.1 a.1 u <;> cases hv : D.N a.2 a.2 v
      · simp [(h.support _ _ _ hu).1]
      · simp [(h.support _ _ _ hu).1]
      · simp [(h.support _ _ _ hv).2]
      · simp; ring

end
end WeylLib.Chiral.Symbols
