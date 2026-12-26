import WeylLib.Gauge
import WeylLib.DoubleAlgebra

/-!
# Finite-group lattice claims

The terms below are the matrices of the gauge language, over ℂ.
A model has separate families for the bulk vertices, faces, boundary
vertices, and boundary edges. Keeping these separate prevents cancellation
in the Hamiltonian from hiding a noncommuting summand.
-/
namespace WeylLib.Gauge
open Matrix
noncomputable section

variable {G V E P : Type} [Group G] [Fintype G] [DecidableEq G] [Fintype E] [DecidableEq E]
abbrev Mat (E G : Type) := Matrix (E → G) (E → G) ℂ

def Projector (A : Mat E G) := Aᴴ = A ∧ A * A = A
def Unitary (A : Mat E G) := Aᴴ * A = 1 ∧ A * Aᴴ = 1
def Representation (f : G → Mat E G) := f 1 = 1 ∧ ∀ x y, f x * f y = f (x * y)

variable (Λ : Lattice V E P) (K : Subgroup G) [DecidablePred (· ∈ K)]

def bulk (v : V) : Mat E G :=
  (Fintype.card G : ℂ)⁻¹ • ∑ g : G, vertexOp Λ v g
def average (v : V) : Mat E G :=
  (Fintype.card K : ℂ)⁻¹ • ∑ x : G, if x ∈ K then vertexOp Λ v x else 0
def edge (l : E) : Mat E G :=
  ∑ x : G, if x ∈ K then ketbra l x x else 0

lemma average_eq (v : V) :
    average Λ K v = (Fintype.card K : ℂ)⁻¹ • ∑ x : K, vertexOp Λ v x.val := by
  unfold average
  rw [← Finset.sum_filter]
  congr 1
  exact Finset.sum_subtype _ (p := fun x => x ∈ K) (by simp) _

lemma vertex_entry {v : V} (hv : Λ.SimpleAt v) (x : G) (a b : E → G) :
    vertexOp (R := ℂ) Λ v x a b = if b = gauge Λ v x a then 1 else 0 := by
  have h := congrArg (fun T => T (Pi.single b (1 : ℂ)) a) (toLin_vertexOp (R := ℂ) Λ hv x)
  simp only [Matrix.toLinAlgEquiv'_apply, Matrix.mulVec_single_one, LinearMap.funLeft_apply] at h
  rw [Matrix.col_apply] at h
  rw [h, Pi.single_apply]
  simp [eq_comm]

lemma vertex_adjoint {v : V} (hv : Λ.SimpleAt v) (x : G) :
    (vertexOp (R := ℂ) Λ v x)ᴴ = vertexOp Λ v x⁻¹ := by
  rw [← vertexOp_transpose Λ hv]
  ext a b
  simp only [conjTranspose_apply,transpose_apply,vertex_entry Λ hv]
  split <;> simp

lemma vertex_unitary {v : V} (hv : Λ.SimpleAt v) (x : G) :
    Unitary (vertexOp Λ v x) := by
  unfold Unitary
  rw [vertex_adjoint Λ hv,vertexOp_mul Λ hv,vertexOp_mul Λ hv,
    inv_mul_cancel,mul_inv_cancel,vertexOp_one Λ hv,one_smul]
  exact ⟨rfl,rfl⟩

lemma vertex_representation {v : V} (hv : Λ.SimpleAt v) :
    Representation (G := G) (vertexOp Λ v) :=
  ⟨by rw [vertexOp_one Λ hv,one_smul],vertexOp_mul Λ hv⟩

omit [Group G] in
lemma project_diagonal (S : (E → G) → Prop) [DecidablePred S] :
    Projector (diagonal fun c => if S c then 1 else 0 : Mat E G) := by
  constructor
  · ext a b
    by_cases h : a = b
    · subst b
      simp
    · simp [h,Ne.symm h]
  · rw [diagonal_mul_diagonal]
    congr 1
    funext a
    split <;> simp

lemma edge_eq (l : E) : edge K l = diagonal (fun c => if c l ∈ K then 1 else 0) := by
  apply eq_of_toLin
  rw [edge,toLin_diag]
  apply LinearMap.ext
  intro f
  funext c
  simp only [toLinAlgEquiv'_apply,mulVec_diagonal,diagLin_apply]
  split <;> simp

lemma edge_projector (l : E) : Projector (edge K l) := by
  rw [edge_eq]
  exact project_diagonal _

lemma face_projector (p : P) : Projector (G := G) (holProj Λ p) :=
  project_diagonal _

omit [Group G] in
lemma mean_projector {H : Type} [Group H] [Fintype H] (f : H → Mat E G)
    (mul : ∀ a b, f a * f b = f (a*b)) (adj : ∀ a, (f a)ᴴ = f a⁻¹) :
    Projector ((Fintype.card H : ℂ)⁻¹ • ∑ a, f a) := by
  constructor
  · rw [conjTranspose_smul,conjTranspose_sum]
    simp only [adj,star_inv₀,star_natCast]
    exact congrArg ((Fintype.card H : ℂ)⁻¹ • ·) (Equiv.sum_comp (Equiv.inv H) f)
  · have perm (a : H) : f a * (∑ b, f b) = ∑ b, f b := by
      rw [Finset.mul_sum]
      simp only [mul]
      exact Equiv.sum_comp (Equiv.mulLeft a) f
    rw [smul_mul_assoc,mul_smul_comm,Finset.sum_mul]
    simp only [perm,Finset.sum_const,Finset.card_univ,← Nat.cast_smul_eq_nsmul ℂ,smul_smul]
    rw [inv_mul_cancel₀ (by simp),mul_one]

lemma average_projector {v : V} (hv : Λ.SimpleAt v) : Projector (average Λ K v) := by
  rw [average_eq]
  exact mean_projector _ (fun a b => vertexOp_mul Λ hv a.val b.val)
    (fun a => vertex_adjoint Λ hv a.val)

lemma bulk_projector {v : V} (hv : Λ.SimpleAt v) : Projector (G := G) (bulk Λ v) :=
  mean_projector _ (vertexOp_mul Λ hv) (vertex_adjoint Λ hv)

lemma average_commute {v w : V} (hv : Λ.Apart v w) (J : Subgroup G) [DecidablePred (· ∈ J)] :
    Commute (average Λ K v) (average Λ J w) := by
  unfold average
  apply Commute.smul_left
  apply Commute.smul_right
  apply commute_sum_mem_left
  intro x _
  apply commute_sum_mem_right
  exact fun y _ => vertexOp_commute Λ hv x y

lemma average_face {v : V} {p : P} (hv : Λ.SimpleAt v) (hp : Λ.ClosedAt v p) :
    Commute (average Λ K v) (holProj Λ p) := by
  unfold average
  apply Commute.smul_left
  apply commute_sum_mem_left
  exact fun x _ => vertexOp_commute_holProj Λ hv hp x

lemma average_edge (v : V) (l : E) : Commute (average Λ K v) (edge K l) := by
  unfold average
  apply Commute.smul_left
  apply commute_sum_mem_left
  exact fun _ hx => vertexOp_commute_diag_mem Λ K v l hx

lemma average_away {v : V} {l : E} (hw : Λ.Away v l) (J : Subgroup G)
    [DecidablePred (· ∈ J)] : Commute (average Λ K v) (edge J l) := by
  unfold average
  apply Commute.smul_left
  apply commute_sum_mem_left
  exact fun x _ => vertexOp_commute_diag Λ J hw x

local instance : DecidablePred (· ∈ (⊤ : Subgroup G)) := fun _ => isTrue trivial

lemma average_top (v : V) : average Λ (⊤ : Subgroup G) v = bulk Λ v := by
  simp [average,bulk]

/-- The four term families before summing the Hamiltonian. -/
structure Families (V E P G : Type) where
  interior : V → Mat E G
  face : P → Mat E G
  vertex : V → Mat E G
  label : E → Mat E G

def standard : Families V E P G :=
  ⟨bulk Λ,holProj Λ,average Λ K,edge K⟩

section

variable [DecidablePred (· ∈ Λ.bdyV)]

abbrev Term := V ⊕ P ⊕ {e : E // e ∈ Λ.bdyE}

def Families.atCell (A : Families V E P G) : Term Λ → Mat E G
  | .inl v => if v ∈ Λ.bdyV then A.vertex v else A.interior v
  | .inr (.inl p) => A.face p
  | .inr (.inr e) => A.label e.val

def Families.Commuting (A : Families V E P G) :=
  ∀ i j, Commute (A.atCell Λ i) (A.atCell Λ j)

set_option maxHeartbeats 1200000 in
lemma commuting (wf : Λ.WellFormed)
    (bd : ∀ v l, v ∉ Λ.bdyV → l ∈ Λ.bdyE → Λ.Away v l) :
    (standard Λ K).Commuting Λ := by
  have vf (v : V) (p : P) :
      Commute ((standard Λ K).atCell Λ (.inl v)) (holProj Λ p) := by
    simp only [Families.atCell,standard]
    split
    · exact average_face Λ K (wf.simple _) (wf.closed _ _)
    · rw [← average_top]
      exact average_face Λ _ (wf.simple _) (wf.closed _ _)
  have ve (v : V) (l : {e : E // e ∈ Λ.bdyE}) :
      Commute ((standard Λ K).atCell Λ (.inl v)) (edge K l.val) := by
    simp only [Families.atCell,standard]
    split
    · exact average_edge Λ K _ _
    next h =>
      rw [← average_top]
      exact average_away Λ _ (bd _ _ h l.property) K
  rintro (v|p|l) (w|q|m)
  · by_cases eq : v = w
    · subst w
      exact Commute.refl _
    simp only [Families.atCell,standard,← average_top]
    split_ifs <;> exact average_commute Λ _ (wf.apart _ _ eq) _
  · exact vf _ _
  · exact ve _ _
  · exact (vf _ _).symm
  · exact holProj_commute Λ _ _
  · exact holProj_commute_diag Λ _ K _
  · exact (ve _ _).symm
  · exact (holProj_commute_diag Λ _ K _).symm
  · exact diag_commute_diag K K _ _

end

lemma edge_test (l : E) (g : G) :
    edge K l * ketbra l g g ≠ 0 ↔ g ∈ K := by
  rw [edge_eq]
  constructor
  · intro nz
    by_contra bad
    apply nz
    ext a b
    rw [diagonal_mul,ketbra]
    by_cases eq : a l = g
    · simp [eq,bad]
    · simp [eq]
  · intro hg eq
    have e := congrArg (fun M : Mat E G => M (fun _ => g) (fun _ => g)) eq
    simp [diagonal_mul,ketbra,hg] at e

lemma vertex_test {v : V} (hv : Λ.SimpleAt v) {l : E} (ho : l ∈ Λ.out v)
    (hi : l ∉ Λ.into v) (g : G) :
    vertexOp Λ v g * average Λ K v = average Λ K v ↔ g ∈ K := by
  rw [average_eq,mul_smul_comm,Finset.mul_sum]
  simp only [vertexOp_mul Λ hv]
  constructor
  · intro eq
    let a : E → G := fun _ => 1
    have free (x : G) : a = gauge Λ v x a ↔ x = 1 := by
      constructor
      · intro h
        have e := congrFun h l
        simpa [gauge,a,ho,hi,eq_comm] using e
      · rintro rfl
        funext e; simp [gauge]
    by_contra bad
    have ne (x : K) : g * x.val ≠ 1 := fun h =>
      bad ((eq_inv_of_mul_eq_one_left h).symm ▸ K.inv_mem x.property)
    have e := congrArg (fun M : Mat E G => M a a) eq
    simp only [Matrix.smul_apply,Matrix.sum_apply,vertex_entry Λ hv,free] at e
    have one (x : K) : x.val = 1 ↔ x = 1 := ⟨fun h => Subtype.ext h,fun h => h ▸ rfl⟩
    simp [ne,one] at e
    exact (show (Fintype.card K : ℂ) ≠ 0 by simp) e.symm
  · intro hg
    exact congrArg ((Fintype.card K : ℂ)⁻¹ • ·)
      (Equiv.sum_comp (Equiv.mulLeft (⟨g,hg⟩ : K)) fun x => vertexOp Λ v x.val)

open Topo
/-- The untwisted boundary selected by the two microscopic tests. -/
def boundaryData : DoubleRep.BoundaryData G where
  H := K
  ω _ _ := 1
  cocycle := by simp
  normalized := by simp

def Families.Condenses (A : Families V E P G) (action : V → G → Mat E G)
    (B : LagrangianAlgebra (DoubleRep G)) :=
  ∃ D : DoubleRep.BoundaryData G, D.A = B ∧ (∀ x y, D.ω x y = 1) ∧
    (∀ l g, A.label l * ketbra l g g ≠ 0 ↔ g ∈ D.H) ∧
    (∀ v l, l ∈ Λ.out v → l ∉ Λ.into v → ∀ g, action v g * A.vertex v = A.vertex v ↔ g ∈ D.H)

lemma condenses (wf : Λ.WellFormed) :
    (standard Λ K).Condenses Λ (vertexOp Λ) (boundaryData K).A :=
  ⟨boundaryData K,rfl,fun _ _ => rfl,edge_test K,
    fun _ _ ho hi => vertex_test Λ K (wf.simple _) ho hi⟩
end
end WeylLib.Gauge
