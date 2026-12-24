import Mathlib.LinearAlgebra.Matrix.Kronecker
import WeylLib.TwistedCenter
import Mathlib.LinearAlgebra.Dimension.Finrank

namespace WeylLib.StringNet
noncomputable section

variable {I : Type} [Fintype I]

abbrev Tensor (I : Type) := I → I → I → I → I → I → ℂ

def PullsThrough (A M : Tensor I) : Prop :=
  ∀ a b c d u p q s t, A p c d u q s * M a b s u p t =
    ∑ x, M a b c q p x * M a x d u q t * A b c d t x s

def loop [DecidableEq I] (A : Tensor I) (i : I) : Tensor I :=
  fun a b c d u v => if a = i then A a b c d u v else 0

theorem loop_iff [DecidableEq I] (A : Tensor I) :
    (∀ i, PullsThrough A (loop A i)) ↔ PullsThrough A A := by
  constructor
  · intro h a b c d u p q s t
    simpa [loop] using h a a b c d u p q s t
  · intro h i a b c d u p q s t
    by_cases ha : a = i
    · simpa [loop, ha] using h a b c d u p q s t
    · simp [loop, ha]

variable {G : Type} [Group G] [DecidableEq G] [Fintype G]

def pointed (ω : Cohomology.Twist G) : Tensor G :=
  fun a b c d p q =>
    if p = a*b ∧ q = b*c ∧ d = a*b*c then ↑(ω.phase a b c) else 0

theorem pointed_pulls (ω : Cohomology.Twist G) (i : G) :
    PullsThrough (pointed ω) (loop (pointed ω) i) := by
  suffices h : PullsThrough (pointed ω) (pointed ω) from (loop_iff _).mpr h i
  intro a b c d u p q s t
  rw [Finset.sum_eq_single_of_mem (b*c) (Finset.mem_univ _) (fun x _ hx => by simp [pointed,hx])]
  have he := congrArg (fun z : ℂˣ => (z : ℂ)) (ω.cocycle a b c d)
  simp only [Units.val_mul] at he
  by_cases hp : p = a*b
  · subst p
    by_cases hq : q = a*b*c
    · subst q
      by_cases hs : s = c*d
      · subst s
        by_cases ht : t = b*(c*d)
        · subst t
          by_cases hu : u = a*(b*(c*d))
          · subst u
            simp [pointed, mul_assoc]
            exact he.symm.trans (by ac_rfl)
          · simp [pointed, mul_assoc,hu]
        · simp [pointed, mul_assoc,ht]
      · simp [pointed, hs]
    · simp [pointed, hq]
  · simp [pointed, hp]

variable {A : Type} [Ring A] [Algebra ℂ A]

namespace Loop
open Matrix
open scoped Kronecker
variable {P D E : Type} [Fintype P] [Fintype D] [Fintype E] [DecidableEq D] [DecidableEq E]

def chain (T : P → P → Matrix D D ℂ) :
    (n : ℕ) → (Fin n → P) → (Fin n → P) → Matrix D D ℂ
  | 0, _, _ => 1
  | n+1, x, y => T (x 0) (y 0) * chain T n (Fin.tail x) (Fin.tail y)

def close (T : P → P → Matrix D D ℂ) (n : ℕ) : Matrix (Fin n → P) (Fin n → P) ℂ :=
  Matrix.of fun x y => (chain T n x y).trace

def stack (T : P → P → Matrix D D ℂ) (U : P → P → Matrix E E ℂ)
    (x z : P) : Matrix (D × E) (D × E) ℂ := ∑ y, T x y ⊗ₖ U y z

theorem convolution (T : P → P → Matrix D D ℂ) (U : P → P → Matrix E E ℂ)
    (n : ℕ) (x z : Fin n → P) :
    chain (stack T U) n x z = ∑ y, chain T n x y ⊗ₖ chain U n y z := by
  induction n with
  | zero => simp [chain]
  | succ n ih =>
    rw [chain,ih,← Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (n+1) => P)),Fintype.sum_prod_type]
    unfold stack
    rw [Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro y _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro w _
    simp [chain,Fin.consEquiv,mul_kronecker_mul]

theorem close_stack (T : P → P → Matrix D D ℂ) (U : P → P → Matrix E E ℂ) (n : ℕ) :
    close T n * close U n = close (stack T U) n := by
  ext x z
  simp [close,Matrix.mul_apply,convolution,Matrix.trace_sum,trace_kronecker]

variable {J : Type} [Fintype J] {V : J → Type} [∀ j, Fintype (V j)] [∀ j, DecidableEq (V j)]

theorem fusion (T : P → P → Matrix D D ℂ) (U : P → P → Matrix E E ℂ)
    (W : ∀ j, P → P → Matrix (V j) (V j) ℂ)
    (L : ∀ j, Matrix (D × E) (V j) ℂ) (R : ∀ j, Matrix (V j) (D × E) ℂ)
    (split : ∀ j, R j * L j = 1)
    (site : ∀ x y, stack T U x y = ∑ j, L j * W j x y * R j)
    (slide : ∀ j x y, stack T U x y * L j = L j * W j x y)
    (n : ℕ) : close T (n+1) * close U (n+1) = ∑ j, close (W j) (n+1) := by
  have contract (m : ℕ) (x y : Fin (m+1) → P) :
      chain (stack T U) (m+1) x y = ∑ j, L j * chain (W j) (m+1) x y * R j := by
    induction m with
    | zero => simpa [chain] using site (x 0) (y 0)
    | succ m ih =>
      rw [chain,ih,Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      conv => rhs; rw [chain]
      rw [← Matrix.mul_assoc,← Matrix.mul_assoc,slide,Matrix.mul_assoc (L j)]
  rw [close_stack]
  ext x y
  simp only [close,Matrix.of_apply,contract,Matrix.trace_sum,Matrix.sum_apply]
  apply Finset.sum_congr rfl
  intro j _
  rw [Matrix.trace_mul_comm,← Matrix.mul_assoc,split,Matrix.one_mul]

theorem exchange (T : P → P → Matrix D D ℂ) (U : P → P → Matrix E E ℂ)
    (L : Matrix (D × E) (E × D) ℂ) (R : Matrix (E × D) (D × E) ℂ)
    (lr : L * R = 1) (rl : R * L = 1)
    (slide : ∀ x y, stack T U x y * L = L * stack U T x y) (n : ℕ) :
    Commute (close T n) (close U n) := by
  have move (m : ℕ) (x y : Fin m → P) :
      chain (stack T U) m x y * L = L * chain (stack U T) m x y := by
    induction m with
    | zero => simp [chain]
    | succ m ih =>
      conv => rhs; rw [chain]
      rw [chain,Matrix.mul_assoc,ih,← Matrix.mul_assoc,slide,Matrix.mul_assoc]
  rw [Commute,SemiconjBy,close_stack,close_stack]
  ext x y
  simp only [close,Matrix.of_apply]
  calc
    _ = ((chain (stack T U) n x y * L) * R).trace := by
      rw [Matrix.mul_assoc,lr,Matrix.mul_one]
    _ = _ := by rw [move,Matrix.trace_mul_comm,← Matrix.mul_assoc,rl,Matrix.one_mul]

end Loop

structure Plaquette (I A : Type) [Fintype I] [Ring A] [Algebra ℂ A] where
  op : I → A
  dim : I → ℂ
  mult : I → I → I → ℕ
  fusion : ∀ i j, op i * op j = ∑ k, (mult i j k : ℂ) • op k
  regular : ∀ i k, ∑ j, dim j * (mult i j k : ℂ) = dim i * dim k
  nonzero : ∑ i, dim i * dim i ≠ 0

namespace Plaquette
variable (p : Plaquette I A)

def ofLocal {P : Type} [Fintype P] [DecidableEq P]
    {D : I → Type} [∀ i, Fintype (D i)] [∀ i, DecidableEq (D i)]
    (T : ∀ i, P → P → Matrix (D i) (D i) ℂ)
    (d : I → ℂ) (m : I → I → I → ℕ)
    (reg : ∀ i k, ∑ j, d j * (m i j k : ℂ) = d i * d k)
    (nz : ∑ i, d i * d i ≠ 0)
    (L : ∀ i j k, Fin (m i j k) → Matrix (D i × D j) (D k) ℂ)
    (R : ∀ i j k, Fin (m i j k) → Matrix (D k) (D i × D j) ℂ)
    (split : ∀ i j k a, R i j k a * L i j k a = 1)
    (site : ∀ i j x y, Loop.stack (T i) (T j) x y =
      ∑ k, ∑ a, L i j k a * T k x y * R i j k a)
    (slide : ∀ i j k a x y, Loop.stack (T i) (T j) x y * L i j k a = L i j k a * T k x y)
    (n : ℕ) : Plaquette I (Matrix (Fin (n+1) → P) (Fin (n+1) → P) ℂ) where
  op i := Loop.close (T i) (n+1)
  dim := d
  mult := m
  regular := reg
  nonzero := nz
  fusion i j := by
    rw [Loop.fusion (J := Σ k, Fin (m i j k)) (V := fun s => D s.1) (T i) (T j)
      (fun s => T s.1) (fun s => L i j s.1 s.2) (fun s => R i j s.1 s.2)
      (fun s => split i j s.1 s.2) (by intro x y; rw [Fintype.sum_sigma]; exact site i j x y)
      (fun s => slide i j s.1 s.2), Fintype.sum_sigma]
    apply Finset.sum_congr rfl
    intro k _
    change ∑ _ : Fin (m i j k), Loop.close (T k) (n+1) = _
    rw [Finset.sum_const,Finset.card_univ,Fintype.card_fin,Nat.cast_smul_eq_nsmul]

def weighted := ∑ i, p.dim i • p.op i

def projector := (∑ i, p.dim i * p.dim i)⁻¹ • p.weighted

theorem absorb (i : I) : p.op i * p.weighted = p.dim i • p.weighted := by
  simp only [weighted, Finset.mul_sum, mul_smul_comm, p.fusion, Finset.smul_sum, smul_smul]
  rw [Finset.sum_comm]
  simp only [← Finset.sum_smul, p.regular]

theorem idempotent : p.projector * p.projector = p.projector := by
  have h : p.weighted * p.weighted = (∑ i, p.dim i * p.dim i) • p.weighted := by
    conv => lhs; lhs; unfold weighted
    simp only [Finset.sum_mul, smul_mul_assoc, absorb, smul_smul, Finset.sum_smul]
  rw [projector, smul_mul_assoc, mul_smul_comm, h, smul_smul, smul_smul, mul_assoc, inv_mul_cancel₀ p.nonzero, mul_one]

theorem adjacent (q : Plaquette I A) (h : ∀ i j, Commute (p.op i) (q.op j)) :
    Commute p.projector q.projector := by
  show p.projector * q.projector = q.projector * p.projector
  simp only [projector, weighted, Finset.sum_mul, Finset.mul_sum, smul_mul_assoc, mul_smul_comm,
    Finset.smul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_congr rfl
  intro i _
  rw [(h j i).eq]
  simp only [smul_smul]
  congr 1
  ac_rfl

end Plaquette

variable {V W : Type} [AddCommGroup V] [Module ℂ V] [AddCommGroup W] [Module ℂ W]

theorem lu_rank (P : V →ₗ[ℂ] V) (Q : W →ₗ[ℂ] W) (U : V ≃ₗ[ℂ] W)
    (h : ∀ x, U (P x) = Q (U x)) :
    Module.finrank ℂ (LinearMap.range P) = Module.finrank ℂ (LinearMap.range Q) := by
  have hr : (LinearMap.range P).map U.toLinearMap = LinearMap.range Q := by
    ext y
    constructor
    · rintro ⟨_,⟨x,rfl⟩,rfl⟩
      exact ⟨U x,(h x).symm⟩
    · rintro ⟨x,rfl⟩
      exact ⟨P (U.symm x),⟨_,rfl⟩,by simp [h]⟩
  rw [← hr]
  exact (U.submoduleMap (LinearMap.range P)).finrank_eq

theorem lu_twist_multiplicity (T : V →ₗ[ℂ] V) (S : W →ₗ[ℂ] W)
    (U : V ≃ₗ[ℂ] W) (h : ∀ x, U (T x) = S (U x)) (z : ℂ) :
    Module.finrank ℂ (LinearMap.ker (T - z • LinearMap.id)) =
      Module.finrank ℂ (LinearMap.ker (S - z • LinearMap.id)) := by
  have he : (LinearMap.ker (T - z • LinearMap.id)).map U.toLinearMap =
      LinearMap.ker (S - z • LinearMap.id) := by
    ext y
    obtain ⟨x,rfl⟩ := U.surjective y
    rw [Submodule.mem_map]
    simp only [LinearEquiv.coe_coe, U.injective.eq_iff, LinearMap.mem_ker,
      LinearMap.sub_apply, LinearMap.smul_apply, LinearMap.id_apply, sub_eq_zero, ← h,
      ← U.map_smul]
    simp
  rw [← he]
  exact (U.submoduleMap _).finrank_eq

def circuit : List (V ≃ₗ[ℂ] V) → V ≃ₗ[ℂ] V
  | [] => LinearEquiv.refl ℂ V
  | u :: us => u.trans (circuit us)

def evolve : List (V ≃ₗ[ℂ] V) → Module.End ℂ V → Module.End ℂ V
  | [], P => P
  | u :: us, P => evolve us (u.toLinearMap.comp (P.comp u.symm.toLinearMap))

theorem circuit_action (us : List (V ≃ₗ[ℂ] V)) (P : Module.End ℂ V) (x : V) :
    circuit us (P x) = evolve us P (circuit us x) := by
  induction us generalizing P x with
  | nil => rfl
  | cons u us ih =>
    simpa [circuit,evolve] using ih (u.toLinearMap.comp (P.comp u.symm.toLinearMap)) (u x)

theorem circuit_invariants (us : List (V ≃ₗ[ℂ] V)) (P T : Module.End ℂ V) (z : ℂ) :
    Module.finrank ℂ (LinearMap.range P) = Module.finrank ℂ (LinearMap.range (evolve us P)) ∧
    Module.finrank ℂ (LinearMap.ker (T - z • LinearMap.id)) =
      Module.finrank ℂ (LinearMap.ker (evolve us T - z • LinearMap.id)) :=
  ⟨lu_rank P _ (circuit us) (circuit_action us P),
    lu_twist_multiplicity T _ (circuit us) (circuit_action us T) z⟩

omit [DecidableEq G] [Fintype G] in
theorem associator_class (ω η : Cohomology.Twist G) (J : G → G → ℂˣ)
    (coherence : ∀ a b c, η.phase a b c * J (a*b) c * J a b =
      ω.phase a b c * J b c * J a (b*c)) :
    ∀ a b c, η.phase a b c = ω.phase a b c * Cohomology.coboundary J a b c := by
  intro a b c
  rw [Cohomology.coboundary, ← mul_div_assoc, eq_div_iff_mul_eq']
  simpa only [mul_assoc] using coherence a b c

end
end WeylLib.StringNet
