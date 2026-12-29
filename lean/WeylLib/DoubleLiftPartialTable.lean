import WeylLib.DoubleLiftPartial
import WeylLib.DoubleAlgebraCertificate

/-!
# Pairings given by finite tables

The projection and the exponents of the pairing are finite tables, so every
law of a pairing is a finite check in the kernel.
-/
namespace WeylLib.Topo.DoubleRep
open WeylLib.Ribbon.Loop RibbonCheck BoundaryData
noncomputable section

/-- The k-th power of the generator of order n, with a rational coefficient. -/
def monomial (n k : ℕ) (c : ℚ) : Value := List.replicate (k % n) 0 ++ [c]

lemma monomial_eval {n : ℕ} (hn : n ≠ 0) (k : ℕ) (c : ℚ) :
    Scalar.eval (root n : ℂ) (monomial n k c) = (c : ℂ) * (root n : ℂ) ^ k := by
  have h := congrArg Units.val (power_root hn k)
  simp only [Units.val_pow_eq_pow_val] at h
  rw [monomial,Scalar.append,Scalar.zero,List.length_replicate,h]
  simp [Scalar.eval,mul_comm]

lemma root_pow_eq_one {n : ℕ} (hn : n ≠ 0) {k : ℕ} (h : root n ^ k = 1) : k % n = 0 := by
  apply Nat.mod_eq_zero_of_dvd
  apply (Complex.isPrimitiveRoot_exp n hn).dvd_of_pow_eq_one
  exact (Units.val_pow_eq_pow_val _ _).symm.trans (congrArg Units.val h)

/-- Exponents e of a pairing on the kernel of proj, for a root of order n.
The kernel has the given size. -/
structure PairingTable (G : Type) [Group G] where
  proj : G →* G
  e : G → G → ℕ
  n : ℕ
  size : ℕ

namespace PairingTable
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] (T : PairingTable G)

/-- Kernel component in the form l * a. -/
def key (x : G) : G := (T.proj x)⁻¹ * x

/-- Kernel component in the form a * l. -/
def left (x : G) : G := x * (T.proj x)⁻¹

/-- The finite laws of a splitting with an invariant pairing. -/
structure Valid : Prop where
  pos : T.n ≠ 0
  idem : ∀ a, T.proj (T.proj a) = T.proj a
  comm : ∀ a b, T.proj a = 1 → T.proj b = 1 → a * b = b * a
  mul : ∀ a b c, T.proj a = 1 → T.proj b = 1 → T.proj c = 1 →
    T.e (a * b) c % T.n = (T.e a c + T.e b c) % T.n
  symm : ∀ a b, T.proj a = 1 → T.proj b = 1 → T.e a b = T.e b a
  invariant : ∀ a b t, T.proj a = 1 → T.proj b = 1 →
    T.e (source a t) (source b t) = T.e a b
  nondegenerate : ∀ a, T.proj a = 1 → (∀ c, T.proj c = 1 → T.e a c % T.n = 0) → a = 1
  card : Fintype.card {c // T.proj c = 1} = T.size

variable {T}

/-- The pairing of a valid table. -/
def Valid.pairing (h : T.Valid) : Pairing G where
  proj := T.proj
  idem := h.idem
  comm := h.comm
  β a b := root T.n ^ T.e a b
  mul a b c ha hb hc := by
    rw [← power_root h.pos,h.mul a b c ha hb hc,power_root h.pos,pow_add]
  symm a b ha hb := by rw [h.symm a b ha hb]
  invariant a b t ha hb := by rw [h.invariant a b t ha hb]
  nondegenerate a ha all :=
    h.nondegenerate a ha fun c hc => root_pow_eq_one h.pos (all c hc)

lemma Valid.size_eq (h : T.Valid) : h.pairing.size = T.size := h.card

end PairingTable
end
end WeylLib.Topo.DoubleRep
