import WeylLib.ChiralModules
import WeylLib.ChiralScalar

namespace WeylLib.Chiral
open WeylLib.Topo.DoubleRep Entry
local infix:50 " ≐ " => Entry.Same

/-- Multiplicity-free input. Arrays are indexed lexicographically. For
a paired change of basis (F,G) the channel arguments are in the same order. -/
structure Packed (p : Polynomial) where
  alphabet : Array (Entry p)
  digits : ℕ

def Packed.read {p : Polynomial} (v : Packed p) (i : ℕ) : Entry p :=
  v.alphabet[(v.digits / 256 ^ i) % 256]?.getD 0

structure Input (p : Polynomial) (r : ℕ) where
  fusion : Array Bool
  assoc : Packed p
  inverse : Packed p
  braid : Array (Entry p)
  dims : Array (Entry p)
  twists : Array (Entry p)
  caps : Array (Entry p)

namespace Input
variable {p : Polynomial} {r : ℕ} [NeZero r] (C : Input p r)

def triple (a b c : Fin r) := (a.val * r + b.val)*r + c.val
def key (a b c d e f : Fin r) := triple a b c * (r*r*r) + triple d e f
def N (a b c : Fin r) := C.fusion[triple a b c]?.getD false
def F (a b c d e f : Fin r) := C.assoc.read (key a b c d e f)
def G (a b c d e f : Fin r) := C.inverse.read (key a b c d e f)
def R (a b c : Fin r) := C.braid[triple a b c]?.getD 0
def dim (i : Fin r) := C.dims[i.val]?.getD 0
def cap (i : Fin r) := C.caps[i.val]?.getD 0
def twist (i : Fin r) := C.twists[i.val]?.getD 0

noncomputable def symbols (z : ℂ) : Symbols (Fin r) where
  N := C.N
  F a b c d e f := eval z (C.F a b c d e f)
  G a b c d e f := eval z (C.G a b c d e f)
  R a b c := eval z (C.R a b c)
  dim i := eval z (C.dim i)
  cap i := eval z (C.cap i)
  twist i := eval z (C.twist i)

abbrev UnitChecks :=
  (∀ s i, C.N 0 s i = true ↔ s = i) ∧
  (∀ s i, C.N s 0 i = true ↔ s = i) ∧
  (∀ j s i, C.N j s i = true → C.G 0 j s i j i = 1) ∧
  (∀ i, C.F 0 0 i i 0 i * C.cap 0 ≐ 1) ∧
  (∀ i j e, total (fun s => (C.F j j i i 0 s * C.cap j) *
      (C.G j j i i e s * C.F j j j j e 0)) ≐ if e = 0 then 1 else 0)

abbrev Support :=
  ∀ a j s k l i, C.G a j s k l i ≠ 0 →
    C.N j s i = true ∧ C.N l s k = true ∧ C.N a i k = true ∧ C.N a j l = true

abbrev SupportF :=
  ∀ a j s k l i, C.F a j s k l i ≠ 0 →
    C.N j s i = true ∧ C.N l s k = true ∧ C.N a i k = true ∧ C.N a j l = true

abbrev MixedPentagon (a : Fin r) :=
  ∀ j s i, C.N j s i = true → ∀ b k, C.N b i k = true →
    ∀ l, C.N b j l = true → ∀ m, C.N a k m = true →
    ∀ n, C.N a l n = true → C.N n s m = true →
    C.G a l s m n k * C.G b j s k l i ≐
      total (fun e => C.G a b i m e k * C.F a b j n e l * C.G e j s m n i)

variable {z : ℂ} (root : Scalar.eval z p.lower + z ^ p.lower.length = 0)

include root in
theorem recoupling (unit : C.UnitChecks) (sf : C.SupportF) (sg : C.Support)
    (mix : ∀ a, C.MixedPentagon a) : (C.symbols z).Recoupling := by
  refine ⟨unit.1,unit.2.1,?_,?_,?_,?_,?_⟩
  · intro a j s k l i h
    exact sg a j s k l i (fun he => h (by simp [symbols,he]))
  · intro j s i h
    simpa only [symbols, eval_one] using congrArg (eval z) (unit.2.2.1 j s i h)
  · intro a b i j k l m n s hi hm
    by_cases all : C.N a k m = true ∧ C.N a l n = true ∧ C.N b i k = true ∧ C.N b j l = true
    · simpa only [symbols, Symbols.coeff, eval_total, eval_mul root] using eval_same (z := z)
        (mix a j s i hi b k all.2.2.1 l all.2.2.2 m all.1 n all.2.1 hm)
    have lhs : C.G a l s m n k = 0 ∨ C.G b j s k l i = 0 := by
      by_contra! h
      exact all ⟨(sg _ _ _ _ _ _ h.1).2.2.1, (sg _ _ _ _ _ _ h.1).2.2.2,
        (sg _ _ _ _ _ _ h.2).2.2⟩
    simp only [symbols,Symbols.coeff]
    have zero : ∀ e, C.G a b i m e k = 0 ∨ C.F a b j n e l = 0 := by
      intro e
      by_contra! h
      have ha := sg _ _ _ _ _ _ h.1
      have hb := sf _ _ _ _ _ _ h.2
      exact all ⟨ha.2.2.1,hb.2.2.1,ha.1,hb.1⟩
    rw [Finset.sum_eq_zero (by intro e _; rcases zero e with h|h <;> simp [h])]
    rcases lhs with h|h <;> simp [h]
  · intro i
    simpa only [symbols,Symbols.weight,eval_one,eval_mul root] using
      eval_same (z := z) (unit.2.2.2.1 i)
  · intro i j e
    simpa only [symbols,Symbols.weight,Symbols.coeff,eval_one,eval_zero,eval_ite,
      eval_mul root, eval_total] using eval_same (z := z) (unit.2.2.2.2 i j e)

end Input
end WeylLib.Chiral
