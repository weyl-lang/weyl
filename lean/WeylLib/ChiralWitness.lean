import WeylLib.ChiralAlgebra

namespace WeylLib.Chiral
open WeylLib.Topo.DoubleRep Entry
local infix:50 " ≐ " => Entry.Same

/-- Additional candidate coefficients. All indices refer to the ordered
simple summands of the input, with the first index changing slowest. -/
structure Witness (p : Polynomial) where
  reverse : Array (Entry p)
  split : Array (Entry p)
  dims : Array (Entry p)
  spins : Array (Entry p)
  links : Array (Entry p)
  order : Entry p

namespace Input
variable {p : Polynomial} {r : ℕ} [NeZero r] (C : Input p r) (W : Witness p)

def sectionAt (x y u : Fin r) := W.split[triple x y u]?.getD 0
def rev (x y u : Fin r) := W.reverse[triple x y u]?.getD 0
def bulkDim (x y : Fin r) := W.dims[x.val * r + y.val]?.getD 0
def spin (x y : Fin r) := W.spins[x.val * r + y.val]?.getD 0
def link (a b c d : Fin r) := W.links[triple a b c * r + d.val]?.getD 0

abbrev InverseCheck (a : Fin r) :=
  ∀ b c d e g, (total (fun f => C.F a b c d e f * C.G a b c d g f) ≐
      if e = g ∧ C.N a b e = true ∧ C.N e c d = true then 1 else 0) ∧
    (total (fun f => C.G a b c d f e * C.F a b c d f g) ≐
      if e = g ∧ C.N b c e = true ∧ C.N a e d = true then 1 else 0)

abbrev SplitCheck :=
  (∀ x y u : Fin r, C.N x y u = false → sectionAt W x y u = 0) ∧
  (∀ u : Fin r, total (fun x => total (fun y => sectionAt W x y u)) ≐ 1) ∧
  (∀ x y u, C.N x y u = true → ∀ v, C.N x y v = true →
    ∀ z w, C.N z w u = true → C.N z w v = true →
      (total (fun t => sectionAt W t w y * C.G x t w u z y * C.F x t w v z y) ≐
        if u = v then sectionAt W z w u else 0) ∧
      (total (fun t => sectionAt W z t x * C.F z t y u x w * C.G z t y v x w) ≐
        if u = v then sectionAt W z w u else 0))

variable {z : ℂ} (root : Scalar.eval z p.lower + z ^ p.lower.length = 0)

omit [NeZero r] in
include root in
theorem inverses (h : ∀ a, C.InverseCheck a) : (C.symbols z).Inverses := by
  constructor
  · intro a b c d e g
    have eqn := eval_same (z := z) (h a b c d e g).1
    simp only [symbols,Symbols.leftPath,eval_total,eval_mul root,eval_ite,eval_one,eval_zero] at eqn ⊢
    rw [eqn]
    congr 1
  · intro a b c d e g
    have eqn := eval_same (z := z) (h a b c d e g).2
    simp only [symbols,Symbols.rightPath,eval_total,eval_mul root,eval_ite,eval_one,eval_zero] at eqn ⊢
    rw [eqn]
    congr 1

omit [NeZero r] in
include root in
theorem bimodule (h : C.SplitCheck W) :
    (C.symbols z).Section (fun x y u => eval z (sectionAt W x y u)) := by
  constructor
  · intro x y u hn
    rw [h.1 x y u hn, eval_zero]
  · intro u
    simpa only [eval_total,eval_one] using eval_same (z := z) (h.2.1 u)
  · intro x y t w u v hu hv htu htv
    simpa only [symbols,eval_total,eval_mul root,eval_ite,eval_zero]
      using eval_same (z := z) (h.2.2 x y u hu v hv t w htu htv).1
  · intro x y t w u v hu hv htu htv
    simpa only [symbols,eval_total,eval_mul root,eval_ite,eval_zero]
      using eval_same (z := z) (h.2.2 x y u hu v hv t w htu htv).2

end Input
end WeylLib.Chiral
