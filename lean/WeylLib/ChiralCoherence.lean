import WeylLib.ChiralWitness

/-!
The split skeleton has a copy of the unit line at each allowed vertex.
A basis of a bracketed tensor product is indexed by its internal channels.
We check the pentagon and both hexagons on every pair of paths, also in
the dual channel bases used in the second tensor factor.
-/
namespace WeylLib.Chiral
open WeylLib.Topo.DoubleRep Entry
local infix:50 " ≐ " => Entry.Same

abbrev Associator (L K : Type) := L → L → L → L → L → L → K
abbrev Crossing (L K : Type) := L → L → L → K

namespace Symbols
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] (D : Symbols L)

def Pentagon (A : Associator L ℂ) :=
  ∀ a b c d m e k l n, D.N a b e = true → D.N e c k = true → D.N k d m = true →
    D.N c d l = true → D.N b l n = true → D.N a n m = true →
    A e c d m k l * A a b l m e n =
      ∑ s, A a b c k e s * A a s d m k n * A b c d n s l

def Hexagon (A : Associator L ℂ) (R : Crossing L ℂ) :=
  ∀ a b c d e f, D.N a b e = true → D.N e c d = true →
      D.N c a f = true → D.N b f d = true →
    R a b e * A b a c d e f * R a c f =
      ∑ s, A a b c d e s * R a s d * A b c a d s f

/-- Vacuum and self-dual conventions. The cap has square d². In this
self-dual basis the pivotal sign can be negative, as for the semion.
The two snake contractions use opposite changes of basis. -/
structure Ribbon (B : Crossing L ℂ) : Prop where
  vacuum : D.dim 0 = 1
  dual : ∀ a b, D.N a b 0 = true ↔ a = b
  rotate : ∀ a b c, D.N a b c = D.N b c a
  commute : ∀ a b c, D.N a b c = D.N b a c
  triangle : ∀ a b c, D.N a b c = true →
    D.F a 0 b c a b = 1 ∧ D.G a 0 b c a b = 1
  snake : ∀ a, D.F a a a a 0 0 * D.cap a = 1 ∧ D.G a a a a 0 0 * D.cap a = 1 ∧
    D.cap a * D.cap a = D.dim a * D.dim a
  inverse : ∀ a b c, D.R a b c * B a b c = D.line a b c
  support : ∀ a b c, D.N a b c = false → D.R a b c = 0 ∧ B a b c = 0
  balance : ∀ a b c, D.N a b c = true →
      D.R a b c * D.R b a c * (D.twist a * D.twist b) = D.twist c

/-- B is the coefficientwise inverse of R on each admissible channel.
The inverse braiding has reversed arguments. The two hexagons for
the dual basis exchange the roles of R and B. -/
structure Coherent (B : Crossing L ℂ) : Prop where
  recouple : D.Recoupling
  inverses : D.Inverses
  ribbon : D.Ribbon B
  forward : D.Pentagon D.F
  backward : D.Pentagon D.G
  hexF : D.Hexagon D.F D.R
  hexF' : D.Hexagon D.F (Function.swap B)
  hexG : D.Hexagon D.G (Function.swap D.R)
  hexG' : D.Hexagon D.G B

end Symbols

namespace Input
variable {p : Polynomial} {r : ℕ} [NeZero r] (C : Input p r) (W : Witness p)

abbrev PentagonCheck (A : Associator (Fin r) (Entry p)) (a : Fin r) :=
  ∀ b e, C.N a b e = true → ∀ c k, C.N e c k = true → ∀ d m, C.N k d m = true →
    ∀ l, C.N c d l = true → ∀ n, C.N b l n = true → C.N a n m = true →
    A e c d m k l * A a b l m e n ≐
      total (fun s => A a b c k e s * A a s d m k n * A b c d n s l)

abbrev HexagonCheck (A : Associator (Fin r) (Entry p)) (R : Crossing (Fin r) (Entry p)) :=
  ∀ a b e, C.N a b e = true → ∀ c d, C.N e c d = true →
      ∀ f, C.N c a f = true → C.N b f d = true →
    R a b e * A b a c d e f * R a c f ≐
      total (fun s => A a b c d e s * R a s d * A b c a d s f)

abbrev RibbonCheck :=
  C.dim 0 = 1 ∧
  (∀ a b, C.N a b 0 = true ↔ a = b) ∧
  (∀ a b c, C.N a b c = C.N b c a) ∧
  (∀ a b c, C.N a b c = C.N b a c) ∧
  (∀ a b c, C.N a b c = true → C.F a 0 b c a b = 1 ∧ C.G a 0 b c a b = 1) ∧
  (∀ a, C.F a a a a 0 0 * C.cap a ≐ 1 ∧ C.G a a a a 0 0 * C.cap a ≐ 1 ∧
    C.cap a * C.cap a ≐ C.dim a * C.dim a) ∧
  (∀ a b c, C.R a b c * rev W a b c ≐ if C.N a b c then 1 else 0) ∧
  (∀ a b c, C.N a b c = false → C.R a b c = 0 ∧ rev W a b c = 0) ∧
  (∀ a b c, C.N a b c = true →
    C.R a b c * C.R b a c * (C.twist a * C.twist b) ≐ C.twist c)

variable {z : ℂ} (root : Scalar.eval z p.lower + z ^ p.lower.length = 0)

omit [NeZero r] in
include root in
theorem pentagon {A : Associator (Fin r) (Entry p)} (h : ∀ a, C.PentagonCheck A a) :
    (C.symbols z).Pentagon (fun a b c d e f => eval z (A a b c d e f)) := by
  intro a b c d m e k l n ha hb hc hd he hf
  simpa only [eval_mul root,eval_total] using eval_same (z := z)
    (h a b e ha c k hb d m hc l hd n he hf)

omit [NeZero r] in
include root in
theorem hexagon {A : Associator (Fin r) (Entry p)} {R : Crossing (Fin r) (Entry p)}
    (h : C.HexagonCheck A R) :
    (C.symbols z).Hexagon (fun a b c d e f => eval z (A a b c d e f))
      (fun a b c => eval z (R a b c)) := by
  intro a b c d e f ha hb hc hd
  simpa only [eval_mul root,eval_total] using eval_same (z := z)
    (h a b e ha c d hb f hc hd)

include root in
theorem ribbon (h : C.RibbonCheck W) :
    (C.symbols z).Ribbon (fun a b c => eval z (rev W a b c)) := by
  obtain ⟨h0,hd,hr,hc,ht,hs,hi,hz,hb⟩ := h
  refine ⟨?_,hd,hr,hc,?_,?_,?_,?_,?_⟩
  · simp [symbols,h0]
  · intro a b c h
    simp [symbols,(ht a b c h).1,(ht a b c h).2]
  · intro a
    refine ⟨?_,?_,?_⟩
    · simpa only [symbols,eval_mul root,eval_one] using eval_same (z := z) (hs a).1
    · simpa only [symbols,eval_mul root,eval_one] using eval_same (z := z) (hs a).2.1
    · simpa only [symbols,eval_mul root] using eval_same (z := z) (hs a).2.2
  · intro a b c
    have eqn := eval_same (z := z) (hi a b c)
    simp only [symbols,Symbols.line,eval_mul root,eval_ite,eval_one,eval_zero] at eqn ⊢
    rw [eqn]
    congr 1
  · intro a b c h
    simp [symbols,(hz a b c h).1,(hz a b c h).2]
  · intro a b c h
    simpa only [symbols,eval_mul root] using eval_same (z := z) (hb a b c h)

include root in
theorem coherent (h : (C.symbols z).Recoupling) (i : (C.symbols z).Inverses)
    (b : C.RibbonCheck W)
    (f : ∀ a, C.PentagonCheck C.F a) (g : ∀ a, C.PentagonCheck C.G a)
    (fr : C.HexagonCheck C.F C.R) (fb : C.HexagonCheck C.F (Function.swap (rev W)))
    (gr : C.HexagonCheck C.G (Function.swap C.R)) (gb : C.HexagonCheck C.G (rev W)) :
    (C.symbols z).Coherent (fun a b c => eval z (rev W a b c)) :=
  ⟨h,i,C.ribbon W root b,C.pentagon root f,C.pentagon root g,
   C.hexagon root fr,C.hexagon root fb,C.hexagon root gr,C.hexagon root gb⟩

end Input
end WeylLib.Chiral
