import WeylLib.ChiralSimple

namespace WeylLib.Chiral
open WeylLib.Topo.DoubleRep Entry
local infix:50 " ≐ " => Entry.Same
noncomputable section
namespace Symbols

variable {L : Type} [DecidableEq L] [Fintype L] [Zero L] (D : Symbols L)

def global := ∑ i, D.size i ^ 2

omit [DecidableEq L] [Zero L] in
theorem global_eq : D.global = (∑ i, D.dim i * D.dim i) ^ 2 := by
  unfold global
  rw [Fintype.sum_prod_type, sq,Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by unfold size; ring

/-- Full rank and trace interpretation. S is unnormalized, i.e. the
supplied matrix multiplied by the total quantum dimension. -/
structure Realization (B : Crossing L ℂ) (d t : L × L → ℂ)
    (s : L × L → L × L → ℂ) (order : ℂ) : Prop where
  coherence : D.Coherent B
  simples : ∀ x : L × L, Irreducible (point x)
  exhaustive : ∀ V : Family (L × L), Irreducible V →
    ∃ x : L × L, ∀ i, Module.finrank ℂ (V i) = Module.finrank ℂ (point x i)
  dimension : ∀ x, D.close (point x) (fun _ => LinearMap.id) = d x
  twists : ∀ x, D.kink B x = t x * d x
  pairing : ∀ x y, D.hopf B x y = s x y
  diagonal : ∀ i, t (i,i) = 1
  order_eq : ∑ i, D.dim i * D.dim i = order

variable {B : Crossing L ℂ} {d t : L × L → ℂ}
    {s : L × L → L × L → ℂ} {order : ℂ}

theorem Realization.size_eq {D : Symbols L} (h : D.Realization B d t s order) (i) :
    D.size i = d i := (D.loop i).symm.trans (h.dimension i)

theorem Realization.nonzero {D : Symbols L} (h : D.Realization B d t s order) (i) :
    d i ≠ 0 := by
  have nz (a : L) : D.dim a ≠ 0 := by
    intro hz
    obtain ⟨snake,_,square⟩ := h.coherence.ribbon.snake a
    simp [hz] at square
    simp [square] at snake
  rw [← h.size_eq]
  exact mul_ne_zero (nz _) (nz _)

end Symbols

namespace Input
variable {p : Polynomial} {r : ℕ} [NeZero r] (C : Input p r) (W : Witness p)

abbrev TraceCheck :=
  total (fun a => C.dim a * C.dim a) ≐ W.order ∧
  (∀ a : Fin r, spin W a a = 1) ∧
  (∀ a b, C.dim a * C.dim b ≐ bulkDim W a b ∧
    total (fun u => C.dim u * C.R a a u) * total (fun u => C.dim u * rev W b b u) ≐
      spin W a b * bulkDim W a b)

abbrev LinkCheck (a : Fin r) :=
  ∀ b c d, total (fun u => C.dim u * (C.R a c u * C.R c a u)) *
      total (fun v => C.dim v * (rev W b d v * rev W d b v)) ≐ link W a b c d

def Realizes (z : ℂ) :=
  (C.symbols z).Realization (fun a b c => eval z (rev W a b c))
    (fun i => eval z (bulkDim W i.1 i.2)) (fun i => eval z (spin W i.1 i.2))
    (fun i j => eval z (link W i.1 i.2 j.1 j.2)) (eval z W.order)

theorem realize {z : ℂ} (root : Scalar.eval z p.lower + z ^ p.lower.length = 0)
    (h : (C.symbols z).Coherent (fun a b c => eval z (rev W a b c)))
    (tr : C.TraceCheck W) (l : ∀ a, C.LinkCheck W a) : C.Realizes W z := by
  refine ⟨h,Symbols.point_simple,?_,?_,?_,?_,?_,?_⟩
  · intro V hv
    obtain ⟨x,hx⟩ := (Symbols.irreducible_iff _).mp hv
    exact ⟨x,fun i => (hx i).trans (Symbols.rank_ofRanks (fun j => if j = x then 1 else 0) i).symm⟩
  · rintro ⟨a,b⟩
    rw [Symbols.loop]
    simpa only [Symbols.size,symbols,eval_mul root] using eval_same (z := z) (tr.2.2 a b).1
  · rintro ⟨a,b⟩
    rw [Symbols.kink_eq _ h.ribbon]
    simpa only [Symbols.curl,symbols,eval_mul root,eval_total]
      using eval_same (z := z) (tr.2.2 a b).2
  · rintro ⟨a,b⟩ ⟨c,d⟩
    rw [Symbols.hopf_eq _ h.ribbon]
    simpa only [Symbols.link,symbols,eval_mul root,eval_total]
      using eval_same (z := z) (l a b c d)
  · intro i
    simp [tr.2.1 i]
  · simpa only [symbols,eval_mul root,eval_total] using eval_same (z := z) tr.1

end Input
end
end WeylLib.Chiral
