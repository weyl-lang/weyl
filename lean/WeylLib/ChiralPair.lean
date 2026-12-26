import WeylLib.ChiralBraid

/-! The two independent channel labels are retained throughout the bulk. -/
namespace WeylLib.Chiral
namespace Symbols
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L]
    (D : Symbols L) (B : Crossing L ℂ)

def paired : Symbols (L × L) where
  N a b c := D.N a.1 b.1 c.1 && D.N a.2 b.2 c.2
  F a b c d e f := D.F a.1 b.1 c.1 d.1 e.1 f.1 * D.G a.2 b.2 c.2 d.2 e.2 f.2
  G a b c d e f := D.G a.1 b.1 c.1 d.1 e.1 f.1 * D.F a.2 b.2 c.2 d.2 e.2 f.2
  R a b c := D.R a.1 b.1 c.1 * B a.2 b.2 c.2
  dim := D.size
  twist a := D.twist a.1 / D.twist a.2
  cap a := D.cap a.1 * D.cap a.2

def opposite : Crossing (L × L) ℂ :=
  fun a b c => B a.1 b.1 c.1 * D.R a.2 b.2 c.2

omit [DecidableEq L] in
private theorem factor (f g : L → ℂ) (v : L × L → ℂ)
    (eq : ∀ a b, v (a,b) = f a * g b) :
    ∑ i, v i = (∑ i, f i) * (∑ i, g i) := by
  rw [Fintype.sum_prod_type,Finset.sum_mul]
  simp only [Finset.mul_sum,eq]

variable [Zero L] {D B} (h : D.Coherent B)
  (support : ∀ a b c d e f, D.F a b c d e f ≠ 0 →
    D.N b c f = true ∧ D.N e c d = true ∧ D.N a f d = true ∧ D.N a b e = true)

include h support in
theorem Coherent.first : D.BraidLaw B where
  vacuum := h.recouple.vacuum
  right_vacuum := h.recouple.right_vacuum
  forward := support
  backward := h.recouple.support
  inverses := h.inverses
  pentagon := h.forward
  triangle a b c hn := (h.ribbon.triangle a b c hn).1
  commute := h.ribbon.commute
  inverse := h.ribbon.inverse
  hex := h.hexF
  revHex := h.hexF'

include h in
private theorem bulkInverses : (D.paired B).Inverses := by
  constructor
  · intro a b c d e g
    have paths : (D.paired B).leftPath a b c d e g =
        D.leftPath a.1 b.1 c.1 d.1 e.1 g.1 * D.leftPath a.2 b.2 c.2 d.2 g.2 e.2 := by
      simp only [leftPath,paired,Bool.and_eq_true,Prod.ext_iff]
      split_ifs <;> first | ring1 | grind
    rw [paths, ← h.inverses.fg, ← h.inverses.fg]
    exact factor _ _ _ fun i j => by simp only [paired]; ring
  · intro a b c d f g
    have paths : (D.paired B).rightPath a b c d f g =
        D.rightPath a.1 b.1 c.1 d.1 f.1 g.1 * D.rightPath a.2 b.2 c.2 d.2 g.2 f.2 := by
      simp only [rightPath,paired,Bool.and_eq_true,Prod.ext_iff]
      split_ifs <;> first | ring1 | grind
    rw [paths, ← h.inverses.gf, ← h.inverses.gf]
    exact factor _ _ _ fun i j => by simp only [paired]; ring

include h in
private theorem bulkPentagon : (D.paired B).Pentagon (D.paired B).F := by
  intro a b c d m e k l n ha hb hc hd he hf
  simp only [paired,Bool.and_eq_true] at ha hb hc hd he hf ⊢
  have h₁ := h.forward _ _ _ _ _ _ _ _ _ ha.1 hb.1 hc.1 hd.1 he.1 hf.1
  have h₂ := h.backward _ _ _ _ _ _ _ _ _ ha.2 hb.2 hc.2 hd.2 he.2 hf.2
  rw [mul_mul_mul_comm,h₁,h₂]
  exact (factor _ _ _ fun i j => by ring).symm

omit [DecidableEq L] [Zero L] in
private theorem bulkHex {R S : Crossing L ℂ} (h₁ : D.Hexagon D.F R)
    (h₂ : D.Hexagon D.G S) :
    (D.paired B).Hexagon (D.paired B).F (fun a b c => R a.1 b.1 c.1 * S a.2 b.2 c.2) := by
  intro a b c d e f ha hb hc hd
  simp only [paired,Bool.and_eq_true] at ha hb hc hd ⊢
  have hr := h₁ _ _ _ _ _ _ ha.1 hb.1 hc.1 hd.1
  have hs := h₂ _ _ _ _ _ _ ha.2 hb.2 hc.2 hd.2
  rw [mul_mul_mul_comm _ _ (D.F _ _ _ _ _ _),mul_mul_mul_comm,hr,hs]
  exact (factor _ _ _ fun i j => by ring).symm

include h support in
theorem Coherent.double : (D.paired B).BraidLaw (D.opposite B) where
  vacuum s i := by simp [paired,h.recouple.vacuum,Prod.ext_iff]
  right_vacuum s i := by simp [paired,h.recouple.right_vacuum,Prod.ext_iff]
  forward a b c d e f ne := by
    have hp := support _ _ _ _ _ _ (left_ne_zero_of_mul ne)
    have hq := h.recouple.support _ _ _ _ _ _ (right_ne_zero_of_mul ne)
    simp only [paired,Bool.and_eq_true]
    exact ⟨⟨hp.1,hq.1⟩,⟨hp.2.1,hq.2.1⟩,⟨hp.2.2.1,hq.2.2.1⟩,⟨hp.2.2.2,hq.2.2.2⟩⟩
  backward a b c d e f ne := by
    have hp := h.recouple.support _ _ _ _ _ _ (left_ne_zero_of_mul ne)
    have hq := support _ _ _ _ _ _ (right_ne_zero_of_mul ne)
    simp only [paired,Bool.and_eq_true]
    exact ⟨⟨hp.1,hq.1⟩,⟨hp.2.1,hq.2.1⟩,⟨hp.2.2.1,hq.2.2.1⟩,⟨hp.2.2.2,hq.2.2.2⟩⟩
  inverses := bulkInverses h
  pentagon := bulkPentagon h
  triangle a b c hn := by
    simp only [paired,Bool.and_eq_true] at hn ⊢
    erw [(h.ribbon.triangle _ _ _ hn.1).1,(h.ribbon.triangle _ _ _ hn.2).2,one_mul]
  commute a b c := by simp only [paired,h.ribbon.commute a.1,h.ribbon.commute a.2]
  inverse a b c := by
    simp only [paired,opposite]
    rw [mul_mul_mul_comm,mul_comm (B _ _ _),h.ribbon.inverse,h.ribbon.inverse]
    simp only [line,Bool.and_eq_true]
    split_ifs <;> first | ring1 | grind
  hex := bulkHex h.hexF h.hexG'
  revHex := by
    change (D.paired B).Hexagon (D.paired B).F
      (fun a b c => B b.1 a.1 c.1 * D.R b.2 a.2 c.2)
    exact bulkHex (B := B) (R := Function.swap B) (S := Function.swap D.R) h.hexF' h.hexG

end
end Symbols

namespace Input
open Entry
variable {p : Polynomial} {r : ℕ} (C : Input p r) {z : ℂ}

theorem supportF (h : C.SupportF) (a b c d e f : Fin r)
    (ne : (C.symbols z).F a b c d e f ≠ 0) :
    (C.symbols z).N b c f = true ∧ (C.symbols z).N e c d = true ∧
    (C.symbols z).N a f d = true ∧ (C.symbols z).N a b e = true :=
  h _ _ _ _ _ _ (fun hz => ne (by simp [symbols,hz]))

end Input
end WeylLib.Chiral
