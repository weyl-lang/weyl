import WeylLib.TwistedDoubleDualityPartner

/-!
# Exchange of the two sides

Transposing every matrix turns a correspondence over a bimodule category into
one over the bimodule category with the two sides exchanged, for the opposite
groups. Hence every object of the right center has a partner as well, and both
projections are equivalences.
-/

namespace WeylLib.Cohomology

open CategoryTheory MonoidalCategory MulOpposite

/-- The associator on the opposite group for the reversed tensor product. -/
def Twist.reverse {G : Type} [Group G] (ω : Twist G) : Twist Gᵐᵒᵖ where
  phase a b c := ω.phase c.unop b.unop a.unop
  normalized x y := ω.normalized _ _
  cocycle a b c d := by
    have h := ω.cocycle d.unop c.unop b.unop a.unop
    simp only [unop_mul] at h ⊢
    rw [mul_right_comm, mul_comm (ω.phase c.unop _ _), mul_right_comm] at h
    rw [h, mul_comm]

namespace TwistedDouble
open Graded Twist
noncomputable section

/-- An order reversing bijection of groups which reverses the associator. -/
structure Reversal {G G' : Type} [Group G] [Group G'] (ω : Twist G) (ω' : Twist G') where
  e : G ≃ G'
  mul : ∀ a b, e (a * b) = e b * e a
  phase : ∀ a b c, ω'.phase (e a) (e b) (e c) = ω.phase c b a

/-- Passing to the opposite group. -/
def Reversal.op {G : Type} [Group G] (ω : Twist G) : Reversal ω ω.reverse :=
  ⟨opEquiv, fun _ _ => rfl, fun _ _ _ => rfl⟩

/-- Returning from the opposite group. -/
def Reversal.unop {G : Type} [Group G] (ω : Twist G) : Reversal ω.reverse ω :=
  ⟨opEquiv.symm, fun _ _ => rfl, fun _ _ _ => rfl⟩

namespace Reversal
variable {G G' : Type} [Group G] [Group G'] {ω : Twist G} {ω' : Twist G'} (r : Reversal ω ω')

lemma conjugate_eq (g x : G) : conjugate (r.e (conjugate g x)) (r.e x) = r.e g := by
  apply mul_left_cancel (a := r.e x)
  rw [← move, ← r.mul, ← r.mul, ← move g x]

lemma theta (g a b : G) : ω'.theta (r.e (conjugate g (b * a))) (r.e a) (r.e b) = ω.theta g b a := by
  have h : conjugate (r.e (conjugate g (b * a))) (r.e a) = r.e (conjugate g b) := by
    rw [← twice, r.conjugate_eq]
  have h' : conjugate (r.e (conjugate g (b * a))) (r.e a * r.e b) = r.e g := by
    rw [← r.mul, r.conjugate_eq]
  rw [Twist.theta, Twist.theta, h, h', r.phase, r.phase, r.phase]
  rw [mul_comm]

/-- The transposed projective representation. -/
def rep (X : TwistedDouble ω) : MatrixRep ω' where
  V := ⟨X.1.I, fun i => r.e (X.1.deg i)⟩
  M g := (act X (r.e.symm g)).transpose
  preserves g i j h := by
    obtain ⟨a, rfl⟩ := r.e.surjective g
    rw [Matrix.transpose_apply, Equiv.symm_apply_apply] at h
    change r.e (X.1.deg j) = conjugate (r.e (X.1.deg i)) (r.e a)
    rw [shifted X a j i h, r.conjugate_eq]
  one := by
    have h : r.e.symm 1 = 1 := by
      rw [Equiv.symm_apply_eq]
      have t := r.mul 1 1
      rw [mul_one] at t
      exact mul_left_cancel ((mul_one _).trans t)
    rw [h, act_one, Matrix.transpose_one]
  projective x y i j := by
    obtain ⟨a, rfl⟩ := r.e.surjective x
    obtain ⟨b, rfl⟩ := r.e.surjective y
    rw [← r.mul]
    simp only [Equiv.symm_apply_apply]
    rw [← Matrix.transpose_mul, Matrix.transpose_apply, Matrix.transpose_apply, projective]
    by_cases h : act X (b * a) j i = 0
    · simp [h]
    rw [shifted X (b * a) j i h, r.theta]

/-- The transposed central object. -/
def obj (X : TwistedDouble ω) : TwistedDouble ω' := (r.rep X).obj

lemma act_obj (X : TwistedDouble ω) (g : G) (i j : X.1.I) :
    act (r.obj X) (r.e g) i j = act X g j i := by
  refine ((r.rep X).act_eq (r.e g) i j).trans ?_
  change act X (r.e.symm (r.e g)) j i = _
  rw [Equiv.symm_apply_apply]

end Reversal

namespace PointedBimodule
variable {G H K : Type} [Group G] [Group H] [Group K] {ω : Twist G} {ω' : Twist H}
  (B : PointedBimodule ω ω' K)

/-- The bimodule category with both sides exchanged. -/
def reverse : PointedBimodule ω'.reverse ω.reverse Kᵐᵒᵖ where
  p := MonoidHom.op B.q
  q := MonoidHom.op B.p
  L a b k := B.R k.unop b.unop a.unop
  M a k b := B.M b.unop k.unop a.unop
  R k a b := B.L b.unop a.unop k.unop
  p_surjective k := by
    obtain ⟨h, e⟩ := B.q_surjective k.unop
    exact ⟨op h, unop_injective e⟩
  q_surjective k := by
    obtain ⟨h, e⟩ := B.p_surjective k.unop
    exact ⟨op h, unop_injective e⟩
  left_one _ _ := B.right_one _ _
  right_one _ _ := B.left_one _ _
  left a b c k := by
    have h := B.right k.unop c.unop b.unop a.unop
    change B.R k.unop c.unop b.unop * B.R k.unop (c.unop * b.unop) a.unop *
      ω'.phase c.unop b.unop a.unop = B.R k.unop c.unop (b.unop * a.unop) *
        B.R (k.unop * B.q c.unop) b.unop a.unop
    rw [mul_comm (B.R k.unop c.unop (b.unop * a.unop)), ← h]
    ac_rfl
  mixed_left a b k h := B.mixed_right h.unop k.unop b.unop a.unop |>.trans (mul_comm _ _) |> fun e => by
    change B.M h.unop k.unop b.unop * B.M h.unop (k.unop * B.q b.unop) a.unop *
      B.R k.unop b.unop a.unop = B.M h.unop k.unop (b.unop * a.unop) *
        B.R (B.p h.unop * k.unop) b.unop a.unop
    rw [← e]
    ac_rfl
  mixed_right g k a b := B.mixed_left b.unop a.unop k.unop g.unop |> fun e => by
    change B.L b.unop a.unop k.unop * B.M b.unop (B.p a.unop * k.unop) g.unop *
      B.M a.unop k.unop g.unop = B.L b.unop a.unop (k.unop * B.q g.unop) *
        B.M (b.unop * a.unop) k.unop g.unop
    rw [mul_comm (B.L b.unop a.unop (k.unop * B.q g.unop)), ← e]
    ac_rfl
  right k a b c := by
    have h := B.left c.unop b.unop a.unop k.unop
    change ω.phase c.unop b.unop a.unop * B.L c.unop (b.unop * a.unop) k.unop *
      B.L b.unop a.unop k.unop = B.L c.unop b.unop (B.p a.unop * k.unop) *
        B.L (c.unop * b.unop) a.unop k.unop
    rw [mul_comm (B.L c.unop b.unop _), ← h]
    ac_rfl
  perfect_left k h hh nh := by
    obtain ⟨g, hg, e⟩ := B.perfect_right k.unop h.unop (op_injective hh)
      (fun t => nh (unop_injective t))
    exact ⟨op g, unop_injective hg, e⟩
  perfect_right k g hg ng := by
    obtain ⟨h, hh, e⟩ := B.perfect_left k.unop g.unop (op_injective hg)
      (fun t => ng (unop_injective t))
    exact ⟨op h, unop_injective hh, e⟩

variable {B}

private lemma swap (a b c : ℂ) : a * (b * c) = c * (b * a) := by ring

/-- Transposition of a correspondence for the exchanged bimodule category. -/
def Correspondence.transpose {Y : TwistedDouble ω'} {X : TwistedDouble ω.reverse}
    (C : B.reverse.Correspondence ((Reversal.op ω').obj Y) X) :
    B.Correspondence ((Reversal.unop ω).obj X) Y where
  φ k := (C.φ (op k)).transpose
  ψ k := (C.ψ (op k)).transpose
  hom_inv k := (Matrix.transpose_mul _ _).symm.trans <|
    (congrArg Matrix.transpose (C.inv_hom (op k))).trans Matrix.transpose_one
  inv_hom k := (Matrix.transpose_mul _ _).symm.trans <|
    (congrArg Matrix.transpose (C.hom_inv (op k))).trans Matrix.transpose_one
  graded k i j h := (congrArg MulOpposite.unop (C.graded (op k) j i h)).symm
  left g k i j := by
    have e := C.right (op k) (op g) j i
    refine e.trans ?_
    congr 1
    · rw [mul_comm]; rfl
    · apply Finset.sum_congr rfl
      intro r _
      have a := (Reversal.unop ω).act_obj X (op g) i r
      change act ((Reversal.unop ω).obj X) g i r = _ at a
      rw [a]
      exact swap _ _ _
  right k h i j := by
    have e := C.left (op h) (op k) j i
    refine e.trans ?_
    congr 1
    · rw [mul_comm]; rfl
    · apply Finset.sum_congr rfl
      intro r _
      have a := (Reversal.op ω').act_obj Y h j r
      change act ((Reversal.op ω').obj Y) (op h) j r = _ at a
      rw [a]
      exact swap _ _ _

variable [Fintype G] [Fintype H]

instance : (Pair.right B).EssSurj where
  mem_essImage Y := by
    classical
    let : Fintype Gᵐᵒᵖ := Fintype.ofEquiv G opEquiv
    let : Fintype Hᵐᵒᵖ := Fintype.ofEquiv H opEquiv
    obtain ⟨F⟩ := B.reverse.frame ((Reversal.op ω').obj Y)
    exact ⟨⟨_, Y, F.correspondence.transpose⟩, ⟨Iso.refl _⟩⟩

instance : (Pair.right B).IsEquivalence where

end PointedBimodule
end
end TwistedDouble
end WeylLib.Cohomology
