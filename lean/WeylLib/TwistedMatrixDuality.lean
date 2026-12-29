import WeylLib.TwistedMatrixLift
import WeylLib.TwistedDoubleDualityCertificate

/-! Matrix intertwiners for invertible pointed bimodules. -/
namespace WeylLib.Cohomology.TwistedDouble.MatrixData
open CategoryTheory MonoidalCategory Graded Twist Topo PointedData RibbonCheck
open WeylLib.Topo.DoubleRep.Scalar
noncomputable section
variable {G J : Type} [Group G]

structure Duality (D : MatrixData G J) (K : Type) [Group K] (n : ℕ) where
  p : G →* K
  q : G →* K
  L : G → G → K → ℕ
  M : G → K → G → ℕ
  R : K → G → G → ℕ
  image : J → J
  φ : ∀ i, K → Fin (D.dim i) → Fin (D.dim (image i)) → Value

namespace Duality
variable {K : Type} [Group K] {D : MatrixData G J} {n : ℕ} (T : D.Duality K n)

/-- The equations of an invertible bimodule category. -/
structure Coherent : Prop where
  p_surjective : ∀ k, ∃ g, T.p g = k
  q_surjective : ∀ k, ∃ g, T.q g = k
  left_one : ∀ g k, T.L g 1 k % n = 0
  right_one : ∀ k h, T.R k 1 h % n = 0
  left : ∀ a b c k, (T.L b c k + T.L a (b * c) k + D.phase a b c) % n =
    (T.L (a * b) c k + T.L a b (T.p c * k)) % n
  mixed_left : ∀ a b k h, (T.M b k h + T.M a (T.p b * k) h + T.L a b k) % n =
    (T.M (a * b) k h + T.L a b (k * T.q h)) % n
  mixed_right : ∀ g k a b, (T.R k a b + T.M g (k * T.q a) b + T.M g k a) % n =
    (T.R (T.p g * k) a b + T.M g k (a * b)) % n
  right : ∀ k a b c, (D.phase a b c + T.R k (a * b) c + T.R k a b) % n =
    (T.R (k * T.q a) b c + T.R k a (b * c)) % n
  perfect_left : ∀ k g, T.p g = 1 → g ≠ 1 → ∃ h, T.q h = 1 ∧ T.M g k h % n ≠ 0
  perfect_right : ∀ k h, T.q h = 1 → h ≠ 1 → ∃ g, T.p g = 1 ∧ T.M g k h % n ≠ 0


abbrev Acts (phi : Value) (i : J) : Prop :=
  (∀ k a b, (T.φ i k a b).length = phi.length) ∧
  (∀ k a b, T.φ i k a b ≠ MatrixObjectData.zeroVal phi →
    T.p (D.flux i a) * k = k * T.q (D.flux (T.image i) b)) ∧
  (∀ g k a b, turn phi (T.L (D.flux i a) g k + T.M g k (D.flux (T.image i) b))
      (T.φ i (T.p g * k) a b) =
    dot phi (D.act i g a) (fun r => turn phi (T.L g (D.flux i r) k) (T.φ i k r b))) ∧
  (∀ k h a b, turn phi (T.M (D.flux i a) k h + T.R k h (D.flux (T.image i) b))
      (T.φ i (k * T.q h) a b) =
    dot phi (T.φ i k a) (fun r => turn phi (T.R k (D.flux (T.image i) r) h)
      (D.act (T.image i) h r b))) ∧
  ∃ a b, T.φ i 1 a b = one phi

variable [DecidableEq G] {m : ℕ} {enum : Fin m ≃ G} {z : ℂˣ} {phi : Value}
  (hD : D.Valid enum n phi) (ζ : IsPrimitiveRoot (z : ℂ) n)
  (root : eval (z : ℂ) phi + (z : ℂ) ^ phi.length = 0) (pos : 0 < phi.length)
  {T} (hT : T.Coherent)

/-- The bimodule category of a checked table. -/
def bimodule : PointedBimodule (hD.twist ζ) (hD.twist ζ) K where
  p := T.p
  q := T.q
  L a b k := z ^ T.L a b k
  M a k b := z ^ T.M a k b
  R k a b := z ^ T.R k a b
  p_surjective := hT.p_surjective
  q_surjective := hT.q_surjective
  left_one g k := by
    simpa using PointedData.Valid.same ζ ((hT.left_one g k).trans (Nat.zero_mod _).symm)
  right_one k h := by
    simpa using PointedData.Valid.same ζ ((hT.right_one k h).trans (Nat.zero_mod _).symm)
  left a b c k := by
    simp only [MatrixData.Valid.twist, ← pow_add]
    exact PointedData.Valid.same ζ (hT.left a b c k)
  mixed_left a b k h := by
    simp only [← pow_add]
    exact PointedData.Valid.same ζ (hT.mixed_left a b k h)
  mixed_right g k a b := by
    simp only [← pow_add]
    exact PointedData.Valid.same ζ (hT.mixed_right g k a b)
  right k a b c := by
    simp only [MatrixData.Valid.twist, ← pow_add]
    exact PointedData.Valid.same ζ (hT.right k a b c)
  perfect_left k g hg ng := by
    obtain ⟨h, hh, ne⟩ := hT.perfect_left k g hg ng
    exact ⟨h, hh, fun e => ne (Nat.mod_eq_zero_of_dvd
      ((ζ.pow_eq_one_iff_dvd _).mp (by simpa using congrArg (fun u : ℂˣ => (u : ℂ)) e)))⟩
  perfect_right k h hh nh := by
    obtain ⟨g, hg, ne⟩ := hT.perfect_right k h hh nh
    exact ⟨g, hg, fun e => ne (Nat.mod_eq_zero_of_dvd
      ((ζ.pow_eq_one_iff_dvd _).mp (by simpa using congrArg (fun u : ℂˣ => (u : ℂ)) e)))⟩


variable [Fintype G]

def intertwiner (i : J) (h : T.Acts phi i) :
    (bimodule hD ζ hT).Intertwiner (hD.X ζ root pos i) (hD.X ζ root pos (T.image i)) where
  φ k := Matrix.of fun a b => eval (z : ℂ) (T.φ i k a b)
  graded k a b ne := h.2.1 k a b fun e => ne (by
    change eval (z : ℂ) (T.φ i k a b) = 0
    rw [e,MatrixObjectData.zeroVal_eval])
  left g k := fun (a : Fin (D.dim i)) (b : Fin (D.dim (T.image i))) => by
    have t (r) := turn_eval root pos (T.L g (D.flux i r) k) (h.1 k r b)
    have e := congrArg (eval (z : ℂ)) (h.2.2.1 g k a b)
    rw [(turn_eval root pos _ (h.1 _ _ _)).2, pow_add,
      (dot_eval _ root pos _ _ (fun r => (t r).1)).2] at e
    change eval (z : ℂ) (T.φ i (T.p g * k) a b) =
      (((z ^ T.L (D.flux i a) g k * z ^ T.M g k (D.flux (T.image i) b))⁻¹ : ℂˣ) : ℂ) *
        ∑ r : Fin (D.dim i), TwistedDouble.act (hD.X ζ root pos i) g a r *
          (((z ^ T.L g (D.flux i r) k : ℂˣ) : ℂ) * eval (z : ℂ) (T.φ i k r b))
    rw [Units.val_inv_eq_inv_val, eq_inv_mul_iff_mul_eq₀ (Units.ne_zero _), e]
    apply Finset.sum_congr rfl
    intro r _
    erw [(t r).2,MatrixRep.act_eq]
    rfl
  right k g := fun (a : Fin (D.dim i)) (b : Fin (D.dim (T.image i))) => by
    have t (r) := turn_eval root pos (T.R k (D.flux (T.image i) r) g)
      ((hD.objects (T.image i)).lengths g r b)
    have e := congrArg (eval (z : ℂ)) (h.2.2.2.1 k g a b)
    erw [(turn_eval root pos _ (h.1 _ _ _)).2, pow_add,
      (dot_eval _ root pos _ _ (fun r => (t r).1)).2] at e
    change eval (z : ℂ) (T.φ i (k * T.q g) a b) =
      (((z ^ T.M (D.flux i a) k g * z ^ T.R k g (D.flux (T.image i) b))⁻¹ : ℂˣ) : ℂ) *
        ∑ r : Fin (D.dim (T.image i)), eval (z : ℂ) (T.φ i k a r) *
          (((z ^ T.R k (D.flux (T.image i) r) g : ℂˣ) : ℂ) *
            TwistedDouble.act (hD.X ζ root pos (T.image i)) g r b)
    rw [Units.val_inv_eq_inv_val, eq_inv_mul_iff_mul_eq₀ (Units.ne_zero _), e]
    apply Finset.sum_congr rfl
    intro r _
    erw [(t r).2,MatrixRep.act_eq]
    rfl

theorem onSimples (i : J) (h : T.Acts phi i) :
    Nonempty ((bimodule hD ζ hT).functor.obj (hD.X ζ root pos i) ≅
      hD.X ζ root pos (T.image i)) := by
  have := hD.simple ζ root pos i
  have := hD.simple ζ root pos (T.image i)
  refine PointedBimodule.image_simple _ (intertwiner hD ζ root pos hT i h) fun hz => ?_
  obtain ⟨a,b,eq⟩ := h.2.2.2.2
  have t : eval (z : ℂ) (T.φ i 1 a b) = 0 := congrFun₂ hz a b
  rw [eq,one_eval] at t
  exact one_ne_zero t

end Duality
end
end WeylLib.Cohomology.TwistedDouble.MatrixData
