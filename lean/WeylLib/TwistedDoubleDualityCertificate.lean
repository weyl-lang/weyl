import WeylLib.TwistedDoubleDualityElectric
import WeylLib.TwistedMonomialBoundary

/-!
# Finite certificates for the duality of an invertible bimodule category

The constraints of the bimodule category and one transformation for every simple
object are tables of exponents of a root of unity. Each simple object is
monomial, so the module equations relate single entries of a transformation and
all checks are equations between natural numbers modulo the root order.
-/

namespace WeylLib.Cohomology.TwistedDouble

open CategoryTheory MonoidalCategory Graded Twist Topo
open WeylLib.Topo.DoubleRep.Scalar
noncomputable section

/-- A root of unity, or zero for the code `0`. -/
def entry (y : ℂˣ) : ℕ → ℂ
  | 0 => 0
  | e + 1 => ((y ^ e : ℂˣ) : ℂ)

lemma entry_ne {y : ℂˣ} {a : ℕ} (h : entry y a ≠ 0) : a ≠ 0 := by
  rintro rfl
  exact h rfl

lemma entry_eq {y : ℂˣ} {n : ℕ} (hy : IsPrimitiveRoot (y : ℂ) n) {a b s t : ℕ}
    (h : (a = 0 ∧ b = 0) ∨ (a ≠ 0 ∧ b ≠ 0 ∧ (a + s) % n = (b + t) % n)) :
    entry y a * ((y ^ s : ℂˣ) : ℂ) = entry y b * ((y ^ t : ℂˣ) : ℂ) := by
  obtain ⟨rfl, rfl⟩ | ⟨ha, hb, e⟩ := h
  · simp [entry]
  obtain ⟨a, rfl⟩ := Nat.exists_eq_succ_of_ne_zero ha
  obtain ⟨b, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hb
  change ((y ^ a : ℂˣ) : ℂ) * _ = ((y ^ b : ℂˣ) : ℂ) * _
  rw [← Units.val_mul, ← Units.val_mul, ← pow_add, ← pow_add]
  have u := PointedData.Valid.same hy (a := a + s) (b := b + t) (by
    have : (1 + (a + s)) % n = (1 + (b + t)) % n := by
      convert e using 2 <;> omega
    exact Nat.ModEq.add_left_cancel' 1 this)
  rw [u]

namespace MonomialData
variable {G J : Type} [Group G]

/-- Exponent tables for an invertible bimodule category and for a transformation
from every simple object to its image. -/
structure Duality (D : MonomialData G J) (K : Type) [Group K] (n step : ℕ) where
  p : G →* K
  q : G →* K
  L : G → G → K → ℕ
  M : G → K → G → ℕ
  R : K → G → G → ℕ
  image : J → J
  φ : J → K → ℕ → ℕ → ℕ

namespace Duality
variable {K : Type} [Group K] {D : MonomialData G J} {n step : ℕ} (T : D.Duality K n step)

/-- Entries agree up to the given exponents. -/
abbrev Match (n a b s t : ℕ) : Prop :=
  (a = 0 ∧ b = 0) ∨ (a ≠ 0 ∧ b ≠ 0 ∧ (a + s) % n = (b + t) % n)

/-- The equations of an invertible bimodule category. -/
structure Coherent : Prop where
  p_surjective : ∀ k, ∃ g, T.p g = k
  q_surjective : ∀ k, ∃ g, T.q g = k
  left_one : ∀ g k, T.L g 1 k % (n * step) = 0
  right_one : ∀ k h, T.R k 1 h % (n * step) = 0
  left : ∀ a b c k, (T.L b c k + T.L a (b * c) k + step * D.phase a b c) % (n * step) =
    (T.L (a * b) c k + T.L a b (T.p c * k)) % (n * step)
  mixed_left : ∀ a b k h, (T.M b k h + T.M a (T.p b * k) h + T.L a b k) % (n * step) =
    (T.M (a * b) k h + T.L a b (k * T.q h)) % (n * step)
  mixed_right : ∀ g k a b, (T.R k a b + T.M g (k * T.q a) b + T.M g k a) % (n * step) =
    (T.R (T.p g * k) a b + T.M g k (a * b)) % (n * step)
  right : ∀ k a b c, (step * D.phase a b c + T.R k (a * b) c + T.R k a b) % (n * step) =
    (T.R (k * T.q a) b c + T.R k a (b * c)) % (n * step)
  perfect_left : ∀ k g, T.p g = 1 → g ≠ 1 → ∃ h, T.q h = 1 ∧ T.M g k h % (n * step) ≠ 0
  perfect_right : ∀ k h, T.q h = 1 → h ≠ 1 → ∃ g, T.p g = 1 ∧ T.M g k h % (n * step) ≠ 0

/-- The equations of a nonzero transformation from a simple object to its image. -/
structure Acts (i : J) : Prop where
  graded : ∀ k (a : Fin (D.dim i)) (b : Fin (D.dim (T.image i))), T.φ i k a b ≠ 0 →
    T.p (D.flux i a) * k = k * T.q (D.flux (T.image i) b)
  left : ∀ g k (a : Fin (D.dim i)) (b : Fin (D.dim (T.image i))),
    Match (n * step) (T.φ i (T.p g * k) a b) (T.φ i k (D.step i a g) b)
      (T.L (D.flux i a) g k + T.M g k (D.flux (T.image i) b))
      (step * D.χ i a g + T.L g (D.flux i (D.step i a g)) k)
  right : ∀ k h (a : Fin (D.dim i)) (b : Fin (D.dim (T.image i))),
    Match (n * step) (T.φ i (k * T.q h) a (D.step (T.image i) b h)) (T.φ i k a b)
      (T.M (D.flux i a) k h + T.R k h (D.flux (T.image i) (D.step (T.image i) b h)))
      (T.R k (D.flux (T.image i) b) h + step * D.χ (T.image i) b h)
  nonzero : ∃ (a : Fin (D.dim i)) (b : Fin (D.dim (T.image i))), T.φ i 1 a b ≠ 0

instance [Fintype G] [Fintype K] [DecidableEq G] [DecidableEq K] (i : J) :
    Decidable (T.Acts i) :=
  decidable_of_iff (
    (∀ k (a : Fin (D.dim i)) (b : Fin (D.dim (T.image i))), T.φ i k a b ≠ 0 →
      T.p (D.flux i a) * k = k * T.q (D.flux (T.image i) b)) ∧
    (∀ g k (a : Fin (D.dim i)) (b : Fin (D.dim (T.image i))),
      Match (n * step) (T.φ i (T.p g * k) a b) (T.φ i k (D.step i a g) b)
        (T.L (D.flux i a) g k + T.M g k (D.flux (T.image i) b))
        (step * D.χ i a g + T.L g (D.flux i (D.step i a g)) k)) ∧
    (∀ k h (a : Fin (D.dim i)) (b : Fin (D.dim (T.image i))),
      Match (n * step) (T.φ i (k * T.q h) a (D.step (T.image i) b h)) (T.φ i k a b)
        (T.M (D.flux i a) k h + T.R k h (D.flux (T.image i) (D.step (T.image i) b h)))
        (T.R k (D.flux (T.image i) b) h + step * D.χ (T.image i) b h)) ∧
    ∃ (a : Fin (D.dim i)) (b : Fin (D.dim (T.image i))), T.φ i 1 a b ≠ 0)
    ⟨fun ⟨a, b, c, d⟩ => ⟨a, b, c, d⟩, fun ⟨a, b, c, d⟩ => ⟨a, b, c, d⟩⟩

variable {z y : ℂˣ} {phi : RibbonCheck.Value} (hD : D.Valid n phi)
  (ζ : IsPrimitiveRoot (z : ℂ) n) (hy : IsPrimitiveRoot (y : ℂ) (n * step)) (hext : y ^ step = z)
  {T} (hT : T.Coherent)

/-- The bimodule category of a checked table. -/
def bimodule : PointedBimodule (hD.twist ζ) (hD.twist ζ) K where
  p := T.p
  q := T.q
  L a b k := y ^ T.L a b k
  M a k b := y ^ T.M a k b
  R k a b := y ^ T.R k a b
  p_surjective := hT.p_surjective
  q_surjective := hT.q_surjective
  left_one g k := by
    simpa using PointedData.Valid.same hy ((hT.left_one g k).trans (Nat.zero_mod _).symm)
  right_one k h := by
    simpa using PointedData.Valid.same hy ((hT.right_one k h).trans (Nat.zero_mod _).symm)
  left a b c k := by
    simp only [MonomialData.Valid.twist, ← hext, ← pow_mul, ← pow_add]
    exact PointedData.Valid.same hy (hT.left a b c k)
  mixed_left a b k h := by
    simp only [← pow_add]
    exact PointedData.Valid.same hy (hT.mixed_left a b k h)
  mixed_right g k a b := by
    simp only [← pow_add]
    exact PointedData.Valid.same hy (hT.mixed_right g k a b)
  right k a b c := by
    simp only [MonomialData.Valid.twist, ← hext, ← pow_mul, ← pow_add]
    exact PointedData.Valid.same hy (hT.right k a b c)
  perfect_left k g hg ng := by
    obtain ⟨h, hh, ne⟩ := hT.perfect_left k g hg ng
    exact ⟨h, hh, fun e => ne (Nat.mod_eq_zero_of_dvd
      ((hy.pow_eq_one_iff_dvd _).mp (by simpa using congrArg (fun u : ℂˣ => (u : ℂ)) e)))⟩
  perfect_right k h hh nh := by
    obtain ⟨g, hg, ne⟩ := hT.perfect_right k h hh nh
    exact ⟨g, hg, fun e => ne (Nat.mod_eq_zero_of_dvd
      ((hy.pow_eq_one_iff_dvd _).mp (by simpa using congrArg (fun u : ℂˣ => (u : ℂ)) e)))⟩

/-- The transformation of a checked table. -/
def intertwiner (i : J) (hA : T.Acts i) :
    (bimodule hD ζ hy hext hT).Intertwiner (hD.X ζ i) (hD.X ζ (T.image i)) where
  φ k := Matrix.of fun (a : Fin (D.dim i)) (b : Fin (D.dim (T.image i))) => entry y (T.φ i k a b)
  graded k a b h := hA.graded k a b (entry_ne h)
  left g k := fun (a : Fin (D.dim i)) (b : Fin (D.dim (T.image i))) => by
    have e := entry_eq hy (hA.left g k a b)
    change entry y (T.φ i (T.p g * k) a b) =
      (((y ^ T.L (D.flux i a) g k * y ^ T.M g k (D.flux (T.image i) b))⁻¹ : ℂˣ) : ℂ) *
        ∑ r : Fin (D.dim i), act (hD.X ζ i) g a r *
          (((y ^ T.L g (D.flux i r) k : ℂˣ) : ℂ) * entry y (T.φ i k r b))
    rw [Finset.sum_eq_single_of_mem (D.step i a g) (Finset.mem_univ _)]
    · erw [Monomial.act_eq, ite_eq_left rfl]
      change _ = _ * (((z ^ D.χ i a g : ℂˣ) : ℂ) * _)
      rw [← hext, ← pow_mul, ← pow_add, Units.val_inv_eq_inv_val, eq_inv_mul_iff_mul_eq₀
        (Units.ne_zero _), mul_comm, e, pow_add, Units.val_mul]
      ring
    · intro r _ ne
      erw [Monomial.act_eq, ite_eq_right (Ne.symm ne), zero_mul]
  right k h := fun (a : Fin (D.dim i)) (b : Fin (D.dim (T.image i))) => by
    obtain ⟨b, rfl⟩ : ∃ c, D.step (T.image i) c h = b :=
      ((hD.action ζ (T.image i)).permute h).surjective b
    have e := entry_eq hy (hA.right k h a b)
    change entry y (T.φ i (k * T.q h) a (D.step (T.image i) b h)) =
      (((y ^ T.M (D.flux i a) k h *
          y ^ T.R k h (D.flux (T.image i) (D.step (T.image i) b h)))⁻¹ : ℂˣ) : ℂ) *
        ∑ r : Fin (D.dim (T.image i)), entry y (T.φ i k a r) *
          (((y ^ T.R k (D.flux (T.image i) r) h : ℂˣ) : ℂ) *
            act (hD.X ζ (T.image i)) h r (D.step (T.image i) b h))
    rw [Finset.sum_eq_single_of_mem b (Finset.mem_univ _)]
    · erw [Monomial.act_eq, ite_eq_left rfl]
      change _ = _ * (_ * (_ * ((z ^ D.χ (T.image i) b h : ℂˣ) : ℂ)))
      rw [← hext, ← pow_mul, ← pow_add, Units.val_inv_eq_inv_val, eq_inv_mul_iff_mul_eq₀
        (Units.ne_zero _), mul_comm, e, pow_add, Units.val_mul]
    · intro r _ ne
      erw [Monomial.act_eq, ite_eq_right (fun e =>
        ne (((hD.action ζ (T.image i)).permute h).injective e)), mul_zero, mul_zero]

/-- The braided equivalence of a checked table permutes the simple objects as listed. -/
theorem onSimples [Fintype G] [DecidableEq G] (i : J) (hA : T.Acts i) :
    Nonempty ((bimodule hD ζ hy hext hT).functor.obj (hD.X ζ i) ≅ hD.X ζ (T.image i)) := by
  have := hD.simple ζ i
  have := hD.simple ζ (T.image i)
  refine PointedBimodule.image_simple _ (intertwiner hD ζ hy hext hT i hA) fun z => ?_
  obtain ⟨a, b, ne⟩ := hA.nonzero
  obtain ⟨e, he⟩ := Nat.exists_eq_succ_of_ne_zero ne
  have t : entry y (T.φ i 1 a b) = 0 := congrFun₂ z a b
  rw [he] at t
  exact Units.ne_zero (y ^ e) t

end Duality
end MonomialData

namespace Electric
variable {G J : Type} [Group G] [Fintype G] [DecidableEq G] {ω : Twist G}

/-- Listed boundaries in the orbit of the electric boundary carry Lagrangian
algebra structures with the listed multiplicities, permuted by the equivalence. -/
theorem boundaries (F : TwistedDouble ω ⥤ TwistedDouble ω) [F.Braided] [F.IsEquivalence]
    [F.Additive] [F.Linear ℂ] (X : J → TwistedDouble ω) (π : J → J)
    (image : ∀ i, Nonempty (F.obj (X i) ≅ X (π i)))
    (complete : ∀ Y : TwistedDouble ω, Simple Y → ∃ i, Nonempty (Y ≅ X i))
    (v : J → ℕ) (electric : ∀ i, Module.finrank ℂ (X i ⟶ (algebra ω).X) = v i)
    {r : ℕ} (mult : Fin r → J → ℕ) (target : Fin r → Fin r) (pos : Fin r → ℕ) (m : ℕ)
    (onto : ∀ j, ∃ i, π i = j) (columns : ∀ b i, mult b (π^[pos b] i) = v i)
    (closed : ∀ i, v (π^[m] i) = v i)
    (next : ∀ b, pos (target b) = pos b + 1 ∨ (pos b + 1 = m ∧ pos (target b) = 0)) :
    ∃ A : Fin r → LagrangianAlgebra (TwistedDouble ω),
      (∀ b i, Module.finrank ℂ (X i ⟶ (A b).X) = mult b i) ∧
      ∀ b, Nonempty (F.mapMon.obj (Mon.mk (A b).X) ≅ Mon.mk (A (target b)).X) := by
  refine ⟨fun b => orbit F (pos b), fun b i => ?_, fun b => ?_⟩
  · obtain ⟨j, rfl⟩ := (show Function.Surjective π from onto).iterate (pos b) i
    rw [orbit_multiplicity F X π image, electric, columns]
  · obtain h | ⟨h, h'⟩ := next b
    · change Nonempty (_ ≅ Mon.mk (orbit F (pos (target b))).X)
      rw [h]
      exact ⟨orbitStep F (pos b)⟩
    · change Nonempty (_ ≅ Mon.mk (orbit F (pos (target b))).X)
      rw [h']
      obtain ⟨e⟩ := orbit_closed F X π image complete onto m
        (fun i => (electric _).trans ((closed i).trans (electric i).symm))
      subst h
      exact ⟨orbitStep F (pos b) ≪≫ e⟩

end Electric
end
end WeylLib.Cohomology.TwistedDouble
