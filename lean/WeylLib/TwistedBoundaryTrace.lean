import WeylLib.TwistedBoundaryAlgebra
import WeylLib.DoubleSymbols
import Mathlib.Algebra.Group.MinimalAxioms

/-!
A certificate for pointed twisted doubles. The entries of the submitted S
(scaled by |G|) and T matrices are coefficient vectors in the named
cyclotomic field. Characters and associator phases are root exponents.
-/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Twist Topo
open WeylLib.Topo.DoubleRep.Scalar RibbonCheck
noncomputable section
variable {G : Type} [Group G] {ω : Twist G}

theorem Charge.tensor_iso (a b c : Charge ω)
    (g : a.g*b.g = c.g)
    (p : ∀ x, gamma ω a.g b.g x * (a.χ x * b.χ x) = c.χ x)
    [Fintype G] [DecidableEq G] : Nonempty (a.obj ⊗ b.obj ≅ c.obj) := by
  let f : a.obj ⊗ b.obj ⟶ c.obj :=
    { f := { mat := fun _ _ => 1, preserves := fun _ _ _ => g }
      comm := (commute _ _ _).mpr (by
        intro x
        ext ⟨⟨⟩,⟨⟩⟩ ⟨⟩
        change (∑ _ : Unit, (1:ℂ) * act c.obj x () ()) =
          ∑ j : Unit × Unit, act (a.obj ⊗ b.obj) x ((),()) j * 1
        erw [Fintype.sum_eq_single ((),()) (fun _ ne => (ne (Subsingleton.elim _ _)).elim)]
        erw [act_tensor, a.act_eq,b.act_eq,c.act_eq]
        simp only [Fintype.sum_unique, one_mul, mul_one]
        exact congrArg (fun z : ℂˣ => (z : ℂ)) (p x).symm) }
  have ne : f ≠ 0 := fun e => one_ne_zero
    (congrArg (fun h : a.obj ⊗ b.obj ⟶ c.obj => h.f.mat ((),()) ()) e : (1:ℂ) = 0)
  let : Simple (a.obj ⊗ b.obj) :=
    (dimension ω).simple_of_one (show Fintype.card (Unit × Unit) = 1 by simp)
  let := isIso_of_hom_simple ne
  exact ⟨asIso f⟩

structure PointedData (G I : Type) where
  phase : G → G → G → ℕ
  flux : I → G
  χ : I → G → ℕ
  S : I → I → Value
  T : I → Value
  product : I → I → I

namespace PointedData
variable {I : Type} {n : ℕ} {z : ℂˣ} {phi : Value}

def power (a : ℕ) : Value := List.replicate a 0 ++ [1]
def one (phi : Value) : Value := 1 :: List.replicate (phi.length-1) 0

/-- All checks use addition of exponents or rational polynomial arithmetic. -/
structure Valid (D : PointedData G I) (n : ℕ) (phi : Value) : Prop where
  normalized : ∀ x y, D.phase x 1 y = 0
  cocycle : ∀ a b c d, (D.phase b c d + D.phase a (b*c) d + D.phase a b c) % n =
    (D.phase (a*b) c d + D.phase a b (c*d)) % n
  central : ∀ i x, D.flux i * x = x * D.flux i
  bounded : ∀ i x, D.χ i x < n
  projective : ∀ i x y, (D.χ i x + D.χ i y + D.phase x (D.flux i) y) % n =
    (D.phase (D.flux i) x y + D.phase x y (D.flux i) + D.χ i (x*y)) % n
  distinct : ∀ i j, D.flux i = D.flux j → (∀ x, D.χ i x = D.χ j x) → i = j
  lengths : ∀ i j, (D.S i j).length = phi.length
  link : ∀ i j, mul phi (power (D.χ i (D.flux j) + D.χ j (D.flux i))) (D.S i j) = one phi
  spin : ∀ i, mul phi (power (D.χ i (D.flux i))) (one phi) = D.T i
  flux_product : ∀ i j, D.flux i * D.flux j = D.flux (D.product i j)
  charge_product : ∀ i j x,
    (D.phase (D.flux i) (D.flux j) x + D.phase x (D.flux i) (D.flux j) +
     D.χ i x + D.χ j x) % n =
    (D.χ (D.product i j) x + D.phase (D.flux i) x (D.flux j)) % n

theorem power_eval (z : ℂ) (a : ℕ) : eval z (power a) = z ^ a := by
  simp [power, append, zero, eval]

theorem one_eval (z : ℂ) (phi : Value) : eval z (one phi) = 1 := by
  simp [one, eval, zero]

namespace Valid
variable {D : PointedData G I} (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n)

include ζ in
theorem same {a b : ℕ} (e : a % n = b % n) : z^a = z^b := by
  apply Units.ext
  have q (j : ℕ) : (z:ℂ) ^ j = (z:ℂ) ^ (j % n) := by
    conv => lhs; rw [← Nat.mod_add_div j n, pow_add, pow_mul, ζ.pow_eq_one, one_pow, mul_one]
  rw [Units.val_pow_eq_pow_val, Units.val_pow_eq_pow_val, q a, q b, e]

def twist (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z : ℂ) n) : Twist G where
  phase x y t := z ^ D.phase x y t
  normalized x y := by rw [h.normalized,pow_zero]
  cocycle a b c d := by
    simp only [← pow_add]
    exact same ζ (h.cocycle a b c d)

include h in
theorem fixed (i : I) (x : G) : conjugate (D.flux i) x = D.flux i := by
  rw [conjugate, mul_assoc,h.central,← mul_assoc,inv_mul_cancel,one_mul]

def charge (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z : ℂ) n) (i : I) :
    Charge (h.twist ζ) where
  g := D.flux i
  central := h.central i
  χ x := z ^ D.χ i x
  projective x y := by
    rw [theta,h.fixed i,h.fixed i,div_mul_eq_mul_div,div_eq_mul_inv,eq_mul_inv_iff_mul_eq]
    simp only [twist, ← pow_add]
    exact same ζ (h.projective i x y)

abbrev X (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z : ℂ) n) (i : I) :=
  (h.charge ζ i).obj

theorem distinct_obj (i j : I) (e : h.X ζ i ≅ h.X ζ j) : i=j := by
  obtain ⟨g,p⟩ := Charge.distinct _ _ e
  apply h.distinct i j g
  intro x
  apply ζ.pow_inj (h.bounded i x) (h.bounded j x)
  rw [← Units.val_pow_eq_pow_val,← Units.val_pow_eq_pow_val]
  exact congrArg Units.val (congrFun p x)

theorem tensor_character (i j : I) (x : G) :
    gamma (h.twist ζ) (D.flux i) (D.flux j) x *
      ((h.charge ζ i).χ x * (h.charge ζ j).χ x) = (h.charge ζ (D.product i j)).χ x := by
  simp only [gamma,charge,h.fixed i,h.fixed j,twist]
  have q := same ζ (h.charge_product i j x)
  simp only [pow_add] at q
  apply mul_right_cancel (b := z ^ D.phase (D.flux i) x (D.flux j))
  rw [← q]
  simp [mul_comm,mul_left_comm,mul_assoc]

variable [Fintype G] [DecidableEq G]

theorem fusion (i j : I) :
    Nonempty (h.X ζ i ⊗ h.X ζ j ≅ h.X ζ (D.product i j)) := by
  exact Charge.tensor_iso _ _ _ (h.flux_product i j) (h.tensor_character ζ i j)

variable (root : eval (z:ℂ) phi + (z:ℂ)^phi.length = 0) (pos : 0 < phi.length)

omit [Fintype G] [DecidableEq G] in
include root pos in
theorem spin_eq (i : I) : rotation (h.X ζ i) = eval (z:ℂ) (D.T i) • 𝟙 _ := by
  rw [← h.spin i, (WeylLib.Topo.DoubleRep.Scalar.product _ root pos _ _ (by simp [one]; omega)).2,
    one_eval,mul_one,power_eval,← Units.val_pow_eq_pow_val]
  exact (h.charge ζ i).twist

omit [Fintype G] [DecidableEq G] in
include root pos in
theorem link_eq (i j : I) :
    trace (h.X ζ i ⊗ h.X ζ j) ((β_ (h.X ζ j) (h.X ζ i)).inv ≫
      (β_ (h.X ζ i) (h.X ζ j)).inv) = eval (z:ℂ) (D.S i j) := by
  have q := (WeylLib.Topo.DoubleRep.Scalar.product _ root pos
    (power (D.χ i (D.flux j) + D.χ j (D.flux i))) _ (h.lengths i j)).2
  rw [h.link,one_eval,power_eval,pow_add] at q
  unfold X
  rw [Charge.inverse_trace]
  simp only [charge,Units.val_mul, Units.val_inv_eq_inv_val,Units.val_pow_eq_pow_val]
  rw [← mul_inv_rev]
  exact inv_eq_of_mul_eq_one_right q.symm

theorem electric (v : I → ℕ) (hv : ∀ i, (if D.flux i = 1 then 1 else 0) = v i) :
    ∀ i, Module.finrank ℂ (h.X ζ i ⟶ (Electric.algebra (h.twist ζ)).X) = v i :=
  fun i => (Electric.multiplicity (h.charge ζ i)).trans (hv i)

end Valid

variable [Fintype G] [DecidableEq G]

structure Realization (D : PointedData G I) (z : ℂ) (X : I → TwistedDouble ω) : Prop where
  simple : ∀ i, Simple (X i)
  complete : ∀ Y : TwistedDouble ω, Simple Y → ∃ i, Nonempty (Y ≅ X i)
  distinct : ∀ i j, (X i ≅ X j) → i = j
  dimension : ∀ i, FusionCategory.fpdim (X i) = 1
  square : ∀ i, Simple (X i ⊗ X i)
  fusion : ∀ i j, Nonempty (X i ⊗ X j ≅ X (D.product i j))
  spin : ∀ i, rotation (X i) = eval z (D.T i) • 𝟙 _
  braid : ∀ i, (β_ (X i) (X i)).hom = eval z (D.T i) • 𝟙 _
  link : ∀ i j, trace (X i ⊗ X j) ((β_ (X j) (X i)).inv ≫ (β_ (X i) (X j)).inv) =
    eval z (D.S i j)

theorem Valid.realized [Fintype I] {D : PointedData G I} (h : D.Valid n phi)
    (ζ : IsPrimitiveRoot (z:ℂ) n)
    (root : eval (z:ℂ) phi + (z:ℂ)^phi.length = 0) (pos : 0 < phi.length)
    (size : Fintype.card I = Fintype.card G ^ 2) : D.Realization z (h.X ζ) where
  simple _ := inferInstance
  complete := complete_of_card _ (fun _ => inferInstance) (h.distinct_obj ζ) size
  distinct := h.distinct_obj ζ
  dimension i := by
    change (Fintype.card Unit : ℝ) = _
    simp
  square i := (dimension _).simple_of_one (show Fintype.card (Unit × Unit) = 1 by simp)
  fusion := h.fusion ζ
  spin := h.spin_eq ζ root pos
  braid i := by
    apply Center.ext
    apply Map.ext
    rintro ⟨⟨⟩,⟨⟩⟩ ⟨⟨⟩,⟨⟩⟩
    have eq := congrArg (fun f : h.X ζ i ⟶ h.X ζ i => f.f.mat () ()) (h.spin_eq ζ root pos i)
    change act (h.X ζ i) (D.flux i) () () =
      eval (z:ℂ) (D.T i) * (1 : Matrix Unit Unit ℂ) () () at eq
    change act (h.X ζ i) (D.flux i) () () =
      eval (z:ℂ) (D.T i) * (1 : Matrix (Unit × Unit) (Unit × Unit) ℂ) ((),()) ((),())
    simpa using eq
  link := h.link_eq ζ root pos

end PointedData
end
end WeylLib.Cohomology.TwistedDouble
