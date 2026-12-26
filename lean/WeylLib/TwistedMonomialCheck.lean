import WeylLib.TwistedMonomialTrace
import WeylLib.TwistedBoundary

/-! Finite certificates for twisted doubles with monomial projective charges.
All group and basis indices are typed. The twist and scalar entries are
checked by exponent arithmetic and exact cyclotomic reduction. -/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Twist Topo PointedData
open WeylLib.Topo.DoubleRep.Scalar RibbonCheck
noncomputable section

structure MonomialData (G I : Type) where
  phase : G → G → G → ℕ
  dim : I → ℕ
  flux : ∀ a, Fin (dim a) → G
  target : ∀ a, Fin (dim a) → G → ℕ
  χ : ∀ a, Fin (dim a) → G → ℕ
  S : I → I → Value
  T : I → Value

namespace MonomialData
variable {G I : Type} [Group G] {n : ℕ} {z : ℂˣ} {phi : Value}
variable (D : MonomialData G I)

def step (a : I) (i : Fin (D.dim a)) (x : G) : Fin (D.dim a) :=
  if h : D.target a i x < D.dim a then ⟨_,h⟩ else i

def term (n : ℕ) (a b : I) (i : Fin (D.dim a)) (j : Fin (D.dim b)) : Value :=
  if D.step b j (D.flux a i) = j ∧ D.step a i (D.flux b j) = i then
    power ((n+n - (D.χ b j (D.flux a i) + D.χ a i (D.flux b j))) % n) else []

def link (n : ℕ) (phi : Value) (a b : I) : Value :=
  dot phi (fun p : Fin (D.dim a * D.dim b) =>
    D.term n a b (finProdFinEquiv.symm p).1 (finProdFinEquiv.symm p).2)
    (fun _ => one phi)

abbrev Separate (a b : I) (i : Fin (D.dim a)) (j : Fin (D.dim b)) : Prop :=
  D.flux a i = D.flux b j →
    ∃ x, D.step a i x = i ∧ D.step b j x = j ∧ D.χ a i x ≠ D.χ b j x

structure Valid (n : ℕ) (phi : Value) : Prop where
  normalized : ∀ x y, D.phase x 1 y = 0
  cocycle : ∀ a b c d, (D.phase b c d + D.phase a (b*c) d + D.phase a b c) % n =
    (D.phase (a*b) c d + D.phase a b (c*d)) % n
  positive : ∀ a, 0 < D.dim a
  bounds : ∀ a i x, D.target a i x < D.dim a ∧ D.χ a i x < n
  unit : ∀ a i, D.step a i 1 = i
  assoc : ∀ a i x y, D.step a (D.step a i x) y = D.step a i (x*y)
  shift : ∀ a i x, D.flux a (D.step a i x) = conjugate (D.flux a i) x
  projective : ∀ a i x y, (D.χ a i x + D.χ a (D.step a i x) y +
    D.phase x (conjugate (D.flux a i) x) y) % n =
    (D.phase (D.flux a i) x y + D.phase x y (conjugate (D.flux a i) (x*y)) + D.χ a i (x*y)) % n
  transitive : ∀ a i j, ∃ x, D.step a i x = j
  diagonal : ∀ a i j, i ≠ j → D.Separate a a i j
  distinct : ∀ a b, a ≠ b → ∀ i j, D.Separate a b i j
  spin : ∀ a i, D.step a i (D.flux a i) = i ∧
    mul phi (power (D.χ a i (D.flux a i))) (one phi) = D.T a
  linkEq : ∀ a b, D.link n phi a b = D.S a b

namespace Valid
variable {D} (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n)

def twist (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z : ℂ) n) : Twist G where
  phase x y t := z ^ D.phase x y t
  normalized x y := by rw [h.normalized,pow_zero]
  cocycle a b c d := by
    simp only [← pow_add]
    exact PointedData.Valid.same ζ (h.cocycle a b c d)

def action (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n) (a : I) : Monomial (h.twist ζ) where
  V := { I := Fin (D.dim a), deg := D.flux a }
  move := D.step a
  c i x := z ^ D.χ a i x
  one := h.unit a
  mul := h.assoc a
  shift := h.shift a
  projective i x y := by
    rw [theta,div_mul_eq_mul_div,div_eq_mul_inv,eq_mul_inv_iff_mul_eq]
    simp only [twist, ← pow_add]
    exact PointedData.Valid.same ζ (h.projective a i x y)

abbrev X (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n) (a : I) := (h.action ζ a).obj

theorem separate {a b : I} {i : Fin (D.dim a)} {j : Fin (D.dim b)}
    (sep : D.Separate a b i j) : (h.action ζ a).Separated (h.action ζ b) i j := by
  intro eq
  obtain ⟨x,hx,hy,ne⟩ := sep eq
  refine ⟨x,hx,hy,fun he => ne (ζ.pow_inj (h.bounds a i x).2 (h.bounds b j x).2 ?_)⟩
  rw [← Units.val_pow_eq_pow_val,← Units.val_pow_eq_pow_val]
  exact congrArg Units.val he

variable [Fintype G] [DecidableEq G]

theorem simple (a : I) : Simple (h.X ζ a) :=
  Monomial.simple (A:=h.action ζ a) ⟨0,h.positive a⟩ (h.transitive a _)
    (fun i j e => h.separate ζ (h.diagonal a i j e))

theorem distinct_obj (a b : I) (e : h.X ζ a ≅ h.X ζ b) : a=b := by
  let := h.simple ζ a
  by_contra ne
  exact Monomial.distinct (A:=h.action ζ a) (B:=h.action ζ b)
    (fun i j => h.separate ζ (h.distinct a b ne i j)) e

variable (root : eval (z:ℂ) phi + (z:ℂ)^phi.length = 0) (pos : 0 < phi.length)
include root pos

omit [Fintype G] [DecidableEq G] in
theorem spin_eq (a : I) : rotation (h.X ζ a) = eval (z:ℂ) (D.T a) • 𝟙 _ := by
  apply Monomial.spin
  intro i
  refine ⟨(h.spin a i).1,?_⟩
  rw [← (h.spin a i).2, (WeylLib.Topo.DoubleRep.Scalar.product _ root pos _ _ (by simp [one]; omega)).2,
    one_eval,mul_one,power_eval,← Units.val_pow_eq_pow_val]
  rfl

omit [Fintype G] [DecidableEq G] in
theorem link_eq (a b : I) :
    trace (h.X ζ a ⊗ h.X ζ b) ((β_ (h.X ζ b) (h.X ζ a)).inv ≫
      (β_ (h.X ζ a) (h.X ζ b)).inv) = eval (z:ℂ) (D.S a b) := by
  rw [← h.linkEq a b,link,(dot_eval _ root pos _ _ (fun _ => by simp [one]; omega)).2]
  unfold X
  rw [Monomial.inverse_trace,← Fintype.sum_prod_type']
  refine Eq.trans ?_ (finProdFinEquiv.symm.sum_comp (fun p : Fin (D.dim a) × Fin (D.dim b) =>
    eval (z:ℂ) (D.term n a b p.1 p.2) * eval (z:ℂ) (one phi))).symm
  apply Finset.sum_congr rfl
  rintro ⟨i,j⟩ _
  simp only [action,term,one_eval,mul_one]
  by_cases h₀ : D.step b j (D.flux a i) = j ∧ D.step a i (D.flux b j) = i
  · erw [ite_eq_left h₀,ite_eq_left h₀,power_eval,Units.val_mul,Units.val_inv_eq_inv_val,Units.val_inv_eq_inv_val,
      Units.val_pow_eq_pow_val,Units.val_pow_eq_pow_val,← mul_inv_rev,← pow_add,add_comm (D.χ a i _)]
    have reduce (k : ℕ) : (z:ℂ)^(k%n) = (z:ℂ)^k := by
      rw [← Units.val_pow_eq_pow_val,← Units.val_pow_eq_pow_val]
      exact congrArg Units.val (PointedData.Valid.same ζ (Nat.mod_mod k n))
    rw [reduce]
    apply inv_eq_of_mul_eq_one_right
    rw [← pow_add, Nat.add_sub_of_le (Nat.add_le_add (h.bounds b j _).2.le (h.bounds a i _).2.le),
      pow_add,ζ.pow_eq_one,mul_one]
  · erw [ite_eq_right h₀,ite_eq_right h₀]; rfl
end Valid
end MonomialData
end
end WeylLib.Cohomology.TwistedDouble
