import Mathlib.Basic.Complex.Basic
import Mathlib.CategoryTheory.Category.Basic
import Mathlib.CategoryTheory.Monoidal.Category
import Mathlib.CategoryTheory.Monoidal.Braided.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Prod
import Mathlib.LinearAlgebra.Matrix.ConjTranspose
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.Ring

/-!
# Hilbert-space instantiation of dagger braided traced monoidal diagram calculus

This module defines `LinearDaggerDiagram`, a `ℂ`-linear dagger braided traced rigid monoidal
diagram interface extending `WeylCore.Diagram` with genuine complex scalars, antilinear
adjoint (`adjScale : adj (scale c f) = scale (star c) (adj f)`), braiding naturality,
dagger-traced yanking, and rigid cup/cap snake laws.

It then constructs the concrete finite-dimensional Hilbert space instantiation
`finHilbDiagram`, where:
- an object word `w : List ℕ` denotes the finite Hilbert space `Fin (wordDim w) → ℂ` of
  dimension `wordDim w` (product of local dimensions, with `wordDim [] = 1`);
- morphisms `Hom a b` are complex matrices `Matrix (Fin (wordDim b)) (Fin (wordDim a)) ℂ`;
- composition is matrix multiplication (`comp f g := g * f`);
- tensor product is the reindexed Kronecker product (`Matrix.kroneckerMap (· * ·)`);
- adjoint is the Hermitian conjugate transpose (`Matrix.conjTranspose`);
- scaling is genuine `ℂ`-scalar multiplication (`c • f`);
- braiding is the unitary swap matrix (`finBraid`);
- trace closure is partial trace (`finClose`);
- cup and cap are the maximally entangled state and covector (`finCup`, `finCap`).
-/

namespace WeylLib.CoreDiagramBridge

open Finset Matrix
open scoped Matrix Kronecker

/-- An object word is a list of local Hilbert-space dimensions (`[]` denotes the scalar unit `ℂ`). -/
abbrev Word := List ℕ

/-- Total Hilbert-space dimension of an object word: product of local dimensions (`wordDim [] = 1`). -/
def wordDim : Word → ℕ
  | [] => 1
  | d :: w => d * wordDim w

instance : NeZero (wordDim []) := ⟨Nat.one_ne_zero⟩

theorem wordDim_nil : wordDim [] = 1 := rfl

theorem wordDim_append (a b : Word) : wordDim (a ++ b) = wordDim a * wordDim b := by
  induction a with
  | nil => simp [wordDim]
  | cons d a ih => simp [wordDim, ih, Nat.mul_assoc]

/-- Complex-linear dagger braided traced rigid monoidal diagram calculus. -/
structure LinearDaggerDiagram where
  Hom : Word → Word → Type
  ident : (a : Word) → Hom a a
  comp : ∀ {a b c}, Hom a b → Hom b c → Hom a c
  tensor : ∀ {a b c d}, Hom a b → Hom c d → Hom (a ++ c) (b ++ d)
  adj : ∀ {a b}, Hom a b → Hom b a
  scale : ∀ {a b}, ℂ → Hom a b → Hom a b
  add : ∀ {a b}, Hom a b → Hom a b → Hom a b
  zero : (a b : Word) → Hom a b
  braid : (a b : Word) → Bool → Hom (a ++ b) (b ++ a)
  close : ∀ a b t, Hom (a ++ t) (b ++ t) → Hom a b
  cup : (a : Word) → Hom [] (a ++ a)
  cap : (a : Word) → Hom (a ++ a) []
  -- Category axioms
  leftId : ∀ {a b} (f : Hom a b), comp (ident a) f = f
  rightId : ∀ {a b} (f : Hom a b), comp f (ident b) = f
  assoc : ∀ {a b c d} (f : Hom a b) (g : Hom b c) (h : Hom c d),
    comp (comp f g) h = comp f (comp g h)
  -- Strict monoidal axioms
  tensorLeft : ∀ {a b} (f : Hom a b), tensor (ident []) f = f
  tensorRight : ∀ {a b} (f : Hom a b), HEq (tensor f (ident [])) f
  tensorAssoc : ∀ {a b c d e f} (x : Hom a b) (y : Hom c d) (z : Hom e f),
    HEq (tensor (tensor x y) z) (tensor x (tensor y z))
  tensorId : ∀ a b, tensor (ident a) (ident b) = ident (a ++ b)
  interchange : ∀ {a b c d e f} (x : Hom a b) (y : Hom b c) (z : Hom d e) (w : Hom e f),
    comp (tensor x z) (tensor y w) = tensor (comp x y) (comp z w)
  -- Complex-linear enrichment
  zeroComp : ∀ {a b c} (f : Hom b c), comp (zero a b) f = zero a c
  compZero : ∀ {a b c} (f : Hom a b), comp f (zero b c) = zero a c
  zeroAdd : ∀ {a b} (f : Hom a b), add (zero a b) f = f
  addZero : ∀ {a b} (f : Hom a b), add f (zero a b) = f
  addAssoc : ∀ {a b} (f g h : Hom a b), add (add f g) h = add f (add g h)
  swapAdd : ∀ {a b} (f g : Hom a b), add f g = add g f
  compAdd : ∀ {a b c} (f : Hom a b) (g h : Hom b c),
    comp f (add g h) = add (comp f g) (comp f h)
  addComp : ∀ {a b c} (f g : Hom a b) (h : Hom b c),
    comp (add f g) h = add (comp f h) (comp g h)
  addTensor : ∀ {a b c d} (f g : Hom a b) (h : Hom c d),
    tensor (add f g) h = add (tensor f h) (tensor g h)
  tensorAdd : ∀ {a b c d} (f : Hom a b) (g h : Hom c d),
    tensor f (add g h) = add (tensor f g) (tensor f h)
  scaleAdd : ∀ {a b} (c : ℂ) (f g : Hom a b), scale c (add f g) = add (scale c f) (scale c g)
  scaleComp : ∀ {a b c} (k : ℂ) (f : Hom a b) (g : Hom b c),
    comp (scale k f) g = scale k (comp f g)
  compScale : ∀ {a b c} (k : ℂ) (f : Hom a b) (g : Hom b c),
    comp f (scale k g) = scale k (comp f g)
  scaleTensor : ∀ {a b c d} (k : ℂ) (f : Hom a b) (g : Hom c d),
    tensor (scale k f) g = scale k (tensor f g)
  tensorScale : ∀ {a b c d} (k : ℂ) (f : Hom a b) (g : Hom c d),
    tensor f (scale k g) = scale k (tensor f g)
  scaleOne : ∀ {a b} (f : Hom a b), scale 1 f = f
  scaleMul : ∀ {a b} (j k : ℂ) (f : Hom a b), scale j (scale k f) = scale (j * k) f
  -- Antilinear dagger axioms
  adjAdd : ∀ {a b} (f g : Hom a b), adj (add f g) = add (adj f) (adj g)
  adjZero : ∀ a b, adj (zero a b) = zero b a
  adjAdj : ∀ {a b} (f : Hom a b), adj (adj f) = f
  adjId : ∀ a, adj (ident a) = ident a
  adjComp : ∀ {a b c} (f : Hom a b) (g : Hom b c),
    adj (comp f g) = comp (adj g) (adj f)
  adjTensor : ∀ {a b c d} (f : Hom a b) (g : Hom c d),
    adj (tensor f g) = tensor (adj f) (adj g)
  adjScale : ∀ {a b} (c : ℂ) (f : Hom a b), adj (scale c f) = scale (star c) (adj f)
  -- Unitary braiding and naturality
  adjBraid : ∀ a b i, adj (braid a b i) = braid b a (!i)
  braidCancel : ∀ a b i, comp (braid a b i) (braid b a (!i)) = ident (a ++ b)
  braidNaturality : ∀ {a b c d} (f : Hom a b) (g : Hom c d) (i : Bool),
    comp (tensor f g) (braid b d i) = comp (braid a c i) (tensor g f)
  -- Dagger partial trace axioms
  closeZero : ∀ a b t, close a b t (zero (a ++ t) (b ++ t)) = zero a b
  closeAdd : ∀ a b t (f g : Hom (a ++ t) (b ++ t)),
    close a b t (add f g) = add (close a b t f) (close a b t g)
  closeScale : ∀ a b t (c : ℂ) (f : Hom (a ++ t) (b ++ t)),
    close a b t (scale c f) = scale c (close a b t f)
  closeAdj : ∀ a b t (f : Hom (a ++ t) (b ++ t)),
    adj (close a b t f) = close b a t (adj f)
  closeYanking : ∀ a i, close a a a (braid a a i) = ident a
  -- Rigid duality (cup/cap and snake identities)
  adjCup : ∀ a, adj (cup a) = cap a
  snakeLeft : ∀ a,
    comp (tensor (cup a) (ident a))
      (comp (@Eq.rec Word ((a ++ a) ++ a) (fun x _ => Hom ((a ++ a) ++ a) x)
          (ident ((a ++ a) ++ a)) (a ++ (a ++ a)) (List.append_assoc a a a))
        (comp (tensor (ident a) (cap a))
          (@Eq.rec Word (a ++ []) (fun x _ => Hom (a ++ []) x)
            (ident (a ++ [])) a (List.append_nil a)))) = ident a
  snakeRight : ∀ a,
    comp (@Eq.rec Word a (fun x _ => Hom a x) (ident a) (a ++ []) (List.append_nil a).symm)
      (comp (tensor (ident a) (cup a))
        (comp (@Eq.rec Word (a ++ (a ++ a)) (fun x _ => Hom (a ++ (a ++ a)) x)
            (ident (a ++ (a ++ a))) ((a ++ a) ++ a) (List.append_assoc a a a).symm)
          (tensor (cap a) (ident a)))) = ident a

/-- Canonical transport isomorphism along an equality of object words. -/
def LinearDaggerDiagram.eqToHom (D : LinearDaggerDiagram) {a b : Word} (h : a = b) : D.Hom a b :=
  @Eq.rec Word a (fun x _ => D.Hom a x) (D.ident a) b h

section FinHilbConstruction

/-- Canonical bijection `Fin (wordDim a) × Fin (wordDim b) ≃ Fin (wordDim (a ++ b))`
ordered big-endian (`(i, j) ↦ j + wordDim b * i`), making associativity and unitors
strictly value-preserving on `.val`. -/
def splitEquiv (a b : Word) : Fin (wordDim a) × Fin (wordDim b) ≃ Fin (wordDim (a ++ b)) :=
  finProdFinEquiv.trans (finCongr (wordDim_append a b).symm)

theorem splitEquiv_val (a b : Word) (i : Fin (wordDim a)) (j : Fin (wordDim b)) :
    (splitEquiv a b (i, j)).val = j.val + wordDim b * i.val :=
  rfl

/-- Unitary wire-swap bijection `Fin (wordDim (a ++ b)) ≃ Fin (wordDim (b ++ a))`. -/
def swapEquiv (a b : Word) : Fin (wordDim (a ++ b)) ≃ Fin (wordDim (b ++ a)) :=
  (splitEquiv a b).symm.trans ((Equiv.prodComm _ _).trans (splitEquiv b a))

theorem swapEquiv_symm (a b : Word) : (swapEquiv a b).symm = swapEquiv b a := by
  ext r
  rfl

theorem swapEquiv_swapEquiv (a b : Word) (r : Fin (wordDim (b ++ a))) :
    swapEquiv a b (swapEquiv b a r) = r := by
  rw [← swapEquiv_symm a b, Equiv.apply_symm_apply]

theorem swapEquiv_splitEquiv (a b : Word) (i : Fin (wordDim a)) (j : Fin (wordDim b)) :
    swapEquiv a b (splitEquiv a b (i, j)) = splitEquiv b a (j, i) := by
  simp [swapEquiv]

/-- Kronecker tensor product on finite-dimensional Hilbert spaces. -/
def finTensor {a b c d : Word}
    (f : Matrix (Fin (wordDim b)) (Fin (wordDim a)) ℂ)
    (g : Matrix (Fin (wordDim d)) (Fin (wordDim c)) ℂ) :
    Matrix (Fin (wordDim (b ++ d))) (Fin (wordDim (a ++ c))) ℂ :=
  Matrix.reindex (splitEquiv b d) (splitEquiv a c) (f ⊗ₖ g)

theorem finTensor_apply {a b c d : Word}
    (f : Matrix (Fin (wordDim b)) (Fin (wordDim a)) ℂ)
    (g : Matrix (Fin (wordDim d)) (Fin (wordDim c)) ℂ)
    (r : Fin (wordDim (b ++ d))) (s : Fin (wordDim (a ++ c))) :
    finTensor f g r s =
      f ((splitEquiv b d).symm r).1 ((splitEquiv a c).symm s).1 *
        g ((splitEquiv b d).symm r).2 ((splitEquiv a c).symm s).2 :=
  rfl

theorem finTensor_splitEquiv {a b c d : Word}
    (f : Matrix (Fin (wordDim b)) (Fin (wordDim a)) ℂ)
    (g : Matrix (Fin (wordDim d)) (Fin (wordDim c)) ℂ)
    (r₁ : Fin (wordDim b)) (r₂ : Fin (wordDim d))
    (s₁ : Fin (wordDim a)) (s₂ : Fin (wordDim c)) :
    finTensor f g (splitEquiv b d (r₁, r₂)) (splitEquiv a c (s₁, s₂)) =
      f r₁ s₁ * g r₂ s₂ := by
  simp [finTensor_apply]

/-- Unitary braiding (swap) matrix on `Fin (wordDim (a ++ b)) → ℂ`. -/
def finBraid (a b : Word) (_ : Bool) :
    Matrix (Fin (wordDim (b ++ a))) (Fin (wordDim (a ++ b))) ℂ :=
  Matrix.of fun r s => if r = swapEquiv a b s then 1 else 0

/-- Partial trace over the trailing Hilbert space factor `t`. -/
def finClose (a b t : Word)
    (f : Matrix (Fin (wordDim (b ++ t))) (Fin (wordDim (a ++ t))) ℂ) :
    Matrix (Fin (wordDim b)) (Fin (wordDim a)) ℂ :=
  Matrix.of fun r s => ∑ k : Fin (wordDim t), f (splitEquiv b t (r, k)) (splitEquiv a t (s, k))

/-- Maximally entangled cup morphism `ℂ → H_a ⊗ H_a`, `1 ↦ ∑_i |i⟩ ⊗ |i⟩`. -/
def finCup (a : Word) : Matrix (Fin (wordDim (a ++ a))) (Fin (wordDim [])) ℂ :=
  Matrix.of fun r _ =>
    if ((splitEquiv a a).symm r).1 = ((splitEquiv a a).symm r).2 then 1 else 0

/-- Maximally entangled cap morphism `H_a ⊗ H_a → ℂ`, `|i⟩ ⊗ |j⟩ ↦ δ_{ij}`. -/
def finCap (a : Word) : Matrix (Fin (wordDim [])) (Fin (wordDim (a ++ a))) ℂ :=
  (finCup a)ᴴ

theorem finCap_apply (a : Word) (r : Fin (wordDim [])) (s : Fin (wordDim (a ++ a))) :
    finCap a r s = if ((splitEquiv a a).symm s).1 = ((splitEquiv a a).symm s).2 then 1 else 0 := by
  simp only [finCap, finCup, Matrix.conjTranspose_apply, Matrix.of_apply]
  split_ifs <;> simp

private theorem splitEquiv_nil_left (a : Word) (j : Fin (wordDim a)) :
    splitEquiv [] a (0, j) = j := by
  apply Fin.ext
  rw [splitEquiv_val]
  change j.val + wordDim a * 0 = j.val
  simp

private theorem splitEquiv_symm_nil_left (a : Word) (j : Fin (wordDim a)) :
    (splitEquiv [] a).symm j = (0, j) := by
  rw [Equiv.symm_apply_eq]
  exact (splitEquiv_nil_left a j).symm

private theorem finTensor_splitEquiv_nil_left {b c d : Word}
    (f : Matrix (Fin (wordDim b)) (Fin (wordDim [])) ℂ)
    (g : Matrix (Fin (wordDim d)) (Fin (wordDim c)) ℂ)
    (r₁ : Fin (wordDim b)) (r₂ : Fin (wordDim d)) (s : Fin (wordDim c)) :
    finTensor f g (splitEquiv b d (r₁, r₂)) s = f r₁ 0 * g r₂ s := by
  rw [finTensor_apply, Equiv.symm_apply_apply, splitEquiv_symm_nil_left]

private theorem finTensor_nil_left_splitEquiv {a c d : Word}
    (f : Matrix (Fin (wordDim [])) (Fin (wordDim a)) ℂ)
    (g : Matrix (Fin (wordDim d)) (Fin (wordDim c)) ℂ)
    (r : Fin (wordDim d)) (s₁ : Fin (wordDim a)) (s₂ : Fin (wordDim c)) :
    finTensor f g r (splitEquiv a c (s₁, s₂)) = f 0 s₁ * g r s₂ := by
  rw [finTensor_apply, Equiv.symm_apply_apply, splitEquiv_symm_nil_left]

private theorem splitEquiv_nil_right (a : Word) (i : Fin (wordDim a)) :
    splitEquiv a [] (i, 0) = Fin.cast (congrArg wordDim (List.append_nil a).symm) i := by
  apply Fin.ext
  rw [splitEquiv_val, Fin.val_cast]
  change 0 + 1 * i.val = i.val
  simp

private theorem splitEquiv_symm_nil_right (a : Word) (r : Fin (wordDim (a ++ []))) :
    (splitEquiv a []).symm r = (Fin.cast (congrArg wordDim (List.append_nil a)) r, 0) := by
  rw [Equiv.symm_apply_eq]
  apply Fin.ext
  rw [splitEquiv_val, Fin.val_cast]
  change r.val = 0 + 1 * r.val
  simp

private theorem splitEquiv_assoc (a b c : Word)
    (i : Fin (wordDim a)) (j : Fin (wordDim b)) (k : Fin (wordDim c)) :
    Fin.cast (congrArg wordDim (List.append_assoc a b c))
        (splitEquiv (a ++ b) c (splitEquiv a b (i, j), k)) =
      splitEquiv a (b ++ c) (i, splitEquiv b c (j, k)) := by
  apply Fin.ext
  simp only [Fin.val_cast, splitEquiv_val, wordDim_append]
  ring

private theorem splitEquiv_assoc_symm (a b c : Word)
    (i : Fin (wordDim a)) (j : Fin (wordDim b)) (k : Fin (wordDim c)) :
    Fin.cast (congrArg wordDim (List.append_assoc a b c).symm)
        (splitEquiv a (b ++ c) (i, splitEquiv b c (j, k))) =
      splitEquiv (a ++ b) c (splitEquiv a b (i, j), k) := by
  apply Fin.ext
  simp only [Fin.val_cast, splitEquiv_val, wordDim_append]
  ring

private theorem matrix_heq_of_val {m₁ n₁ m₂ n₂ : ℕ}
    (hm : m₁ = m₂) (hn : n₁ = n₂)
    (M : Matrix (Fin m₁) (Fin n₁) ℂ) (N : Matrix (Fin m₂) (Fin n₂) ℂ)
    (h : ∀ (r : Fin m₁) (s : Fin n₁), M r s = N (Fin.cast hm r) (Fin.cast hn s)) :
    HEq M N := by
  subst hm hn
  exact heq_of_eq (Matrix.ext fun r s => h r s)

private theorem finEqToHom_mul {a b c : Word} (h : b = c)
    (f : Matrix (Fin (wordDim b)) (Fin (wordDim a)) ℂ)
    (r : Fin (wordDim c)) (s : Fin (wordDim a)) :
    ((@Eq.rec Word b (fun x _ => Matrix (Fin (wordDim x)) (Fin (wordDim b)) ℂ) 1 c h) * f) r s =
      f (Fin.cast (congrArg wordDim h.symm) r) s := by
  cases h
  simp

private theorem mul_finEqToHom {a b c : Word} (h : a = b)
    (f : Matrix (Fin (wordDim c)) (Fin (wordDim b)) ℂ)
    (r : Fin (wordDim c)) (s : Fin (wordDim a)) :
    (f * (@Eq.rec Word a (fun x _ => Matrix (Fin (wordDim x)) (Fin (wordDim a)) ℂ) 1 b h)) r s =
      f r (Fin.cast (congrArg wordDim h) s) := by
  cases h
  simp

private theorem finTensor_left {a b : Word}
    (f : Matrix (Fin (wordDim b)) (Fin (wordDim a)) ℂ) :
    finTensor (1 : Matrix (Fin (wordDim [])) (Fin (wordDim [])) ℂ) f = f := by
  ext r s
  rw [finTensor_apply, splitEquiv_symm_nil_left, splitEquiv_symm_nil_left]
  simp

private theorem finTensor_right {a b : Word}
    (f : Matrix (Fin (wordDim b)) (Fin (wordDim a)) ℂ) :
    HEq (finTensor f (1 : Matrix (Fin (wordDim [])) (Fin (wordDim [])) ℂ)) f := by
  apply matrix_heq_of_val (congrArg wordDim (List.append_nil b))
    (congrArg wordDim (List.append_nil a))
  intro r s
  rw [finTensor_apply, splitEquiv_symm_nil_right, splitEquiv_symm_nil_right]
  simp

private theorem finTensor_assoc {a b c d e f : Word}
    (x : Matrix (Fin (wordDim b)) (Fin (wordDim a)) ℂ)
    (y : Matrix (Fin (wordDim d)) (Fin (wordDim c)) ℂ)
    (z : Matrix (Fin (wordDim f)) (Fin (wordDim e)) ℂ) :
    HEq (finTensor (finTensor x y) z) (finTensor x (finTensor y z)) := by
  apply matrix_heq_of_val (congrArg wordDim (List.append_assoc b d f))
    (congrArg wordDim (List.append_assoc a c e))
  intro r s
  set rk := (splitEquiv (b ++ d) f).symm r
  set rij := (splitEquiv b d).symm rk.1
  set sk := (splitEquiv (a ++ c) e).symm s
  set sij := (splitEquiv a c).symm sk.1
  have hr : r = splitEquiv (b ++ d) f (splitEquiv b d (rij.1, rij.2), rk.2) := by
    simp [rij, rk]
  have hs : s = splitEquiv (a ++ c) e (splitEquiv a c (sij.1, sij.2), sk.2) := by
    simp [sij, sk]
  rw [hr, hs, splitEquiv_assoc, splitEquiv_assoc]
  simp only [finTensor_splitEquiv]
  ring

private theorem finTensor_id (a b : Word) :
    finTensor (1 : Matrix (Fin (wordDim a)) (Fin (wordDim a)) ℂ)
      (1 : Matrix (Fin (wordDim b)) (Fin (wordDim b)) ℂ) = 1 := by
  ext r s
  simp only [finTensor, Matrix.one_kronecker_one, Matrix.reindex_apply, Matrix.submatrix_apply,
    Matrix.one_apply, EmbeddingLike.apply_eq_iff_eq]

private theorem finTensor_interchange {a b c d e f : Word}
    (x : Matrix (Fin (wordDim b)) (Fin (wordDim a)) ℂ)
    (y : Matrix (Fin (wordDim c)) (Fin (wordDim b)) ℂ)
    (z : Matrix (Fin (wordDim e)) (Fin (wordDim d)) ℂ)
    (w : Matrix (Fin (wordDim f)) (Fin (wordDim e)) ℂ) :
    finTensor y w * finTensor x z = finTensor (y * x) (w * z) := by
  unfold finTensor
  rw [Matrix.reindex_apply, Matrix.reindex_apply, Matrix.reindex_apply,
    Matrix.submatrix_mul_equiv, ← Matrix.mul_kronecker_mul]

private theorem finTensor_adj {a b c d : Word}
    (f : Matrix (Fin (wordDim b)) (Fin (wordDim a)) ℂ)
    (g : Matrix (Fin (wordDim d)) (Fin (wordDim c)) ℂ) :
    (finTensor f g)ᴴ = finTensor fᴴ gᴴ := by
  ext r s
  simp [finTensor_apply, star_mul, mul_comm]

private theorem finBraid_adj (a b : Word) (i : Bool) :
    (finBraid a b i)ᴴ = finBraid b a (!i) := by
  ext r s
  simp only [finBraid, Matrix.conjTranspose_apply, Matrix.of_apply]
  have heq : (s = swapEquiv a b r) ↔ (r = swapEquiv b a s) := by
    rw [← swapEquiv_symm a b, eq_comm, Equiv.eq_symm_apply, eq_comm]
  by_cases h : r = swapEquiv b a s
  · rw [if_pos (heq.mpr h), if_pos h, star_one]
  · have h' : s ≠ swapEquiv a b r := fun hs => h (heq.mp hs)
    rw [if_neg h', if_neg h, star_zero]

private theorem finBraid_cancel (a b : Word) (i : Bool) :
    finBraid b a (!i) * finBraid a b i = 1 := by
  ext r s
  simp only [Matrix.mul_apply, finBraid, Matrix.of_apply, Matrix.one_apply]
  rw [Fintype.sum_eq_single (swapEquiv a b s)]
  · rw [← swapEquiv_symm a b, Equiv.symm_apply_apply]
    simp
  · intro k hk
    simp [hk]

private theorem finBraid_naturality {a b c d : Word}
    (f : Matrix (Fin (wordDim b)) (Fin (wordDim a)) ℂ)
    (g : Matrix (Fin (wordDim d)) (Fin (wordDim c)) ℂ) (i : Bool) :
    finBraid b d i * finTensor f g = finTensor g f * finBraid a c i := by
  ext r s
  simp only [Matrix.mul_apply, finBraid, Matrix.of_apply]
  rw [Fintype.sum_eq_single (swapEquiv d b r)]
  · rw [Fintype.sum_eq_single (swapEquiv a c s)]
    · rw [swapEquiv_swapEquiv b d r]
      simp only [eq_self, ↓reduceIte, one_mul, mul_one, finTensor_apply]
      have h1 : (splitEquiv b d).symm (swapEquiv d b r) =
          (((splitEquiv d b).symm r).2, ((splitEquiv d b).symm r).1) := by
        simp [swapEquiv]; rfl
      have h2 : (splitEquiv c a).symm (swapEquiv a c s) =
          (((splitEquiv a c).symm s).2, ((splitEquiv a c).symm s).1) := by
        simp [swapEquiv]; rfl
      rw [h1, h2]
      exact mul_comm _ _
    · intro k hk
      simp [hk]
  · intro k hk
    have hne : r ≠ swapEquiv b d k := by
      intro h
      apply hk
      rw [h, ← swapEquiv_symm b d, Equiv.symm_apply_apply]
    simp [hne]

private theorem finClose_yanking (a : Word) (i : Bool) :
    finClose a a a (finBraid a a i) = 1 := by
  ext r s
  simp only [finClose, finBraid, Matrix.of_apply, Matrix.one_apply]
  rw [Fintype.sum_eq_single s]
  · rw [swapEquiv_splitEquiv]
    simp only [EmbeddingLike.apply_eq_iff_eq, Prod.mk.injEq, and_true]
  · intro k hk
    rw [swapEquiv_splitEquiv]
    have hne : splitEquiv a a (r, k) ≠ splitEquiv a a (k, s) := by
      intro h
      have hp := (splitEquiv a a).injective h
      exact hk (Prod.mk.inj hp).2
    simp [hne]

private theorem finSnake_left (a : Word) :
    (((@Eq.rec Word (a ++ []) (fun x _ => Matrix (Fin (wordDim x)) (Fin (wordDim (a ++ []))) ℂ)
        1 a (List.append_nil a)) *
      finTensor (1 : Matrix (Fin (wordDim a)) (Fin (wordDim a)) ℂ) (finCap a)) *
      (@Eq.rec Word ((a ++ a) ++ a)
          (fun x _ => Matrix (Fin (wordDim x)) (Fin (wordDim ((a ++ a) ++ a))) ℂ)
          1 (a ++ (a ++ a)) (List.append_assoc a a a))) *
      finTensor (finCup a) (1 : Matrix (Fin (wordDim a)) (Fin (wordDim a)) ℂ) =
      (1 : Matrix (Fin (wordDim a)) (Fin (wordDim a)) ℂ) := by
  rw [Matrix.mul_assoc, Matrix.mul_assoc]
  ext r s
  rw [finEqToHom_mul (List.append_nil a), ← Matrix.mul_assoc, Matrix.mul_apply]
  set p₀ : Fin (wordDim ((a ++ a) ++ a)) :=
    splitEquiv (a ++ a) a (splitEquiv a a (s, s), s)
  have hr : Fin.cast (congrArg wordDim (List.append_nil a).symm) r = splitEquiv a [] (r, 0) :=
    (splitEquiv_nil_right a r).symm
  rw [Fintype.sum_eq_single p₀]
  · dsimp only [p₀]
    rw [mul_finEqToHom (List.append_assoc a a a), hr, splitEquiv_assoc a a a s s s,
      finTensor_splitEquiv, finTensor_splitEquiv_nil_left]
    simp only [finCap_apply, finCup, Matrix.of_apply, Equiv.symm_apply_apply, Matrix.one_apply,
      eq_self, ↓reduceIte, mul_one, one_mul]
  · intro p hp
    rw [mul_finEqToHom (List.append_assoc a a a)]
    set pk := (splitEquiv (a ++ a) a).symm p
    set pij := (splitEquiv a a).symm pk.1
    have hp_eq : p = splitEquiv (a ++ a) a (splitEquiv a a (pij.1, pij.2), pk.2) := by
      simp [pij, pk]
    rw [hp_eq, hr, splitEquiv_assoc, finTensor_splitEquiv, finTensor_splitEquiv_nil_left]
    simp only [finCap_apply, finCup, Matrix.of_apply, Equiv.symm_apply_apply, Matrix.one_apply]
    by_cases hks : pk.2 = s
    · by_cases hij : pij.1 = pij.2
      · by_cases hjk : pij.2 = pk.2
        · exfalso
          apply hp
          rw [hp_eq, hij, hjk, hks]
        · simp [hjk]
      · simp [hij]
    · simp [hks]

private theorem finSnake_right (a : Word) :
    ((finTensor (finCap a) (1 : Matrix (Fin (wordDim a)) (Fin (wordDim a)) ℂ) *
        (@Eq.rec Word (a ++ (a ++ a))
            (fun x _ => Matrix (Fin (wordDim x)) (Fin (wordDim (a ++ (a ++ a)))) ℂ)
            1 ((a ++ a) ++ a) (List.append_assoc a a a).symm)) *
      finTensor (1 : Matrix (Fin (wordDim a)) (Fin (wordDim a)) ℂ) (finCup a)) *
      (@Eq.rec Word a (fun x _ => Matrix (Fin (wordDim x)) (Fin (wordDim a)) ℂ)
        1 (a ++ []) (List.append_nil a).symm) =
      (1 : Matrix (Fin (wordDim a)) (Fin (wordDim a)) ℂ) := by
  ext r s
  rw [mul_finEqToHom (List.append_nil a).symm, Matrix.mul_apply]
  set q₀ : Fin (wordDim (a ++ (a ++ a))) :=
    splitEquiv a (a ++ a) (s, splitEquiv a a (s, s))
  have hs : Fin.cast (congrArg wordDim (List.append_nil a).symm) s = splitEquiv a [] (s, 0) :=
    (splitEquiv_nil_right a s).symm
  rw [Fintype.sum_eq_single q₀]
  · dsimp only [q₀]
    rw [mul_finEqToHom (List.append_assoc a a a).symm, splitEquiv_assoc_symm a a a s s s,
      finTensor_nil_left_splitEquiv, hs, finTensor_splitEquiv]
    simp only [finCap_apply, finCup, Matrix.of_apply, Equiv.symm_apply_apply, Matrix.one_apply,
      eq_self, ↓reduceIte, mul_one, one_mul]
  · intro q hq
    rw [mul_finEqToHom (List.append_assoc a a a).symm]
    set qi := (splitEquiv a (a ++ a)).symm q
    set qjk := (splitEquiv a a).symm qi.2
    have hq_eq : q = splitEquiv a (a ++ a) (qi.1, splitEquiv a a (qjk.1, qjk.2)) := by
      simp [qjk, qi]
    rw [hq_eq, splitEquiv_assoc_symm, finTensor_nil_left_splitEquiv, hs, finTensor_splitEquiv]
    simp only [finCap_apply, finCup, Matrix.of_apply, Equiv.symm_apply_apply, Matrix.one_apply]
    by_cases his : qi.1 = s
    · by_cases hij : qi.1 = qjk.1
      · by_cases hjk : qjk.1 = qjk.2
        · exfalso
          apply hq
          rw [hq_eq, ← hjk, ← hij, his]
        · simp [hjk]
      · simp [hij]
    · simp [his]

/-- Concrete finite-dimensional Hilbert space instantiation of `LinearDaggerDiagram`. -/
def finHilbDiagram : LinearDaggerDiagram where
  Hom a b := Matrix (Fin (wordDim b)) (Fin (wordDim a)) ℂ
  ident a := 1
  comp f g := g * f
  tensor f g := finTensor f g
  adj f := fᴴ
  scale c f := c • f
  add f g := f + g
  zero a b := 0
  braid a b i := finBraid a b i
  close a b t f := finClose a b t f
  cup a := finCup a
  cap a := finCap a
  leftId f := Matrix.mul_one f
  rightId f := Matrix.one_mul f
  assoc f g h := (Matrix.mul_assoc h g f).symm
  tensorLeft f := finTensor_left f
  tensorRight f := finTensor_right f
  tensorAssoc x y z := finTensor_assoc x y z
  tensorId a b := finTensor_id a b
  interchange x y z w := finTensor_interchange x y z w
  zeroComp f := Matrix.mul_zero f
  compZero f := Matrix.zero_mul f
  zeroAdd f := zero_add f
  addZero f := add_zero f
  addAssoc f g h := add_assoc f g h
  swapAdd f g := add_comm f g
  compAdd f g h := Matrix.add_mul g h f
  addComp f g h := Matrix.mul_add h f g
  addTensor f g h := by ext r s; simp [finTensor_apply, add_mul]
  tensorAdd f g h := by ext r s; simp [finTensor_apply, mul_add]
  scaleAdd c f g := smul_add c f g
  scaleComp k f g := Matrix.mul_smul g k f
  compScale k f g := Matrix.smul_mul k g f
  scaleTensor k f g := by ext r s; simp [finTensor_apply, mul_assoc]
  tensorScale k f g := by ext r s; simp [finTensor_apply, mul_left_comm]
  scaleOne f := one_smul ℂ f
  scaleMul j k f := smul_smul j k f
  adjAdd f g := Matrix.conjTranspose_add f g
  adjZero a b := Matrix.conjTranspose_zero
  adjAdj f := Matrix.conjTranspose_conjTranspose f
  adjId a := Matrix.conjTranspose_one
  adjComp f g := Matrix.conjTranspose_mul g f
  adjTensor f g := finTensor_adj f g
  adjScale c f := Matrix.conjTranspose_smul c f
  adjBraid a b i := finBraid_adj a b i
  braidCancel a b i := finBraid_cancel a b i
  braidNaturality f g i := finBraid_naturality f g i
  closeZero a b t := by ext r s; simp [finClose]
  closeAdd a b t f g := by ext r s; simp [finClose, Finset.sum_add_distrib]
  closeScale a b t c f := by ext r s; simp [finClose, Finset.mul_sum]
  closeAdj a b t f := by ext r s; simp [finClose, star_sum]
  closeYanking a i := finClose_yanking a i
  adjCup a := rfl
  snakeLeft a := finSnake_left a
  snakeRight a := finSnake_right a

/-- Closing a maximally entangled loop yields the Hilbert-space dimension `wordDim a`. -/
theorem finHilbDiagram_loop (a : Word) :
    finHilbDiagram.comp (finHilbDiagram.cup a) (finHilbDiagram.cap a) =
      finHilbDiagram.scale (wordDim a : ℂ) (finHilbDiagram.ident []) := by
  change finCap a * finCup a = (wordDim a : ℂ) • (1 : Matrix (Fin (wordDim [])) (Fin (wordDim [])) ℂ)
  ext r s
  have hr0 : r = 0 := Fin.ext (Nat.lt_one_iff.mp r.isLt)
  have hs0 : s = 0 := Fin.ext (Nat.lt_one_iff.mp s.isLt)
  subst hr0 hs0
  simp only [Matrix.mul_apply, Matrix.smul_apply, Matrix.one_apply, eq_self, ↓reduceIte, smul_eq_mul,
    mul_one, finCap_apply, finCup, Matrix.of_apply]
  have heq :
      (∑ p : Fin (wordDim (a ++ a)),
          (if ((splitEquiv a a).symm p).1 = ((splitEquiv a a).symm p).2 then (1 : ℂ) else 0) *
          (if ((splitEquiv a a).symm p).1 = ((splitEquiv a a).symm p).2 then (1 : ℂ) else 0)) =
      ∑ p : Fin (wordDim a) × Fin (wordDim a), if p.1 = p.2 then (1 : ℂ) else 0 := by
    refine Fintype.sum_equiv (splitEquiv a a).symm _ _ fun p => ?_
    split_ifs <;> simp
  rw [heq, Fintype.sum_prod_type]
  simp only [Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, mul_one]

end FinHilbConstruction

section MatCatInstance

open CategoryTheory

/-- Objects of the concrete finite-dimensional complex Hilbert-space category `MatCat`:
an object `⟨d⟩` represents `ℂ^d = Fin d → ℂ`, and morphisms `A ⟶ B` are complex matrices
`Matrix (Fin B.dim) (Fin A.dim) ℂ` with Kronecker tensor product and unitary swap braiding. -/
structure MatCat where
  dim : ℕ

/-- Permutation matrix `Matrix (Fin n) (Fin m) ℂ` associated to a bijection `e : Fin m ≃ Fin n`. -/
def permMat {m n : ℕ} (e : Fin m ≃ Fin n) : Matrix (Fin n) (Fin m) ℂ :=
  Matrix.of fun r s => if r = e s then 1 else 0

private theorem permMat_refl (m : ℕ) : permMat (Equiv.refl (Fin m)) = 1 := by
  ext r s
  simp only [permMat, Matrix.of_apply, Equiv.refl_apply, Matrix.one_apply]
  by_cases h : r = s <;> simp [h]

private theorem permMat_mul {m n k : ℕ} (e₁ : Fin m ≃ Fin n) (e₂ : Fin n ≃ Fin k) :
    permMat e₂ * permMat e₁ = permMat (e₁.trans e₂) := by
  ext r s
  simp only [Matrix.mul_apply, permMat, Matrix.of_apply, Equiv.trans_apply]
  rw [Fintype.sum_eq_single (e₁ s)]
  · simp only [↓reduceIte, mul_one]
    by_cases h : r = e₂ (e₁ s) <;> simp [h]
  · intro x hx
    simp [hx]

private theorem permMat_mul_matrix {m n k : ℕ} (e : Fin n ≃ Fin k)
    (f : Matrix (Fin n) (Fin m) ℂ) (r : Fin k) (s : Fin m) :
    (permMat e * f) r s = f (e.symm r) s := by
  simp only [Matrix.mul_apply, permMat, Matrix.of_apply]
  rw [Fintype.sum_eq_single (e.symm r)]
  · simp
  · intro x hx
    have hne : r ≠ e x := fun h => hx (e.injective (by rw [Equiv.apply_symm_apply, h]))
    simp [hne]

private theorem matrix_mul_permMat {m n k : ℕ} (e : Fin m ≃ Fin n)
    (f : Matrix (Fin k) (Fin n) ℂ) (r : Fin k) (s : Fin m) :
    (f * permMat e) r s = f r (e s) := by
  simp only [Matrix.mul_apply, permMat, Matrix.of_apply]
  rw [Fintype.sum_eq_single (e s)]
  · simp
  · intro x hx
    simp [hx]

/-- Reindexed Kronecker product on `Matrix (Fin n₁) (Fin m₁) ℂ` and
`Matrix (Fin n₂) (Fin m₂) ℂ`. -/
def matTensor {m₁ n₁ m₂ n₂ : ℕ}
    (f : Matrix (Fin n₁) (Fin m₁) ℂ) (g : Matrix (Fin n₂) (Fin m₂) ℂ) :
    Matrix (Fin (n₁ * n₂)) (Fin (m₁ * m₂)) ℂ :=
  Matrix.reindex finProdFinEquiv finProdFinEquiv (f ⊗ₖ g)

private theorem matTensor_apply {m₁ n₁ m₂ n₂ : ℕ}
    (f : Matrix (Fin n₁) (Fin m₁) ℂ) (g : Matrix (Fin n₂) (Fin m₂) ℂ)
    (r : Fin (n₁ * n₂)) (s : Fin (m₁ * m₂)) :
    matTensor f g r s =
      f (finProdFinEquiv.symm r).1 (finProdFinEquiv.symm s).1 *
        g (finProdFinEquiv.symm r).2 (finProdFinEquiv.symm s).2 :=
  rfl

private theorem matTensor_id (m n : ℕ) :
    matTensor (1 : Matrix (Fin m) (Fin m) ℂ) (1 : Matrix (Fin n) (Fin n) ℂ) = 1 := by
  ext r s
  simp only [matTensor, Matrix.one_kronecker_one, Matrix.reindex_apply, Matrix.submatrix_apply,
    Matrix.one_apply, EmbeddingLike.apply_eq_iff_eq]

private theorem matTensor_mul {m₁ n₁ k₁ m₂ n₂ k₂ : ℕ}
    (g₁ : Matrix (Fin k₁) (Fin n₁) ℂ) (g₂ : Matrix (Fin k₂) (Fin n₂) ℂ)
    (f₁ : Matrix (Fin n₁) (Fin m₁) ℂ) (f₂ : Matrix (Fin n₂) (Fin m₂) ℂ) :
    matTensor g₁ g₂ * matTensor f₁ f₂ = matTensor (g₁ * f₁) (g₂ * f₂) := by
  unfold matTensor
  rw [Matrix.reindex_apply, Matrix.reindex_apply, Matrix.reindex_apply,
    Matrix.submatrix_mul_equiv, ← Matrix.mul_kronecker_mul]

/-- Product of two index bijections under `finProdFinEquiv`. -/
def matProdEquiv {m₁ n₁ m₂ n₂ : ℕ} (e₁ : Fin m₁ ≃ Fin n₁) (e₂ : Fin m₂ ≃ Fin n₂) :
    Fin (m₁ * m₂) ≃ Fin (n₁ * n₂) :=
  finProdFinEquiv.symm.trans ((Equiv.prodCongr e₁ e₂).trans finProdFinEquiv)

private theorem matTensor_permMat {m₁ n₁ m₂ n₂ : ℕ}
    (e₁ : Fin m₁ ≃ Fin n₁) (e₂ : Fin m₂ ≃ Fin n₂) :
    matTensor (permMat e₁) (permMat e₂) = permMat (matProdEquiv e₁ e₂) := by
  ext r s
  rw [matTensor_apply]
  simp only [permMat, Matrix.of_apply, matProdEquiv, Equiv.trans_apply, Equiv.prodCongr_apply,
    Prod.map]
  have hiff :
      r = finProdFinEquiv (e₁ (finProdFinEquiv.symm s).1, e₂ (finProdFinEquiv.symm s).2) ↔
        (finProdFinEquiv.symm r).1 = e₁ (finProdFinEquiv.symm s).1 ∧
        (finProdFinEquiv.symm r).2 = e₂ (finProdFinEquiv.symm s).2 := by
    rw [← Equiv.symm_apply_eq finProdFinEquiv, Prod.ext_iff]
  by_cases h1 : (finProdFinEquiv.symm r).1 = e₁ (finProdFinEquiv.symm s).1
  · by_cases h2 : (finProdFinEquiv.symm r).2 = e₂ (finProdFinEquiv.symm s).2
    · rw [if_pos h1, if_pos h2, if_pos (hiff.mpr ⟨h1, h2⟩), mul_one]
    · rw [if_pos h1, if_neg h2, if_neg (fun h => h2 (hiff.mp h).2), mul_zero]
  · rw [if_neg h1, if_neg (fun h => h1 (hiff.mp h).1), zero_mul]

private theorem matProdEquiv_congr_left {m₁ m₂ n : ℕ} (h : m₁ = m₂) :
    matProdEquiv (finCongr h) (Equiv.refl (Fin n)) = finCongr (congrArg (· * n) h) := by
  cases h
  ext s
  simp [matProdEquiv]

private theorem matProdEquiv_congr_right {m n₁ n₂ : ℕ} (h : n₁ = n₂) :
    matProdEquiv (Equiv.refl (Fin m)) (finCongr h) = finCongr (congrArg (m * ·) h) := by
  cases h
  ext s
  simp [matProdEquiv]

/-- Unitary wire-swap bijection `Fin (m * n) ≃ Fin (n * m)`. -/
def matSwap (m n : ℕ) : Fin (m * n) ≃ Fin (n * m) :=
  finProdFinEquiv.symm.trans ((Equiv.prodComm _ _).trans finProdFinEquiv)

private theorem matSwap_symm (m n : ℕ) : (matSwap m n).symm = matSwap n m := by
  ext r
  rfl

private theorem matAssoc_apply (a b c : ℕ)
    (i : Fin a) (j : Fin b) (k : Fin c) :
    finCongr (Nat.mul_assoc a b c) (finProdFinEquiv (finProdFinEquiv (i, j), k)) =
      finProdFinEquiv (i, finProdFinEquiv (j, k)) := by
  apply Fin.ext
  change k.val + c * (j.val + b * i.val) = (k.val + c * j.val) + (b * c) * i.val
  ring

private theorem matAssoc_symm_apply (a b c : ℕ)
    (i : Fin a) (j : Fin b) (k : Fin c) :
    (finCongr (Nat.mul_assoc a b c)).symm (finProdFinEquiv (i, finProdFinEquiv (j, k))) =
      finProdFinEquiv (finProdFinEquiv (i, j), k) := by
  rw [Equiv.symm_apply_eq]
  exact (matAssoc_apply a b c i j k).symm

private theorem matLeftUnit_apply (a : ℕ) (i : Fin 1) (j : Fin a) :
    finCongr (Nat.one_mul a) (finProdFinEquiv (i, j)) = j := by
  have hi : i.val = 0 := Nat.lt_one_iff.mp i.isLt
  apply Fin.ext
  change j.val + a * i.val = j.val
  rw [hi]
  simp

private theorem matLeftUnit_symm_apply (a : ℕ) (j : Fin a) :
    (finCongr (Nat.one_mul a)).symm j = finProdFinEquiv ((0 : Fin 1), j) := by
  rw [Equiv.symm_apply_eq]
  exact (matLeftUnit_apply a 0 j).symm

private theorem matRightUnit_apply (a : ℕ) (i : Fin a) (j : Fin 1) :
    finCongr (Nat.mul_one a) (finProdFinEquiv (i, j)) = i := by
  have hj : j.val = 0 := Nat.lt_one_iff.mp j.isLt
  apply Fin.ext
  change j.val + 1 * i.val = i.val
  rw [hj]
  simp

private theorem matRightUnit_symm_apply (a : ℕ) (i : Fin a) :
    (finCongr (Nat.mul_one a)).symm i = finProdFinEquiv (i, (0 : Fin 1)) := by
  rw [Equiv.symm_apply_eq]
  exact (matRightUnit_apply a i 0).symm

instance : Category.{0} MatCat where
  Hom A B := Matrix (Fin B.dim) (Fin A.dim) ℂ
  id A := 1
  comp f g := g * f
  id_comp f := Matrix.mul_one f
  comp_id f := Matrix.one_mul f
  assoc f g h := (Matrix.mul_assoc h g f).symm

private def matIso {A B : MatCat} (e : Fin A.dim ≃ Fin B.dim) : A ≅ B where
  hom := permMat e
  inv := permMat e.symm
  hom_inv_id := by
    change permMat e.symm * permMat e = 1
    rw [permMat_mul, Equiv.self_trans_symm, permMat_refl]
  inv_hom_id := by
    change permMat e * permMat e.symm = 1
    rw [permMat_mul, Equiv.symm_trans_self, permMat_refl]

private theorem matTensor_associator_naturality {a₁ a₂ a₃ b₁ b₂ b₃ : ℕ}
    (f₁ : Matrix (Fin b₁) (Fin a₁) ℂ) (f₂ : Matrix (Fin b₂) (Fin a₂) ℂ)
    (f₃ : Matrix (Fin b₃) (Fin a₃) ℂ) :
    permMat (finCongr (Nat.mul_assoc b₁ b₂ b₃)) * matTensor (matTensor f₁ f₂) f₃ =
      matTensor f₁ (matTensor f₂ f₃) * permMat (finCongr (Nat.mul_assoc a₁ a₂ a₃)) := by
  ext r s
  rw [permMat_mul_matrix, matrix_mul_permMat]
  set r1 := (finProdFinEquiv.symm r).1
  set r23 := (finProdFinEquiv.symm r).2
  set r2 := (finProdFinEquiv.symm r23).1
  set r3 := (finProdFinEquiv.symm r23).2
  set s12 := (finProdFinEquiv.symm s).1
  set s3 := (finProdFinEquiv.symm s).2
  set s1 := (finProdFinEquiv.symm s12).1
  set s2 := (finProdFinEquiv.symm s12).2
  have hr : r = finProdFinEquiv (r1, finProdFinEquiv (r2, r3)) := by
    rw [show finProdFinEquiv (r2, r3) = r23 from Equiv.apply_symm_apply _ _]
    exact (Equiv.apply_symm_apply _ _).symm
  have hs : s = finProdFinEquiv (finProdFinEquiv (s1, s2), s3) := by
    rw [show finProdFinEquiv (s1, s2) = s12 from Equiv.apply_symm_apply _ _]
    exact (Equiv.apply_symm_apply _ _).symm
  rw [hr, hs, matAssoc_symm_apply, matAssoc_apply]
  simp only [matTensor_apply, Equiv.symm_apply_apply]
  ring

private theorem matTensor_leftUnitor_naturality {a b : ℕ}
    (f : Matrix (Fin b) (Fin a) ℂ) :
    permMat (finCongr (Nat.one_mul b)) * matTensor (1 : Matrix (Fin 1) (Fin 1) ℂ) f =
      f * permMat (finCongr (Nat.one_mul a)) := by
  ext r s
  rw [permMat_mul_matrix, matrix_mul_permMat]
  set s1 := (finProdFinEquiv.symm s).1
  set s2 := (finProdFinEquiv.symm s).2
  have hs1 : s1 = 0 := Fin.ext (Nat.lt_one_iff.mp s1.isLt)
  have hs : s = finProdFinEquiv ((0 : Fin 1), s2) := by
    rw [← hs1]
    exact (Equiv.apply_symm_apply finProdFinEquiv s).symm
  rw [hs, matLeftUnit_symm_apply, matLeftUnit_apply]
  simp [matTensor_apply, Matrix.one_apply]

private theorem matTensor_rightUnitor_naturality {a b : ℕ}
    (f : Matrix (Fin b) (Fin a) ℂ) :
    permMat (finCongr (Nat.mul_one b)) * matTensor f (1 : Matrix (Fin 1) (Fin 1) ℂ) =
      f * permMat (finCongr (Nat.mul_one a)) := by
  ext r s
  rw [permMat_mul_matrix, matrix_mul_permMat]
  set s1 := (finProdFinEquiv.symm s).1
  set s2 := (finProdFinEquiv.symm s).2
  have hs2 : s2 = 0 := Fin.ext (Nat.lt_one_iff.mp s2.isLt)
  have hs : s = finProdFinEquiv (s1, (0 : Fin 1)) := by
    rw [← hs2]
    exact (Equiv.apply_symm_apply finProdFinEquiv s).symm
  rw [hs, matRightUnit_symm_apply, matRightUnit_apply]
  simp [matTensor_apply, Matrix.one_apply]

private theorem matBraid_naturality {a₁ b₁ a₂ b₂ : ℕ}
    (f : Matrix (Fin b₁) (Fin a₁) ℂ) (g : Matrix (Fin b₂) (Fin a₂) ℂ) :
    permMat (matSwap b₁ b₂) * matTensor f g = matTensor g f * permMat (matSwap a₁ a₂) := by
  ext r s
  rw [permMat_mul_matrix, matrix_mul_permMat]
  set r1 := (finProdFinEquiv.symm r).1
  set r2 := (finProdFinEquiv.symm r).2
  set s1 := (finProdFinEquiv.symm s).1
  set s2 := (finProdFinEquiv.symm s).2
  have hr : r = finProdFinEquiv (r1, r2) := (Equiv.apply_symm_apply finProdFinEquiv r).symm
  have hs : s = finProdFinEquiv (s1, s2) := (Equiv.apply_symm_apply finProdFinEquiv s).symm
  rw [hr, hs, matSwap_symm]
  simp only [matSwap, Equiv.trans_apply, Equiv.symm_apply_apply, Equiv.prodComm_apply,
    Prod.swap_prod_mk, matTensor_apply]
  ring

instance : MonoidalCategoryStruct MatCat where
  tensorObj A B := ⟨A.dim * B.dim⟩
  whiskerLeft A {_ _} f := matTensor (1 : Matrix (Fin A.dim) (Fin A.dim) ℂ) f
  whiskerRight {_ _} f B := matTensor f (1 : Matrix (Fin B.dim) (Fin B.dim) ℂ)
  tensorHom {_ _ _ _} f g := matTensor f g
  tensorUnit := ⟨1⟩
  associator A B C := matIso (finCongr (Nat.mul_assoc A.dim B.dim C.dim))
  leftUnitor A := matIso (finCongr (Nat.one_mul A.dim))
  rightUnitor A := matIso (finCongr (Nat.mul_one A.dim))

instance : MonoidalCategory MatCat where
  tensorHom_def f g := by
    change matTensor f g = matTensor 1 g * matTensor f 1
    rw [matTensor_mul, Matrix.one_mul, Matrix.mul_one]
  id_tensorHom_id A B := matTensor_id A.dim B.dim
  tensorHom_comp_tensorHom f₁ f₂ g₁ g₂ := matTensor_mul g₁ g₂ f₁ f₂
  whiskerLeft_id A B := matTensor_id A.dim B.dim
  id_whiskerRight A B := matTensor_id A.dim B.dim
  associator_naturality f₁ f₂ f₃ := matTensor_associator_naturality f₁ f₂ f₃
  leftUnitor_naturality f := matTensor_leftUnitor_naturality f
  rightUnitor_naturality f := matTensor_rightUnitor_naturality f
  pentagon W X Y Z := by
    change
      (matTensor (1 : Matrix (Fin W.dim) (Fin W.dim) ℂ)
          (permMat (finCongr (Nat.mul_assoc X.dim Y.dim Z.dim))) *
        permMat (finCongr (Nat.mul_assoc W.dim (X.dim * Y.dim) Z.dim))) *
        matTensor (permMat (finCongr (Nat.mul_assoc W.dim X.dim Y.dim)))
          (1 : Matrix (Fin Z.dim) (Fin Z.dim) ℂ) =
      permMat (finCongr (Nat.mul_assoc W.dim X.dim (Y.dim * Z.dim))) *
        permMat (finCongr (Nat.mul_assoc (W.dim * X.dim) Y.dim Z.dim))
    rw [← permMat_refl W.dim, ← permMat_refl Z.dim, matTensor_permMat, matTensor_permMat,
      matProdEquiv_congr_left, matProdEquiv_congr_right, permMat_mul, permMat_mul, permMat_mul]
    congr 1
  triangle X Y := by
    change
      matTensor (1 : Matrix (Fin X.dim) (Fin X.dim) ℂ) (permMat (finCongr (Nat.one_mul Y.dim))) *
        permMat (finCongr (Nat.mul_assoc X.dim 1 Y.dim)) =
      matTensor (permMat (finCongr (Nat.mul_one X.dim))) (1 : Matrix (Fin Y.dim) (Fin Y.dim) ℂ)
    rw [← permMat_refl X.dim, ← permMat_refl Y.dim, matTensor_permMat, matTensor_permMat,
      matProdEquiv_congr_left, matProdEquiv_congr_right, permMat_mul]
    congr 1

instance : BraidedCategory MatCat where
  braiding A B := matIso (matSwap A.dim B.dim)
  braiding_naturality_right A {_ _} f := matBraid_naturality (1 : Matrix (Fin A.dim) (Fin A.dim) ℂ) f
  braiding_naturality_left {_ _} f B := matBraid_naturality f (1 : Matrix (Fin B.dim) (Fin B.dim) ℂ)
  hexagon_forward X Y Z := by
    change
      (permMat (finCongr (Nat.mul_assoc Y.dim Z.dim X.dim)) *
        permMat (matSwap X.dim (Y.dim * Z.dim))) *
        permMat (finCongr (Nat.mul_assoc X.dim Y.dim Z.dim)) =
      (matTensor (1 : Matrix (Fin Y.dim) (Fin Y.dim) ℂ) (permMat (matSwap X.dim Z.dim)) *
        permMat (finCongr (Nat.mul_assoc Y.dim X.dim Z.dim))) *
        matTensor (permMat (matSwap X.dim Y.dim)) (1 : Matrix (Fin Z.dim) (Fin Z.dim) ℂ)
    rw [← permMat_refl Y.dim, ← permMat_refl Z.dim, matTensor_permMat, matTensor_permMat,
      permMat_mul, permMat_mul, permMat_mul, permMat_mul]
    congr 1
    apply Equiv.ext
    intro s
    set s12 := (finProdFinEquiv.symm s).1
    set s3 := (finProdFinEquiv.symm s).2
    set s1 := (finProdFinEquiv.symm s12).1
    set s2 := (finProdFinEquiv.symm s12).2
    have hs : s = finProdFinEquiv (finProdFinEquiv (s1, s2), s3) := by
      rw [show finProdFinEquiv (s1, s2) = s12 from Equiv.apply_symm_apply _ _]
      exact (Equiv.apply_symm_apply _ _).symm
    rw [hs]
    simp only [Equiv.trans_apply, matAssoc_apply, matProdEquiv, matSwap,
      Equiv.symm_apply_apply, Equiv.prodComm_apply, Equiv.prodCongr_apply,
      Equiv.refl_apply, Prod.swap_prod_mk, Prod.map_apply]
  hexagon_reverse X Y Z := by
    change
      (permMat (finCongr (Nat.mul_assoc Z.dim X.dim Y.dim)).symm *
        permMat (matSwap (X.dim * Y.dim) Z.dim)) *
        permMat (finCongr (Nat.mul_assoc X.dim Y.dim Z.dim)).symm =
      (matTensor (permMat (matSwap X.dim Z.dim)) (1 : Matrix (Fin Y.dim) (Fin Y.dim) ℂ) *
        permMat (finCongr (Nat.mul_assoc X.dim Z.dim Y.dim)).symm) *
        matTensor (1 : Matrix (Fin X.dim) (Fin X.dim) ℂ) (permMat (matSwap Y.dim Z.dim))
    rw [← permMat_refl X.dim, ← permMat_refl Y.dim, matTensor_permMat, matTensor_permMat,
      permMat_mul, permMat_mul, permMat_mul, permMat_mul]
    congr 1
    apply Equiv.ext
    intro s
    set s1 := (finProdFinEquiv.symm s).1
    set s23 := (finProdFinEquiv.symm s).2
    set s2 := (finProdFinEquiv.symm s23).1
    set s3 := (finProdFinEquiv.symm s23).2
    have hs : s = finProdFinEquiv (s1, finProdFinEquiv (s2, s3)) := by
      rw [show finProdFinEquiv (s2, s3) = s23 from Equiv.apply_symm_apply _ _]
      exact (Equiv.apply_symm_apply _ _).symm
    rw [hs]
    simp only [Equiv.trans_apply, matAssoc_symm_apply, matProdEquiv, matSwap,
      Equiv.symm_apply_apply, Equiv.prodComm_apply, Equiv.prodCongr_apply,
      Equiv.refl_apply, Prod.swap_prod_mk, Prod.map_apply]

end MatCatInstance

end WeylLib.CoreDiagramBridge
