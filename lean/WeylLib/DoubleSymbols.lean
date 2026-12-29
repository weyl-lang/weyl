import WeylLib.FusionBasis
import WeylLib.RibbonCheck
import Mathlib.Algebra.Group.MinimalAxioms
import Mathlib.NumberTheory.Cyclotomic.PrimitiveRoots
import Mathlib.RingTheory.RootsOfUnity.Complex
import Mathlib.LinearAlgebra.TensorProduct.Matrix

namespace WeylLib.Topo.DoubleRep

open CategoryTheory MonoidalCategory
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
variable {S W X Y Z : DoubleRep G}

open WeylLib.Ribbon.Loop
open scoped TensorProduct Kronecker

section
variable {K I J L : Type} [Field K] [Fintype I] [DecidableEq I] [Fintype J] [DecidableEq J]
  [Fintype L] [DecidableEq L] (σ : K →+* ℂ)

attribute [local instance high] CyclotomicField.algebra

def cyclotomicEmbedding (n : ℕ) [NeZero n] : CyclotomicField n ℚ →+* ℂ :=
  let e := (IsCyclotomicExtension.zeta_spec n ℚ (CyclotomicField n ℚ)).embeddingsEquivPrimitiveRoots
    ℂ (Polynomial.cyclotomic.irreducible_rat (NeZero.pos n))
  (e.symm ⟨_,(mem_primitiveRoots (NeZero.pos n)).mpr (Complex.isPrimitiveRoot_exp n (NeZero.ne n))⟩).toRingHom

theorem cyclotomicEmbedding_zeta (n : ℕ) [NeZero n] :
    cyclotomicEmbedding n (IsCyclotomicExtension.zeta n ℚ (CyclotomicField n ℚ)) =
      Complex.exp (2 * Real.pi * Complex.I / n) := by
  let e := (IsCyclotomicExtension.zeta_spec n ℚ (CyclotomicField n ℚ)).embeddingsEquivPrimitiveRoots
    ℂ (Polynomial.cyclotomic.irreducible_rat (NeZero.pos n))
  exact congrArg Subtype.val (e.apply_symm_apply
    ⟨_,(mem_primitiveRoots (NeZero.pos n)).mpr (Complex.isPrimitiveRoot_exp n (NeZero.ne n))⟩)

namespace Scalar
open RibbonCheck
variable {K : Type} [Field K] (z : K)

def eval : Value → K
  | [] => 0
  | c :: t => c + z * eval t

theorem zero (n : ℕ) : eval z (List.replicate n 0) = 0 := by
  induction n <;> simp_all [List.replicate_succ,eval]

theorem append (a b : Value) : eval z (a ++ b) = eval z a + z ^ a.length * eval z b := by
  induction a with
  | nil => simp [eval]
  | cons c a ih => simp only [List.cons_append,eval,ih,List.length_cons,pow_succ]; ring

variable [CharZero K]

theorem sum {a b : Value} (h : a.length = b.length) :
    eval z (RibbonCheck.add a b) = eval z a + eval z b := by
  induction a generalizing b with
  | nil => cases b <;> simp_all [eval,RibbonCheck.add]
  | cons c a ih =>
    cases b with
    | nil => simp at h
    | cons d b =>
      change eval z ((c+d) :: RibbonCheck.add a b) = _
      rw [eval,ih (by simpa using h),eval,eval,Rat.cast_add]
      ring

theorem scale (c : ℚ) (a : Value) : eval z (a.map (c * ·)) = c * eval z a := by
  induction a with
  | nil => simp [eval]
  | cons d a ih => simp only [List.map_cons,eval,ih,Rat.cast_mul]; ring

variable {phi : Value} (root : eval z phi + z ^ phi.length = 0) (pos : 0 < phi.length)

include root pos in
theorem shift (a : Value) (h : a.length = phi.length) :
    let s := (0 :: a.dropLast).zipWith (fun x y => x - a.getLast?.getD 0 * y) phi
    s.length = phi.length ∧ eval z s = z * eval z a := by
  induction a using List.reverseRecOn with
  | nil => simp_all
  | append_singleton a c =>
    simp only [List.length_append,List.length_singleton] at h
    simp only [List.dropLast_concat,List.getLast?_concat,Option.getD_some]
    constructor
    · simp [h]
    · have e (x y : ℚ) : x - c * y = x + -c * y := by ring
      have t : (0 :: a).zipWith (fun x y => x - c * y) phi =
          RibbonCheck.add (0 :: a) (phi.map (-c * ·)) := by
        simp only [RibbonCheck.add,List.zipWith_map_right,e]
      rw [t]
      rw [sum z (by simp [h]),scale,append,eval,eval,eval,Rat.cast_zero,Rat.cast_neg]
      rw [← h,pow_succ] at root
      rw [show eval z phi = -(z ^ a.length * z) by linear_combination root]
      ring

include root pos in
theorem product (a b : Value) (hb : b.length = phi.length) :
    (mul phi a b).length = phi.length ∧ eval z (mul phi a b) = eval z a * eval z b := by
  induction a with
  | nil => simp [mul,zero,eval]
  | cons c a ih =>
    let d := mul phi a b
    let s := (0 :: d.dropLast).zipWith (fun x y => x - d.getLast?.getD 0 * y) phi
    have hs : s.length = phi.length ∧ eval z s = z * eval z d := shift z root pos d ih.1
    change (RibbonCheck.add (b.map (c * ·)) s).length = _ ∧ eval z (RibbonCheck.add (b.map (c * ·)) s) = _
    constructor
    · simp [RibbonCheck.add,hb,hs.1]
    · rw [sum z (by simp [hb,hs.1]),scale,hs.2,eval]
      unfold d
      rw [ih.2]
      ring

/-- Keep sparse matrix products sparse during kernel reduction. In particular
the dot products for a fusion rule have coefficients [0] and [1], whereas
matrix entries are padded to the full degree. -/
def step (phi a b tail : Value) : Value :=
  let blank := List.replicate phi.length (0 : ℚ)
  if b = blank ∨ a = blank ∨ a = [] ∨ a = [0] then tail
  else
    let u := if a = [1] ∨ a = 1 :: List.replicate (phi.length - 1) 0 then b else mul phi a b
    if tail = blank then u else RibbonCheck.add u tail

include root pos in
private theorem step_eval (a b t : Value) (hb : b.length = phi.length)
    (ht : t.length = phi.length) :
    (step phi a b t).length = phi.length ∧
    eval z (step phi a b t) = eval z a * eval z b + eval z t := by
  unfold step
  dsimp only
  split
  · rename_i h
    rcases h with h|h|h|h <;> simp [h,ht,zero,eval]
  have u := product z root pos a b hb
  have aux (x : Value) (h : x.length = phi.length ∧ eval z x = eval z a * eval z b) :
      (if t = List.replicate phi.length 0 then x else RibbonCheck.add x t).length = phi.length ∧
      eval z (if t = List.replicate phi.length 0 then x else RibbonCheck.add x t) =
        eval z a * eval z b + eval z t := by
    split
    · rename_i e
      simp [h.1,h.2,e,zero]
    · exact ⟨by simp [RibbonCheck.add,h.1,ht],by rw [sum z (h.1.trans ht.symm),h.2]⟩
  apply aux
  split
  · rename_i e
    rcases e with e|e <;> simp [e,eval,zero,hb]
  exact u

def dot (phi : Value) : {n : ℕ} → (Fin n → Value) → (Fin n → Value) → Value
  | 0, _, _ => List.replicate phi.length 0
  | n+1, a, b => step phi (a 0) (b 0) (dot phi (fun i : Fin n => a i.succ) (fun i => b i.succ))

include root pos in
theorem dot_eval {d : ℕ} (a b : Fin d → Value) (hb : ∀ i, (b i).length = phi.length) :
    (dot phi a b).length = phi.length ∧
      eval z (dot phi a b) = ∑ i, eval z (a i) * eval z (b i) := by
  induction d with
  | zero => simp [dot,zero]
  | succ n ih =>
    have hs := ih (fun i => a i.succ) (fun i => b i.succ) (fun i => hb _)
    have hp := step_eval z root pos (a 0) (b 0) _ (hb 0) hs.1
    rw [dot,Fin.sum_univ_succ,hp.2,hs.2]
    exact ⟨hp.1,rfl⟩

end Scalar

structure GradedAction (G K I : Type) [Group G] [Field K] [Fintype I] [DecidableEq I] where
  flux : I → G
  action : G → Matrix I I K
  identity : action 1 = 1
  product : ∀ g h, action (g*h) = action g * action h
  support : ∀ g i j, action g i j ≠ 0 → flux i = g * flux j * g⁻¹

namespace GradedAction
variable (a : GradedAction G K I)

open RibbonCheck in
def ofTable {d : ℕ} [CharZero K] (z : K) (phi : Value)
    (root : Scalar.eval z phi + z ^ phi.length = 0) (pos : 0 < phi.length)
    (flux : Fin d → G) (entry : G → Fin d → Fin d → Value)
    (length : ∀ g i j, (entry g i j).length = phi.length)
    (one : ∀ i j, entry 1 i j = if i = j then 1 :: List.replicate (phi.length-1) 0
      else List.replicate phi.length 0)
    (prod : ∀ g h i j, entry (g*h) i j =
      Scalar.dot phi (entry g i) (fun k => entry h k j))
    (graded : ∀ g i j, entry g i j ≠ List.replicate phi.length 0 → flux i = g * flux j * g⁻¹) :
    GradedAction G K (Fin d) where
  flux := flux
  action g := Matrix.of fun i j => Scalar.eval z (entry g i j)
  identity := by
    ext i j
    simp only [Matrix.of_apply,one,Matrix.one_apply]
    split <;> simp [Scalar.eval,Scalar.zero]
  product g h := by
    ext i j
    rw [Matrix.of_apply,prod,Matrix.mul_apply]
    exact (Scalar.dot_eval z root pos _ _ (fun k => length h k j)).2
  support g i j h := graded g i j (by
    intro e
    exact h (by rw [Matrix.of_apply,e,Scalar.zero]))

def rep : DoubleRep G where
  carrier := I → ℂ
  data := {
    space := ⊤
    grade := fun g => Matrix.toLin' (Matrix.diagonal fun i => if g = a.flux i then (1 : ℂ) else 0)
    act := fun t => Matrix.toLin' ((a.action t⁻¹).map σ)
    grade_mem := by simp
    act_mem := by simp
    total := by
      intro x _
      ext i
      simp [Finset.sum_apply,Matrix.toLin'_apply,Matrix.mulVec_diagonal]
    orthogonal := by
      intro g h x _
      ext i
      simp only [Matrix.toLin'_apply,Matrix.mulVec_diagonal]
      split_ifs <;> simp_all [Matrix.mulVec_diagonal]
    identity := by
      intro x _
      rw [inv_one,a.identity,Matrix.map_one σ (map_zero σ) (map_one σ),Matrix.toLin'_one]
      rfl
    product := by
      intro t u x _
      rw [mul_inv_rev,a.product,Matrix.map_mul,Matrix.toLin'_mul_apply]
    covariance := by
      intro g t x _
      simp only [← Matrix.toLin'_mul_apply]
      congr 2
      ext i j
      rw [Matrix.diagonal_mul,Matrix.mul_diagonal,Matrix.map_apply]
      by_cases nz : a.action t⁻¹ i j = 0
      · simp [nz]
      have e : source g t = a.flux i ↔ g = a.flux j := by
        rw [a.support _ _ _ nz, inv_inv, source]
        simp
      simp [e]
  }
  full := rfl

end GradedAction

structure Coordinates (X : DoubleRep G) (I : Type) [Fintype I] [DecidableEq I] where
  basis : Module.Basis I ℂ X.carrier
  flux : I → G
  action : G → Matrix I I K
  grade : ∀ g i, X.data.grade g (basis i) = if g = flux i then basis i else 0
  act : ∀ g, LinearMap.toMatrix basis basis (X.data.act g) = (action g⁻¹).map σ

def GradedAction.coordinates (a : GradedAction G K I) : Coordinates σ (a.rep σ) I where
  basis := Pi.basisFun ℂ I
  flux := a.flux
  action := a.action
  grade := by
    intro g i
    change Matrix.toLin' (Matrix.diagonal fun j => if g = a.flux j then (1 : ℂ) else 0)
      (Pi.basisFun ℂ I i) = if g = a.flux i then Pi.basisFun ℂ I i else 0
    ext j
    by_cases e : i = j
    · subst j
      split <;> simp_all [Matrix.toLin'_apply,Matrix.mulVec_diagonal]
    · split <;> simp [Matrix.toLin'_apply,Matrix.mulVec_diagonal,Ne.symm e]
  act g := LinearMap.toMatrix'_toLin' _

namespace Coordinates
variable {σ} (a : Coordinates σ X I) (b : Coordinates σ Y J)

def average (f : X.carrier →ₗ[ℂ] Y.carrier) : X ⟶ Y := by
  let q := ∑ t : G, (Y.data.act t⁻¹).comp (f.comp (X.data.act t))
  have comm (s : G) (x : X.carrier) : q (X.data.act s x) = Y.data.act s (q x) := by
    simp only [q,LinearMap.sum_apply,LinearMap.comp_apply,map_sum]
    conv => rhs; rw [← Equiv.sum_comp (Equiv.mulLeft s)]
    apply Finset.sum_congr rfl
    intro t _
    rw [X.data.product s t x (X.mem _),show Equiv.mulLeft s t = s*t from rfl,
      Y.data.product _ s _ (Y.mem _),mul_inv_rev,inv_mul_cancel_right]
  refine ⟨∑ g : G, (Y.data.grade g).comp (q.comp (X.data.grade g)),?_,?_⟩
  · intro s x
    simp only [LinearMap.sum_apply,LinearMap.comp_apply,map_sum]
    apply Finset.sum_congr rfl
    intro t _
    rw [X.data.orthogonal _ _ _ (X.mem _),Y.data.orthogonal _ _ _ (Y.mem _)]
    by_cases e : s = t
    · subst s; simp
    · simp [e,Ne.symm e]
  · intro s x
    simp only [LinearMap.sum_apply,LinearMap.comp_apply,map_sum]
    let e := (Equiv.mulLeft s⁻¹).trans (Equiv.mulRight s)
    conv => lhs; rw [← Equiv.sum_comp e]
    apply Finset.sum_congr rfl
    intro t _
    rw [show e t = source t s from rfl,X.data.covariance _ _ x (X.mem _),comm,
      Y.data.covariance _ _ _ (Y.mem _)]

theorem average_apply (f : X.carrier →ₗ[ℂ] Y.carrier) (x : X.carrier) :
    lin (average f) x = ∑ g : G, Y.data.grade g
      (∑ t : G, Y.data.act t⁻¹ (f (X.data.act t (X.data.grade g x)))) := by
  simp [average,lin,LinearMap.sum_apply]

def averageMap : (X.carrier →ₗ[ℂ] Y.carrier) →ₗ[ℂ] (X ⟶ Y) where
  toFun := average
  map_add' f h := by
    apply hom_ext
    intro x
    change lin (average _) x = lin (average f) x + lin (average h) x
    simp [average_apply,Finset.sum_add_distrib]
  map_smul' r f := by
    apply hom_ext
    intro x
    change lin (average _) x = r • lin (average f) x
    simp [average_apply,Finset.smul_sum]

theorem fixed (f : X ⟶ Y) : averageMap (lin f) = (Fintype.card G : ℂ) • f := by
  apply hom_ext
  intro x
  change lin (average (lin f)) x = (Fintype.card G : ℂ) • lin f x
  have step (t : G) (y : X.carrier) : Y.data.act t⁻¹ (lin f (X.data.act t y)) = lin f y := by
    rw [f.property.2,Y.data.product _ _ _ (Y.mem _),mul_inv_cancel,Y.data.identity _ (Y.mem _)]
  rw [average_apply]
  simp only [step,Finset.sum_const,Finset.card_univ,← Nat.cast_smul_eq_nsmul ℂ,map_smul,
    ← f.property.1,X.data.orthogonal _ _ _ (X.mem _),ite_true,← Finset.smul_sum,← map_sum,
    X.data.total _ (X.mem _)]

def unitMap (i : I) (j : J) := (a.basis.coord i).smulRight (b.basis j)

theorem expansion (f : X ⟶ Y) :
    ∑ i, ∑ j, FusionBasis.coefficient a.basis b.basis i j f • a.unitMap b i j = lin f := by
  apply a.basis.ext
  intro k
  simp [LinearMap.sum_apply,unitMap,FusionBasis.coefficient,Module.Basis.coord_apply,
    Finsupp.single_apply,ite_smul]

theorem dimension :
    (Fintype.card G : ℂ) * Module.finrank ℂ (X ⟶ Y) =
      ∑ i, ∑ j, FusionBasis.coefficient a.basis b.basis i j
        (average (a.unitMap b i j)) := by
  let p (i : I) (j : J) := (FusionBasis.coefficient a.basis b.basis i j).smulRight
    (averageMap (a.unitMap b i j))
  have e : ∑ i, ∑ j, p i j = (Fintype.card G : ℂ) • (LinearMap.id : Module.End ℂ (X ⟶ Y)) := by
    apply LinearMap.ext
    intro f
    simp only [p,LinearMap.sum_apply,LinearMap.smulRight_apply,← map_smul,← map_sum,
      expansion, fixed,LinearMap.smul_apply,LinearMap.id_apply]
  have h := congrArg (LinearMap.trace ℂ _) e
  simp only [map_sum,p,LinearMap.trace_smulRight,map_smul,LinearMap.trace_id,smul_eq_mul] at h
  exact h.symm

theorem diagonal (g : G) (j : J) (x : Y.carrier) :
    b.basis.repr (Y.data.grade g x) j = if g = b.flux j then b.basis.repr x j else 0 := by
  change b.basis.coord j (Y.data.grade g x) = _
  rw [← b.basis.sum_repr x,map_sum,map_sum]
  simp only [map_smul,b.grade,apply_ite (b.basis.coord j),map_zero,Module.Basis.coord_apply,
    Module.Basis.repr_self,Finsupp.single_apply,Module.Basis.sum_repr]
  rw [Finset.sum_eq_single_of_mem j (Finset.mem_univ _)]
  · split <;> simp_all
  · intro i _ ne
    simp [ne]

theorem character :
    (Fintype.card G : ℂ) * Module.finrank ℂ (X ⟶ Y) =
      ∑ i, ∑ j, if a.flux i = b.flux j then
        ∑ g, σ (a.action g⁻¹ i i * b.action g j j) else 0 := by
  rw [a.dimension b]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  change b.basis.repr (lin (average (a.unitMap b i j)) (a.basis i)) j = _
  rw [average_apply,Finset.sum_eq_single_of_mem (a.flux i) (Finset.mem_univ _)]
  · rw [b.diagonal,a.grade,ite_eq_left rfl]
    split
    · change b.basis.coord j _ = _
      rw [map_sum]
      refine Finset.sum_congr rfl fun t _ => ?_
      have u := congrFun (congrFun (a.act t) i) i
      have v := congrFun (congrFun (b.act t⁻¹) j) j
      rw [LinearMap.toMatrix_apply,Matrix.map_apply] at u v
      rw [inv_inv] at v
      simp [unitMap,Module.Basis.coord_apply,u,v]
    · rfl
  · intro g _ ne
    simp [a.grade,ne]

def tensor : Coordinates σ (X ⊗ Y) (I × J) where
  basis := a.basis.tensorProduct b.basis
  flux p := a.flux p.1 * b.flux p.2
  action g := a.action g ⊗ₖ b.action g
  grade := by
    rintro g ⟨i,j⟩
    dsimp only
    erw [Module.Basis.tensorProduct_apply]
    exact DoubleModule.pairGrade_apply X.data Y.data (X.mem _) (Y.mem _)
      ((a.grade _ i).trans (ite_eq_left rfl)) ((b.grade _ j).trans (ite_eq_left rfl)) g
  act := by
    intro g
    change LinearMap.toMatrix (a.basis.tensorProduct b.basis) (a.basis.tensorProduct b.basis)
      (TensorProduct.map (X.data.act g) (Y.data.act g)) = _
    rw [TensorProduct.toMatrix_map,a.act,b.act]
    ext
    simp [Matrix.kroneckerMap_apply]

def column (m : Matrix J I K)
    (degree : ∀ j i, m j i ≠ 0 → b.flux j = a.flux i)
    (equivariant : ∀ g, m * a.action g = b.action g * m) : X ⟶ Y := by
  let f := Matrix.toLin a.basis b.basis (m.map σ)
  refine ⟨f,maps_of_comp f ?_ ?_⟩
  · intro g
    apply a.basis.ext
    intro i
    rw [LinearMap.comp_apply,LinearMap.comp_apply,a.grade,apply_ite f,map_zero]
    have expand : f (a.basis i) = ∑ j, σ (m j i) • b.basis j := by
      simp [f,Matrix.toLin_self]
    rw [expand,map_sum]
    split <;> rename_i h
    · refine Finset.sum_congr rfl fun j _ => ?_
      by_cases z : m j i = 0
      · simp [z]
      rw [map_smul,b.grade,degree j i z,ite_eq_left h]
    · symm
      apply Finset.sum_eq_zero
      intro j _
      by_cases z : m j i = 0
      · simp [z]
      rw [map_smul,b.grade,degree j i z,ite_eq_right h,smul_zero]
  · intro g
    apply (LinearMap.toMatrix a.basis b.basis).injective
    rw [LinearMap.toMatrix_comp a.basis a.basis b.basis,LinearMap.toMatrix_comp a.basis b.basis b.basis,a.act,b.act]
    simp only [f,LinearMap.toMatrix_toLin,← Matrix.map_mul,equivariant]

theorem left_braid (i : I) (y : Y.carrier) :
    lin (β_ Y X).inv (a.basis i ⊗ₜ[ℂ] y) =
      Y.data.act (a.flux i)⁻¹ y ⊗ₜ[ℂ] a.basis i := by
  change DoubleModule.uncross Y.data X.data _ = _
  rw [DoubleModule.uncross_apply,Finset.sum_eq_single_of_mem (a.flux i) (Finset.mem_univ _)]
  · rw [a.grade,ite_eq_left rfl]
  · intro g _ ne
    rw [a.grade,ite_eq_right ne,TensorProduct.tmul_zero]

theorem coeff (f : X ⟶ Y) (i : I) (j : J) :
    FusionBasis.coefficient a.basis b.basis i j f =
      LinearMap.toMatrix a.basis b.basis (lin f) j i := by
  rw [LinearMap.toMatrix_apply]
  rfl

def homBasis (m : L → Matrix J I K)
    (degree : ∀ l j i, m l j i ≠ 0 → b.flux j = a.flux i)
    (equivariant : ∀ l g, m l * a.action g = b.action g * m l)
    (read : L → I → J → K)
    (inverse : ∀ i j, ∑ x, ∑ y, read i x y * m j y x = if i = j then 1 else 0)
    (size : Fintype.card L = Module.finrank ℂ (X ⟶ Y)) : FusionBasis X Y :=
  FusionBasis.ofColumns a.basis b.basis σ
    (fun l => a.column b (m l) (degree l) (equivariant l)) (fun l i j => m l j i)
    read (by
      intro l i j
      rw [a.coeff b]
      change LinearMap.toMatrix a.basis b.basis (Matrix.toLin a.basis b.basis
        ((m l).map σ)) j i = _
      rw [LinearMap.toMatrix_toLin]
      rfl) inverse size

def crossingMatrix : Matrix (J × I) (I × J) K :=
  fun p q => if p.2 = q.1 then b.action (a.flux q.1) p.1 q.2 else 0

theorem crossing_entries :
    LinearMap.toMatrix (a.tensor b).basis (b.tensor a).basis (lin (β_ Y X).inv) =
      (a.crossingMatrix b).map σ := by
  ext ⟨j,i⟩ ⟨k,l⟩
  change LinearMap.toMatrix (a.basis.tensorProduct b.basis) (b.basis.tensorProduct a.basis)
    (lin (β_ Y X).inv) (j,i) (k,l) = _
  rw [LinearMap.toMatrix_apply,Module.Basis.tensorProduct_apply,a.left_braid,
    Module.Basis.tensorProduct_repr_tmul_apply]
  have e := congrFun (congrFun (b.act (a.flux k)⁻¹) j) l
  rw [LinearMap.toMatrix_apply,inv_inv] at e
  rw [e]
  simp [crossingMatrix,Finsupp.single_apply,eq_comm,apply_ite σ]

theorem associator_entries (c : Coordinates σ Z L) :
    LinearMap.toMatrix ((a.tensor b).tensor c).basis (a.tensor (b.tensor c)).basis
      (lin (α_ X Y Z).hom) =
      (Matrix.of (fun (p : I × J × L) (q : (I × J) × L) =>
        if (q.1.1,q.1.2,q.2) = p then (1 : K) else 0)).map σ := by
  ext ⟨i,j,k⟩ ⟨⟨u,v⟩,w⟩
  change LinearMap.toMatrix ((a.basis.tensorProduct b.basis).tensorProduct c.basis)
    (a.basis.tensorProduct (b.basis.tensorProduct c.basis))
    (TensorProduct.assoc ℂ X.carrier Y.carrier Z.carrier).toLinearMap _ _ = _
  rw [LinearMap.toMatrix_apply,Module.Basis.tensorProduct_apply,Module.Basis.tensorProduct_apply,
    LinearEquiv.coe_coe,TensorProduct.assoc_tmul,← Module.Basis.tensorProduct_apply,
    ← Module.Basis.tensorProduct_apply,Module.Basis.repr_self]
  simp [Finsupp.single_apply,apply_ite σ,eq_comm]

theorem homBasis_entries (m : L → Matrix J I K)
    (degree : ∀ l j i, m l j i ≠ 0 → b.flux j = a.flux i)
    (equivariant : ∀ l g, m l * a.action g = b.action g * m l)
    (read : L → I → J → K)
    (inverse : ∀ i j, ∑ x, ∑ y, read i x y * m j y x = if i = j then 1 else 0)
    (size : Fintype.card L = Module.finrank ℂ (X ⟶ Y)) (l : L) :
    LinearMap.toMatrix a.basis b.basis
      (lin ((a.homBasis b m degree equivariant read inverse size).basis l)) = (m l).map σ := by
  unfold homBasis FusionBasis.ofColumns
  dsimp only
  erw [coe_basisOfLinearIndependentOfCardEqFinrank']
  exact LinearMap.toMatrix_toLin _ _ _

theorem transport_matrix {T : Type} [Fintype T] [DecidableEq T]
    (c : Coordinates σ Z T) (f : Y ⟶ Z) (h : Matrix T J K)
    (coords : LinearMap.toMatrix b.basis c.basis (lin f) = h.map σ)
    (p : FusionBasis X Y) (q : FusionBasis X Z)
    (m : p.Channel → Matrix J I K) (n : q.Channel → Matrix T I K)
    (src : ∀ i, LinearMap.toMatrix a.basis b.basis (lin (p.basis i)) = (m i).map σ)
    (dst : ∀ j, LinearMap.toMatrix a.basis c.basis (lin (q.basis j)) = (n j).map σ)
    (table : Matrix p.Channel q.Channel K) :
    (∀ i x y, (h * m i) y x = ∑ j, table i j * n j y x) ↔
      (table.map σ).transpose = FusionBasis.transport p q f := by
  apply FusionBasis.realizes_field a.basis c.basis σ p q f table
    (fun i x y => (h * m i) y x) (fun j x y => n j y x)
  · intro i x y
    rw [a.coeff c]
    change LinearMap.toMatrix a.basis c.basis ((lin f).comp (lin (p.basis i))) y x = _
    rw [LinearMap.toMatrix_comp a.basis b.basis c.basis,src,coords,← Matrix.map_mul]
    rfl
  · intro j x y
    rw [a.coeff c,dst]
    rfl

open RibbonCheck

structure Chart (z : K) (phi : Value) (a : Coordinates σ X I) where
  cell : G → I → I → Value
  len : ∀ g i j, (cell g i j).length = phi.length
  spec : ∀ g i j, Scalar.eval z (cell g i j) = a.action g i j

namespace Chart
variable {z : K} {phi : Value} {a : Coordinates σ X I} {b : Coordinates σ Y J}
  [CharZero K] (root : Scalar.eval z phi + z ^ phi.length = 0) (pos : 0 < phi.length)

def tensor (u : Chart z phi a) (v : Chart z phi b)
    (root : Scalar.eval z phi + z ^ phi.length = 0) (pos : 0 < phi.length) :
    Chart z phi (a.tensor b) where
  cell g i j := mul phi (u.cell g i.1 j.1) (v.cell g i.2 j.2)
  len g i j := (Scalar.product z root pos _ _ (v.len _ _ _)).1
  spec g i j := by
    rw [(Scalar.product z root pos _ _ (v.len _ _ _)).2,u.spec,v.spec]
    rfl

variable (u : Chart z phi a) (v : Chart z phi b)
  {d e r : ℕ} (ix : Fin d ≃ I) (iy : Fin e ≃ J) (ig : Fin r ≃ G)

def weight (_v : Chart z phi b) (u : Chart z phi a) (i : I) (j : J) (g : G) :=
  if a.flux i = b.flux j then u.cell g⁻¹ i i else List.replicate phi.length (0 : Rat)

def count :=
  let t := finProdFinEquiv.symm.trans ((finProdFinEquiv.symm.trans (ix.prodCongr iy)).prodCongr ig)
  Scalar.dot phi (fun k => v.cell (t k).2 (t k).1.2 (t k).1.2)
    (fun k => weight v u (t k).1.1 (t k).1.2 (t k).2)

include root pos in
theorem size (m : ℕ) (h : u.count v ix iy ig =
    ((r*m : ℕ) : Rat) :: List.replicate (phi.length-1) 0) :
    Fintype.card (Fin m) = Module.finrank ℂ (X ⟶ Y) := by
  let t := finProdFinEquiv.symm.trans ((finProdFinEquiv.symm.trans (ix.prodCongr iy)).prodCongr ig)
  have len (i : I) (j : J) (g : G) : (weight v u i j g).length = phi.length := by
    unfold weight
    split <;> simp [u.len]
  have s := (Scalar.dot_eval z root pos (fun k => v.cell (t k).2 (t k).1.2 (t k).1.2)
    (fun k => weight v u (t k).1.1 (t k).1.2 (t k).2) (fun k => len _ _ _)).2
  change Scalar.eval z (u.count v ix iy ig) = _ at s
  rw [h,Scalar.eval,Scalar.zero,mul_zero,add_zero] at s
  have hcard : r = Fintype.card G := by simpa using Fintype.card_congr ig
  rw [Fintype.card_fin]
  apply Nat.cast_injective (R := ℂ)
  apply mul_left_cancel₀ (show (Fintype.card G : ℂ) ≠ 0 by exact_mod_cast Fintype.card_ne_zero)
  rw [a.character b]
  have eq := congrArg σ s
  simp only [map_natCast,Nat.cast_mul,hcard,map_sum,map_mul,Rat.cast_mul,Rat.cast_natCast] at eq
  rw [eq]
  have re := Equiv.sum_comp t (fun p => σ (Scalar.eval z (v.cell p.2 p.1.2 p.1.2)) * σ (Scalar.eval z (weight v u p.1.1 p.1.2 p.2)))
  simp only [map_mul] at *
  rw [re,Fintype.sum_prod_type,Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  by_cases e : a.flux i = b.flux j <;> simp [weight,e,Scalar.zero,u.spec,v.spec,mul_comm]

variable {m : ℕ} (col : Fin m → J → I → Value) (read : Fin m → J → Value) (first : I)

def matrix (z : K) (col : Fin m → J → I → Value) (l : Fin m) : Matrix J I K :=
  Matrix.of fun j i => Scalar.eval z (col l j i)

structure Certificate : Prop where
  len : ∀ l j i, (col l j i).length = phi.length
  graded : ∀ l j i, col l j i ≠ List.replicate phi.length 0 → b.flux j = a.flux i
  commute : ∀ l g j i, Scalar.dot phi (fun k => u.cell g (ix k) i) (fun k => col l j (ix k)) =
    Scalar.dot phi (fun k => v.cell g j (iy k)) (fun k => col l (iy k) i)
  dual : ∀ l k, Scalar.dot phi (fun j => read l (iy j)) (fun j => col k (iy j) first) =
    if l = k then 1 :: List.replicate (phi.length-1) 0 else List.replicate phi.length 0
  card : u.count v ix iy ig = ((r*m : ℕ) : Rat) :: List.replicate (phi.length-1) 0

variable (h : Certificate u v ix iy ig col read first)
include root pos h in
def basis : FusionBasis X Y :=
  a.homBasis b (matrix z col)
    (by
      intro l j i nz
      apply h.graded l j i
      intro e
      exact nz (by simp [matrix,e,Scalar.zero]))
    (by
      intro l g
      ext j i
      rw [Matrix.mul_apply,Matrix.mul_apply,← Equiv.sum_comp ix,← Equiv.sum_comp iy]
      have eq := congrArg (Scalar.eval z) (h.commute l g j i)
      rw [(Scalar.dot_eval z root pos _ _ (fun k => h.len l j (ix k))).2,
        (Scalar.dot_eval z root pos _ _ (fun k => h.len l (iy k) i)).2] at eq
      simp only [u.spec,v.spec] at eq
      simp only [matrix,Matrix.of_apply]
      exact (Finset.sum_congr rfl (fun _ _ => mul_comm _ _)).trans eq)
    (fun l i j => if i = first then Scalar.eval z (read l j) else 0)
    (by
      intro l k
      rw [Finset.sum_eq_single_of_mem first (Finset.mem_univ _)]
      · rw [← Equiv.sum_comp iy]
        have eq := congrArg (Scalar.eval z) (h.dual l k)
        rw [(Scalar.dot_eval z root pos _ _ (fun j => h.len k (iy j) first)).2] at eq
        split at eq <;> rename_i he <;> simpa [matrix,he,Scalar.eval,Scalar.zero] using eq
      · intro i _ ne
        simp [ne])
    (u.size root pos v ix iy ig m h.card)

theorem entries (l : Fin m) :
    LinearMap.toMatrix a.basis b.basis
      (lin ((basis root pos u v ix iy ig col read first h).basis l)) =
      (matrix z col l).map σ := by
  unfold basis
  apply homBasis_entries

variable {c : Coordinates σ Z L} {f n : ℕ} (w : Chart z phi c)
    (iz : Fin f ≃ L) (firstZ : L)
    (src : Fin m → I × J → L → Value) (dst : Fin n → J × I → L → Value)
    (p : Fin m → I × J → Value) (q : Fin n → J × I → Value)
    (hs : Certificate w (u.tensor v root pos) iz
      (finProdFinEquiv.symm.trans (ix.prodCongr iy)) ig src p firstZ)
    (ht : Certificate w (v.tensor u root pos) iz
      (finProdFinEquiv.symm.trans (iy.prodCongr ix)) ig dst q firstZ)

theorem braid (table : Fin m → Fin n → Value)
    (eq : ∀ l x i j,
      Scalar.dot phi (fun k => v.cell (a.flux i) j (iy k)) (fun k => src l (i,iy k) x) =
      Scalar.dot phi (table l) (fun k => dst k (j,i) x)) :
    (Matrix.of (fun l k => σ (Scalar.eval z (table l k)))).transpose =
      FusionBasis.transport (basis root pos _ _ _ _ _ _ _ _ hs)
        (basis root pos _ _ _ _ _ _ _ _ ht) (β_ Y X).inv := by
  let r : Matrix (Fin m) (Fin n) K := Matrix.of fun l k => Scalar.eval z (table l k)
  refine (transport_matrix c (a.tensor b) (b.tensor a) _ _ (a.crossing_entries b)
    (basis root pos _ _ _ _ _ _ _ _ hs) (basis root pos _ _ _ _ _ _ _ _ ht)
    (matrix z src) (matrix z dst) (entries root pos _ _ _ _ _ _ _ _ hs)
      (entries root pos _ _ _ _ _ _ _ _ ht) r).mp ?_
  intro l x y
  obtain ⟨j,i⟩ := y
  have e := congrArg (Scalar.eval z) (eq l x i j)
  rw [(Scalar.dot_eval z root pos _ _ (fun k => hs.len l (i,iy k) x)).2,
    (Scalar.dot_eval z root pos _ _ (fun k => ht.len k (j,i) x)).2] at e
  rw [Matrix.mul_apply,Fintype.sum_prod_type]
  simp only [crossingMatrix,ite_mul,zero_mul,← Finset.ite_sum_zero,Finset.sum_ite_eq,
    Finset.mem_univ,ite_true]
  rw [← Equiv.sum_comp iy]
  simp only [v.spec] at e
  exact e

end Chart

end Coordinates

end

end
end WeylLib.Topo.DoubleRep
