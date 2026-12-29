import WeylLib.ChiralMonodromy

/-! Regrade all multiplicity spaces along a bijection of the labels.
A change of scalar on each fusion channel is the tensorator. Its two coherence
equations are checked on channels and extended to arbitrary objects. -/
namespace WeylLib.Chiral.Symbols
open CategoryTheory MonoidalCategory Module
noncomputable section
variable {L : Type} [Zero L] [Fintype L] [DecidableEq L]

/-- The indexing equivalence is contravariant, so the action on the
simples is given by its inverse. -/
structure Relabel (D : Symbols L) where
  e : L ≃ L
  J : L → L → L → ℂ
  vac : e 0 = 0
  perm : ∀ a b c, D.N (e a) (e b) (e c) = D.N a b c
  ne : ∀ a b c, J a b c ≠ 0
  left : ∀ a, J 0 a a = 1
  right : ∀ a, J a 0 a = 1
  assoc : ∀ a b c d i j, J a b i * J i c d * D.F (e a) (e b) (e c) (e d) (e i) (e j) =
    D.F a b c d i j * (J b c j * J a j d)
  braid : ∀ a b c, D.N a b c = true →
    J a b c * D.R (e a) (e b) (e c) = D.R a b c * J b a c

namespace Relabel
variable {D : Symbols L} (T : D.Relabel)

abbrev functor : Family L ⥤ Family L where
  obj X i := X (T.e i)
  map f i := f (T.e i)
  map_id _ := rfl
  map_comp _ _ := rfl

omit [Fintype L] [DecidableEq L] in
theorem equiv : T.functor.IsEquivalence :=
  (CategoryTheory.Pi.equivalenceOfEquiv (fun _ : L => FGModuleCat.{0} ℂ) T.e).isEquivalence_inverse

omit [Fintype L] [DecidableEq L] in
theorem linear : T.functor.Linear ℂ where
  map_smul := by intros; rfl

omit [Fintype L] [DecidableEq L] in
theorem additive : T.functor.Additive where
  map_add := by intros; rfl

omit [Fintype L] in
theorem on_simple (a b : L) (h : T.e b = a) :
    Nonempty (T.functor.obj (point a) ≅ point b) := by
  apply iso_of_ranks
  intro i
  change finrank ℂ (point a (T.e i)) = _
  simp [point,← h]

omit [Fintype L] [DecidableEq L] in
theorem app_map {X Y : Family L} (f : X ⟶ Y) (i : L) (x : X (T.e i)) :
    app (T.functor.map f) i x = app f (T.e i) x := rfl

omit [Zero L] [Fintype L] [DecidableEq L] in
def isoOfSurjective {X Y : Family L} (f : X ⟶ Y)
    (rank : ∀ i, finrank ℂ (X i) = finrank ℂ (Y i))
    (surj : ∀ i, Function.Surjective (app f i)) : X ≅ Y := by
  let e (i : L) := LinearEquiv.ofBijective (app f i)
    ⟨(LinearMap.injective_iff_surjective_of_finrank_eq_finrank (rank i)).mpr (surj i),surj i⟩
  refine ⟨f,fun i => FGModuleCat.ofHom (e i).symm.toLinearMap,?_,?_⟩
  · exact Symbols.ext fun i x => (e i).symm_apply_apply x
  · exact Symbols.ext fun i y => (e i).apply_symm_apply y

def unitMap : one L ⟶ T.functor.obj (one L) :=
  fun i => FGModuleCat.ofHom ((value i).smulRight (fun _ => 1 : one L (T.e i)))

def unit : one L ≅ T.functor.obj (one L) := by
  apply isoOfSurjective T.unitMap
  · intro i
    change finrank ℂ (one L i) = finrank ℂ (one L (T.e i))
    have h : T.e i = 0 ↔ i = 0 := by rw [← T.vac,T.e.injective.eq_iff,T.vac]
    simp [h]
  · intro i y
    change one L (T.e i) at y
    by_cases hi : i = 0
    · subst i
      refine ⟨value (T.e 0) y • scalar L,?_⟩
      change value 0 (value (T.e 0) y • scalar L) • (fun _ => 1 : one L (T.e 0)) = y
      simp only [map_smul,show value 0 (scalar L) = 1 by simp [value,scalar],
        smul_eq_mul,mul_one]
      have gen (j : L) (hj : j = 0) (v : one L j) :
          value j v • (fun _ => 1 : one L j) = v := by
        subst j
        exact scalar_eq v
      exact gen _ T.vac y
    · have ne : T.e i ≠ 0 := fun h => hi (T.e.injective (h.trans T.vac.symm))
      exact ⟨0,(map_zero _).trans (other_zero _ ne y).symm⟩

def tensorator (X Y : Family L) :
    D.pair (T.functor.obj X) (T.functor.obj Y) ⟶ T.functor.obj (D.pair X Y) :=
  D.liftPair fun a b c => T.J a b c • D.node X Y (T.e a) (T.e b) (T.e c)

theorem tensorator_node (X Y : Family L) (a b c : L) (x : X (T.e a)) (y : Y (T.e b)) :
    app (T.tensorator X Y) c (D.node (T.functor.obj X) (T.functor.obj Y) a b c x y) =
      T.J a b c • D.node X Y (T.e a) (T.e b) (T.e c) x y := by
  cases hn : D.N a b c
  · simp [node_false _ _ _ _ _ _ hn,node_false _ _ _ _ _ _ ((T.perm a b c).trans hn)]
  · rw [tensorator,liftPair_node _ _ _ _ _ hn]
    rfl

def comparison (X Y : Family L) :
    D.pair (T.functor.obj X) (T.functor.obj Y) ≅ T.functor.obj (D.pair X Y) := by
  apply isoOfSurjective (T.tensorator X Y)
  · intro c
    change _ = finrank ℂ (D.pair X Y (T.e c))
    rw [pair_rank,pair_rank,← Equiv.sum_comp T.e
      (fun a => ∑ b, if D.N a b (T.e c) then finrank ℂ (X a) * finrank ℂ (Y b) else 0)]
    apply Finset.sum_congr rfl
    intro a _
    rw [← Equiv.sum_comp T.e
      (fun b => if D.N (T.e a) b (T.e c) then finrank ℂ (X (T.e a)) * finrank ℂ (Y b) else 0)]
    simp only [T.perm]
  · intro c z
    change D.pair X Y (T.e c) at z
    induction z using D.induction (T.e c) with
    | zero => exact ⟨0,map_zero _⟩
    | add u v hu hv =>
      obtain ⟨x,rfl⟩ := hu
      obtain ⟨y,rfl⟩ := hv
      exact ⟨x+y,map_add _ _ _⟩
    | pure a b _ x y =>
      obtain ⟨i,rfl⟩ := T.e.surjective a
      obtain ⟨j,rfl⟩ := T.e.surjective b
      refine ⟨(T.J i j c)⁻¹ • D.node (T.functor.obj X) (T.functor.obj Y) i j c x y,?_⟩
      rw [map_smul,T.tensorator_node,inv_smul_smul₀ (T.ne i j c)]

theorem natural {X Y Z W : Family L} (f : X ⟶ Y) (g : Z ⟶ W) :
    D.tensor (T.functor.map f) (T.functor.map g) ≫ T.tensorator Y W =
      T.tensorator X Z ≫ T.functor.map (D.tensor f g) := by
  apply pair_ext
  intros
  simp only [app_comp,tensor_node,T.tensorator_node,T.app_map,map_smul]

variable {B : Crossing L ℂ} (q : D.BraidLaw B)

include q in
theorem associativity (X Y Z : Family L) :
    D.tensor (T.tensorator X Y) (𝟙 (T.functor.obj Z)) ≫ T.tensorator (D.pair X Y) Z ≫
        T.functor.map (D.associate X Y Z) =
      D.associate (T.functor.obj X) (T.functor.obj Y) (T.functor.obj Z) ≫
        D.tensor (𝟙 (T.functor.obj X)) (T.tensorator Y Z) ≫ T.tensorator X (D.pair Y Z) := by
  apply pair_ext
  intro i c d _ u z
  induction u using D.induction i with
  | zero => simp
  | add u v hu hv => simp [hu,hv]
  | pure a b _ x y =>
    simp only [app_comp,tensor_node,app_id,T.tensorator_node,T.app_map,
      associate_node D _ _ _ _ _ _ _ q.toFusion,map_sum,map_smul,LinearMap.smul_apply,
      Finset.smul_sum,smul_smul]
    apply Fintype.sum_equiv T.e.symm
    intro j
    obtain ⟨k,rfl⟩ := T.e.surjective j
    rw [T.e.symm_apply_apply k]
    simp only [← mul_assoc,T.assoc]

include q in
theorem unitLeft (X : Family L) :
    D.left (T.functor.obj X) =
      D.tensor T.unitMap (𝟙 (T.functor.obj X)) ≫ T.tensorator (one L) X ≫
        T.functor.map (D.left X) := by
  apply pair_ext
  intro a b c hn x y
  by_cases ha : a = 0
  · subst a
    obtain rfl := (q.vacuum b c).mp hn
    rw [app_comp,app_comp,tensor_node,app_id,T.tensorator_node,T.left,one_smul,T.app_map,
      left_node _ _ q.toFusion]
    change _ = app (D.left X) _ (D.node (one L) X (T.e 0) (T.e b) (T.e b)
      (value 0 x • (fun _ => 1 : one L (T.e 0))) y)
    rw [T.vac,left_node _ _ q.toFusion]
    simp [value]
  · simp [other_zero a ha x]

include q in
theorem unitRight (X : Family L) :
    D.right (T.functor.obj X) =
      D.tensor (𝟙 (T.functor.obj X)) T.unitMap ≫ T.tensorator X (one L) ≫
        T.functor.map (D.right X) := by
  apply pair_ext
  intro a b c hn x y
  by_cases hb : b = 0
  · subst b
    obtain rfl := (q.right_vacuum a c).mp hn
    rw [app_comp,app_comp,tensor_node,app_id,T.tensorator_node,T.right,one_smul,T.app_map,
      right_node _ _ q.toFusion]
    change _ = app (D.right X) _ (D.node X (one L) (T.e a) (T.e 0) (T.e a) x
      (value 0 y • (fun _ => 1 : one L (T.e 0))))
    rw [T.vac,right_node _ _ q.toFusion]
    simp [value]
  · simp [other_zero b hb y]

@[instance_reducible] def monoidal :
    letI := D.monoidal q.toFusion
    T.functor.Monoidal := by
  letI := D.monoidal q.toFusion
  apply Functor.CoreMonoidal.toMonoidal
  refine ⟨T.unit,T.comparison,?_,?_,T.associativity q,T.unitLeft q,T.unitRight q⟩
  · intro X Y f Z
    exact T.natural f (𝟙 Z)
  · intro Y Z X f
    exact T.natural (𝟙 X) f

@[instance_reducible] def braided :
    letI := D.monoidal q.toFusion
    letI := q.braided
    T.functor.Braided := by
  letI := D.monoidal q.toFusion
  letI := q.braided
  letI := T.monoidal q
  refine { braided := ?_ }
  intro X Y
  change T.tensorator X Y ≫ T.functor.map (D.cross D.R X Y) =
    D.cross D.R (T.functor.obj X) (T.functor.obj Y) ≫ T.tensorator Y X
  apply pair_ext
  intro a b c hn x y
  simp only [app_comp,T.tensorator_node,T.app_map,q.cross_node,map_smul,smul_smul,
    T.braid a b c hn]

end Relabel
end
end WeylLib.Chiral.Symbols
