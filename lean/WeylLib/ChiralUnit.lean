import WeylLib.ChiralAssociator

namespace WeylLib.Chiral.Symbols
open CategoryTheory
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] (D : Symbols L)
variable (X : Family L)

abbrev one (L : Type) [DecidableEq L] [Zero L] : Family L :=
  fun i => FGModuleCat.of ℂ ({_u : Unit // i = 0} → ℂ)

def value (a : L) : one L a →ₗ[ℂ] ℂ :=
  if h : a = 0 then LinearMap.proj (⟨(),h⟩ : {_u : Unit // a = 0}) else 0

def scalar (L : Type) [DecidableEq L] [Zero L] : one L 0 := fun _ => 1

omit [Fintype L] in
theorem scalar_eq (x : one L 0) : value 0 x • scalar L = x := by
  funext u
  rcases u with ⟨⟨⟩,_⟩
  change value 0 x * 1 = _
  rw [mul_one]
  simp [value]

omit [Fintype L] in
theorem other_zero (a : L) (ha : a ≠ 0) (x : one L a) : x = 0 := by
  funext u
  exact (ha u.property).elim

def move (a b : L) : X a →ₗ[ℂ] X b :=
  if h : a = b then h ▸ LinearMap.id else 0

def left : D.pair (one L) X ⟶ X :=
  D.liftPair fun a b c => (value a).smulRight (move X b c)

def right : D.pair X (one L) ⟶ X :=
  D.liftPair fun a b c => ((value b).smulRight (move X a c)).flip

def leftInv : X ⟶ D.pair (one L) X :=
  fun i => FGModuleCat.ofHom (D.node (one L) X 0 i i (scalar L))

def rightInv : X ⟶ D.pair X (one L) :=
  fun i => FGModuleCat.ofHom ((D.node X (one L) i 0 i).flip (scalar L))

variable (h : D.Fusion)
include h

theorem left_node (i : L) (x : one L 0) (y : X i) :
    app (D.left X) i (D.node (one L) X 0 i i x y) = value 0 x • y := by
  rw [left,liftPair_node _ _ _ _ _ ((h.vacuum i i).mpr rfl)]
  simp [move]

theorem right_node (i : L) (x : X i) (y : one L 0) :
    app (D.right X) i (D.node X (one L) i 0 i x y) = value 0 y • x := by
  rw [right,liftPair_node _ _ _ _ _ ((h.right_vacuum i i).mpr rfl)]
  simp [move]

def leftIso : D.pair (one L) X ≅ X where
  hom := D.left X
  inv := D.leftInv X
  hom_inv_id := by
    apply pair_ext
    intro a b c hab x y
    by_cases ha : a = 0
    · subst a
      obtain rfl := (h.vacuum _ _).mp hab
      rw [app_comp,app_id,left_node D X h]
      change D.node (one L) X 0 b b (scalar L) (value 0 x • y) = _
      rw [map_smul]
      conv_rhs => rw [← scalar_eq x]
      simp
    · simp [other_zero a ha x]
  inv_hom_id := by
    apply ext
    intro i x
    rw [app_comp,app_id]
    change app (D.left X) i (D.node (one L) X 0 i i (scalar L) x) = x
    rw [left_node D X h]
    simp [value,scalar]

def rightIso : D.pair X (one L) ≅ X where
  hom := D.right X
  inv := D.rightInv X
  hom_inv_id := by
    apply pair_ext
    intro a b c hab x y
    by_cases hb : b = 0
    · subst b
      obtain rfl := (h.right_vacuum _ _).mp hab
      rw [app_comp,app_id,right_node D X h]
      change D.node X (one L) a 0 a (value 0 y • x) (scalar L) = _
      rw [map_smul]
      conv_rhs => rw [← scalar_eq y]
      simp
    · simp [other_zero b hb y]
  inv_hom_id := by
    apply ext
    intro i x
    rw [app_comp,app_id]
    change app (D.right X) i (D.node X (one L) i 0 i x (scalar L)) = x
    rw [right_node D X h]
    simp [value,scalar]

variable {X} {Y : Family L}

theorem left_nat (f : X ⟶ Y) :
    D.tensor (𝟙 (one L)) f ≫ D.left Y = D.left X ≫ f := by
  apply pair_ext
  intro a b c hab x y
  by_cases ha : a = 0
  · subst a
    obtain rfl := (h.vacuum _ _).mp hab
    simp only [app_comp,tensor_node,left_node D _ h,map_smul]
    rfl
  · simp [other_zero a ha x]

theorem right_nat (f : X ⟶ Y) :
    D.tensor f (𝟙 (one L)) ≫ D.right Y = D.right X ≫ f := by
  apply pair_ext
  intro a b c hab x y
  by_cases hb : b = 0
  · subst b
    obtain rfl := (h.right_vacuum _ _).mp hab
    simp only [app_comp,tensor_node,right_node D _ h,map_smul]
    rfl
  · simp [other_zero b hb y]

theorem triangle (X Y : Family L) :
    D.associate X (one L) Y ≫ D.tensor (𝟙 X) (D.left Y) =
      D.tensor (D.right X) (𝟙 Y) := by
  apply pair_ext
  intro e b c he u y
  induction u using D.induction e with
  | zero => simp
  | add u v hu hv => simp [hu,hv]
  | pure a t ht x z =>
    by_cases hz : t = 0
    · subst t
      obtain rfl := (h.right_vacuum _ _).mp ht
      rw [app_comp,associate_node D _ _ _ _ _ _ _ h,Finset.sum_eq_single_of_mem b
        (Finset.mem_univ _) (by
          intro k _ hk
          have absent := Bool.eq_false_iff.mpr (mt (h.vacuum b k).mp (Ne.symm hk))
          simp [node_false _ _ _ _ _ _ absent])]
      simp only [h.triangle _ _ _ he,one_smul,tensor_node,app_id,left_node D _ h,
        right_node D _ h,map_smul,LinearMap.smul_apply]
    · simp [other_zero t hz z]

end
end WeylLib.Chiral.Symbols
