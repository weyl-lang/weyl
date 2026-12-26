import WeylLib.ChiralVacuum
import WeylLib.ChiralPair

namespace WeylLib.Chiral.Symbols.Vacuum
open CategoryTheory
noncomputable section
variable {L : Type} [DecidableEq L] [Zero L]

def unitMap : one (L × L) ⟶ obj (one L) :=
  fun i => FGModuleCat.ofHom ((value i).smulRight
    (put (one L) i (fun _ => 1 : one L i.1)))

def unitInv : obj (one L) ⟶ one (L × L) :=
  fun i => FGModuleCat.ofHom (((value i.1).comp (get (one L) i)).smulRight
    (fun _ => 1 : one (L × L) i))

theorem unitMap_scalar :
    app (unitMap (L := L)) 0 (scalar (L × L)) = put (one L) (0,0) (scalar L) := by
  change value 0 (scalar (L × L)) • put _ (0,0) (scalar L) = _
  simp [scalar,value]

theorem unitInv_scalar :
    app (unitInv (L := L)) (0,0) (put (one L) (0,0) (scalar L)) = scalar (L × L) := by
  change value 0 (get _ (0,0) (put (one L) (0,0) (scalar L))) • scalar (L × L) = _
  rw [get_put]
  simp [scalar,value]

def unit : one (L × L) ≅ obj (one L) where
  hom := unitMap
  inv := unitInv
  hom_inv_id := by
    apply Symbols.ext
    intro i x
    by_cases hi : i = 0
    · subst i
      rw [app_comp,app_id,← scalar_eq x,map_smul,map_smul,unitMap_scalar]
      exact congrArg (fun v : one (L × L) 0 => value 0 x • v) unitInv_scalar
    · simp [other_zero i hi x]
  inv_hom_id := by
    apply ext
    intro i x
    by_cases hi : i = 0
    · subst i
      rw [app_comp,app_id,← scalar_eq x,map_smul,map_smul,map_smul,unitInv_scalar]
      exact congrArg (fun v : obj (one L) 0 => value 0 x • v) unitMap_scalar
    · simp [other_zero i hi x]

variable [Fintype L] (D : Symbols L) (B : Crossing L ℂ) (X Y : Family L)

def combine : (D.paired B).pair (obj X) (obj Y) ⟶ obj (D.pair X Y) :=
  (D.paired B).liftPair fun a b c => LinearMap.mk₂ ℂ
    (fun x y => put (D.pair X Y) c (D.node X Y a.1 b.1 c.1 (get X a x) (get Y b y)))
    (by intros; simp) (by intros; simp) (by intros; simp) (by intros; simp)

def includePair : D.pair X Y ⟶ (restrict L).obj ((D.paired B).pair (obj X) (obj Y)) :=
  D.liftPair fun a b c => LinearMap.mk₂ ℂ
    (fun x y => (D.paired B).node (obj X) (obj Y) (a,0) (b,0) (c,0)
      (put X (a,0) x) (put Y (b,0) y))
    (by intros; simp; rfl) (by intros; simp; rfl) (by intros; simp; rfl) (by intros; simp; rfl)

def separate : obj (D.pair X Y) ⟶ (D.paired B).pair (obj X) (obj Y) :=
  extend (includePair D B X Y)

variable {D B} (s : D.BraidLaw B)

theorem separate_node (a b c : L) (x : X a) (y : Y b) :
    app (separate D B X Y) (c,0) (put _ (c,0) (D.node X Y a b c x y)) =
    (D.paired B).node (obj X) (obj Y) (a,0) (b,0) (c,0)
      (put X (a,0) x) (put Y (b,0) y) := by
  rw [separate,extend_put]
  cases hn : D.N a b c
  · have hv : (D.paired B).N (a,0) (b,0) (c,0) = false := by simp [paired,hn]
    simp [node_false _ _ _ _ _ _ hn,node_false _ _ _ _ _ _ hv]
    rfl
  · rw [includePair,liftPair_node _ _ _ _ _ hn]
    rfl

include s in
theorem combine_node (a b c : L) (hn : D.N a b c = true) (x : X a) (y : Y b) :
    app (combine D B X Y) (c,0)
      ((D.paired B).node (obj X) (obj Y) (a,0) (b,0) (c,0)
        (put X (a,0) x) (put Y (b,0) y)) =
    put _ (c,0) (D.node X Y a b c x y) := by
  have hv : (D.paired B).N (a,0) (b,0) (c,0) = true :=
    Bool.and_eq_true_iff.mpr ⟨hn,(s.vacuum _ _).mpr rfl⟩
  rw [combine,liftPair_node _ _ _ _ _ hv]
  simp
  rw [get_put,get_put]

def comparison (s : D.BraidLaw B) : (D.paired B).pair (obj X) (obj Y) ≅ obj (D.pair X Y) where
  hom := combine D B X Y
  inv := separate D B X Y
  hom_inv_id := by
    apply pair_ext
    rintro ⟨a,i⟩ ⟨b,j⟩ ⟨c,k⟩ hn x y
    by_cases hi : i = 0
    · subst i
      by_cases hj : j = 0
      · subst j
        obtain ⟨h,hk⟩ := Bool.and_eq_true_iff.mp hn
        obtain rfl := (s.vacuum 0 k).mp hk
        rw [app_comp,app_id,← put_get X (a,0) x,← put_get Y (b,0) y,
          combine_node _ _ s _ _ _ h,separate_node]
      · simp [absent Y (b,j) hj y]
    · simp [absent X (a,i) hi x]
  inv_hom_id := by
    apply ext
    intro c u
    induction u using D.induction c with
    | zero => simp
    | add u v hu hv => simp only [map_add,hu,hv]
    | pure a b hn x y => rw [app_comp,app_id,separate_node,combine_node _ _ s _ _ _ hn]

end
end WeylLib.Chiral.Symbols.Vacuum
