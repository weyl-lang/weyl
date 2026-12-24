import WeylLib.DoubleFusion

namespace WeylLib.Topo.DoubleRep

open CategoryTheory MonoidalCategory
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
variable {S W X Y Z : DoubleRep G}

structure FusionBasis (S X : DoubleRep G) where
  Channel : Type
  [finite : Fintype Channel]
  [dec : DecidableEq Channel]
  basis : Module.Basis Channel ℂ (S ⟶ X)

attribute [instance] FusionBasis.finite FusionBasis.dec

namespace FusionBasis

def ofHom (S X : DoubleRep G) : FusionBasis S X where
  Channel := Fin (Module.finrank ℂ (S ⟶ X))
  basis := Module.finBasis ℂ (S ⟶ X)

def transport (a : FusionBasis S X) (b : FusionBasis S Y) (f : X ⟶ Y) :
    Matrix b.Channel a.Channel ℂ :=
  LinearMap.toMatrix a.basis b.basis (Linear.rightComp ℂ S f)

theorem entry (a : FusionBasis S X) (b : FusionBasis S Y) (f : X ⟶ Y)
    (i : b.Channel) (j : a.Channel) :
    transport a b f i j = b.basis.repr (a.basis j ≫ f) i := by
  rw [transport, LinearMap.toMatrix_apply]
  rfl

theorem compose (a : FusionBasis S X) (b : FusionBasis S Y) (c : FusionBasis S Z)
    (f : X ⟶ Y) (g : Y ⟶ Z) :
    transport b c g * transport a b f = transport a c (f ≫ g) := by
  unfold transport
  rw [← LinearMap.toMatrix_comp]
  rfl

theorem inverse (a : FusionBasis S X) (b : FusionBasis S Y) (e : X ≅ Y) :
    transport b a e.inv * transport a b e.hom = 1 := by
  rw [compose, e.hom_inv_id]
  change LinearMap.toMatrix a.basis a.basis (LinearMap.id : (S ⟶ X) →ₗ[ℂ] (S ⟶ X)) = _
  exact LinearMap.toMatrix_id _

def F (a : FusionBasis S ((X ⊗ Y) ⊗ Z)) (b : FusionBasis S (X ⊗ (Y ⊗ Z))) :=
  transport a b (α_ X Y Z).hom

def FInv (a : FusionBasis S (X ⊗ (Y ⊗ Z))) (b : FusionBasis S ((X ⊗ Y) ⊗ Z)) :=
  transport a b (α_ X Y Z).inv

def R (a : FusionBasis S (X ⊗ Y)) (b : FusionBasis S (Y ⊗ X)) :=
  transport a b (β_ X Y).hom

theorem pentagon
    (a : FusionBasis S (((W ⊗ X) ⊗ Y) ⊗ Z))
    (b : FusionBasis S ((W ⊗ (X ⊗ Y)) ⊗ Z))
    (c : FusionBasis S (W ⊗ ((X ⊗ Y) ⊗ Z)))
    (d : FusionBasis S (W ⊗ (X ⊗ (Y ⊗ Z))))
    (e : FusionBasis S ((W ⊗ X) ⊗ (Y ⊗ Z))) :
    transport c d (W ◁ (α_ X Y Z).hom) * F b c * transport a b ((α_ W X Y).hom ▷ Z) =
      F e d * F a e := by
  unfold F
  rw [compose, compose, compose, MonoidalCategory.pentagon]

theorem hexagon_forward
    (a : FusionBasis S ((X ⊗ Y) ⊗ Z)) (b : FusionBasis S (X ⊗ (Y ⊗ Z)))
    (c : FusionBasis S ((Y ⊗ Z) ⊗ X)) (d : FusionBasis S (Y ⊗ (Z ⊗ X)))
    (e : FusionBasis S ((Y ⊗ X) ⊗ Z)) (h : FusionBasis S (Y ⊗ (X ⊗ Z))) :
    F c d * R b c * F a b =
      transport h d (Y ◁ (β_ X Z).hom) * F e h * transport a e ((β_ X Y).hom ▷ Z) := by
  unfold F R
  simp only [compose, BraidedCategory.hexagon_forward]

theorem hexagon_reverse
    (a : FusionBasis S (X ⊗ (Y ⊗ Z))) (b : FusionBasis S ((X ⊗ Y) ⊗ Z))
    (c : FusionBasis S (Z ⊗ (X ⊗ Y))) (d : FusionBasis S ((Z ⊗ X) ⊗ Y))
    (e : FusionBasis S (X ⊗ (Z ⊗ Y))) (h : FusionBasis S ((X ⊗ Z) ⊗ Y)) :
    FInv c d * R b c * FInv a b =
      transport h d ((β_ X Z).hom ▷ Y) * FInv e h * transport a e (X ◁ (β_ Y Z).hom) := by
  unfold FInv R
  simp only [compose, BraidedCategory.hexagon_reverse]

theorem change_basis (a a' : FusionBasis S X) (b b' : FusionBasis S Y) (f : X ⟶ Y) :
    transport b b' (𝟙 Y) * transport a b f * transport a' a (𝟙 X) = transport a' b' f := by
  rw [compose, compose, Category.comp_id, Category.id_comp]

theorem expansion (a : FusionBasis S X) (b : FusionBasis S Y) (f : X ⟶ Y)
    (j : a.Channel) :
    a.basis j ≫ f = ∑ i : b.Channel, transport a b f i j • b.basis i := by
  simp only [entry]
  exact (b.basis.sum_repr _).symm

theorem realizes_iff (a : FusionBasis S X) (b : FusionBasis S Y) (f : X ⟶ Y)
    (M : Matrix b.Channel a.Channel ℂ) :
    (∀ j, a.basis j ≫ f = ∑ i, M i j • b.basis i) ↔ M = transport a b f := by
  constructor
  · intro h
    ext i j
    rw [entry, h]
    simp [Finsupp.finsetSum_apply, Finsupp.single_apply, eq_comm]
  · rintro rfl
    exact expansion a b f

variable {I J : Type} (u : Module.Basis I ℂ S.carrier) (v : Module.Basis J ℂ Y.carrier)

def coefficient (x : I) (y : J) : (S ⟶ Y) →ₗ[ℂ] ℂ where
  toFun m := v.repr (lin m (u x)) y
  map_add' m n := by
    change v.repr (lin m (u x) + lin n (u x)) y = _
    rw [map_add, Finsupp.add_apply]
  map_smul' c m := by
    change v.repr (c • lin m (u x)) y = _
    rw [map_smul, Finsupp.smul_apply]
    rfl

theorem realizes_coordinates_iff (a : FusionBasis S X) (b : FusionBasis S Y) (f : X ⟶ Y)
    (table : Matrix a.Channel b.Channel ℂ) :
    (∀ j x y, coefficient u v x y (a.basis j ≫ f) =
      ∑ i, table j i * coefficient u v x y (b.basis i)) ↔
      table.transpose = transport a b f := by
  rw [← realizes_iff]
  constructor
  · intro h j
    apply eq_of_lin
    apply u.ext
    intro x
    apply v.repr.injective
    ext y
    change coefficient u v x y _ = coefficient u v x y _
    simp only [map_sum, map_smul, smul_eq_mul, Matrix.transpose_apply]
    exact h j x y
  · intro h j x y
    rw [h j, map_sum]
    simp only [map_smul, smul_eq_mul, Matrix.transpose_apply]

variable {K : Type} [Field K] (σ : K →+* ℂ) {L : Type} [Fintype L] [DecidableEq L]

def ofColumns [Fintype I] [Fintype J] (cols : L → (S ⟶ Y))
    (data : L → I → J → K)
    (read : L → I → J → K)
    (entries : ∀ j x y, coefficient u v x y (cols j) = σ (data j x y))
    (inverse : ∀ i j, ∑ x, ∑ y, read i x y * data j x y = if i = j then 1 else 0)
    (size : Fintype.card L = Module.finrank ℂ (S ⟶ Y)) : FusionBasis S Y where
  Channel := L
  basis := basisOfLinearIndependentOfCardEqFinrank' cols (by
    let dual (i : L) : (S ⟶ Y) →ₗ[ℂ] ℂ := ∑ x, ∑ y, σ (read i x y) • coefficient u v x y
    have pairing (i j : L) : dual i (cols j) = if i = j then 1 else 0 := by
      simpa [dual,LinearMap.sum_apply,entries,apply_ite σ] using congrArg σ (inverse i j)
    apply Fintype.linearIndependent_iff.mpr
    intro c h i
    have e := congrArg (dual i) h
    simpa [map_sum,pairing] using e) size

theorem realizes_field (a : FusionBasis S X) (b : FusionBasis S Y) (f : X ⟶ Y)
    (table : Matrix a.Channel b.Channel K)
    (lhs : a.Channel → I → J → K) (rhs : b.Channel → I → J → K)
    (left : ∀ j x y, coefficient u v x y (a.basis j ≫ f) = σ (lhs j x y))
    (right : ∀ i x y, coefficient u v x y (b.basis i) = σ (rhs i x y)) :
    (∀ j x y, lhs j x y = ∑ i, table j i * rhs i x y) ↔
      (table.map σ).transpose = transport a b f := by
  rw [← realizes_coordinates_iff u v]
  simp only [left,right,Matrix.map_apply,← map_mul,← map_sum,σ.injective.eq_iff]

end FusionBasis

structure Splitting (X : DoubleRep G) where
  Index : Type
  [finite : Fintype Index]
  [dec : DecidableEq Index]
  obj : Index → DoubleRep G
  inc : ∀ i, obj i ⟶ X
  proj : ∀ i, X ⟶ obj i
  diag : ∀ i, inc i ≫ proj i = 𝟙 _
  off : ∀ i j, i ≠ j → inc i ≫ proj j = 0
  total : ∑ i, proj i ≫ inc i = 𝟙 X

attribute [instance] Splitting.finite Splitting.dec

namespace Splitting
open MonoidalPreadditive

def left (p : Splitting X) (Z : DoubleRep G) : Splitting (X ⊗ Z) where
  Index := p.Index
  obj i := p.obj i ⊗ Z
  inc i := p.inc i ▷ Z
  proj i := p.proj i ▷ Z
  diag i := by rw [← comp_whiskerRight, p.diag, id_whiskerRight]
  off i j h := by rw [← comp_whiskerRight, p.off i j h, zero_whiskerRight]
  total := by simp only [← comp_whiskerRight, ← sum_whiskerRight, p.total, id_whiskerRight]

def right (p : Splitting Y) (X : DoubleRep G) : Splitting (X ⊗ Y) where
  Index := p.Index
  obj i := X ⊗ p.obj i
  inc i := X ◁ p.inc i
  proj i := X ◁ p.proj i
  diag i := by rw [← whiskerLeft_comp, p.diag, whiskerLeft_id]
  off i j h := by rw [← whiskerLeft_comp, p.off i j h, whiskerLeft_zero]
  total := by simp only [← whiskerLeft_comp, ← whiskerLeft_sum, p.total, whiskerLeft_id]

variable (p : Splitting X) (b : ∀ i, FusionBasis S (p.obj i))

abbrev Path := Σ i, (b i).Channel

def vector (j : p.Path b) : S ⟶ X := (b j.1).basis j.2 ≫ p.inc j.1

def coord (j : p.Path b) : (S ⟶ X) →ₗ[ℂ] ℂ :=
  ((b j.1).basis.coord j.2).comp (Linear.rightComp ℂ S (p.proj j.1))

theorem coord_vector (i j : p.Path b) :
    p.coord b i (p.vector b j) = if j = i then 1 else 0 := by
  obtain ⟨i,u⟩ := i
  obtain ⟨j,v⟩ := j
  change (b i).basis.repr (((b j).basis v ≫ p.inc j) ≫ p.proj i) u = _
  rw [Category.assoc]
  by_cases h : j = i
  · subst j
    simp [p.diag, Finsupp.single_apply, eq_comm]
  · simp [p.off j i h, h]

theorem reconstruct (f : S ⟶ X) :
    ∑ j, p.coord b j f • p.vector b j = f := by
  rw [Fintype.sum_sigma]
  calc
    _ = ∑ i, (f ≫ p.proj i) ≫ p.inc i := by
      apply Finset.sum_congr rfl
      intro i _
      rw [← (b i).basis.sum_repr (f ≫ p.proj i), Preadditive.sum_comp]
      simp only [Linear.smul_comp]
      rfl
    _ = f := by simp only [Category.assoc, ← Preadditive.comp_sum, p.total, Category.comp_id]

def tree : FusionBasis S X where
  Channel := p.Path b
  basis := Module.Basis.mk (v := p.vector b) (by
    apply Fintype.linearIndependent_iff.mpr
    intro g hg i
    have h := congrArg (p.coord b i) hg
    simpa [map_sum, coord_vector] using h) (by
    intro f _
    rw [← p.reconstruct b f]
    exact Submodule.sum_mem _ fun j _ => Submodule.smul_mem _ _
      (Submodule.subset_span (Set.mem_range_self j)))

theorem tree_vector (i : p.Path b) : (p.tree b).basis i = p.vector b i := by
  unfold tree
  dsimp only
  erw [Module.Basis.mk_apply]

theorem tree_coord (f : S ⟶ X) (i : p.Path b) :
    (p.tree b).basis.repr f i = p.coord b i f := by
  have h := congrArg (p.coord b i) ((p.tree b).basis.sum_repr f)
  simp only [map_sum, map_smul, smul_eq_mul] at h
  erw [Finset.sum_eq_single i] at h
  · erw [p.tree_vector b i, p.coord_vector, ite_eq_left (show i = i from rfl), mul_one] at h
    exact h
  · intro j _ hj
    erw [p.tree_vector b j, p.coord_vector, ite_eq_right hj, mul_zero]
  · exact fun hn => (hn (Finset.mem_univ _)).elim

include b in
theorem path_count :
    Module.finrank ℂ (S ⟶ X) = ∑ i, Module.finrank ℂ (S ⟶ p.obj i) := by
  rw [Module.finrank_eq_card_basis (p.tree b).basis]
  change Fintype.card (Σ i, (b i).Channel) = _
  rw [Fintype.card_sigma]
  exact Finset.sum_congr rfl fun i _ => (Module.finrank_eq_card_basis (b i).basis).symm

open Limits

def ofBiproduct {n : ℕ} (A : Fin n → DoubleRep G) (e : X ≅ ⨁ A) : Splitting X where
  Index := Fin n
  obj := A
  inc i := biproduct.ι A i ≫ e.inv
  proj i := e.hom ≫ biproduct.π A i
  diag i := by rw [Category.assoc, e.inv_hom_id_assoc, biproduct.ι_π_self]
  off i j h := by rw [Category.assoc, e.inv_hom_id_assoc, biproduct.ι_π_ne A h]
  total := by
    simp only [Category.assoc, ← Preadditive.comp_sum]
    have t := congrArg (fun m => m ≫ e.inv) (biproduct.total (f := A))
    simp only [Preadditive.sum_comp, Category.assoc, Category.id_comp] at t
    rw [t, e.hom_inv_id]

theorem simple_channels (L : Split.Labels (DoubleRep G)) (X : DoubleRep G) :
    ∃ p : Splitting X, ∀ i, ∃ j, p.obj i = L.obj j := by
  obtain ⟨n,f,⟨e⟩⟩ := @FusionCategory.decompose _ (fusion L) X
  exact ⟨ofBiproduct (fun i => L.obj (f i)) e, fun i => ⟨f i, rfl⟩⟩

end Splitting

theorem R_entry (a : FusionBasis S (X ⊗ Y)) (b : FusionBasis S (Y ⊗ X))
    (i : a.Channel) (j : b.Channel) :
    FusionBasis.R a b j i = b.basis.repr (a.basis i ≫ (β_ X Y).hom) j :=
  FusionBasis.entry a b _ j i

theorem F_entry (p : Splitting (X ⊗ Y)) (q : Splitting (Y ⊗ Z))
    (a : ∀ i, FusionBasis S (p.obj i ⊗ Z)) (b : ∀ j, FusionBasis S (X ⊗ q.obj j))
    (i : p.Index) (u : (a i).Channel) (j : q.Index) (v : (b j).Channel) :
    FusionBasis.F ((p.left Z).tree a) ((q.right X).tree b) ⟨j,v⟩ ⟨i,u⟩ =
      (b j).basis.repr ((a i).basis u ≫ (p.inc i ▷ Z) ≫ (α_ X Y Z).hom ≫ (X ◁ q.proj j)) v := by
  exact (FusionBasis.entry ((p.left Z).tree a) ((q.right X).tree b) (α_ X Y Z).hom
    ⟨j,v⟩ ⟨i,u⟩).trans (by
      erw [(p.left Z).tree_vector a ⟨i,u⟩]
      exact (q.right X).tree_coord b _ ⟨j,v⟩)

end
end WeylLib.Topo.DoubleRep
