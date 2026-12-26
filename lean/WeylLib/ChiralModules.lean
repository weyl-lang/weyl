import Mathlib.Algebra.Category.FGModuleCat.Basic
import Mathlib.CategoryTheory.Pi.Basic
import Mathlib.Analysis.Complex.Basic

/-!
The diagonal algebra of a split, multiplicity-free category in the paired basis.
In the second factor the channel basis is dual, hence the inverse transpose
associator. In particular a diagonal multiplication vertex pairs equal channels
with coefficient one. The two indices of a left module are its bulk grades.
The index on its action matrix is the diagonal summand acting on the module.
-/
namespace WeylLib.Chiral

open CategoryTheory

noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L]

/-- Entries of F and of its inverse are both indexed by the left channel
first and the right channel second. A forbidden entry is extended by zero. -/
structure Symbols (L : Type) where
  N : L → L → L → Bool
  F : L → L → L → L → L → L → ℂ
  G : L → L → L → L → L → L → ℂ
  R : L → L → L → ℂ
  dim : L → ℂ
  twist : L → ℂ
  cap : L → ℂ

namespace Symbols
variable (D : Symbols L)

/-- Recouple (a b) i and (a b) j before acting with the diagonal channel e. -/
def coeff (a b i j k l m n e : L) : ℂ :=
  D.G a b i m e k * D.F a b j n e l

/-- The inverse zigzag coefficient, in the chosen channel bases. -/
def weight (i j s : L) := D.F j j i i 0 s * D.cap j

/-- The local identities needed to recover a module from its vacuum row.
These identities involve only the input's F symbols, never a module or
any putative equivalence. -/
structure Recoupling : Prop where
  vacuum : ∀ s i, D.N 0 s i = true ↔ s = i
  right_vacuum : ∀ s i, D.N s 0 i = true ↔ s = i
  support : ∀ a j s k l i, D.G a j s k l i ≠ 0 →
    D.N j s i = true ∧ D.N l s k = true ∧ D.N a i k = true ∧ D.N a j l = true
  unit : ∀ j s i, D.N j s i = true → D.G 0 j s i j i = 1
  -- The pentagon with its outside two changes of basis inverted.
  product : ∀ a b i j k l m n s, D.N j s i = true → D.N n s m = true →
    D.G a l s m n k * D.G b j s k l i =
      ∑ e, D.coeff a b i j k l m n e * D.G e j s m n i
  vac_weight : ∀ i, D.weight i 0 i = 1
  resolve : ∀ i j e, ∑ s, D.weight i j s * D.coeff j j i j s 0 i j e =
    if e = 0 then 1 else 0

abbrev Family (L : Type) := L → FGModuleCat.{0} ℂ

/-- A left module over the diagonal pair algebra in channel coordinates.
The last field is the action diagram precomposed with the inverse
associator. The two intermediate channels of A ⊗ A are identified by
the evaluation pairing. -/
structure LeftModule where
  V : L → L → FGModuleCat.{0} ℂ
  act : ∀ (_a i j k l : L), V i j →ₗ[ℂ] V k l
  support : ∀ a i j k l, (D.N a i k = false ∨ D.N a j l = false) → act a i j k l = 0
  unit : ∀ i j x, act 0 i j i j x = x
  product : ∀ a b i j k l m n x, act a k l m n (act b i j k l x) =
    ∑ e, D.coeff a b i j k l m n e • act e i j m n x

namespace LeftModule
variable {D} (X Y Z : D.LeftModule)

@[ext] structure Hom where
  map : ∀ i j, X.V i j →ₗ[ℂ] Y.V i j
  comm : ∀ a i j k l x, map k l (X.act a i j k l x) = Y.act a i j k l (map i j x)

instance : Category D.LeftModule where
  Hom := Hom
  id X := ⟨fun _ _ => LinearMap.id, by intros; rfl⟩
  comp f g := ⟨fun i j => (g.map i j).comp (f.map i j), by
    intros
    simp only [LinearMap.comp_apply, f.comm, g.comm]⟩
  id_comp _ := by ext; rfl
  comp_id _ := by ext; rfl
  assoc _ _ _ := by ext; rfl

variable (D)

/-- Take the row with vacuum second coordinate. -/
def restrict : D.LeftModule ⥤ Family L where
  obj X := fun i => X.V i 0
  map f := fun i => FGModuleCat.ofHom (f.map i 0)
  map_id _ := rfl
  map_comp _ _ := rfl

variable {D} (h : D.Recoupling)
include h

/-- A decomposition valid in every module, including modules with arbitrary
multiplicities. The terms factor through the vacuum row. -/
theorem resolution (i j : L) (x : X.V i j) :
    ∑ s, D.weight i j s • X.act j s 0 i j (X.act j i j s 0 x) = x := by
  simp only [X.product, Finset.smul_sum, smul_smul]
  rw [Finset.sum_comm]
  simp only [← Finset.sum_smul, h.resolve]
  simp [X.unit, ite_smul]


/-- A map is determined by its restriction to the vacuum row. -/
theorem faithful : (restrict D).Faithful where
  map_injective {X Y} f g hfg := by
    have agree (s : L) : f.map s 0 = g.map s 0 :=
      congrArg (fun u => u.hom.hom) (congrFun hfg s)
    apply Hom.ext
    funext i j
    apply LinearMap.ext
    intro x
    rw [← resolution X h i j x]
    simp only [map_sum, map_smul, f.comm, g.comm, agree]

variable {X Y} (f : ∀ i, X.V i 0 →ₗ[ℂ] Y.V i 0)

/-- On the vacuum row the only possible diagonal action is the identity. -/
private theorem vacuum_comm (a i k : L) (x : X.V i 0) :
    (f k) (X.act a i 0 k 0 x) = Y.act a i 0 k 0 ((f i) x) := by
  by_cases ha : a = 0
  · subst a
    by_cases h' : i = k
    · subst k; rw [X.unit, Y.unit]
    have hn := Bool.eq_false_iff.mpr (mt (h.vacuum _ _).mp h')
    rw [X.support _ _ _ _ _ (.inl hn), Y.support _ _ _ _ _ (.inl hn)]
    simp
  have hn : D.N a 0 0 = false := by
    by_contra! hf
    -- The right unit fusion rule.
    exact ha ((h.right_vacuum a 0).mp (by simpa using hf))
  rw [X.support _ _ _ _ _ (.inr hn), Y.support _ _ _ _ _ (.inr hn)]
  simp

/-- Sandwiching by vacuum-row maps reduces arbitrary actions to scalars. -/
private theorem sandwich (a i j k l s t : L) (x : X.V s 0) :
    (f t) (X.act l k l t 0 (X.act a i j k l (X.act j s 0 i j x))) =
      Y.act l k l t 0 (Y.act a i j k l (Y.act j s 0 i j ((f s) x))) := by
  rw [X.product, Y.product]
  simp only [map_sum, map_smul, X.product, Y.product, vacuum_comm h f]

omit h in
def extend (i j : L) : X.V i j →ₗ[ℂ] Y.V i j :=
  ∑ s, D.weight i j s •
    (Y.act j s 0 i j).comp ((f s).comp (X.act j i j s 0))

private theorem extend_comm (a i j k l : L) (x : X.V i j) :
    extend f k l (X.act a i j k l x) = Y.act a i j k l (extend f i j x) := by
  unfold extend
  simp only [LinearMap.sum_apply, LinearMap.smul_apply, LinearMap.comp_apply]
  conv_lhs => rw [← resolution X h i j x]
  simp only [map_sum, map_smul, Finset.smul_sum, sandwich h f]
  rw [Finset.sum_comm]
  simp only [smul_comm (D.weight k l _), ← Finset.smul_sum, resolution Y h]

private theorem extend_vacuum (i : L) :
    extend f i 0 = (f i) := by
  unfold extend
  rw [Finset.sum_eq_single_of_mem i (Finset.mem_univ _) (by
    intro s _ hs
    have hn := Bool.eq_false_iff.mpr (mt (h.vacuum _ _).mp hs)
    simp [Y.support 0 s 0 i 0 (.inl hn)])]
  ext x
  simp [h.vac_weight, X.unit, Y.unit]

theorem full : (restrict D).Full where
  map_surjective {X Y} f := by
    let g (i : L) : X.V i 0 →ₗ[ℂ] Y.V i 0 := (f i).hom.hom
    refine ⟨⟨extend g, extend_comm h g⟩, ?_⟩
    funext i
    exact FGModuleCat.hom_ext (extend_vacuum h g i)



variable (D) (V : Family L)
omit h

/-- The free module on (V,1) has multiplicity space ⊕ₛ N_{js}^i Vₛ
at (i,j). The only diagonal summand contributing here is j. -/
abbrev Fiber (i j : L) := ∀ s : {s // D.N j s i = true}, V s.val

def extract (i j s : L) : Fiber D V i j →ₗ[ℂ] V s :=
  if h : D.N j s i = true then LinearMap.proj (⟨s,h⟩ : {s // D.N j s i = true}) else 0

def freeAction (a i j k l : L) : Fiber D V i j →ₗ[ℂ] Fiber D V k l :=
  LinearMap.pi fun s => D.G a j s.val k l i • extract D V i j s.val

variable {D V}
include h

private theorem freeSupport (a i j k l : L)
    (absent : D.N a i k = false ∨ D.N a j l = false) :
    freeAction D V a i j k l = 0 := by
  apply LinearMap.ext
  intro x
  funext s
  have z : D.G a j s.val k l i = 0 := by
    by_contra ne
    obtain ⟨_,_,h1,h2⟩ := h.support _ _ _ _ _ _ ne
    simp [h1,h2] at absent
  simp [freeAction,z]

private theorem freeUnit (i j : L) (x : Fiber D V i j) :
    freeAction D V 0 i j i j x = x := by
  funext s
  simp [freeAction, h.unit _ _ _ s.property, extract, s.property]

private theorem freeProduct (a b i j k l m n : L) (x : Fiber D V i j) :
    freeAction D V a k l m n (freeAction D V b i j k l x) =
      ∑ e, D.coeff a b i j k l m n e • freeAction D V e i j m n x := by
  funext s
  simp only [Finset.sum_apply, Pi.smul_apply, freeAction, LinearMap.pi_apply,
    LinearMap.smul_apply, smul_smul]
  by_cases hs : D.N j s.val i = true
  · rw [← Finset.sum_smul, ← h.product _ _ _ _ _ _ _ _ _ hs s.property]
    by_cases hh : D.N l s.val k = true
    · simp [extract,hh,hs,smul_smul]
    · have hz : D.G b j s.val k l i = 0 := by
        by_contra hne
        exact hh (h.support _ _ _ _ _ _ hne).2.1
      simp [extract,hh,hz]
  · by_cases hh : D.N l s.val k = true <;> simp [extract,hh,hs]

variable (V)

def free : D.LeftModule where
  V i j := FGModuleCat.of ℂ (Fiber D V i j)
  act := freeAction D V
  support := freeSupport h
  unit := freeUnit h
  product := freeProduct h

omit h in
def changeGrade (i s : L) (e : i = s) : V i →ₗ[ℂ] V s := e ▸ LinearMap.id

def includeVac (i : L) : V i →ₗ[ℂ] Fiber D V i 0 :=
  LinearMap.pi fun s => changeGrade V i s.val ((h.vacuum _ _).mp s.property).symm

/-- At the vacuum row the free module recovers its generator. -/
def recover (i : L) : (free h V).V i 0 ≅ V i where
  hom := FGModuleCat.ofHom (extract D V i 0 i)
  inv := FGModuleCat.ofHom (includeVac h V i)
  hom_inv_id := by
    apply FGModuleCat.hom_ext
    apply LinearMap.ext
    intro x
    change includeVac h V i (extract D V i 0 i x) = x
    funext s
    rcases s with ⟨s,hs⟩
    obtain rfl := (h.vacuum s i).mp hs
    simp [includeVac, changeGrade, extract, hs]
  inv_hom_id := by
    apply FGModuleCat.hom_ext
    apply LinearMap.ext
    intro x
    change extract D V i 0 i (includeVac h V i x) = x
    simp [includeVac, changeGrade, extract, (h.vacuum i i).mpr rfl]

theorem essSurj : (restrict D).EssSurj where
  mem_essImage V := ⟨free h V, ⟨CategoryTheory.Pi.isoMk (recover h V)⟩⟩

/-- Every finite-dimensional left module is recovered from its vacuum row. -/
def equivalence : D.LeftModule ≌ Family L :=
  letI : (restrict D).IsEquivalence := ⟨faithful h, full h, essSurj h⟩
  (restrict D).asEquivalence


end LeftModule
end Symbols
end
end WeylLib.Chiral
