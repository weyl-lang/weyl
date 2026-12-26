import WeylLib.PointedModules
import WeylLib.PointedLift

/-! Conversion from finite labels to subgroup and functor data. All
premises used below can be evaluated on the finite labels, without
computing with complex numbers or quotient representatives. -/
namespace WeylLib.Pointed
open CategoryTheory MonoidalCategory Cohomology
noncomputable section
variable {q : ℕ} [NeZero q] {I B : Type}

/-- An explicit enumeration of the simple objects. -/
structure Chart (q : ℕ) [NeZero q] (I : Type) where
  c : I ≃ Lattice q
  product : I → I → I
  product_eq : ∀ i j, c (product i j) = c i * c j

namespace Chart
variable (C : Chart q I)

/-- The support of a candidate condensate, with a size witness. -/
structure Support (v : I → ℕ) where
  id : I
  unit : C.c id = 1
  contains : v id = 1
  inv : I → I
  inverse : ∀ i, C.c (inv i) = (C.c i)⁻¹
  inverse_mem : ∀ i, v i = 1 → v (inv i) = 1
  closed : ∀ i j, v i = 1 → v j = 1 → v (C.product i j) = 1
  isotropic : ∀ i j, v i = 1 → v j = 1 → (C.c i).2.toAdd * (C.c j).1.toAdd = 0
  bound : ∀ i, v i ≤ 1
  enum : Fin q → I
  injective : Function.Injective enum
  range : ∀ i, v i = 1 ↔ ∃ x, enum x = i

variable {C} {v : I → ℕ}

namespace Support
variable (S : C.Support v)

def subgroup (S : C.Support v) : Subgroup (Lattice q) where
  carrier := {a | v (C.c.symm a) = 1}
  one_mem' := by change v _ = 1; rw [← S.unit,Equiv.symm_apply_apply,S.contains]
  inv_mem' := by
    rintro a
    obtain ⟨i,rfl⟩ := C.c.surjective a
    change v _ = 1 → v _ = 1
    rw [← S.inverse,Equiv.symm_apply_apply,Equiv.symm_apply_apply]
    exact S.inverse_mem i
  mul_mem' := by
    intro a b
    obtain ⟨i,rfl⟩ := C.c.surjective a
    obtain ⟨j,rfl⟩ := C.c.surjective b
    change v _ = 1 → v _ = 1 → v _ = 1
    simp only [← C.product_eq,Equiv.symm_apply_apply]
    exact S.closed i j

theorem mem (i : I) : C.c i ∈ S.subgroup ↔ v i = 1 := by
  change v (C.c.symm (C.c i)) = 1 ↔ _
  rw [Equiv.symm_apply_apply]

theorem trivial_braid (a b : Lattice q) (ha : a ∈ S.subgroup) (hb : b ∈ S.subgroup) :
    (double q).r a b = 1 := by
  obtain ⟨i,rfl⟩ := C.c.surjective a
  obtain ⟨j,rfl⟩ := C.c.surjective b
  change root _ = 1
  rw [S.isotropic i j ((S.mem i).mp ha) ((S.mem j).mp hb),root_zero]

def elements : Fin q ≃ S.subgroup :=
  Equiv.ofBijective (fun x => (⟨C.c (S.enum x), (S.mem _).mpr ((S.range _).mpr ⟨x,rfl⟩)⟩ :
    S.subgroup)) (by
      constructor
      · intro x y e
        exact S.injective (C.c.injective (congrArg Subtype.val e))
      · rintro ⟨a,h⟩
        obtain ⟨i,rfl⟩ := C.c.surjective a
        obtain ⟨x,rfl⟩ := (S.range _).mp ((S.mem _).mp h)
        exact ⟨x,rfl⟩)

abbrev Q := Lattice q ⧸ S.subgroup

def orbit : Orbit (double q) S.Q := by
  classical
  let π := QuotientGroup.mk' S.subgroup
  let surj := QuotientGroup.mk'_surjective S.subgroup
  let s := Function.surjInv surj
  have hs := Function.rightInverse_surjInv surj
  exact {
    π := π
    s := fun x => if x = 1 then 1 else s x
    section_eq := fun x => by
      split
      · next e => rw [map_one,e]
      · exact hs x
    normal := by simp
    isotropic := fun a b ha hb => S.trivial_braid a b
      ((QuotientGroup.eq_one_iff _).mp ha) ((QuotientGroup.eq_one_iff _).mp hb) }

theorem proj_eq (i j : I) :
    S.orbit.π (C.c i) = S.orbit.π (C.c j) ↔ v (C.product (S.inv i) j) = 1 := by
  rw [← S.mem,C.product_eq,S.inverse]
  change (↑(C.c i) : Lattice q ⧸ S.subgroup) = ↑(C.c j) ↔ _
  exact QuotientGroup.eq

/-- Each simple of the submitted boundary is named by a column, and the
image of each bulk simple is the single indicated column. -/
structure Branch (b : I → B) (m : B → B → B) where
  rep : B → I
  hit : ∀ x, b (rep x) = x
  fiber : ∀ i j, v (C.product (S.inv i) j) = 1 ↔ b i = b j
  tensor : ∀ i j, b (C.product i j) = m (b i) (b j)

namespace Branch
variable {S} {b : I → B} {m : B → B → B} (T : S.Branch b m)

def labels : B ≃ S.Q :=
  Equiv.ofBijective (fun x => S.orbit.π (C.c (T.rep x))) (by
    constructor
    · intro x y e
      simpa only [T.hit] using (T.fiber _ _).mp ((S.proj_eq _ _).mp e)
    · intro z
      obtain ⟨i,e⟩ := C.c.surjective (S.orbit.s z)
      refine ⟨b i,?_⟩
      change S.orbit.π (C.c (T.rep (b i))) = z
      rw [(S.proj_eq _ _).mpr ((T.fiber _ _).mpr (T.hit _)),e,S.orbit.section_eq])

theorem image (i : I) : T.labels (b i) = S.orbit.π (C.c i) :=
  (S.proj_eq _ _).mpr ((T.fiber _ _).mpr (T.hit _))

theorem product (x y : B) : T.labels (m x y) = T.labels x * T.labels y := by
  have e := T.image (C.product (T.rep x) (T.rep y))
  rw [T.tensor,T.hit,T.hit,C.product_eq,map_mul] at e
  exact e

end Branch
end Support

/-- Permuting coordinates with a bilinear tensorator. -/
structure Symmetry (p : I → I) where
  injective : Function.Injective p
  multiplicative : ∀ i j, p (C.product i j) = C.product (p i) (p j)
  u : ZMod q
  square : ∀ i j,
    u * (C.c i).1.toAdd * (C.c j).2.toAdd + (C.c i).2.toAdd * (C.c j).1.toAdd =
      (C.c (p i)).2.toAdd * (C.c (p j)).1.toAdd + u * (C.c j).1.toAdd * (C.c i).2.toAdd

namespace Symmetry
variable [Finite I] {p : I → I} (F : C.Symmetry p)

def perm : Lattice q ≃* Lattice q where
  toEquiv := C.c.symm.trans ((Equiv.ofBijective p
    (Finite.injective_iff_bijective.mp F.injective)).trans C.c)
  map_mul' a b := by
    obtain ⟨i,rfl⟩ := C.c.surjective a
    obtain ⟨j,rfl⟩ := C.c.surjective b
    change C.c (p (C.c.symm (C.c i * C.c j))) =
      C.c (p (C.c.symm (C.c i))) * C.c (p (C.c.symm (C.c j)))
    rw [← C.product_eq]
    simp only [Equiv.symm_apply_apply]
    rw [F.multiplicative,C.product_eq]

theorem perm_apply (i : I) : F.perm (C.c i) = C.c (p i) := by
  change C.c (p (C.c.symm (C.c i))) = _
  rw [Equiv.symm_apply_apply]

def lift : Lift (double q) where
  p := F.perm
  j a b := root (F.u * a.1.toAdd * b.2.toAdd)
  unital a := by simp
  pentagon a b c := by
    rw [← root_add,← root_add]
    congr 1
    simp only [Prod.fst_mul,Prod.snd_mul,toAdd_mul]
    ring
  square a b := by
    obtain ⟨i,rfl⟩ := C.c.surjective a
    obtain ⟨j,rfl⟩ := C.c.surjective b
    rw [F.perm_apply,F.perm_apply]
    simp only [double,← root_add,F.square]

end Symmetry
end Chart
end
end WeylLib.Pointed
