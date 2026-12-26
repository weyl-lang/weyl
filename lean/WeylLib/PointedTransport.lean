import WeylLib.PointedAlgebra
import WeylLib.PointedIndex

/-! Transport of the subgroup algebra, including the multiplication
map and the tensorator of the functor. -/
namespace WeylLib.Pointed
open CategoryTheory MonoidalCategory Cohomology Cohomology.Graded
open GroupAlgebra
noncomputable section
variable {A : Type} [CommGroup A] {R : Pairing A}

namespace Lift
variable (L : Lift R) (H K : Subgroup A) [Fintype H] [DecidableEq H] [Fintype K] [DecidableEq K]
  (e : ∀ a, a ∈ H ↔ L.p a ∈ K)

def restrict : H ≃* K where
  toFun a := ⟨L.p a.val,(e _).mp a.property⟩
  invFun b := ⟨L.p.symm b.val, (e _).mpr (by rw [L.p.apply_symm_apply]; exact b.property)⟩
  left_inv a := Subtype.ext (L.p.symm_apply_apply a.val)
  right_inv b := Subtype.ext (L.p.apply_symm_apply b.val)
  map_mul' a b := Subtype.ext (L.p.map_mul _ _)

def algebraIso : L.obj (carrier H) ≅ carrier K :=
  permIso (L.restrict H K e).toEquiv (fun _ => rfl) (fun _ => 1)

theorem actIso : Acts (L.algebraIso H K e).hom (L.restrict H K e) (fun _ => 1) :=
  fun _ _ => rfl

theorem preserves_unit :
    L.epsilon.hom ≫ L.regrade.map (GroupAlgebra.unit H) ≫ (L.algebraIso H K e).hom =
      GroupAlgebra.unit K := by
  have a : Acts L.epsilon.hom id (fun _ => 1) := fun _ _ => rfl
  have h := a.comp ((L.actMap (actUnit H)).comp (L.actIso H K e))
  apply Map.ext
  intro i j
  erw [h _ _,actUnit _ _ _]
  change (if L.restrict H K e 1 = j then (1:ℂ)*(1*1) else 0) = if 1=j then 1 else 0
  simp

theorem preserves_product (hj : ∀ a b : H, L.j a b = 1) :
    (L.mu (carrier H) (carrier H)).hom ≫ L.regrade.map (product H) ≫
      (L.algebraIso H K e).hom =
    ((L.algebraIso H K e).hom ⊗ₘ (L.algebraIso H K e).hom) ≫ product K := by
  have l := (L.actMu _ _).comp ((L.actMap (actProduct H)).comp (L.actIso H K e))
  have r := ((L.actIso H K e).tensor (L.actIso H K e)).comp (actProduct K)
  apply Map.ext
  rintro ⟨a,b⟩ j
  change ↥H at a b
  erw [l _ _,r _ _]
  change (if L.restrict H K e ((a:H)*(b:H)) = j then (L.j (a:H) (b:H):ℂ)*(1*1) else 0) =
    if L.restrict H K e a * L.restrict H K e b = j then (1:ℂ)*1*1 else 0
  simp [hj]

end Lift

namespace Chart.Symmetry
variable {q : ℕ} [NeZero q] {I : Type} [Finite I] {C : Chart q I} {p : I → I}
  (F : C.Symmetry p) {v w : I → ℕ} (S : C.Support v) (T : C.Support w)

theorem image (h : ∀ i, v i = w (p i)) :
    ∀ a, a ∈ S.subgroup ↔ F.lift.p a ∈ T.subgroup := by
  intro a
  obtain ⟨i,rfl⟩ := C.c.surjective a
  change C.c i ∈ S.subgroup ↔ F.perm (C.c i) ∈ T.subgroup
  rw [F.perm_apply,S.mem,T.mem,h]

theorem identity (h : ∀ i j, v i = 1 → v j = 1 →
    F.u * (C.c i).1.toAdd * (C.c j).2.toAdd = 0) :
    ∀ a b : S.subgroup, F.lift.j a b = 1 := by
  rintro ⟨a,ha⟩ ⟨b,hb⟩
  obtain ⟨i,rfl⟩ := C.c.surjective a
  obtain ⟨j,rfl⟩ := C.c.surjective b
  change root _ = 1
  rw [h i j ((S.mem i).mp ha) ((S.mem j).mp hb),root_zero]

end Chart.Symmetry
end
end WeylLib.Pointed
