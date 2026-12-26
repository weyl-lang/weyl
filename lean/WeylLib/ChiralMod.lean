import WeylLib.ChiralCoordinate
import WeylLib.ChiralVacuum

namespace WeylLib.Chiral.Symbols.Diag
open CategoryTheory
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] {D : Symbols L}
    {B : Crossing L ℂ} (s : D.BraidLaw B) (q : (D.paired B).BraidLaw (D.opposite B))

def toModules :
    letI := (D.paired B).monoidal q.toFusion
    letI := monoid s q
    D.LeftModule ⥤ CategoryTheory.Mod (Family (L × L)) (carrier L) := by
  letI := (D.paired B).monoidal q.toFusion
  letI := monoid s q
  exact {
    obj M := asModule s q M
    map g := CategoryTheory.Mod.Hom.mk' (underlyingMap g) (intertwines (B := B) g)
    map_id X := by apply CategoryTheory.Mod.hom_ext; rfl
    map_comp f g := by apply CategoryTheory.Mod.hom_ext; rfl }

/-- Every internal left module is recovered with its own action. -/
def coordinateEquivalence :
    letI := (D.paired B).monoidal q.toFusion
    letI := monoid s q
    D.LeftModule ≌ CategoryTheory.Mod (Family (L × L)) (carrier L) := by
  letI := (D.paired B).monoidal q.toFusion
  letI := monoid s q
  let F := toModules s q
  haveI faithful : F.Faithful := by
    constructor
    intro X Y f g eq
    apply LeftModule.Hom.ext
    funext i j
    exact congrArg (fun u => app u.hom (i,j)) eq
  haveI full : F.Full := by
    constructor
    intro X Y f
    let g := liftMap (M := X) (N := Y) (B := B) f.hom f.isModHom.smul_hom
    exact ⟨g,CategoryTheory.Mod.hom_ext _ _ rfl⟩
  haveI surjective : F.EssSurj := by
    constructor
    intro M
    let X := coordinates s q M.X M.mod.smul M.mod.one_smul M.assoc_flip
    have eq : action B X = M.mod.smul :=
      recover_action s q M.X M.mod.smul M.mod.one_smul M.assoc_flip
    let i : F.obj X ⟶ M := CategoryTheory.Mod.Hom.mk' (𝟙 M.X) (by
      change action B X ≫ 𝟙 _ = (D.paired B).tensor (𝟙 _) (𝟙 _) ≫ M.mod.smul
      rw [tensor_id,Category.id_comp,Category.comp_id,eq])
    let j : M ⟶ F.obj X := CategoryTheory.Mod.Hom.mk' (𝟙 M.X) (by
      change M.mod.smul ≫ 𝟙 _ = (D.paired B).tensor (𝟙 _) (𝟙 _) ≫ action B X
      rw [tensor_id,Category.id_comp,Category.comp_id,eq])
    exact ⟨X,⟨⟨i,j,by apply CategoryTheory.Mod.hom_ext; rfl,
        by apply CategoryTheory.Mod.hom_ext; rfl⟩⟩⟩
  letI : F.IsEquivalence := ⟨faithful,full,surjective⟩
  exact F.asEquivalence

/-- On internal modules the functor is literally restriction to the
vacuum row, without choosing inverses to the coordinate equivalence. -/
theorem row_equivalence (h : D.Recoupling) :
    letI := (D.paired B).monoidal q.toFusion
    letI := monoid s q
    (Mod.forget (carrier L) ⋙ Vacuum.restrict L).IsEquivalence := by
  let := (D.paired B).monoidal q.toFusion
  let := monoid s q
  let T := toModules s q
  let G := Mod.forget (D := Family (L × L)) (carrier L) ⋙ Vacuum.restrict L
  have : T.IsEquivalence := (coordinateEquivalence s q).isEquivalence_functor
  have : (T ⋙ G).IsEquivalence := (LeftModule.equivalence h).isEquivalence_functor
  exact Functor.isEquivalence_of_comp_left T G

end
end WeylLib.Chiral.Symbols.Diag
