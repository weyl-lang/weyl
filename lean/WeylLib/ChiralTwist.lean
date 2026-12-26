import WeylLib.ChiralFusion

namespace WeylLib.Chiral.Symbols
open CategoryTheory MonoidalCategory Module
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] {D : Symbols L}

def turn (f : L → ℂ) (X : Family L) : X ⟶ X := fun i => f i • 𝟙 (X i)

def turns (f : L → ℂ) : 𝟭 (Family L) ⟶ 𝟭 (Family L) where
  app X := turn f X
  naturality X Y g := by
    change g ≫ (fun i => f i • 𝟙 (Y i) : Y ⟶ Y) =
      (fun i => f i • 𝟙 (X i) : X ⟶ X) ≫ g
    funext i
    change (g i ≫ (f i • 𝟙 (Y i))) = (f i • 𝟙 (X i)) ≫ g i
    rw [Linear.smul_comp,Linear.comp_smul,Category.comp_id,Category.id_comp]

omit [Fintype L] [Zero L] [DecidableEq L] in
@[simp] theorem turn_scalar (f : L → ℂ) (X : Family L) (i : L) (x : X i) :
    app (turn f X) i x = f i • x := rfl

structure Rotation (D : Symbols L) : Prop where
  nonzero : ∀ i, D.twist i ≠ 0
  balance : ∀ a b c, D.N a b c = true →
    D.R a b c * D.R b a c * (D.twist a * D.twist b) = D.twist c
  detect : ∀ i, i ≠ 0 → ∃ j k, D.N i j k = true ∧ D.R i j k * D.R j i k ≠ 1

def Rotation.iso (r : D.Rotation) : 𝟭 (Family L) ≅ 𝟭 (Family L) where
  hom := turns D.twist
  inv := turns (fun i => (D.twist i)⁻¹)
  hom_inv_id := by
    apply NatTrans.ext; funext X; dsimp only [NatTrans.comp_app,turns]
    apply Symbols.ext
    intro i x
    exact inv_smul_smul₀ (r.nonzero i) (x : X i)
  inv_hom_id := by
    apply NatTrans.ext; funext X; dsimp only [NatTrans.comp_app,turns]
    apply Symbols.ext
    intro i x
    exact smul_inv_smul₀ (r.nonzero i) (x : X i)

variable (r : D.Rotation) {B : Crossing L ℂ} (h : D.BraidLaw B) (d : D.Duality)

include h r in
theorem Rotation.tensor (X Y : Family L) :
    turn D.twist (D.pair X Y) =
    D.tensor (turn D.twist X) (turn D.twist Y) ≫
      D.cross D.R X Y ≫ D.cross D.R Y X := by
  apply pair_ext
  intro a b c hn x y
  simp only [app_comp,tensor_node,turn_scalar,map_smul,LinearMap.smul_apply,
    h.cross_node,smul_smul,← r.balance _ _ _ hn]
  congr 1
  ring

include d in
theorem turn_evaluation (X : Family L) :
    D.tensor (turn D.twist X) (𝟙 X) ≫ D.ev X =
      D.tensor (𝟙 X) (turn D.twist X) ≫ D.ev X := by
  apply pair_ext
  intro a b c hn x y
  rw [app_comp, app_comp]
  simp only [tensor_node,turn_scalar,app_id,map_smul,
    LinearMap.smul_apply,ev_apply X d]
  split
  · rename_i e
    rw [congrArg D.twist e.1]
  · simp

include d in
theorem turn_mate (X : Family L) :
    letI := D.monoidal d.toFusion
    letI := d.rigid
    turn D.twist (Xᘁ) = (turn D.twist X)ᘁ := by
  let := D.monoidal d.toFusion
  let := d.rigid
  have slide :
      (turn D.twist (Xᘁ) ▷ X) ≫ ε_ X (Xᘁ) =
      ((Xᘁ) ◁ turn D.twist X) ≫ ε_ X (Xᘁ) := by
    exact turn_evaluation d X
  apply_fun tensorRightHomEquiv (Xᘁ) X (Xᘁ) (𝟙_ (Family L)) at slide
  simpa using slide

end
end WeylLib.Chiral.Symbols
