import WeylLib.ChiralTensor

namespace WeylLib.Chiral.Symbols
open CategoryTheory
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] (D : Symbols L)

/-- A fusion presentation. Both the source category and the doubled bulk
will use the same extension to arbitrary multiplicity spaces. -/
structure Fusion [Zero L] : Prop where
  vacuum : ∀ s i, D.N 0 s i = true ↔ s = i
  right_vacuum : ∀ s i, D.N s 0 i = true ↔ s = i
  forward : ∀ a b c d e f, D.F a b c d e f ≠ 0 →
    D.N b c f = true ∧ D.N e c d = true ∧ D.N a f d = true ∧ D.N a b e = true
  backward : ∀ a b c d e f, D.G a b c d e f ≠ 0 →
    D.N b c f = true ∧ D.N e c d = true ∧ D.N a f d = true ∧ D.N a b e = true
  inverses : D.Inverses
  pentagon : D.Pentagon D.F
  triangle : ∀ a b c, D.N a b c = true → D.F a 0 b c a b = 1

variable (X Y Z : Family L) (a b c d : L)

def rightTree (f : L) :
    X a →ₗ[ℂ] Y b →ₗ[ℂ] Z c →ₗ[ℂ] D.pair X (D.pair Y Z) d :=
  LinearMap.mk₂ ℂ (fun x y =>
    (D.node X (D.pair Y Z) a f d x).comp (D.node Y Z b c f y))
    (by intros; ext; simp) (by intros; ext; simp)
    (by intros; ext; simp) (by intros; ext; simp)

def leftTree (e : L) :
    Y b →ₗ[ℂ] Z c →ₗ[ℂ] X a →ₗ[ℂ] D.pair (D.pair X Y) Z d :=
  LinearMap.mk₂ ℂ (fun y z =>
    ((D.node (D.pair X Y) Z e c d).flip z).comp ((D.node X Y a b e).flip y))
    (by intros; ext; simp) (by intros; ext; simp)
    (by intros; ext; simp) (by intros; ext; simp)

def forward (e c d : L) :
    D.pair X Y e →ₗ[ℂ] Z c →ₗ[ℂ] D.pair X (D.pair Y Z) d :=
  D.combine e fun a b => ∑ f, D.F a b c d e f • D.rightTree X Y Z a b c d f

def backward (a f d : L) :
    X a →ₗ[ℂ] D.pair Y Z f →ₗ[ℂ] D.pair (D.pair X Y) Z d :=
  (D.combine f fun b c => ∑ e, D.G a b c d e f • D.leftTree X Y Z a b c d e).flip

def associate : D.pair (D.pair X Y) Z ⟶ D.pair X (D.pair Y Z) :=
  D.liftPair (D.forward X Y Z)

def unassociate : D.pair X (D.pair Y Z) ⟶ D.pair (D.pair X Y) Z :=
  D.liftPair (D.backward X Y Z)

variable [Zero L] (h : D.Fusion)
include h

theorem associate_node (e : L) (x : X a) (y : Y b) (z : Z c) :
    app (D.associate X Y Z) d
      (D.node (D.pair X Y) Z e c d (D.node X Y a b e x y) z) =
    ∑ f, D.F a b c d e f • D.node X (D.pair Y Z) a f d x (D.node Y Z b c f y z) := by
  by_cases ok : D.N a b e = true ∧ D.N e c d = true
  · rw [associate,liftPair_node _ _ _ _ _ ok.2, forward, combine_node _ _ _ _ _ ok.1]
    simp only [LinearMap.sum_apply,LinearMap.smul_apply]
    rfl
  have hz (f : L) : D.F a b c d e f = 0 := by
    by_contra ne
    have hf := h.forward _ _ _ _ _ _ ne
    exact ok ⟨hf.2.2.2,hf.2.1⟩
  rcases not_and_or.mp ok with bad|bad <;>
    simp [hz,node_false _ _ _ _ _ _ (Bool.eq_false_iff.mpr bad)]

theorem unassociate_node (f : L) (x : X a) (y : Y b) (z : Z c) :
    app (D.unassociate X Y Z) d
      (D.node X (D.pair Y Z) a f d x (D.node Y Z b c f y z)) =
    ∑ e, D.G a b c d e f • D.node (D.pair X Y) Z e c d (D.node X Y a b e x y) z := by
  by_cases ok : D.N b c f = true ∧ D.N a f d = true
  · rw [unassociate,liftPair_node _ _ _ _ _ ok.2, backward, LinearMap.flip_apply,
       combine_node _ _ _ _ _ ok.1]
    simp only [LinearMap.sum_apply,LinearMap.smul_apply]
    rfl
  have hz (e : L) : D.G a b c d e f = 0 := by
    by_contra ne
    have hf := h.backward _ _ _ _ _ _ ne
    exact ok ⟨hf.1,hf.2.2.1⟩
  rcases not_and_or.mp ok with bad|bad <;>
    simp [hz,node_false _ _ _ _ _ _ (Bool.eq_false_iff.mpr bad)]

theorem associate_inverse :
    D.associate X Y Z ≫ D.unassociate X Y Z = 𝟙 _ := by
  apply pair_ext
  intro e c d hc u z
  rw [app_comp,app_id]
  induction u using D.induction e with
  | zero => simp
  | add u v hu hv => simp [hu,hv]
  | pure a b he x y =>
    simp only [associate_node _ _ _ _ _ _ _ _ h,map_sum,map_smul,
      unassociate_node _ _ _ _ _ _ _ _ h, Finset.smul_sum, smul_smul]
    rw [Finset.sum_comm]
    simp_rw [← Finset.sum_smul,h.inverses.fg]
    simp [leftPath,he,hc,ite_smul]

theorem inverse_associate :
    D.unassociate X Y Z ≫ D.associate X Y Z = 𝟙 _ := by
  apply pair_ext
  intro a f d ha x u
  rw [app_comp,app_id]
  induction u using D.induction f with
  | zero => simp
  | add u v hu hv => simp [hu,hv]
  | pure b c hf y z =>
    simp only [unassociate_node _ _ _ _ _ _ _ _ h,map_sum,map_smul,
      associate_node _ _ _ _ _ _ _ _ h, Finset.smul_sum,smul_smul]
    rw [Finset.sum_comm]
    simp_rw [← Finset.sum_smul,h.inverses.gf]
    simp [rightPath,hf,ha,ite_smul]

def associator : D.pair (D.pair X Y) Z ≅ D.pair X (D.pair Y Z) where
  hom := D.associate X Y Z
  inv := D.unassociate X Y Z
  hom_inv_id := D.associate_inverse X Y Z h
  inv_hom_id := D.inverse_associate X Y Z h

end
end WeylLib.Chiral.Symbols
