import WeylLib.ChiralPair
import Mathlib.CategoryTheory.Monoidal.Rigid.Basic

/-!
In a self-dual skeleton every finite object can serve as its own dual,
by pairing its multiplicity spaces against themselves in dual bases.
The scalar normalization of evaluation is part of the input.
-/
namespace WeylLib.Chiral.Symbols
open CategoryTheory Module
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L]
    (D : Symbols L) (X : Family L)

structure Duality : Prop extends D.Fusion where
  dual : ∀ i j, D.N i j 0 = true ↔ i = j
  snake : ∀ i, D.F i i i i 0 0 * D.cap i = 1 ∧ D.G i i i i 0 0 * D.cap i = 1

abbrev Index (a : L) := Fin (finrank ℂ (X a))
abbrev vectors (a : L) : Basis (Index X a) ℂ (X a) := finBasis ℂ (X a)

def bilinear (a b : L) : X a →ₗ[ℂ] X b →ₗ[ℂ] ℂ :=
  ∑ i : Index X a, ((vectors X a).coord i).smulRight
    (((vectors X a).coord i).comp (move X b a))

omit [Zero L] [Fintype L] in
theorem bilinear_left (a : L) (i : Index X a) (x : X a) :
    bilinear X a a (vectors X a i) x = (vectors X a).repr x i := by
  simp [bilinear,move,LinearMap.sum_apply,Basis.coord_apply,Finsupp.single_apply]

omit [Zero L] [Fintype L] in
theorem bilinear_right (a : L) (i : Index X a) (x : X a) :
    bilinear X a a x (vectors X a i) = (vectors X a).repr x i := by
  simp [bilinear,move,LinearMap.sum_apply,Basis.coord_apply,Finsupp.single_apply,mul_ite]

def ev : D.pair X X ⟶ one L :=
  D.liftPair fun a b c => LinearMap.mk₂ ℂ (fun x y =>
    (D.cap a * bilinear X a b x y) • (fun _ => 1 : one L c))
    (by intros; simp [mul_add,add_smul])
    (by intros; simp [smul_smul,mul_left_comm])
    (by intros; simp [mul_add,add_smul])
    (by intros; simp [smul_smul,mul_left_comm])

def coev : one L ⟶ D.pair X X :=
  fun c => FGModuleCat.ofHom ((value c).smulRight
    (∑ a, ∑ i : Index X a, D.node X X a a c (vectors X a i) (vectors X a i)))

theorem coev_apply (x : one L 0) :
    app (D.coev X) 0 x =
      value 0 x • (∑ a, ∑ i : Index X a, D.node X X a a 0 (vectors X a i) (vectors X a i)) := rfl

variable {D} (h : D.Duality)

include h in
theorem ev_apply (a b c : L) (x : X a) (y : X b) :
    app (D.ev X) c (D.node X X a b c x y) =
      if a = b ∧ c = 0 then (D.cap a * bilinear X a b x y) • (fun _ => 1 : one L c)
      else 0 := by
  by_cases hc : c = 0
  · subst c
    by_cases hb : a = b
    · rw [ev,liftPair_node _ _ _ _ _ ((h.dual a b).mpr hb),ite_eq_left ⟨hb,rfl⟩]
      rfl
    · have hn := Bool.eq_false_iff.mpr (mt (h.dual a b).mp hb)
      simp [node_false _ _ _ _ _ _ hn,hb]
  · simp [hc,other_zero c hc]

include h in
theorem right_snake :
    D.tensor (𝟙 X) (D.coev X) ≫ D.unassociate X X X ≫ D.tensor (D.ev X) (𝟙 X) =
      D.right X ≫ D.leftInv X := by
  apply pair_ext
  intro a b c hn x y
  by_cases hb : b = 0
  · subst b
    obtain rfl := (h.right_vacuum a c).mp hn
    rw [app_comp,tensor_node,coev_apply D X y]
    simp only [app_comp,tensor_node,app_id,right_node D X h.toFusion,
      map_smul,map_sum,unassociate_node D _ _ _ _ _ _ _ h.toFusion]
    congr 1
    rw [Finset.sum_eq_single_of_mem a (Finset.mem_univ _) (by
      intro b _ hb
      simp [ev_apply X h,Ne.symm hb])]
    trans (∑ i, (vectors X a).repr x i • D.node (one L) X 0 a a (scalar L) (vectors X a i))
    · apply Finset.sum_congr rfl
      intro i _
      rw [Finset.sum_eq_single_of_mem 0 (Finset.mem_univ _) (by
        intro e _ he
        simp [ev_apply X h,he])]
      rw [ev_apply X h]
      simp only [and_self,ite_true,bilinear_right,map_smul,LinearMap.smul_apply,
        smul_smul,← mul_assoc,(h.snake a).2,one_mul]
      rfl
    · simp_rw [← map_smul, ← map_sum, Basis.sum_repr]
      rfl
  · simp [other_zero b hb y]

include h in
theorem left_snake :
    D.tensor (D.coev X) (𝟙 X) ≫ D.associate X X X ≫ D.tensor (𝟙 X) (D.ev X) =
      D.left X ≫ D.rightInv X := by
  apply pair_ext
  intro b a c hn y x
  by_cases hb : b = 0
  · subst b
    obtain rfl := (h.vacuum a c).mp hn
    rw [app_comp,tensor_node,coev_apply D X y]
    simp only [app_comp,tensor_node,app_id,left_node D X h.toFusion,
      map_smul,map_sum,LinearMap.smul_apply,LinearMap.sum_apply,associate_node D _ _ _ _ _ _ _ h.toFusion]
    congr 1
    rw [Finset.sum_eq_single_of_mem a (Finset.mem_univ _) (by
      intro b _ hb
      simp [ev_apply X h,hb])]
    trans (∑ i, (vectors X a).repr x i •
       (D.node X (one L) a 0 a).flip (scalar L) (vectors X a i))
    · apply Finset.sum_congr rfl
      intro i _
      rw [Finset.sum_eq_single_of_mem 0 (Finset.mem_univ _) (by
        intro e _ he
        simp [ev_apply X h,he])]
      rw [ev_apply X h]
      simp only [and_self,ite_true,bilinear_left,map_smul,
        smul_smul,← mul_assoc,(h.snake a).1,one_mul]
      rfl
    · simp_rw [← map_smul, ← map_sum, Basis.sum_repr]
      rfl
  · simp [other_zero b hb y]

@[instance_reducible] def Duality.exactPairing :
    letI := D.monoidal h.toFusion
    ExactPairing X X := by
  letI := D.monoidal h.toFusion
  exact ⟨D.coev X,D.ev X,right_snake X h,left_snake X h⟩

@[instance_reducible] def Duality.rigid :
    letI := D.monoidal h.toFusion
    RigidCategory (Family L) := by
  letI := D.monoidal h.toFusion
  exact { rightDual := fun V => { rightDual := V, exact := h.exactPairing V }
          leftDual := fun V => { leftDual := V, exact := h.exactPairing V } }

end
end WeylLib.Chiral.Symbols
