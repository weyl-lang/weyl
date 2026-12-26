import WeylLib.BoundaryObstruction
import WeylLib.ChiralWeight

namespace WeylLib.Chiral.Symbols
open CategoryTheory MonoidalCategory MonObj BraidedCategory Module WeylLib.Topo
noncomputable section

section
universe u v
variable {C : Type u} [F : FusionCategory.{v} C] [BraidedCategory C]
    (A : CondensableAlgebra C)

/-- Multiplication by one nonzero channel is injective on the space of
channels. In particular a self-inverse invertible object occurs at most once. -/
theorem order_two_bound (X : C) (e : X ⊗ X ≅ 𝟙_ C) : finrank ℂ (X ⟶ A.X) ≤ 1 := by
  by_cases emp : finrank ℂ (X ⟶ A.X) = 0
  · omega
  have := Module.nontrivial_of_finrank_pos (R := ℂ) (Nat.pos_of_ne_zero emp)
  obtain ⟨f,hf⟩ := exists_ne (0 : X ⟶ A.X)
  let m : (X ⟶ A.X) →ₗ[ℂ] (X ⊗ X ⟶ A.X) := {
    toFun := fun g => (g ⊗ₘ f) ≫ μ[A.X]
    map_add' := by
      intro g h
      simp [tensorHom_def]
    map_smul' := by
      intro r g
      simp [tensorHom_def] }
  have inj : Function.Injective m := by
    refine (injective_iff_map_eq_zero m).mpr fun g hg => ?_
    by_contra ne
    exact A.channel_product ne hf hg
  have := F.homFinite (X ⊗ X) A.X
  have bound := LinearMap.finrank_le_finrank_of_injective inj
  rwa [(Linear.homCongr ℂ e (Iso.refl _)).finrank_eq,A.connected] at bound

/-- Braided commutativity makes any nonzero self-product invariant
under exchange of the two input copies. -/
theorem symmetric_product (X : C) (present : finrank ℂ (X ⟶ A.X) ≠ 0) :
    ∃ g : X ⊗ X ⟶ A.X, g ≠ 0 ∧ (β_ X X).hom ≫ g = g := by
  have := Module.nontrivial_of_finrank_pos (R := ℂ) (Nat.pos_of_ne_zero present)
  obtain ⟨f,hf⟩ := exists_ne (0 : X ⟶ A.X)
  refine ⟨(f ⊗ₘ f) ≫ μ[A.X], A.channel_product hf hf,?_⟩
  rw [← braiding_naturality_assoc, IsCommMonObj.mul_comm]

end

variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] {P : Symbols L}
  {Q : Crossing L ℂ} (q : P.BraidLaw Q)

include q in
theorem exchange_scalar (a i : L) :
    app (P.cross P.R (point a) (point a)) i = P.R a a i • LinearMap.id := by
  apply LinearMap.ext
  intro u
  induction u using P.induction i with
  | zero => simp
  | add u v hu hv => rw [map_add,map_add,hu,hv]
  | pure j k hn x y =>
    by_cases hj : j = a
    · subst j
      by_cases hk : k = a
      · subst k
        obtain ⟨c,rfl⟩ := scalar_element a x
        obtain ⟨d,rfl⟩ := scalar_element a y
        rw [q.cross_node]
        simp only [map_smul,LinearMap.smul_apply,LinearMap.id_apply,smul_smul]
        rw [mul_comm c d,mul_comm (P.R a a i)]
      · simp [point_zero a k hk y]
    · simp [point_zero a j hj x]

include q in
theorem no_symmetric_product (a : L) (blocked : ∀ i, P.N a a i = true → P.R a a i ≠ 1)
    (V : Family L) (g : P.pair (point a) (point a) ⟶ V)
    (fixed : P.cross P.R (point a) (point a) ≫ g = g) : g = 0 := by
  apply Symbols.ext
  intro i x
  by_cases hn : P.N a a i = true
  · have eqn := congrArg (fun f => app f i x) fixed
    change app (P.cross P.R (point a) (point a) ≫ g) i x = _ at eqn
    rw [app_comp,exchange_scalar q,LinearMap.smul_apply,LinearMap.id_apply,map_smul] at eqn
    by_contra ne
    exact blocked i hn (smul_left_injective ℂ ne (eqn.trans (one_smul ℂ _).symm))
  · have zero : x = 0 := by
      by_contra ne
      have := nontrivial_of_ne x 0 ne
      have hp := (finrank_pos_iff (R := ℂ)).mpr this
      rw [rank_path,ite_eq_right hn] at hp
      exact Nat.lt_irrefl _ hp
    simp [zero]

end
end WeylLib.Chiral.Symbols
