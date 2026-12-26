import WeylLib.ChiralAction

namespace WeylLib.Chiral.Symbols.Diag
open CategoryTheory
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] {D : Symbols L}
    {B : Crossing L ℂ} (s : D.BraidLaw B) (q : (D.paired B).BraidLaw (D.opposite B))

include q in
theorem product_unit :
    (D.paired B).tensor (𝟙 (carrier L)) (unitMap L) ≫ product s =
      (D.paired B).right (carrier L) := by
  apply left_ext
  intro a p c hn y
  by_cases hp : p = 0
  · subst p
    obtain rfl := (q.right_vacuum _ _).mp hn
    rw [app_comp,tensor_node,right_node _ _ q.toFusion]
    change app (product s) (a,a)
      ((D.paired B).node (carrier L) (carrier L) (a,a) (0,0) (a,a) (basis (a,a))
        (value 0 y • basis (0,0))) = _
    rw [map_smul,map_smul,product_diagonal _ _ _ _ ((s.right_vacuum a a).mpr rfl)]
  · simp [other_zero _ hp y]

include q in
theorem product_comm :
    (D.paired B).cross (D.paired B).R (carrier L) (carrier L) ≫ product s =
      product s := by
  apply product_ext
  rintro a b ⟨i,j⟩ hn
  by_cases hij : i = j
  · subst j
    have h₁ : D.N a b i = true := by simpa [paired] using hn
    have h₂ := (s.commute b a i).trans h₁
    rw [app_comp,q.cross_node,map_smul,product_diagonal _ _ _ _ h₂,product_diagonal _ _ _ _ h₁]
    change (D.R a b i * B a b i) • basis (i,i) = _
    rw [s.inverse]
    simp [line,h₁]
  · exact (absent hij _).trans (absent hij _).symm

@[instance_reducible] def monoid :
    letI := (D.paired B).monoidal q.toFusion
    MonObj (carrier L) := by
  letI := (D.paired B).monoidal q.toFusion
  exact ⟨unitMap L,product s,action_unit q (regular s),product_unit s q,
    action_assoc s q (regular s)⟩

def commutative :
    letI := (D.paired B).monoidal q.toFusion
    letI := q.braided
    CommMon (Family (L × L)) := by
  letI := (D.paired B).monoidal q.toFusion
  letI := q.braided
  letI := monoid s q
  letI : IsCommMonObj (carrier L) := ⟨product_comm s q⟩
  exact CommMon.mk (carrier L)

def asModule (M : D.LeftModule) :
    letI := (D.paired B).monoidal q.toFusion
    letI := monoid s q
    CategoryTheory.Mod (Family (L × L)) (carrier L) := by
  letI := (D.paired B).monoidal q.toFusion
  letI := monoid s q
  letI : ModObj (carrier L) (underlying M) := ⟨action B M,action_unit q M,action_assoc s q M⟩
  exact CategoryTheory.Mod.mk (underlying M)

end
end WeylLib.Chiral.Symbols.Diag
