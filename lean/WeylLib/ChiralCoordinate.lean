import WeylLib.ChiralMonoid

/-! Recover the coordinate module from an arbitrary internal module object. -/
namespace WeylLib.Chiral.Symbols.Diag
open CategoryTheory
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] {D : Symbols L}
    {B : Crossing L ℂ} (s : D.BraidLaw B) (q : (D.paired B).BraidLaw (D.opposite B))
    (X : Family (L × L)) (f : (D.paired B).pair (carrier L) X ⟶ X)
    (hu : (D.paired B).tensor (unitMap L) (𝟙 X) ≫ f = (D.paired B).left X)
    (hm : (D.paired B).tensor (𝟙 (carrier L)) f ≫ f =
      (D.paired B).unassociate (carrier L) (carrier L) X ≫
        (D.paired B).tensor (product s) (𝟙 X) ≫ f)

include q hu in
theorem block_unit (i j : L) (x : X (i,j)) : block X f 0 i j i j x = x := by
  let v := (D.paired B).node (one (L × L)) X 0 (i,j) (i,j) (scalar _) x
  have eqn := congrArg (fun g => app g (i,j) v) hu
  dsimp only [v] at eqn
  rw [app_comp,tensor_node,app_id,left_node _ _ q.toFusion] at eqn
  have value_eq : value 0 (scalar (L × L)) = 1 := by simp [value,scalar]
  have unit_eq : app (unitMap L) 0 (scalar _) = basis 0 := by
    change value 0 (scalar (L × L)) • basis 0 = _
    rw [value_eq,one_smul]
  rw [unit_eq,value_eq,one_smul] at eqn
  exact eqn

include q hm in
theorem block_product (a b i j k l m n : L) (x : X (i,j)) :
    block X f a k l m n (block X f b i j k l x) =
      ∑ e, D.coeff a b i j k l m n e • block X f e i j m n x := by
  rw [← flip_lhs,hm,flip_rhs s q]

omit [Zero L] in
theorem block_support (a i j k l : L)
    (bad : D.N a i k = false ∨ D.N a j l = false) : block X f a i j k l = 0 := by
  have hn : (D.paired B).N (a,a) (i,j) (k,l) = false := by
    rcases bad with he | he <;> simp [paired,he]
  apply LinearMap.ext
  intro x
  simp only [block,LinearMap.comp_apply,node_false _ _ _ _ _ _ hn,map_zero,LinearMap.zero_apply]

def coordinates : D.LeftModule where
  V i j := X (i,j)
  act := block X f
  support := block_support X f
  unit := block_unit q X f hu
  product := block_product s q X f hm

theorem recover_action : action B (coordinates s q X f hu hm) = f := by
  apply left_ext
  rintro a ⟨i,j⟩ ⟨k,l⟩ _ y
  exact on_basis B (coordinates s q X f hu hm) a (i,j) (k,l) y

variable {M N : D.LeftModule}

def underlyingMap (g : M ⟶ N) : underlying M ⟶ underlying N :=
  fun p => FGModuleCat.ofHom (g.map p.1 p.2)

theorem intertwines (g : M ⟶ N) :
    action B M ≫ underlyingMap g =
    (D.paired B).tensor (𝟙 (carrier L)) (underlyingMap g) ≫ action B N := by
  apply left_ext
  rintro a ⟨i,j⟩ ⟨k,l⟩ _ y
  rw [app_comp,app_comp,tensor_node,on_basis]
  refine (g.comm a i j k l y).trans ?_
  exact (on_basis B N a (i,j) (k,l) (g.map i j y)).symm

def liftMap (g : underlying M ⟶ underlying N)
    (hg : action B M ≫ g = (D.paired B).tensor (𝟙 (carrier L)) g ≫ action B N) :
    M ⟶ N where
  map i j := app g (i,j)
  comm a i j k l x := by
    have eqn := congrArg (fun u => app u (k,l)
      ((D.paired B).node (carrier L) (underlying M) (a,a) (i,j) (k,l) (basis (a,a)) x)) hg
    rw [app_comp,on_basis,app_comp,tensor_node] at eqn
    exact eqn.trans (on_basis B N a (i,j) (k,l) (app g (i,j) x))

end
end WeylLib.Chiral.Symbols.Diag
