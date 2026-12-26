import WeylLib.ChiralRegular
import Mathlib.CategoryTheory.Monoidal.CommMon_
import Mathlib.CategoryTheory.Monoidal.Mod

namespace WeylLib.Chiral.Symbols.Diag
open CategoryTheory
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] {D : Symbols L}
    (B : Crossing L ℂ)

abbrev underlying (M : D.LeftModule) : Family (L × L) := fun p => M.V p.1 p.2

def action (M : D.LeftModule) :
    (D.paired B).pair (carrier L) (underlying M) ⟶ underlying M :=
  (D.paired B).liftPair fun a p q =>
    (pick a).smulRight (M.act a.1 p.1 p.2 q.1 q.2)

theorem action_node (M : D.LeftModule) (a : L) (p q : L × L)
    (x : carrier L (a,a)) (y : underlying M p) :
    app (action B M) q ((D.paired B).node (carrier L) (underlying M) (a,a) p q x y) =
      pick (a,a) x • M.act a p.1 p.2 q.1 q.2 y := by
  cases hn : (D.paired B).N (a,a) p q
  · rw [node_false _ _ _ _ _ _ hn]
    have hab : D.N a p.1 q.1 = false ∨ D.N a p.2 q.2 = false := by
      simp [paired] at hn
      cases ha : D.N a p.1 q.1
      · exact .inl rfl
      · exact .inr (hn ha)
    rw [M.support _ _ _ _ _ hab]
    simp
  · rw [action,liftPair_node _ _ _ _ _ hn]
    rfl

theorem on_basis (M : D.LeftModule) (a : L) (p q : L × L) (y : underlying M p) :
    app (action B M) q ((D.paired B).node (carrier L) (underlying M)
      (a,a) p q (basis (a,a)) y) = M.act a p.1 p.2 q.1 q.2 y := by
  rw [action_node,pick_basis,one_smul]

def unitMap (L : Type) [DecidableEq L] [Zero L] : one (L × L) ⟶ carrier L :=
  fun p => FGModuleCat.ofHom ((value p).smulRight (basis p))

variable {B} (s : D.BraidLaw B) (q : (D.paired B).BraidLaw (D.opposite B))


def product : (D.paired B).pair (carrier L) (carrier L) ⟶ carrier L :=
  action B (regular s)

theorem product_node (a b : L) (p : L × L) :
    app (product s) p ((D.paired B).node (carrier L) (carrier L)
      (a,a) (b,b) p (basis (a,a)) (basis (b,b))) =
        regularMap D a b b p.1 p.2 (basis (b,b)) :=
  on_basis B (regular s) a (b,b) p _

theorem product_diagonal (a b c : L) (hn : D.N a b c = true) :
    app (product s) (c,c) ((D.paired B).node (carrier L) (carrier L)
      (a,a) (b,b) (c,c) (basis (a,a)) (basis (b,b))) = basis (c,c) := by
  rw [product_node,regular_channel _ _ _ _ hn,pick_basis,one_smul]

include q in
theorem action_unit (M : D.LeftModule) :
    (D.paired B).tensor (unitMap L) (𝟙 (underlying M)) ≫ action B M = (D.paired B).left (underlying M) := by
  apply pair_ext
  intro a b c hn x y
  by_cases ha : a = 0
  · subst a
    obtain rfl := (q.vacuum _ _).mp hn
    rw [app_comp,tensor_node,app_id,left_node _ _ q.toFusion]
    change app _ b ((D.paired B).node _ _ ((0 : L),0) b b
      (value 0 x • basis ((0 : L),0)) y) = _
    rw [map_smul,LinearMap.smul_apply,map_smul,on_basis,M.unit]
  · simp [other_zero _ ha x]

omit [Zero L] in
theorem left_ext {P : Symbols (L × L)} {X Y : Family (L × L)}
    {f g : P.pair (carrier L) X ⟶ Y}
    (h : ∀ a p q, P.N (a,a) p q = true → ∀ y,
      app f q (P.node _ _ (a,a) p q (basis (a,a)) y) =
      app g q (P.node _ _ (a,a) p q (basis (a,a)) y)) : f = g := by
  apply pair_ext
  rintro ⟨a,b⟩ p q hn x y
  by_cases ha : a = b
  · subst b
    rw [← generate (a,a) x,map_smul,LinearMap.smul_apply,map_smul,map_smul,h _ _ _ hn]
  · simp [absent ha x]

omit [Zero L] in
theorem product_ext {P : Symbols (L × L)} {Y : Family (L × L)}
    {f g : P.pair (carrier L) (carrier L) ⟶ Y}
    (h : ∀ a b q, P.N (a,a) (b,b) q = true →
      app f q (P.node _ _ (a,a) (b,b) q (basis (a,a)) (basis (b,b))) =
      app g q (P.node _ _ (a,a) (b,b) q (basis (a,a)) (basis (b,b)))) : f = g := by
  apply left_ext
  rintro a ⟨b,c⟩ q hn y
  by_cases hb : b = c
  · subst c
    rw [← generate (b,b) y,map_smul,map_smul,map_smul,h _ _ _ hn]
  · simp [absent hb y]

variable (X : Family (L × L))

include q in
/-- Applying the diagonal evaluation after changing the parenthesization
contracts the two summation indices to one. -/
theorem collapse (a b i j k l m n : L) (x : X (i,j)) :
    app ((D.paired B).tensor (product s) (𝟙 X)) (m,n)
      (app ((D.paired B).unassociate (carrier L) (carrier L) X) (m,n)
        ((D.paired B).node (carrier L) ((D.paired B).pair (carrier L) X)
          (a,a) (k,l) (m,n) (basis (a,a))
          ((D.paired B).node (carrier L) X (b,b) (i,j) (k,l) (basis (b,b)) x))) =
    ∑ e, D.coeff a b i j k l m n e •
      (D.paired B).node (carrier L) X (e,e) (i,j) (m,n) (basis (e,e)) x := by
  rw [unassociate_node _ _ _ _ _ _ _ _ q.toFusion,Fintype.sum_prod_type,map_sum]
  apply Finset.sum_congr rfl
  intro e _
  rw [map_sum,Finset.sum_eq_single_of_mem e (Finset.mem_univ _) (by
    intro f _ hfe
    rw [map_smul,tensor_node]
    have hz := absent (Ne.symm hfe) (app (product s) (e,f)
      ((D.paired B).node _ _ (a,a) (b,b) (e,f) (basis (a,a)) (basis (b,b))))
    rw [hz]
    simp)]
  cases hab : D.N a b e
  · have zero : D.G a b i m e k = 0 := by
      by_contra ne
      exact Bool.false_ne_true (hab.symm.trans (s.backward _ _ _ _ _ _ ne).2.2.2)
    have hg : (D.paired B).G (a,a) (b,b) (i,j) (m,n) (e,e) (k,l) = 0 := by
      simp [paired,zero]
    rw [hg]
    simp [coeff,zero]
  · rw [map_smul,tensor_node,product_diagonal s a b e hab]
    rfl

def block (f : (D.paired B).pair (carrier L) X ⟶ X) (a i j k l : L) :
    X (i,j) →ₗ[ℂ] X (k,l) :=
  (app f (k,l)).comp
    ((D.paired B).node (carrier L) X (a,a) (i,j) (k,l) (basis (a,a)))

include q in
theorem flip_rhs (f : (D.paired B).pair (carrier L) X ⟶ X)
    (a b i j k l m n : L) (x : X (i,j)) :
    app ((D.paired B).unassociate (carrier L) (carrier L) X ≫
      (D.paired B).tensor (product s) (𝟙 X) ≫ f) (m,n)
      ((D.paired B).node (carrier L) ((D.paired B).pair (carrier L) X)
        (a,a) (k,l) (m,n) (basis (a,a))
        ((D.paired B).node (carrier L) X (b,b) (i,j) (k,l) (basis (b,b)) x)) =
    ∑ e, D.coeff a b i j k l m n e • block X f e i j m n x := by
  rw [app_comp,app_comp,collapse s q,map_sum]
  exact Finset.sum_congr rfl fun e _ => map_smul _ _ _

omit [Zero L] in
theorem flip_lhs (f : (D.paired B).pair (carrier L) X ⟶ X)
    (a b i j k l m n : L) (x : X (i,j)) :
    app ((D.paired B).tensor (𝟙 (carrier L)) f ≫ f) (m,n)
      ((D.paired B).node (carrier L) ((D.paired B).pair (carrier L) X)
        (a,a) (k,l) (m,n) (basis (a,a))
        ((D.paired B).node (carrier L) X (b,b) (i,j) (k,l) (basis (b,b)) x)) =
    block X f a k l m n (block X f b i j k l x) := by
  rw [app_comp,tensor_node]
  rfl

theorem block_action (M : D.LeftModule) (a i j k l : L) (x : M.V i j) :
    block (underlying M) (action B M) a i j k l x = M.act a i j k l x :=
  on_basis B M a (i,j) (k,l) x

include q in
theorem action_flip (M : D.LeftModule) :
    (D.paired B).tensor (𝟙 (carrier L)) (action B M) ≫ action B M =
      (D.paired B).unassociate (carrier L) (carrier L) (underlying M) ≫
        (D.paired B).tensor (product s) (𝟙 (underlying M)) ≫ action B M := by
  apply left_ext
  rintro a ⟨k,l⟩ ⟨m,n⟩ hn u
  induction u using (D.paired B).induction (k,l) with
  | zero => simp
  | add u v hu hv => simp [hu,hv]
  | pure b p hp y z =>
    rcases b with ⟨b,t⟩
    rcases p with ⟨i,j⟩
    by_cases hb : b = t
    · subst t
      rw [← generate (b,b) y,map_smul,LinearMap.smul_apply,map_smul,map_smul,map_smul]
      congr 1
      rw [flip_lhs,flip_rhs s q]
      simp only [block_action,M.product]
    · simp [absent hb y]

include q in
theorem action_assoc (M : D.LeftModule) :
    (D.paired B).tensor (product s) (𝟙 (underlying M)) ≫ action B M =
    (D.paired B).associate (carrier L) (carrier L) (underlying M) ≫
      (D.paired B).tensor (𝟙 (carrier L)) (action B M) ≫ action B M := by
  rw [action_flip s q,← Category.assoc,associate_inverse _ _ _ _ q.toFusion,Category.id_comp]

end
end WeylLib.Chiral.Symbols.Diag
