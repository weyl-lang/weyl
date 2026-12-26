import WeylLib.TwistedBoundaryTrace
import WeylLib.TwistedBoundaryEquivalence
import WeylLib.TwistedBoundaryBranching

/-!
The electric boundary certificate identifies A-modules with Vec_G^ω.
The tensor product is specified by its universal arrow in the bulk.
The group grading labels the boundary lines and the original bulk
objects determine every entry of the branching matrix.
-/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Topo Electric Induction
open WeylLib.Topo.DoubleRep.Scalar RibbonCheck
noncomputable section
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {ω : Twist G} {I : Type}

structure Electric.Model (ω : Twist G) : Prop where
  modules : Nonempty (Graded ω ≌ (algebra ω).Modules)
  equiv : (induce ω).IsEquivalence
  linear : (induce ω).Linear ℂ
  simple : ∀ g, Simple (line ω g)
  complete : ∀ Y : Graded ω, Simple Y → ∃ g, Nonempty (Y ≅ line ω g)
  simpleModule : ∀ g, Simple (induced (line ω g))
  completeModule : ∀ M : Modules ω, Simple M → ∃ g, Nonempty (M ≅ induced (line ω g))
  distinctModule : ∀ g h, (induced (line ω g) ≅ induced (line ω h)) → g = h
  tensor : ∀ V W : Graded ω,
    ∃ e : (algebra ω).relative (induced V) (induced W) ≅ obj (V ⊗ W),
      (algebra ω).quotient (induced V) (induced W) ≫ e.hom = q V W
  action_compat : ∀ V W : Graded ω, action V ▷ obj W ≫ q V W =
    (α_ (bulk ω) (obj V) (obj W)).hom ≫ bulk ω ◁ q V W ≫ action (V ⊗ W)
  natural : ∀ {U V T W : Graded ω} (f : U ⟶ V) (g : T ⟶ W),
    ((Electric.map f).hom ⊗ₘ (Electric.map g).hom) ≫ q V W =
      q U T ≫ (Electric.map (f ⊗ₘ g)).hom
  assoc : ∀ U V W : Graded ω,
    q U V ▷ obj W ≫ q (U ⊗ V) W ≫ (Electric.map (α_ U V W).hom).hom =
      (α_ (obj U) (obj V) (obj W)).hom ≫ obj U ◁ q V W ≫ q U (V ⊗ W)
  left : ∀ V : Graded ω, q (𝟙_ (Graded ω)) V ≫ (Electric.map (λ_ V).hom).hom = action V
  right : ∀ V : Graded ω, q V (𝟙_ (Graded ω)) ≫ (Electric.map (ρ_ V).hom).hom =
    (algebra ω).rightAction (induced V)

theorem Electric.model (ω : Twist G) : Model ω where
  modules := ⟨Electric.equivalence ω⟩
  equiv := inferInstance
  linear := inferInstance
  simple := line_simple ω
  complete Y _s := line_complete Y
  simpleModule g := (simple_obj_iff (induce ω) _).mpr (line_simple ω g)
  completeModule M s := by
    obtain ⟨V,⟨e⟩⟩ := essential M
    have : Simple V := (simple_obj_iff (induce ω) V).mp ((Simple.iff_of_iso e).mpr s)
    obtain ⟨g,⟨i⟩⟩ := line_complete V
    exact ⟨g,⟨e.symm ≪≫ (induce ω).mapIso i⟩⟩
  distinctModule g h e := by
    let i : line ω g ≅ line ω h := (induce ω).preimageIso e
    apply i.hom.preserves () ()
    intro z
    have q := congrArg (fun f : line ω g ⟶ line ω g => f.mat () ()) i.hom_inv_id
    change (∑ _ : Unit, i.hom.mat () () * i.inv.mat () ()) = (1:Matrix Unit Unit ℂ) () () at q
    simp [z] at q
  tensor := relative
  action_compat := module_action
  natural := Electric.natural
  assoc := associativity
  left := left_unit
  right := right_unit

structure Electric.Boundary (X : I → TwistedDouble ω)
    (branch : I → G → ℕ) (fusion : G → G → G → ℕ) : Prop where
  model : Model ω
  branching : ∀ i g, Module.finrank ℂ (Electric.free (X i) ⟶ induced (line ω g)) = branch i g
  product : ∀ g h k, Module.finrank ℂ (line ω g ⊗ line ω h ⟶ line ω k) = fusion g h k

theorem PointedData.Valid.boundary {n : ℕ} {z : ℂˣ} {phi : Value}
    {D : PointedData G I} (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n)
    (branch : I → G → ℕ) (fusion : G → G → G → ℕ)
    (hb : ∀ i g, (if D.flux i=g then 1 else 0) = branch i g)
    (hf : ∀ g k l, (if g*k=l then 1 else 0) = fusion g k l) :
    Electric.Boundary (h.X ζ) branch fusion where
  model := model _
  branching i g := (Electric.branching (h.charge ζ i) g).trans (hb i g)
  product g k l := (line_fusion _ g k l).trans (hf g k l)

end
end WeylLib.Cohomology.TwistedDouble
