import WeylLib.TwistedBoundaryLines

namespace WeylLib.Pointed
open CategoryTheory MonoidalCategory Cohomology Cohomology.Graded
noncomputable section
variable {A : Type} [Group A] (ω : Twist A)

theorem distinct (a b : A) (e : TwistedDouble.line ω a ≅ TwistedDouble.line ω b) : a = b := by
  have h : e.hom.mat () () ≠ 0 := by
    intro z
    have k := congrArg (fun u => Map.mat u () ()) e.hom_inv_id
    change (∑ _ : Unit, e.hom.mat () () * e.inv.mat () ()) = (1:Matrix Unit Unit ℂ) () () at k
    simp [z] at k
  exact e.hom.preserves _ _ h

end
end WeylLib.Pointed
