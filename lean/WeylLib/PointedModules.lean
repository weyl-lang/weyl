import WeylLib.PointedOrbit
import WeylLib.PointedSimple

namespace WeylLib.Pointed.Orbit
open CategoryTheory MonoidalCategory Cohomology Cohomology.Graded
noncomputable section
variable {A Q : Type} [CommGroup A] [CommGroup Q] {R : Pairing A} (D : Orbit R Q)

/-- The free right module generated in degree a has one line at each
translate of a. Right multiplication identifies those lines. -/
abbrev free (a : A) : D.RightModule :=
  D.induce.obj (TwistedDouble.line D.twist (D.π a))

theorem free_degree (a : A) (h : D.H) :
    D.coordinates.symm (D.π a,D.component a * h) = a * h.val :=
  (D.translate _ _ _).trans (congrArg (· * h.val) (D.coordinates.symm_apply_apply a))

theorem simple_free (a : A) : Simple (D.free a) := by
  let := TwistedDouble.Electric.line_simple D.twist (D.π a)
  exact simple_obj D.equivalence.functor _

theorem all_simples (M : D.RightModule) [Simple M] : ∃ a, Nonempty (M ≅ D.free a) := by
  have : Simple (D.atOne.obj M) := simple_obj D.equivalence.inverse M
  obtain ⟨x,⟨i⟩⟩ := TwistedDouble.Electric.line_complete (D.atOne.obj M)
  refine ⟨D.s x,?_⟩
  unfold free
  rw [D.section_eq]
  exact ⟨(D.trivialization M).symm ≪≫ D.induce.mapIso i⟩

theorem free_iso (a b : A) : Nonempty (D.free a ≅ D.free b) ↔ D.π a = D.π b := by
  constructor
  · rintro ⟨e⟩
    exact distinct D.twist _ _ (D.atOne.mapIso e)
  · intro h
    unfold free
    rw [h]
    exact ⟨Iso.refl _⟩

def fusion (a b : A) : D.free a ⊗ D.free b ≅ D.free (a*b) :=
  letI := D.monoidal
  Functor.Monoidal.μIso D.induce _ _ ≪≫ D.induce.mapIso
    (permIso (Equiv.prodPUnit Unit) (fun _ => (map_mul D.π a b).symm) (fun _ => 1))

/- A balanced map to T is recorded after transporting inputs and output
to the section. The inverse changes basis by the actual right actions
of the three modules, which need not be permutation matrices. -/
abbrev Pair (M N T : D.RightModule) :=
  D.atOne.obj M ⊗ D.atOne.obj N ⟶ D.atOne.obj T

def normalize (M N T : D.RightModule) (h k : D.H) :
    (M.obj ⟨h⟩ ⊗ N.obj ⟨k⟩ ⟶ D.atOne.obj T) ≃ D.Pair M N T :=
  Iso.homCongr (((D.trivialization M).app ⟨h⟩).symm ⊗ᵢ
    ((D.trivialization N).app ⟨k⟩).symm) (Iso.refl _)

/-- In these coordinates the output is in degree s(xy)·carry(x,y)·h·k.
The right action on the output cancels the action on the second input.
Moving l from the first input to the second uses the braiding with the
latter, whose coefficient is `phase l y` by `phase_degree`. -/
@[ext] structure Balanced (M N T : D.RightModule) where
  app : D.H → D.H → D.Pair M N T
  equivariant : ∀ h k l, app h (k*l) = app h k
  balance : ∀ h k l (i : (D.atOne.obj M).I) (j : (D.atOne.obj N).I) z,
    (app (h*l) k).mat (i,j) z =
      ↑(D.phase l ((D.atOne.obj N).deg j)) * (app h (k*l)).mat (i,j) z

variable {D} {M N T : D.RightModule}

def expand (f : D.Pair M N T) : D.Balanced M N T where
  app h _ := {
    mat := fun i z => ↑(D.phase h ((D.atOne.obj N).deg i.2)) * f.mat i z
    preserves := fun i z e => f.preserves _ _ (right_ne_zero_of_mul e) }
  equivariant _ _ _ := rfl
  balance h k l i j z := by
    dsimp only
    rw [D.phase_left,Units.val_mul]
    ring

/-- The relative tensor product represents all balanced intertwiners. -/
def balancedTensor (M N T : D.RightModule) : (M ⊗ N ⟶ T) ≃ D.Balanced M N T :=
  (D.equivalence.fullyFaithfulInverse.homEquiv (X := M ⊗ N) (Y := T)).trans
  { toFun := fun f => expand (D := D) (M := M) (N := N) (T := T) f
    invFun := fun B => B.app 1 1
    left_inv := by
      intro f
      apply Map.ext
      rintro ⟨i,j⟩ z
      change (↑(D.phase 1 ((D.atOne.obj N).deg j)) : ℂ) * f.mat (i,j) z = _
      rw [D.one_phase,Units.val_one,one_mul]
    right_inv := by
      intro B
      suffices h : (expand (B.app 1 1)).app = B.app by
        exact Balanced.ext h
      funext h k
      apply Map.ext
      rintro ⟨i,j⟩ z
      have e := B.balance 1 k h i j z
      rw [one_mul, ← one_mul (k*h), B.equivariant] at e
      exact e.symm }

end
end WeylLib.Pointed.Orbit
