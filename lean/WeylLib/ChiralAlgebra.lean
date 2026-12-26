import WeylLib.ChiralInput

/-!
In the multiplicity-free skeleton, a diagonal multiplication vertex is
evaluation between a splitting line and its dual. The section goes in the
opposite direction. To check its module equations one must allow *distinct*
output labels u,v, including channels on which the result has to vanish.
-/
namespace WeylLib.Chiral
noncomputable section
namespace Symbols
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] (D : Symbols L)

def line (a b c : L) : ℂ := if D.N a b c then 1 else 0

def leftPath (a b c d e g : L) : ℂ :=
  if e = g ∧ D.N a b e = true ∧ D.N e c d = true then 1 else 0

def rightPath (a b c d f g : L) : ℂ :=
  if f = g ∧ D.N b c f = true ∧ D.N a f d = true then 1 else 0

/-- Both changes of basis, including zero extension off the admissible paths. -/
structure Inverses : Prop where
  fg : ∀ a b c d e g, ∑ f, D.F a b c d e f * D.G a b c d g f = D.leftPath a b c d e g
  gf : ∀ a b c d f g, ∑ e, D.G a b c d e f * D.F a b c d e g = D.rightPath a b c d f g

/-- A section of the diagonal multiplication. Entries parameterize maps from
the line in degree (u,u) to its copies in A ⊗ A. -/
structure Section (split : L → L → L → ℂ) : Prop where
  support : ∀ x y u, D.N x y u = false → split x y u = 0
  retract : ∀ u, ∑ x, ∑ y, split x y u = 1
  left : ∀ x y z w u v, D.N x y u = true → D.N x y v = true →
      D.N z w u = true → D.N z w v = true →
      (∑ t, split t w y * D.G x t w u z y * D.F x t w v z y) =
        if u = v then split z w u else 0
  right : ∀ x y z w u v, D.N x y u = true → D.N x y v = true →
      D.N z w u = true → D.N z w v = true →
      (∑ t, split z t x * D.F z t y u x w * D.G z t y v x w) =
        if u = v then split z w u else 0
end Symbols
end
end WeylLib.Chiral
