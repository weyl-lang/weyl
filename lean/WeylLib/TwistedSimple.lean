import WeylLib.TwistedMaschke

namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory CategoryTheory.Limits Graded Twist
noncomputable section
variable {G : Type} [Group G] {ω : Twist G} {X Y : TwistedDouble ω}

variable [Fintype G] [DecidableEq G]

omit [Fintype G] [DecidableEq G] in
theorem positive (h : 𝟙 X ≠ 0) : 0 < Fintype.card X.1.I := by
  apply Fintype.card_pos_iff.mpr
  by_contra hn
  exact h (Center.ext _ _ (Map.ext fun i _ => (hn ⟨i⟩).elim))

def dimension (ω : Twist G) : Topo.Split.Dimension (TwistedDouble ω) where
  inverse := inverse
  size X := Fintype.card X.1.I
  positive _ := positive
  trace := trace
  cyclic := cyclic
  trace_id := trace_id

def orbitMap (X : TwistedDouble ω) (i : X.1.I) : ω.regular ⟶ X.1 where
  mat (p : G × G) j := if p.1 = X.1.deg i then act X p.2 i j else 0
  preserves p j h := by
    change conjugate p.1 p.2 = X.1.deg j
    by_cases he : p.1 = X.1.deg i
    · rw [he]
      exact (shifted X _ _ _ (fun z => h (by simp [he,z]))).symm
    · exact (h (ite_eq_right he)).elim

def orbit (X : TwistedDouble ω) (i : X.1.I) : ω.regularObject ⟶ X where
  f := orbitMap X i
  comm := (commute _ _ _).mpr (by
    intro x
    ext ⟨g,y⟩ j
    change (∑ k, (if g = X.1.deg i then act X y i k else 0) * act X x k j) =
      ∑ r : G × G, (if ((),g,y*x) = ((),r) then ↑(ω.theta g y x) else (0:ℂ)) *
        (if r.1 = X.1.deg i then act X r.2 i j else 0)
    rw [Finset.sum_eq_single_of_mem (g,y*x) (Finset.mem_univ _) (by
      intro r _ hn
      simp [Ne.symm hn])]
    by_cases he : g = X.1.deg i
    · subst g
      simpa only [ite_true, Matrix.mul_apply] using projective X y x i j
    · simp [he])

theorem orbit_ne (X : TwistedDouble ω) (i : X.1.I) : orbit X i ≠ 0 := by
  intro h
  have t := congrArg (fun f : ω.regularObject ⟶ X => f.f.mat (X.1.deg i,1) i) h
  change (if X.1.deg i = X.1.deg i then act X 1 i i else 0) = 0 at t
  simp [act_one] at t

theorem labelsExist (ω : Twist G) : Nonempty (Topo.Split.Labels (TwistedDouble ω)) := by
  apply (dimension ω).labelsExist ω.regularObject
  intro X sx
  obtain ⟨i⟩ := Fintype.card_pos_iff.mp (positive (id_ne_zero X))
  exact ⟨orbit X i,orbit_ne X i⟩

end
end WeylLib.Cohomology.TwistedDouble
