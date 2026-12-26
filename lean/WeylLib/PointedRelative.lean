import WeylLib.PointedRestriction

/-! The balanced tensor of induced right modules. Arbitrary bulk
targets are allowed in the coequalizer universal property. -/
namespace WeylLib.Pointed.Orbit
open CategoryTheory MonoidalCategory Cohomology Cohomology.Graded GroupAlgebra
noncomputable section
variable {A Q : Type} [CommGroup A] [CommGroup Q] {R : Pairing A}
  (D : Orbit R Q) [Fintype D.H] [DecidableEq D.H]

variable (X Y : Graded D.twist)

def projection : D.extension X ⊗ D.extension Y ⟶ D.extension (X ⊗ Y) where
  mat p (j : (X.I × Y.I) × D.H) := if ((p.1.1,p.2.1),D.carry (X.deg p.1.1) (Y.deg p.2.1) * p.1.2 * p.2.2) = j
    then ↑(D.phase p.1.2 (Y.deg p.2.1)) else 0
  preserves p j t := by
    split at t
    · next e => subst j; exact D.degrees _ _ _ _
    · contradiction

theorem actProjection : Acts (D.projection X Y)
    (fun p => ((p.1.1,p.2.1),D.carry (X.deg p.1.1) (Y.deg p.2.1) * p.1.2 * p.2.2))
    (fun p => ↑(D.phase p.1.2 (Y.deg p.2.1))) := fun _ _ => rfl

theorem actTranslate : Acts (D.translateMap X)
    (fun p => (p.1.1,p.1.2*p.2)) (fun _ => 1) := fun _ _ => rfl

def left : carrier D.H ⊗ D.extension X ⟶ D.extension X :=
  (R.swap (carrier D.H) (D.extension X)).hom ≫ D.translateMap X

theorem actLeft : Acts (D.left X)
    (fun p => (p.2.1,p.2.2*p.1)) (fun p => ↑(D.phase p.1 (X.deg p.2.1))) := by
  have t := (R.actSwap _ _).comp (D.actTranslate X)
  intro p j
  unfold left
  erw [t _ _]
  change (if (p.2.1,p.2.2*p.1) = j then
    (R.r p.1.val (D.coordinates.symm (X.deg p.2.1,p.2.2)) : ℂ) * 1 else 0) = _
  rw [D.phase_degree,mul_one]

abbrev balanced {T : Vec A} (f : D.extension X ⊗ D.extension Y ⟶ T) : Prop :=
  D.translateMap X ▷ D.extension Y ≫ f =
    (α_ (D.extension X) (carrier D.H) (D.extension Y)).hom ≫ D.extension X ◁ D.left Y ≫ f

theorem applied {U V T : Vec A} {g : U ⟶ V} {e : U.I → V.I} {c : U.I → ℂ}
      (t : Acts g e c) (m : V ⟶ T) (i : U.I) (j : T.I) :
      (g ≫ m).mat i j = c i * m.mat (e i) j := by
    change (∑ k, g.mat i k * m.mat k j) = _
    simp [t _,ite_mul]

set_option maxHeartbeats 500000 in
theorem balanced_iff {T : Vec A} (f : D.extension X ⊗ D.extension Y ⟶ T) :
    D.balanced X Y f ↔
    ∀ (i : X.I) (j : Y.I) (h k l : D.H) (z : T.I),
      f.mat ((i,h*l),(j,k)) z = ↑(D.phase l (Y.deg j)) * f.mat ((i,h),(j,k*l)) z := by
  have a := (D.actTranslate X).tensor (actId (D.extension Y))
  have b := (actAssoc (D.extension X) (carrier D.H) (D.extension Y)).comp
    ((actId (D.extension X)).tensor (D.actLeft Y))
  unfold balanced
  rw [← Category.assoc]
  have l (i : X.I) (j : Y.I) (h k t : D.H) (z : T.I) :=
    applied a f (((i,h),t),(j,k)) z
  have r (i : X.I) (j : Y.I) (h k t : D.H) (z : T.I) :=
    applied b f (((i,h),t),(j,k)) z
  simp only [one_mul,Topo.DoubleRep.CenterModel.trivial,Units.val_one] at l r
  constructor
  · intro e i j h k t z
    exact (l i j h k t z).symm.trans ((congrArg (fun m : (D.extension X ⊗ carrier D.H) ⊗ D.extension Y ⟶ T => m.mat (((i,h),t),(j,k)) z)
      e).trans (r i j h k t z))
  · intro e
    apply Map.ext
    rintro ⟨⟨⟨i,h⟩,t⟩,j,k⟩ z
    exact (l i j h k t z).trans ((e i j h k t z).trans (r i j h k t z).symm)

theorem projection_balanced : D.balanced X Y (D.projection X Y) := by
  apply (D.balanced_iff _ _ _).mpr
  intro i j h k l z
  have e : D.carry (X.deg i) (Y.deg j) * (h*l) * k =
      D.carry (X.deg i) (Y.deg j) * h * (k*l) := by ac_rfl
  erw [D.actProjection X Y _ _,D.actProjection X Y _ _]
  simp only [e,D.phase_left,Units.val_mul,ite_mul,zero_mul,mul_comm (↑(D.phase l (Y.deg j)):ℂ)]

/-- Splitting as a graded map. It need not be balanced or module-linear. -/
def chooseRepresentative : D.extension (X ⊗ Y) ⟶ D.extension X ⊗ D.extension Y where
  mat p (j : (X.I × D.H) × (Y.I × D.H)) := if ((p.1.1,1),(p.1.2,(D.carry (X.deg p.1.1) (Y.deg p.1.2))⁻¹*p.2)) = j
    then 1 else 0
  preserves p j n := by
    split at n
    · next e =>
        subst j
        have t := D.degrees (X.deg p.1.1) (Y.deg p.1.2) 1
          ((D.carry (X.deg p.1.1) (Y.deg p.1.2))⁻¹*p.2)
        rw [mul_one,mul_inv_cancel_left] at t
        exact t.symm
    · contradiction

theorem actRepresentative : Acts (D.chooseRepresentative X Y)
    (fun p => ((p.1.1,1),(p.1.2,(D.carry (X.deg p.1.1) (Y.deg p.1.2))⁻¹*p.2)))
    (fun _ => 1) := fun _ _ => rfl

theorem projection_split : D.chooseRepresentative X Y ≫ D.projection X Y = 𝟙 _ := by
  apply Map.ext
  rintro ⟨⟨i,j⟩,h⟩ z
  rw [((D.actRepresentative X Y).comp (D.actProjection X Y)) _ _]
  simp [id_entry]

theorem universal (T : Vec A) (f : D.extension X ⊗ D.extension Y ⟶ T)
    (h : D.balanced X Y f) :
    ∃! g : D.extension (X ⊗ Y) ⟶ T, D.projection X Y ≫ g = f := by
  refine ⟨D.chooseRepresentative X Y ≫ f,?_,?_⟩
  · dsimp only
    rw [← Category.assoc]
    apply Map.ext
    rintro ⟨⟨i,a⟩,j,b⟩ z
    have t := (D.actProjection X Y).comp (D.actRepresentative X Y)
    erw [applied t f _ _]
    have e := (D.balanced_iff _ _ _).mp h i j 1 b a z
    rw [one_mul] at e
    simpa [mul_assoc,mul_comm a b] using e.symm
  · intro g e
    rw [← e,← Category.assoc,D.projection_split,Category.id_comp]

end
end WeylLib.Pointed.Orbit
