import WeylLib.TwistedBoundaryModules

/-! Classification and tensor products of the graded lines. -/
namespace WeylLib.Cohomology.TwistedDouble.Electric
open CategoryTheory MonoidalCategory Graded Twist Topo Induction
open scoped MonObj
noncomputable section
variable {G : Type} [Group G] {ω : Twist G}

theorem line_simple (ω : Twist G) (g : G) : Simple (line ω g) where
  mono_isIso_iff_nonzero {Y} f _ := by
    constructor
    · intro hf e
      have t := (IsIso.inv_hom_id f).symm.trans
        ((congrArg (inv f ≫ ·) e).trans CategoryTheory.Limits.comp_zero)
      have z := congrArg (fun m : line ω g ⟶ line ω g => m.mat () ()) t
      change (1 : Matrix Unit Unit ℂ) () () = 0 at z
      simp at z
    · intro ne
      obtain ⟨i,hi⟩ : ∃ i, f.mat i () ≠ 0 := by
        by_contra! h
        exact ne (Map.ext (by rintro j ⟨⟩; exact h j))
      let r : line ω g ⟶ Y :=
        { mat := fun _ j => if i=j then (f.mat i ())⁻¹ else 0
          preserves := by
            intro _ j hj
            split at hj
            · next e => exact (f.preserves i () hi).symm.trans (congrArg _ e)
            · contradiction }
      have s : r ≫ f = 𝟙 _ := by
        apply Map.ext
        rintro ⟨⟩ ⟨⟩
        change (∑ j, (if i=j then (f.mat i ())⁻¹ else 0) * f.mat j ()) =
          (1 : Matrix Unit Unit ℂ) () ()
        simp [ite_mul,hi]
      exact ⟨r,(cancel_mono f).mp (by rw [Category.assoc,s,Category.comp_id,Category.id_comp]),s⟩

theorem line_complete (Y : Graded ω) [Simple Y] : ∃ g, Nonempty (Y ≅ line ω g) := by
  obtain ⟨i⟩ : Nonempty Y.I := by
    by_contra hn
    exact id_ne_zero Y (Map.ext (fun j _ => (hn ⟨j⟩).elim))
  let p := pick Y i
  let r : Y ⟶ line ω (Y.deg i) :=
    { mat := fun j _ => if j=i then 1 else 0
      preserves := by
        intro j _ h
        split at h
        · next e => exact congrArg Y.deg e
        · contradiction }
  have s : p ≫ r = 𝟙 _ := by
    apply Map.ext
    rintro ⟨⟩ ⟨⟩
    change (∑ j, (if i=j then (1:ℂ) else 0) * (if j=i then 1 else 0)) =
      (1 : Matrix Unit Unit ℂ) () ()
    simp
  let : Mono p := ⟨fun f g e => by
    simpa only [Category.assoc,s,Category.comp_id] using congrArg (· ≫ r) e⟩
  have ne : p ≠ 0 := by
    intro h
    have q := congrArg (fun m : line ω (Y.deg i) ⟶ Y => m.mat () i) h
    change (if i=i then (1:ℂ) else 0) = 0 at q
    simp at q
  let := (Simple.mono_isIso_iff_nonzero p).mpr ne
  exact ⟨Y.deg i, ⟨(asIso p).symm⟩⟩

def lineProduct (ω : Twist G) (g h : G) : line ω g ⊗ line ω h ≅ line ω (g*h) :=
  permIso (Equiv.prodPUnit Unit) (fun _ => rfl) (fun _ => 1)

theorem line_fusion [DecidableEq G] (ω : Twist G) (g h k : G) :
    Module.finrank ℂ (line ω g ⊗ line ω h ⟶ line ω k) = if g*h=k then 1 else 0 :=
  (Linear.homCongr ℂ (lineProduct ω g h) (Iso.refl (line ω k))).finrank_eq.trans
    (line_dimension ω (g*h) k)

end
end WeylLib.Cohomology.TwistedDouble.Electric
