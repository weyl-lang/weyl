import WeylLib.TwistedMonomial

/-! Stabilizer characters detect the entries of intertwiners. Transitivity
and separation of distinct basis vectors imply irreducibility. -/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Twist Topo
noncomputable section
variable {G : Type} [Group G] {ω : Twist G}

namespace Monomial
variable {A B : Monomial ω}

theorem equivariant (f : A.obj ⟶ B.obj) (i : A.V.I) (j : B.V.I) (x : G) :
    f.f.mat i j * (B.c j x : ℂ) = (A.c i x : ℂ) * f.f.mat (A.move i x) (B.move j x) := by
  have e := congrFun₂ ((commute _ _ _).mp f.comm x) i (B.move j x)
  change (∑ k : B.V.I, f.f.mat i k * act B.obj x k (B.move j x)) =
    ∑ k : A.V.I, act A.obj x i k * f.f.mat k (B.move j x) at e
  erw [Fintype.sum_eq_single j, Fintype.sum_eq_single (A.move i x)] at e
  · erw [act_eq, act_eq, ite_eq_left rfl,ite_eq_left rfl] at e
    exact e
  · intro k ne
    erw [act_eq,ite_eq_right (Ne.symm ne),zero_mul]
  · intro k ne
    erw [act_eq,ite_eq_right (show B.move k x ≠ B.move j x from fun he => ne ((B.permute x).injective he)),mul_zero]

def Separated (A B : Monomial ω) (i : A.V.I) (j : B.V.I) : Prop :=
  A.V.deg i = B.V.deg j →
    ∃ x, A.move i x = i ∧ B.move j x = j ∧ A.c i x ≠ B.c j x

theorem zero_entry (f : A.obj ⟶ B.obj) (i : A.V.I) (j : B.V.I)
    (h : A.Separated B i j) : f.f.mat i j = 0 := by
  by_contra ne
  obtain ⟨x,hx,hy,hn⟩ := h (f.f.preserves _ _ ne)
  have e := equivariant f i j x
  rw [hx,hy,mul_comm] at e
  exact hn (Units.ext (mul_right_cancel₀ ne e.symm))

theorem scalar (f : A.obj ⟶ A.obj) (i : A.V.I)
    (orbit : ∀ j, ∃ x, A.move i x = j)
    (sep : ∀ j k, j ≠ k → A.Separated A j k) :
    f = f.f.mat i i • 𝟙 A.obj := by
  apply Center.ext
  apply Map.ext
  intro (j : A.V.I) (k : A.V.I)
  change f.f.mat j k = f.f.mat i i * (1:Matrix A.V.I A.V.I ℂ) j k
  erw [Matrix.one_apply]
  by_cases e : j=k
  · subst k
    obtain ⟨x,hx⟩ := orbit j
    have h := equivariant f i i x
    rw [hx,mul_comm] at h
    rw [ite_eq_left rfl,mul_one]
    exact mul_left_cancel₀ (A.c i x).ne_zero h.symm
  · rw [ite_eq_right e,mul_zero]
    exact zero_entry f j k (sep j k e)

variable [Fintype G] [DecidableEq G]

theorem simple (i : A.V.I) (orbit : ∀ j, ∃ x, A.move i x = j)
    (sep : ∀ j k, j ≠ k → A.Separated A j k) : Simple A.obj where
  mono_isIso_iff_nonzero {Y} f _ := by
    constructor
    · intro hf z
      have h := (IsIso.inv_hom_id f).symm.trans
        ((congrArg (inv f ≫ ·) z).trans CategoryTheory.Limits.comp_zero)
      have t := congrArg (fun m : A.obj ⟶ A.obj => m.f.mat i i) h
      change (1:Matrix A.V.I A.V.I ℂ) i i = 0 at t
      simp at t
    · intro ne
      obtain ⟨s,hs⟩ := FusionCategory.mono_retraction f
      have e := scalar (s ≫ f) i orbit sep
      have h := congrArg (f ≫ ·) e
      rw [← Category.assoc,hs,Category.id_comp,Linear.comp_smul,Category.comp_id] at h
      have one := smul_left_injective ℂ ne (h.symm.trans (one_smul ℂ f).symm)
      rw [one,one_smul] at e
      exact ⟨s,hs,e⟩

omit [Fintype G] [DecidableEq G] in
theorem distinct [Simple A.obj] (sep : ∀ i j, A.Separated B i j) (e : A.obj ≅ B.obj) : False := by
  have h : e.hom = 0 := Center.ext _ _ (Map.ext fun i j => zero_entry _ _ _ (sep i j))
  exact id_ne_zero A.obj (by rw [← e.hom_inv_id,h,CategoryTheory.Limits.zero_comp])

end Monomial

variable [Fintype G] [DecidableEq G]

theorem complete_of_dimension {I : Type} [Fintype I] (X : I → TwistedDouble ω)
    (simple : ∀ i, Simple (X i)) (distinct : ∀ i j, (X i ≅ X j) → i = j)
    (size : ∑ i, (Fintype.card (X i).1.I)^2 = Fintype.card G ^ 2) :
    ∀ Y : TwistedDouble ω, Simple Y → ∃ i, Nonempty (Y ≅ X i) := by
  let F := modular (ω:=ω)
  choose f hf using fun i => @simple_label G _ ω _ _ (X i) (simple i)
  have inj : Function.Injective f := by
    intro i j eq
    exact distinct i j ((hf i).some ≪≫ eqToIso (congrArg _ eq) ≪≫ (hf j).some.symm)
  let d := fun j => F.fpdim (F.representative j)^2
  have eq : ∑ j ∈ Finset.univ.image f, d j = ∑ j, d j := by
    rw [Finset.sum_image inj.injOn]
    change ∑ i, F.fpdim (F.representative (f i))^2 =
      ∑ j, F.fpdim (F.representative j)^2
    rw [global_dimension]
    simp_rw [← F.dim_iso (hf _).some]
    change ∑ i, (Fintype.card (X i).1.I:ℝ)^2 = _
    exact_mod_cast size
  intro Y _
  obtain ⟨i,⟨e⟩⟩ := simple_label Y
  have mem : i ∈ Finset.univ.image f := by
    by_contra hn
    refine ne_of_lt (Finset.sum_lt_sum_of_subset (Finset.subset_univ _)
      (Finset.mem_univ i) hn ?_ (fun j _ _ => sq_nonneg _)) eq
    let := F.simple i
    have h := positive (id_ne_zero (F.representative i))
    change 0 < (Fintype.card (F.representative i).1.I:ℝ)^2
    positivity
  obtain ⟨j,_,rfl⟩ := Finset.mem_image.mp mem
  exact ⟨j,⟨e ≪≫ (hf j).some.symm⟩⟩

end
end WeylLib.Cohomology.TwistedDouble
