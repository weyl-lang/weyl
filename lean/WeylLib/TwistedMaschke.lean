import WeylLib.Split
import WeylLib.TwistedAction

namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Twist
noncomputable section
variable {G : Type} [Group G] {ω : Twist G} {X Y Z : TwistedDouble ω}

theorem undo_shift (X : TwistedDouble ω) (x : G) (i j : X.1.I) (h : undo X x i j ≠ 0) :
    X.1.deg i = conjugate (X.1.deg j) x := by
  have t : x * X.1.deg i = X.1.deg j * x :=
    (X.2.β (line ω x)).inv.preserves ((),i) (j,()) h
  exact mul_left_cancel (t.trans (move _ _))

def conjugation (X Y : TwistedDouble ω) (x : G) (f : X.1 ⟶ Y.1) : X.1 ⟶ Y.1 where
  mat := act X x * f.mat * undo Y x
  preserves i j h := by
    obtain ⟨b,_,hb⟩ := Finset.exists_ne_zero_of_sum_ne_zero (show
      ∑ b, (act X x * f.mat) i b * undo Y x b j ≠ 0 from h)
    obtain ⟨a,_,ha⟩ := Finset.exists_ne_zero_of_sum_ne_zero (show
      ∑ a, act X x i a * f.mat a b ≠ 0 from left_ne_zero_of_mul hb)
    have eq := (shifted X x i a (left_ne_zero_of_mul ha)).symm.trans
      ((f.preserves a b (right_ne_zero_of_mul ha)).trans (undo_shift Y x b j (right_ne_zero_of_mul hb)))
    simpa [conjugate] using eq

theorem twist_cancel (x y : G) (f : X.1 ⟶ Y.1) :
    act X x * act X y * f.mat =
      (conjugation X Y (x*y) f).mat * (act Y x * act Y y) := by
  ext i j
  have h := (conjugation X Y (x*y) f).preserves
  calc
    _ = ↑(ω.theta (X.1.deg i) x y) * (act X (x*y) * f.mat) i j := by
      rw [Matrix.mul_apply,Matrix.mul_apply,Finset.mul_sum]
      simp only [projective,mul_assoc]
    _ = ↑(ω.theta (X.1.deg i) x y) * ((conjugation X Y (x*y) f).mat * act Y (x*y)) i j := by
      simp only [conjugation, Matrix.mul_assoc, mul_eq_one_comm.mp (act_undo Y (x*y)),Matrix.mul_one]
    _ = _ := by
      rw [Matrix.mul_apply,Finset.mul_sum,Matrix.mul_apply]
      apply Finset.sum_congr rfl
      intro k _
      rw [projective]
      by_cases e : (conjugation X Y (x*y) f).mat i k = 0
      · simp [e]
      rw [h _ _ e, mul_left_comm]

theorem conjugation_mul (x y : G) (f : X.1 ⟶ Y.1) :
    conjugation X Y x (conjugation X Y y f) = conjugation X Y (x*y) f := by
  have t := congrArg (fun a => a * undo Y y * undo Y x) (twist_cancel (X := X) (Y := Y) x y f)
  simp only [← Matrix.mul_assoc] at t
  rw [Matrix.mul_assoc _ (act Y y),act_undo,Matrix.mul_one,
    Matrix.mul_assoc _ (act Y x),act_undo,Matrix.mul_one] at t
  apply Map.ext
  intro i j
  simp only [conjugation,← Matrix.mul_assoc]
  exact congrFun₂ t i j

variable [Fintype G]
def average (X Y : TwistedDouble ω) (f : X.1 ⟶ Y.1) : X ⟶ Y where
  f := (Fintype.card G : ℂ)⁻¹ • ∑ x, conjugation X Y x f
  comm := (commute X Y _).mpr (by
    intro g
    change matrix ((Fintype.card G : ℂ)⁻¹ • ∑ x, conjugation X Y x f) * _ =
      _ * matrix ((Fintype.card G : ℂ)⁻¹ • ∑ x, conjugation X Y x f)
    rw [map_smul,map_sum,Matrix.smul_mul,Matrix.mul_smul,Matrix.sum_mul,Matrix.mul_sum]
    congr 1
    apply Fintype.sum_equiv (Equiv.mulLeft g).symm
    intro x
    change (conjugation X Y x f).mat * act Y g =
      act X g * (conjugation X Y (g⁻¹*x) f).mat
    have eq := conjugation_mul (X := X) (Y := Y) g (g⁻¹*x) f
    rw [mul_inv_cancel_left] at eq
    conv => lhs; rw [← eq]
    simp only [conjugation,Matrix.mul_assoc,mul_eq_one_comm.mp (act_undo Y g),Matrix.mul_one])

theorem average_inverse (f : X ⟶ Y) (g : Y.1 ⟶ X.1) (h : f.f ≫ g ≫ f.f = f.f) :
    f ≫ average Y X g ≫ f = f := by
  have c (x : G) : f.f ≫ conjugation Y X x g ≫ f.f = f.f := by
    have t := (commute X Y f.f).mp f.comm x
    have he : f.f.mat * g.mat * f.f.mat = f.f.mat := by
      rw [Matrix.mul_assoc]
      exact congrArg Map.mat h
    have r : undo X x * f.f.mat = f.f.mat * undo Y x := by
      rw [← Matrix.one_mul (f.f.mat * undo Y x), ← mul_eq_one_comm.mp (act_undo X x),
        Matrix.mul_assoc, ← Matrix.mul_assoc (act X x), ← t, Matrix.mul_assoc f.f.mat, act_undo,
        Matrix.mul_one]
    apply Map.ext
    intro i j
    change (f.f.mat * (act Y x * g.mat * undo X x * f.f.mat)) i j = _
    rw [Matrix.mul_assoc _ (undo X x),r, ← Matrix.mul_assoc, ← Matrix.mul_assoc,
      ← Matrix.mul_assoc,t, Matrix.mul_assoc (act X x), Matrix.mul_assoc (act X x),
      he, ← t, Matrix.mul_assoc,act_undo,Matrix.mul_one]
  apply Center.ext
  change f.f ≫ ((Fintype.card G : ℂ)⁻¹ • ∑ x, conjugation Y X x g) ≫ f.f = f.f
  simp only [Linear.smul_comp,Linear.comp_smul,Preadditive.sum_comp,Preadditive.comp_sum,c,
    Finset.sum_const,Finset.card_univ]
  rw [← Nat.cast_smul_eq_nsmul ℂ,inv_smul_smul₀ (by exact_mod_cast Fintype.card_ne_zero)]


section Factor
variable {U V : Graded ω} [DecidableEq G]

def keep (U V : Graded ω) (m : Matrix U.I V.I ℂ) : U ⟶ V where
  mat i j := if U.deg i = V.deg j then m i j else 0
  preserves i j h := by by_contra hn; exact h (ite_eq_right hn)

omit [Fintype G] in
theorem retraction (f : U ⟶ V) (h : LinearIndependent ℂ f.mat.col) :
    ∃ g : V ⟶ U, g ≫ f = 𝟙 _ := by
  obtain ⟨m,hm⟩ := f.mat.toLin'.exists_leftInverse_of_injective
    (LinearMap.ker_eq_bot.mpr (Matrix.mulVec_injective_iff.mpr h))
  have eq : m.toMatrix' * f.mat = 1 := by
    apply Matrix.toLin'.injective
    rw [Matrix.toLin'_mul, Matrix.toLin'_toMatrix',hm,Matrix.toLin'_one]
  refine ⟨keep V U m.toMatrix',Map.ext ?_⟩
  intro i j
  by_cases e : V.deg i = V.deg j
  · change ((keep V U m.toMatrix').mat * f.mat) i j = (1 : Matrix V.I V.I ℂ) i j
    rw [← eq]
    apply Finset.sum_congr rfl
    intro k _
    by_cases z : f.mat k j = 0
    · simp [z]
    simp only [keep,ite_eq_left (e.trans (f.preserves _ _ z).symm)]
  · have ne : i ≠ j := fun h => e (congrArg V.deg h)
    rw [id_entry,ite_eq_right ne]
    exact not_not.mp (mt (((keep V U m.toMatrix') ≫ f).preserves i j) e)

omit [Fintype G] in
theorem factor (f : U ⟶ V) :
    ∃ (T : Graded ω) (a : U ⟶ T) (r : T ⟶ U) (s : V ⟶ T),
      r ≫ a = 𝟙 _ ∧ f ≫ s = a ∧ a ≫ r ≫ f = f := by
  classical
  obtain ⟨I,b,hb,span,ind⟩ := exists_linearIndependent' ℂ f.mat.col
  let := Fintype.ofInjective b hb
  let T : Graded ω := ⟨I, V.deg ∘ b⟩
  let s : V ⟶ T := ⟨fun i (j : I) => if i = b j then 1 else 0, by
    intro i j h
    by_cases e : i = b j
    · exact congrArg V.deg e
    · exact (h (ite_eq_right e)).elim⟩
  let a := f ≫ s
  have cols : a.mat.col = f.mat.col ∘ b := by
    funext j i
    change (∑ k, f.mat i k * (if k = b j then 1 else 0)) = f.mat i (b j)
    simp
  obtain ⟨r,hr⟩ := retraction a (by rw [cols]; exact ind)
  refine ⟨T,a,r,s,hr,rfl,Map.ext ?_⟩
  intro i j
  have mem : f.mat.col j ∈ LinearMap.range a.mat.toLin' := by
    rw [Matrix.range_toLin',cols,span]
    exact Submodule.subset_span ⟨j,rfl⟩
  obtain ⟨x,hx⟩ := mem
  have he : r.mat * a.mat = 1 := congrArg Map.mat hr
  change (a.mat.toLin' (r.mat.toLin' (f.mat.col j))) i = f.mat.col j i
  rw [← hx,← Matrix.toLin'_mul_apply r.mat,he,Matrix.toLin'_one,LinearMap.id_apply]

omit [Fintype G] in
theorem graded_split (p : U ⟶ U) (h : p ≫ p = p) :
    ∃ (T : Graded ω) (i : T ⟶ U) (r : U ⟶ T), i ≫ r = 𝟙 _ ∧ r ≫ i = p := by
  obtain ⟨T,a,r,s,hr,hs,hf⟩ := factor p
  refine ⟨T,r ≫ p,a,?_,hf⟩
  rw [Category.assoc,← hs,← Category.assoc p,h,hs,hr]

theorem inverse (f : X ⟶ Y) : ∃ g : Y ⟶ X, f ≫ g ≫ f = f := by
  obtain ⟨T,a,r,s,_,hs,hf⟩ := factor f.f
  exact ⟨_,average_inverse f (s ≫ r) (by rw [Category.assoc,← Category.assoc,hs,hf])⟩
end Factor

section Retract
omit [Fintype G]
variable {T : Graded ω} (p : X ⟶ X) (i : T ⟶ X.1) (r : X.1 ⟶ T)
  (ir : i ≫ r = 𝟙 _) (ri : r ≫ i = p.f)

include ir ri

def retractBraid (U : Graded ω) : T ⊗ U ≅ U ⊗ T where
  hom := i ▷ U ≫ (X.2.β U).hom ≫ U ◁ r
  inv := U ◁ i ≫ (X.2.β U).inv ≫ r ▷ U
  hom_inv_id := by
    rw [Category.assoc,Category.assoc, ← Category.assoc (U ◁ r), ← whiskerLeft_comp, ri,
      ← Category.assoc (X.2.β U).hom, ← p.comm, Category.assoc, Iso.hom_inv_id_assoc,
      ← Category.assoc, ← comp_whiskerRight, ← ri, ← Category.assoc, ir, Category.id_comp,
      ← comp_whiskerRight, ir, id_whiskerRight]
  inv_hom_id := by
    rw [Category.assoc,Category.assoc, ← Category.assoc (r ▷ U), ← comp_whiskerRight, ri,
      ← Category.assoc (p.f ▷ U), p.comm, Category.assoc, Iso.inv_hom_id_assoc,
      ← Category.assoc, ← whiskerLeft_comp, ← ri, ← Category.assoc, ir, Category.id_comp,
      ← whiskerLeft_comp, ir, whiskerLeft_id]

theorem retract_out (U : Graded ω) :
    r ▷ U ≫ (retractBraid p i r ir ri U).hom = (X.2.β U).hom ≫ U ◁ r := by
  dsimp only [retractBraid]
  rw [← Category.assoc, ← comp_whiskerRight, ri, ← Category.assoc, p.comm,
    Category.assoc, ← whiskerLeft_comp, ← ri, Category.assoc, ir, Category.comp_id]

theorem retract_in (U : Graded ω) :
    i ▷ U ≫ (X.2.β U).hom = (retractBraid p i r ir ri U).hom ≫ U ◁ i := by
  dsimp only [retractBraid]
  rw [Category.assoc, Category.assoc, ← whiskerLeft_comp, ri, ← p.comm,
    ← Category.assoc, ← comp_whiskerRight, ← ri, ← Category.assoc, ir, Category.id_comp]

omit ri p in
theorem retract_ext {U V : Graded ω} {a b : T ⊗ U ⟶ V}
    (h : r ▷ U ≫ a = r ▷ U ≫ b) : a = b := by
  have t := congrArg (i ▷ U ≫ ·) h
  simpa only [← Category.assoc,← comp_whiskerRight,ir,id_whiskerRight,Category.id_comp] using t

def retractObj : TwistedDouble ω := ⟨T,{
  β := retractBraid p i r ir ri
  naturality := by
    intro U V f
    apply retract_ext i r ir
    rw [← Category.assoc, ← whisker_exchange, Category.assoc, retract_out,
      ← Category.assoc (r ▷ U), retract_out, Category.assoc, whisker_exchange,
      ← Category.assoc, HalfBraiding.naturality, Category.assoc]
  monoidal := by
    intro U V
    apply retract_ext i r ir
    rw [retract_out, HalfBraiding.monoidal, associator_inv_naturality_left_assoc,
      ← Category.assoc (r ▷ U ▷ V), ← comp_whiskerRight, retract_out, comp_whiskerRight,
      Category.assoc (_ ▷ V), associator_naturality_middle_assoc,
      ← Category.assoc (U ◁ r ▷ V), ← whiskerLeft_comp, retract_out, whiskerLeft_comp,
      Category.assoc (U ◁ _), associator_inv_naturality_right]
    simp only [Category.assoc] }⟩
end Retract

variable [DecidableEq G]
omit [Fintype G] in
theorem splitEnd (p : X ⟶ X) (h : p ≫ p = p) :
    ∃ (T : TwistedDouble ω) (i : T ⟶ X) (r : X ⟶ T), i ≫ r = 𝟙 _ ∧ r ≫ i = p := by
  obtain ⟨T,i,r,ir,ri⟩ := graded_split p.f (congrArg Center.Hom.f h)
  exact ⟨retractObj p i r ir ri, ⟨i,retract_in p i r ir ri⟩,⟨r,retract_out p i r ir ri⟩,
    Center.ext _ _ ir, Center.ext _ _ ri⟩

open Topo CategoryTheory.Limits
instance : Abelian (TwistedDouble ω) := Split.abelian inverse splitEnd

end
end WeylLib.Cohomology.TwistedDouble
