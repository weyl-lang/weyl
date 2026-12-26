import WeylLib.PointedCenter

namespace WeylLib.Pointed.Realize
open CategoryTheory MonoidalCategory Cohomology Cohomology.Graded
open Topo.DoubleRep.CenterModel (trivial)
noncomputable section

variable {q : ℕ} [NeZero q]

theorem prod_act (X Y : Bulk q) (g : Cyclic q) :
    TwistedDouble.act (obj X ⊗ obj Y) g = TwistedDouble.act (obj (X ⊗ Y)) g := by
  apply Matrix.ext
  rintro ⟨i,j⟩ ⟨k,l⟩
  erw [TwistedDouble.act_tensor,act_eq,act_eq,act_eq]
  change (↑(TwistedDouble.gamma _ _ _ _) : ℂ) * _ =
    if (i,j) = (k,l) then
      ↑(root (((X.deg i).2 * (Y.deg j).2).toAdd * g.toAdd)) else (0:ℂ)
  by_cases e : i = k <;> by_cases f : j = l <;>
    simp [e,f,TwistedDouble.gamma,Topo.DoubleRep.CenterModel.trivial,charge,add_mul,root_add]

def pack (T : Vec (Cyclic q)) (u : HalfBraiding T) : Z q := ⟨T,u⟩

def identify (T : Vec (Cyclic q)) (u v : HalfBraiding T)
    (e : ∀ g, TwistedDouble.act (⟨T,u⟩ : Z q) g = TwistedDouble.act (⟨T,v⟩ : Z q) g) :
    pack T u ≅ pack T v :=
  @Center.isoMk _ _ _ (pack T u) (pack T v) {
    f := 𝟙 T
    comm := (TwistedDouble.commute (pack T u) (pack T v) (𝟙 T)).mpr (by
      intro g
      have H := congrArg (fun m : Matrix T.I T.I ℂ => m) (e g)
      exact (Matrix.one_mul _).trans (H.symm.trans (Matrix.mul_one _).symm)) }
    (by exact inferInstanceAs (IsIso (𝟙 T)))

def tensorIso (X Y : Bulk q) : obj X ⊗ obj Y ≅ obj (X ⊗ Y) :=
  identify (space X ⊗ space Y) (obj X ⊗ obj Y).2 (obj (X ⊗ Y)).2 (prod_act X Y)

theorem unit_act (g : Cyclic q) : TwistedDouble.act (𝟙_ (Z q)) g =
    TwistedDouble.act (obj (𝟙_ (Bulk q))) g := by
  apply Matrix.ext
  rintro ⟨⟩ ⟨⟩
  have e := Twist.transparent_flip (𝟙_ (Z q)) (Twist.transparent_unit _)
    (TwistedDouble.line (trivial (Cyclic q)) g)
  erw [act_eq]
  unfold TwistedDouble.act
  erw [e,ite_eq_left rfl]
  change (1:ℂ) = if () = () then ↑(root ((1:Cyclic q).toAdd * g.toAdd)) else 0
  simp

def unitIso : 𝟙_ (Z q) ≅ obj (𝟙_ (Bulk q)) :=
  identify _ (𝟙_ (Z q)).2 (obj (𝟙_ (Bulk q))).2 unit_act

def monoidal (q : ℕ) [NeZero q] : (functor q).CoreMonoidal where
  εIso := unitIso
  μIso := tensorIso
  μIso_hom_natural_left f X := by
    apply Center.ext
    rw [Center.comp_f,Center.comp_f]
    erw [Category.comp_id,Category.id_comp]
    rfl
  μIso_hom_natural_right X f := by
    apply Center.ext
    rw [Center.comp_f,Center.comp_f]
    erw [Category.comp_id,Category.id_comp]
    rfl
  associativity X Y Z := by
    apply Center.ext
    simp only [Center.comp_f,Center.whiskerRight_f,Center.whiskerLeft_f]
    erw [id_whiskerRight,whiskerLeft_id,Category.id_comp,Category.id_comp,Category.id_comp,Category.comp_id]
    rfl
  left_unitality X := by
    apply Center.ext
    simp only [Center.comp_f,Center.whiskerRight_f]
    erw [id_whiskerRight,Category.id_comp,Category.id_comp]
    rfl
  right_unitality X := by
    apply Center.ext
    simp only [Center.comp_f,Center.whiskerLeft_f]
    erw [whiskerLeft_id,Category.id_comp,Category.id_comp]
    rfl

instance : (functor q).Monoidal := (monoidal q).toMonoidal

@[instance_reducible] def braided (q : ℕ) [NeZero q] :
    letI := (double q).braided; (functor q).Braided := by
  letI := (double q).braided
  constructor
  intro X Y
  apply Center.ext
  rw [Center.comp_f,Center.comp_f]
  erw [Category.id_comp,Category.comp_id]
  rfl

end
end WeylLib.Pointed.Realize

namespace WeylLib.Pointed
open CategoryTheory MonoidalCategory Cohomology Cohomology.Graded
noncomputable section
variable {q : ℕ} [NeZero q]

instance tensorSimple (a b : Lattice q) : Simple ((charge a).obj ⊗ (charge b).obj) :=
  (TwistedDouble.dimension _).simple_of_one (show Fintype.card (Unit × Unit) = 1 by simp)

theorem self_braid (a : Lattice q) :
    (β_ (charge a).obj (charge a).obj).hom = ((double q).r a a : ℂ) • 𝟙 _ := by
  apply Center.ext
  apply Map.ext
  rintro ⟨⟨⟩,⟨⟩⟩ ⟨⟨⟩,⟨⟩⟩
  change (if ((),()) = ((),()) then ((double q).r a a : ℂ) else 0) =
    ((double q).r a a : ℂ) * (1 : Matrix (Unit × Unit) (Unit × Unit) ℂ) ((),()) ((),())
  simp

def Realize.fusion (a b : Lattice q) :
    (charge a).obj ⊗ (charge b).obj ≅ (charge (a*b)).obj :=
  Realize.tensorIso (line a) (line b) ≪≫ (Realize.functor q).mapIso
    (permIso (Equiv.prodPUnit Unit) (fun _ => rfl) (fun _ => 1) :
      line a ⊗ line b ≅ line (a*b))

end
end WeylLib.Pointed
