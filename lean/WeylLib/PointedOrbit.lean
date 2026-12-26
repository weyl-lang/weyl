import WeylLib.PointedCore
import Mathlib.CategoryTheory.CodiscreteCategory
import Mathlib.CategoryTheory.Monoidal.FunctorCategory

/-!
Fix a section of the projection to the orbits. Write a degree uniquely
as s(x) h. Right multiplication by k goes from (x,h) to (x,hk).
In these coordinates the groupoid of the free right action is the
codiscrete groupoid on the second coordinate, independently at each x.
-/

namespace WeylLib.Pointed
open CategoryTheory MonoidalCategory Cohomology Cohomology.Graded
noncomputable section
variable {A Q : Type} [CommGroup A] [CommGroup Q] {R : Pairing A}

/-- The subgroup algebra has one copy of each degree in the kernel.
Its multiplication has all coefficients one in the group basis. -/
structure Orbit (R : Pairing A) (Q : Type) [CommGroup Q] where
  π : A →* Q
  s : Q → A
  section_eq : ∀ x, π (s x) = x
  normal : s 1 = 1
  isotropic : ∀ a b, π a = 1 → π b = 1 → R.r a b = 1

namespace Orbit
variable (D : Orbit R Q)

abbrev H := D.π.ker

def component (a : A) : D.H :=
  ⟨a / D.s (D.π a), by simp [MonoidHom.mem_ker,D.section_eq]⟩

def coordinates : A ≃ Q × D.H where
  toFun a := (D.π a,D.component a)
  invFun i := D.s i.1 * i.2.val
  left_inv a := by simp [component]
  right_inv := by
    rintro ⟨x,h⟩
    have e : D.π h.val = 1 := h.property
    apply Prod.ext
    · simp [D.section_eq,e]
    · apply Subtype.ext
      simp [component,D.section_eq,e]

theorem translate (x : Q) (h k : D.H) :
    D.coordinates.symm (x,h*k) = D.coordinates.symm (x,h) * k.val :=
  (mul_assoc _ _ _).symm

def carry (x y : Q) : D.H :=
  ⟨D.s x * D.s y / D.s (x*y), by simp [MonoidHom.mem_ker,D.section_eq]⟩

@[simp] theorem carry_one (x : Q) : D.carry x 1 = 1 := by
  apply Subtype.ext
  simp [carry,D.normal]

@[simp] theorem one_carry (x : Q) : D.carry 1 x = 1 := by
  apply Subtype.ext
  simp [carry,D.normal]

theorem carry_mul (x y z : Q) :
    D.carry x y * D.carry (x*y) z = D.carry y z * D.carry x (y*z) := by
  apply Subtype.ext
  simp only [Subgroup.coe_mul,carry,mul_assoc]
  simp [div_eq_mul_inv,mul_assoc,mul_left_comm,mul_comm]

theorem degrees (x y : Q) (h k : D.H) :
    D.coordinates.symm (x,h) * D.coordinates.symm (y,k) =
      D.coordinates.symm (x*y,D.carry x y * h * k) := by
  change D.s x * h.val * (D.s y * k.val) =
    D.s (x*y) * ((D.s x * D.s y / D.s (x*y)) * h.val * k.val)
  simp [div_eq_mul_inv,mul_assoc,mul_left_comm,mul_comm]

/-- The factor from moving h across the second strand. -/
def phase (h : D.H) (x : Q) := R.r h.val (D.s x)

theorem phase_degree (h k : D.H) (x : Q) :
    R.r h.val (D.coordinates.symm (x,k)) = D.phase h x := by
  change R.r _ (D.s x * k.val) = _
  rw [R.right, D.isotropic _ _ h.property k.property, mul_one]
  rfl

@[simp] theorem phase_one (h : D.H) : D.phase h 1 = 1 := by simp [phase,D.normal]
@[simp] theorem one_phase (x : Q) : D.phase 1 x = 1 := by simp [phase]

theorem phase_left (h k : D.H) (x : Q) :
    D.phase (h*k) x = D.phase h x * D.phase k x := R.left _ _ _

theorem phase_right (h : D.H) (x y : Q) :
    D.phase h (x*y) = D.phase h x * D.phase h y := by
  rw [← D.phase_degree h (D.carry x y)]
  change R.r _ (D.s (x*y) * (D.s x * D.s y / D.s (x*y))) = _
  rw [mul_comm,div_mul_cancel,R.right]
  rfl

/-- Associator determined by the balanced tensor product. In general
the section fails to be multiplicative. Omitting this phase would
produce the wrong monoidal category. -/
def twist : Twist Q where
  phase x y z := (D.phase (D.carry x y) z)⁻¹
  normalized x y := by simp
  cocycle := by
    intro x y z w
    have t := congrArg (fun h => D.phase h w) (D.carry_mul x y z)
    rw [D.phase_left,D.phase_left] at t
    dsimp only
    rw [D.phase_right, ← mul_inv, ← t]
    simp only [mul_inv,mul_assoc,mul_comm]

/-- Compare the two composites from the ordinary triple tensor product.
This fixes the direction of the associator, including its sign. -/
theorem balanced_associator (x y z : Q) (h k : D.H) :
    D.phase h y * D.phase (D.carry x y * h * k) z * D.twist.phase x y z =
      D.phase k z * D.phase h (y*z) := by
  change _ * (D.phase (D.carry x y) z)⁻¹ = _
  rw [D.phase_left,D.phase_left,D.phase_right]
  simp [mul_assoc,mul_left_comm,mul_comm]

/-- Right modules in homogeneous components. A component at h is
a Q-graded space, with its x block in total degree s(x) h.
The unique arrow h → k is action by h⁻¹k. No basis action, rank, or
decomposition into simple modules is imposed on the linear maps. -/
abbrev RightModule := Codiscrete D.H ⥤ Graded D.twist

abbrev atOne : D.RightModule ⥤ Graded D.twist :=
  (evaluation _ _).obj (Codiscrete.mk 1)

abbrev induce : Graded D.twist ⥤ D.RightModule := Functor.const _

/-- The inverse on each homogeneous component is right multiplication by h⁻¹. -/
def trivialization (M : D.RightModule) : D.induce.obj (D.atOne.obj M) ≅ M :=
  NatIso.ofComponents (fun h => M.mapIso (Codiscrete.iso ⟨1⟩ h)) (by
    intro h k f
    change 𝟙 _ ≫ M.map _ = M.map _ ≫ M.map _
    rw [Category.id_comp, ← Functor.map_comp]
    rfl)

def equivalence : Graded D.twist ≌ D.RightModule where
  functor := D.induce
  inverse := D.atOne
  unitIso := NatIso.ofComponents (fun _ => Iso.refl _)
  counitIso := NatIso.ofComponents D.trivialization (by
    intro M N f
    ext h
    exact (f.naturality (Codiscrete.iso ⟨1⟩ h).hom).symm)
  functor_unitIso_comp X := by
    ext h
    exact Category.id_comp _

set_option backward.isDefEq.respectTransparency.types false in
@[instance_reducible] def monoidal : D.induce.Monoidal :=
  Functor.CoreMonoidal.toMonoidal {
    εIso := Iso.refl _
    μIso X Y := NatIso.ofComponents (fun _ => Iso.refl _) (by
      intros
      change (𝟙 X ⊗ₘ 𝟙 Y) ≫ 𝟙 _ = 𝟙 _ ≫ 𝟙 _
      rw [Graded.tensor_id])
    μIso_hom_natural_left f X := by ext; simp [induce]
    μIso_hom_natural_right X f := by ext; simp [induce]
    associativity X Y Z := by ext; simp [induce]
    left_unitality X := by ext; simp [induce]
    right_unitality X := by ext; simp [induce] }

end Orbit
end
end WeylLib.Pointed
