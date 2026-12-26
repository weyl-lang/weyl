import WeylLib.TwistedBoundary

/-! Graded diagonal actions in the twisted center. A matrix intertwines
them exactly when every nonzero entry has equal characters at both ends. -/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Twist Topo
noncomputable section
variable {G : Type} [Group G] {ω : Twist G} {X Y : TwistedDouble ω}

structure Eigenbasis (X : TwistedDouble ω) where
  χ : X.1.I → G → ℂˣ
  diagonal : ∀ x i j, act X x i j = if i = j then ↑(χ i x) else 0

namespace Eigenbasis

def charge (a : Charge ω) : Eigenbasis a.obj where
  χ _ := a.χ
  diagonal x := by rintro ⟨⟩ ⟨⟩; exact a.act_eq x

def unit [Fintype G] [DecidableEq G] (ω : Twist G) : Eigenbasis (𝟙_ (TwistedDouble ω)) where
  χ _ _ := 1
  diagonal x := by rintro ⟨⟩ ⟨⟩; exact Electric.act_unit x

variable (A : Eigenbasis X) (B : Eigenbasis Y)

def tensor : Eigenbasis (X ⊗ Y) where
  χ i x := gamma ω (X.1.deg i.1) (Y.1.deg i.2) x * (A.χ i.1 x * B.χ i.2 x)
  diagonal x := by
    rintro ⟨i,j⟩ ⟨k,l⟩
    rw [act_tensor,A.diagonal,B.diagonal]
    change _ = if (i,j) = (k,l) then (↑(gamma ω (X.1.deg i) (Y.1.deg j) x * (A.χ i x * B.χ j x)) : ℂ) else 0
    by_cases h : i = k <;> by_cases e : j = l <;> simp [h,e]

theorem entry (f : X.1 ⟶ Y.1) (x : G) (i : X.1.I) (j : Y.1.I) :
    (f.mat * act Y x) i j = (act X x * f.mat) i j ↔
      f.mat i j * (B.χ j x : ℂ) = (A.χ i x : ℂ) * f.mat i j := by
  simp [Matrix.mul_apply,A.diagonal,B.diagonal,ite_mul,mul_ite]

theorem preserves (f : X ⟶ Y) (i : X.1.I) (j : Y.1.I) (nz : f.f.mat i j ≠ 0) :
    A.χ i = B.χ j := by
  funext x
  apply Units.ext
  apply mul_left_cancel₀ nz
  rw [mul_comm (f.f.mat i j) (A.χ i x : ℂ)]
  exact ((A.entry B f.f x i j).mp
    (congrFun₂ ((commute X Y f.f).mp f.comm x) i j)).symm

def hom (m : Matrix X.1.I Y.1.I ℂ)
    (deg : ∀ i j, m i j ≠ 0 → X.1.deg i = Y.1.deg j)
    (char : ∀ i j, m i j ≠ 0 → A.χ i = B.χ j) : X ⟶ Y where
  f := ⟨m,deg⟩
  comm := by
    apply (commute _ _ _).mpr
    intro x
    ext i j
    apply (A.entry B _ x i j).mpr
    change m i j * _ = _ * m i j
    by_cases e : m i j = 0
    · simp [e]
    rw [char i j e,mul_comm]

def Match (a : Charge ω) (j : Y.1.I) : Prop := a.g = Y.1.deg j ∧ a.χ = B.χ j

def coordinates (a : Charge ω) : (a.obj ⟶ Y) ≃ₗ[ℂ] ({j // B.Match a j} → ℂ) := by
  classical
  refine {
    toFun := fun f j => f.f.mat () j.val
    invFun := fun v => (charge a).hom B (fun _ j => if e : B.Match a j then v ⟨j,e⟩ else 0)
      (by intro i j ne; exact (show B.Match a j from Classical.byContradiction fun e => ne (dite_eq_right e)).1)
      (by intro i j ne; exact (show B.Match a j from Classical.byContradiction fun e => ne (dite_eq_right e)).2)
    left_inv := ?_
    right_inv := ?_
    map_add' := fun _ _ => rfl
    map_smul' := fun _ _ => rfl }
  · intro f
    apply Center.ext
    apply Map.ext
    rintro ⟨⟩ j
    change (if _ : B.Match a j then f.f.mat () j else 0) = f.f.mat () j
    split
    · rfl
    · next e =>
      exact (show f.f.mat () j = 0 from Classical.byContradiction fun n => e ⟨f.f.preserves () j n,(charge a).preserves B f () j n⟩).symm
  · intro v
    funext j
    exact dite_eq_left j.property

open scoped Classical in
theorem multiplicity (a : Charge ω) :
    Module.finrank ℂ (a.obj ⟶ Y) = Fintype.card {j // B.Match a j} := by
  rw [(B.coordinates a).finrank_eq,Module.finrank_pi]

end Eigenbasis
end
end WeylLib.Cohomology.TwistedDouble
