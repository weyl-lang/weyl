import WeylLib.TwistedBoundaryBasic

/-! Monomial projective actions on a graded basis. These include induced
one-dimensional representations of stabilizers in a nonabelian group. -/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Twist Topo
noncomputable section
variable {G : Type} [Group G] {ω : Twist G}

structure Monomial (ω : Twist G) where
  V : Graded ω
  move : V.I → G → V.I
  c : V.I → G → ℂˣ
  one : ∀ i, move i 1 = i
  mul : ∀ i x y, move (move i x) y = move i (x*y)
  shift : ∀ i x, V.deg (move i x) = conjugate (V.deg i) x
  projective : ∀ i x y, c i x * c (move i x) y = ω.theta (V.deg i) x y * c i (x*y)

namespace Monomial
variable (A : Monomial ω)

def permute (x : G) : A.V.I ≃ A.V.I where
  toFun i := A.move i x
  invFun i := A.move i x⁻¹
  left_inv i := by simp [A.mul,A.one]
  right_inv i := by simp [A.mul,A.one]

def cross (Y : Graded ω) : (A.V.I × Y.I) ≃ (Y.I × A.V.I) where
  toFun i := (i.2, A.permute (Y.deg i.2) i.1)
  invFun j := ((A.permute (Y.deg j.1)).symm j.2, j.1)
  left_inv := by intro; simp
  right_inv := by intro; simp

theorem cross_deg (Y : Graded ω) (i : A.V.I × Y.I) :
    (A.V ⊗ Y).deg i = (Y ⊗ A.V).deg (A.cross Y i) := by
  change A.V.deg i.1 * Y.deg i.2 = Y.deg i.2 * A.V.deg (A.move i.1 (Y.deg i.2))
  rw [A.shift,Twist.move]

def exchange (Y : Graded ω) : A.V ⊗ Y ≅ Y ⊗ A.V :=
  permIso (A.cross Y) (A.cross_deg Y) (fun i => A.c i.1 (Y.deg i.2))

theorem natural {Y Z : Graded ω} (f : Y ⟶ Z) :
    A.V ◁ f ≫ (A.exchange Z).hom = (A.exchange Y).hom ≫ f ▷ A.V := by
  apply Map.ext
  rintro ⟨i,y⟩ ⟨z,j⟩
  change (tensor (𝟙 A.V) f ≫ (A.exchange Z).hom).mat _ _ =
    ((A.exchange Y).hom ≫ tensor f (𝟙 A.V)).mat _ _
  unfold exchange
  dsimp only [permIso]
  erw [comp_perm,perm_comp]
  change ((𝟙 A.V : Map _ _).mat i ((A.permute (Z.deg z)).symm j) * f.mat y z) *
    (A.c ((A.permute (Z.deg z)).symm j) (Z.deg z) : ℂ) =
    (A.c i (Y.deg y) : ℂ) * (f.mat y z * (𝟙 A.V : Map _ _).mat (A.permute (Y.deg y) i) j)
  by_cases h : f.mat y z = 0
  · simp [h]
  erw [f.preserves _ _ h,id_entry,id_entry]
  simp only [← Equiv.eq_symm_apply]
  split
  · next e => rw [e]; simp [mul_comm]
  · simp

theorem actExchange (Y : Graded ω) : Acts (A.exchange Y).hom (A.cross Y)
    (fun i => ↑(A.c i.1 (Y.deg i.2))) := fun _ _ => rfl

theorem phase_cross (i : A.V.I) (x y : G) :
    A.c i (x*y) =
      (ω.phase (A.V.deg i) x y)⁻¹ * (A.c i x *
        (ω.phase x (A.V.deg (A.move i x)) y *
          (A.c (A.move i x) y * (ω.phase x y (A.V.deg (A.move (A.move i x) y)))⁻¹))) := by
  rw [A.shift i x, A.mul,A.shift]
  have h := A.projective i x y
  rw [theta] at h
  apply mul_left_cancel (a := ω.phase (A.V.deg i) x y *
    ω.phase x y (conjugate (A.V.deg i) (x*y)) / ω.phase x (conjugate (A.V.deg i) x) y)
  rw [← h]
  simp [div_eq_mul_inv, mul_comm,mul_left_comm,mul_assoc]

theorem monoidal (Y Z : Graded ω) :
    (A.exchange (Y ⊗ Z)).hom = (α_ A.V Y Z).inv ≫
      ((A.exchange Y).hom ▷ Z) ≫ (α_ Y A.V Z).hom ≫
      (Y ◁ (A.exchange Z).hom) ≫ (α_ Y Z A.V).inv := by
  have h := (actInv A.V Y Z).comp (((A.actExchange Y).tensor (actId Z)).comp
    ((actAssoc Y A.V Z).comp (((actId Y).tensor (A.actExchange Z)).comp
      (actInv Y Z A.V))))
  apply Map.ext
  rintro ⟨i,y,z⟩ j
  refine (A.actExchange (Y ⊗ Z) _ _).trans (Eq.trans ?_ (h _ _).symm)
  have e := congrArg (fun u : ℂˣ => (u : ℂ)) (A.phase_cross i (Y.deg y) (Z.deg z))
  simp only [Units.val_mul] at e
  simp only [cross,permute, Equiv.coe_fn_mk, id_eq, one_mul, mul_one]
  have eq : ((y,z), A.move i (Y.deg y * Z.deg z)) =
      ((y,z), A.move (A.move i (Y.deg y)) (Z.deg z)) := by rw [A.mul]
  by_cases he : ((y,z), A.move i (Y.deg y * Z.deg z)) = j
  · erw [ite_eq_left he, ite_eq_left (eq.symm.trans he)]
    exact e
  · erw [ite_eq_right he, ite_eq_right (mt eq.trans he)]

def obj : TwistedDouble ω := ⟨A.V,A.exchange,A.monoidal,A.natural⟩

theorem act_eq (x : G) (i j : A.V.I) :
    act A.obj x i j = if A.move i x = j then ↑(A.c i x) else 0 := by
  change (if ((),A.move i x) = ((),j) then ↑(A.c i x) else (0 : ℂ)) = _
  simp

end Monomial
end
end WeylLib.Cohomology.TwistedDouble
