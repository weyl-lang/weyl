import WeylLib.PointedCore
import WeylLib.TwistedBoundaryBasic

/-! Diagonalizing the action of a cyclic group identifies the pointed
matrix realization with the actual Drinfeld center. -/
namespace WeylLib.Pointed
open CategoryTheory MonoidalCategory Limits Cohomology Cohomology.Graded
open Topo.DoubleRep.CenterModel (trivial)
noncomputable section

variable {q : ℕ} [NeZero q]

abbrev Z (q : ℕ) [NeZero q] := TwistedDouble (trivial (Cyclic q))
abbrev Bulk (q : ℕ) [NeZero q] := Vec (Lattice q)

def charge (a : Lattice q) : TwistedDouble.Charge (trivial (Cyclic q)) where
  g := a.1
  central _ := mul_comm _ _
  χ x := root (a.2.toAdd * x.toAdd)
  projective x y := by simp [Twist.theta,Topo.DoubleRep.CenterModel.trivial,mul_add,root_add]

theorem charge_distinct (a b : Lattice q) (e : (charge a).obj ≅ (charge b).obj) : a = b := by
  obtain ⟨f,g⟩ := (charge a).distinct (charge b) e
  refine Prod.ext f (Multiplicative.toAdd.injective (root_injective ?_))
  simpa [charge] using congrFun g (Multiplicative.ofAdd 1)

theorem exhaustive (X : Z q) [Simple X] :
    ∃ a : Lattice q, Nonempty (X ≅ (charge a).obj) :=
  TwistedDouble.complete_of_card (fun a => (charge a).obj) (fun _ => inferInstance)
    charge_distinct (by rw [Fintype.card_prod,sq]) X inferInstance

theorem inverse_trace (a b : Lattice q) :
    TwistedDouble.trace ((charge a).obj ⊗ (charge b).obj)
      ((β_ (charge b).obj (charge a).obj).inv ≫ (β_ (charge a).obj (charge b).obj).inv) =
    ↑(((double q).r b a * (double q).r a b)⁻¹) := by
  rw [mul_inv]
  exact (charge a).inverse_trace (charge b)

namespace Realize
variable (X Y : Bulk q)

abbrev space : Vec (Cyclic q) where
  I := X.I
  deg i := (X.deg i).1

def cross (T : Vec (Cyclic q)) : space X ⊗ T ≅ T ⊗ space X :=
  permIso (Equiv.prodComm X.I T.I) (fun _ => mul_comm _ _)
    (fun i => (charge (X.deg i.1)).χ (T.deg i.2))

theorem natural {U V : Vec (Cyclic q)} (f : U ⟶ V) :
    space X ◁ f ≫ (cross X V).hom = (cross X U).hom ≫ f ▷ space X := by
  apply Map.ext
  rintro ⟨x,u⟩ ⟨v,y⟩
  unfold cross
  erw [comp_perm,perm_comp]
  · change (1:Matrix X.I X.I ℂ) x y * f.mat u v * ↑((charge (X.deg y)).χ (V.deg v)) =
      ↑((charge (X.deg x)).χ (U.deg u)) * (f.mat u v * (1:Matrix X.I X.I ℂ) x y)
    by_cases h : f.mat u v = 0
    · simp [h]
    by_cases e : x = y
    · simp [e,f.preserves _ _ h,mul_comm]
    · rw [Matrix.one_apply,ite_eq_right e]; simp
  all_goals exact fun _ => mul_comm _ _

theorem actCross (T : Vec (Cyclic q)) : Acts (cross X T).hom
    (fun i => (i.2,i.1)) (fun i => ↑((charge (X.deg i.1)).χ (T.deg i.2))) :=
  fun _ _ => rfl

theorem cross_monoidal (U V : Vec (Cyclic q)) :
    (cross X (U ⊗ V)).hom = (α_ (space X) U V).inv ≫
      ((cross X U).hom ▷ V) ≫ (α_ U (space X) V).hom ≫
      (U ◁ (cross X V).hom) ≫ (α_ U V (space X)).inv := by
  have h := (Pairing.actInv (space X) U V).comp (((actCross X U).tensor (actId V)).comp
    ((actAssoc U (space X) V).comp (((actId U).tensor (actCross X V)).comp
      (Pairing.actInv U V (space X)))))
  apply Map.ext
  rintro ⟨x,u,v⟩ j
  erw [actCross _ _ _ _,h _ _]
  congr 1
  change (root ((X.deg x).2.toAdd * (U.deg u * V.deg v).toAdd) : ℂ) =
    1 * (((root ((X.deg x).2.toAdd * (U.deg u).toAdd) : ℂ) * 1) *
    (1 * ((1 * (root ((X.deg x).2.toAdd * (V.deg v).toAdd) : ℂ)) * 1)))
  simp [mul_add,root_add]

abbrev obj : Z q := ⟨space X, cross X, cross_monoidal X, natural X⟩

theorem on_line (a : Lattice q) : obj (line a) = (charge a).obj := rfl

theorem act_eq (x : Cyclic q) (i j : X.I) :
    TwistedDouble.act (obj X) x i j =
      if i = j then ↑((charge (X.deg i)).χ x) else (0:ℂ) := by
  change (if ((),i) = ((),j) then ↑((charge (X.deg i)).χ x) else (0:ℂ)) = _
  simp

theorem intertwines (f : space X ⟶ space Y) :
    (∀ g, f.mat * TwistedDouble.act (obj Y) g = TwistedDouble.act (obj X) g * f.mat) ↔
      ∀ i j, f.mat i j ≠ 0 → X.deg i = Y.deg j := by
  have e (g : Cyclic q) (i : X.I) (j : Y.I) :
      (f.mat * TwistedDouble.act (obj Y) g) i j =
        f.mat i j * ↑((charge (Y.deg j)).χ g) ∧
      (TwistedDouble.act (obj X) g * f.mat) i j =
        ↑((charge (X.deg i)).χ g) * f.mat i j := by
    change (∑ k : Y.I, f.mat i k * TwistedDouble.act (obj Y) g k j) = _ ∧
      (∑ k : X.I, TwistedDouble.act (obj X) g i k * f.mat k j) = _
    simp [act_eq,mul_ite,ite_mul]
  constructor
  · intro h i j hn
    obtain ⟨l,r⟩ := e (Multiplicative.ofAdd 1) i j
    rw [h] at l
    rw [l,mul_comm] at r
    have eq := Units.ext (mul_right_cancel₀ hn r)
    refine Prod.ext (f.preserves _ _ hn) (Multiplicative.toAdd.injective (root_injective ?_))
    simpa [charge] using eq.symm
  · intro h g
    apply Matrix.ext
    intro i j
    rw [(e g i j).1,(e g i j).2]
    by_cases n : f.mat i j = 0
    · simp [n]
    rw [h i j n,mul_comm]

def functor (q : ℕ) [NeZero q] : Bulk q ⥤ Z q where
  obj := obj
  map {X Y} f := {
    f := ⟨f.mat,fun _ _ h => congrArg Prod.fst (f.preserves _ _ h)⟩
    comm := (TwistedDouble.commute _ _ _).mpr ((intertwines X Y _).mpr f.preserves) }
  map_id _ := rfl
  map_comp _ _ := rfl

instance : (functor q).Faithful where
  map_injective {X Y} _ _ h :=
    Map.ext fun i j => congrArg (fun u : obj X ⟶ obj Y => u.f.mat i j) h

instance : (functor q).Full where
  map_surjective {X Y} f := ⟨⟨f.f.mat, (intertwines X Y f.f).mp
    ((TwistedDouble.commute _ _ _).mp f.comm)⟩,rfl⟩

instance : (functor q).Additive where
  map_add := rfl

instance : (functor q).EssSurj where
  mem_essImage T := by
    let L := (TwistedDouble.labelsExist (trivial (Cyclic q))).some
    obtain ⟨n,f,⟨e⟩⟩ := (TwistedDouble.dimension _).decomposition L T
    choose a ha using fun i : Fin n =>
      @exhaustive q _ (L.obj (f i)) (L.simple _)
    let U := fun i => line (a i)
    exact ⟨⨁ U,⟨(functor q).mapBiproduct U ≪≫
      biproduct.mapIso (fun i => (ha i).some.symm) ≪≫ e.symm⟩⟩

instance : (functor q).IsEquivalence where

end Realize
end
end WeylLib.Pointed
