import WeylLib.TwistedSubgroupSplit

/-! Finite witnesses for twisted subgroup algebras. Each phase is checked
against the given three-cocycle, not inferred from the fusion table. -/
namespace WeylLib.Cohomology.TwistedDouble.PointedData
open CategoryTheory MonoidalCategory Graded Twist Topo
open WeylLib.Topo.DoubleRep.Scalar RibbonCheck
noncomputable section
variable {G H I : Type} [Group G] [Group H] {n : ℕ} {z : ℂˣ} {phi : Value}

structure SubgroupData (I H : Type) where
  label : H → I
  m : H → H → ℕ

namespace SubgroupData

structure Valid (T : SubgroupData I H) (D : PointedData G I) (n : ℕ) : Prop where
  unit : D.flux (T.label 1) = 1
  trivial : ∀ x, D.χ (T.label 1) x = 0
  product : ∀ i j, D.product (T.label i) (T.label j) = T.label (i*j)
  comm : ∀ i j : H, i*j = j*i
  left : ∀ i, T.m 1 i = 0
  right : ∀ i, T.m i 1 = 0
  assoc : ∀ i j k, (T.m i j + T.m (i*j) k) % n =
    (D.phase (D.flux (T.label i)) (D.flux (T.label j)) (D.flux (T.label k)) +
      (T.m j k + T.m i (j*k))) % n
  braid : ∀ i j, (D.χ (T.label i) (D.flux (T.label j)) + T.m j i) % n = T.m i j % n

namespace Valid
variable {D : PointedData G I} {T : SubgroupData I H}
  (t : T.Valid D n) (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n)

def support (t : T.Valid D n) (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n) :
    Support (h.twist ζ) H where
  a i := h.charge ζ (T.label i)
  unit := t.unit
  trivial x := by change z ^ D.χ _ _ = 1; rw [t.trivial,pow_zero]
  product i j := (h.flux_product _ _).trans (congrArg D.flux (t.product i j))
  character i j x := by
    have e := h.tensor_character ζ (T.label i) (T.label j) x
    rw [t.product] at e
    exact e
  comm := t.comm
  m i j := z ^ T.m i j
  left i := by rw [t.left,pow_zero]
  right i := by rw [t.right,pow_zero]
  assoc i j k := by
    simp only [PointedData.Valid.twist,PointedData.Valid.charge,← pow_add]
    exact PointedData.Valid.same ζ (t.assoc i j k)
  braid i j := by
    simp only [PointedData.Valid.charge,← pow_add]
    exact PointedData.Valid.same ζ (t.braid i j)

theorem same_label (i j : I) :
    D.flux i = D.flux j ∧ (h.charge ζ i).χ = (h.charge ζ j).χ ↔ i = j := by
  refine ⟨fun e => h.distinct i j e.1 (fun x => ?_),by rintro rfl; exact ⟨rfl,rfl⟩⟩
  apply ζ.pow_inj (h.bounded i x) (h.bounded j x)
  rw [← Units.val_pow_eq_pow_val,← Units.val_pow_eq_pow_val]
  exact congrArg Units.val (congrFun e.2 x)

variable [Fintype H] [DecidableEq H] [DecidableEq I] [Fintype G] [DecidableEq G]

theorem multiplicity (i : I) :
    Module.finrank ℂ (h.X ζ i ⟶ (t.support h ζ).bulk) = Fintype.card {j // i = T.label j} := by
  classical
  refine ((t.support h ζ).eig.multiplicity (h.charge ζ i)).trans ?_
  exact Fintype.card_congr (Equiv.subtypeEquivRight (fun j => same_label h ζ i (T.label j)))

theorem connected (one : Fintype.card {j // T.label 1 = T.label j} = 1) :
    Module.finrank ℂ (𝟙_ (TwistedDouble (h.twist ζ)) ⟶ (t.support h ζ).bulk) = 1 := by
  let a := h.charge ζ (T.label 1)
  let f : a.obj ⟶ 𝟙_ (TwistedDouble (h.twist ζ)) :=
    (Eigenbasis.charge a).hom (Eigenbasis.unit _) (fun _ _ => 1)
      (fun _ _ _ => t.unit) (fun _ _ _ => funext fun x => (t.support h ζ).trivial x)
  have nz : f ≠ 0 := fun e => one_ne_zero
    (congrArg (fun g : a.obj ⟶ 𝟙_ (TwistedDouble (h.twist ζ)) => g.f.mat () ()) e : (1:ℂ) = 0)
  let _ : Simple (𝟙_ (TwistedDouble (h.twist ζ))) :=
    (dimension _).simple_of_one (show Fintype.card Unit = 1 by simp)
  let _ := isIso_of_hom_simple nz
  exact (Linear.homCongr ℂ (asIso f).symm (Iso.refl _)).finrank_eq.trans
    ((t.multiplicity h ζ _).trans one)

def algebra (t : T.Valid D n) (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n)
    (one : Fintype.card {j // T.label 1 = T.label j} = 1)
    (size : Fintype.card H = Fintype.card G) : LagrangianAlgebra (TwistedDouble (h.twist ζ)) where
  X := (t.support h ζ).bulk
  connected := t.connected h ζ one
  splitMul := (t.support h ζ).δ
  split_id := (t.support h ζ).split_id
  linear_left := (t.support h ζ).linear_left
  linear_right := (t.support h ζ).linear_right
  maximal := by
    rw [global_dimension]
    change (Fintype.card H : ℝ)^2 = _
    rw [size]

end Valid
end SubgroupData
end
end WeylLib.Cohomology.TwistedDouble.PointedData
