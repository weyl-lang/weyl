import WeylLib.SymmetryPresentation
import WeylLib.ExchangeSearch
import WeylLib.ModularTrace
import WeylLib.DoubleTrace
import WeylLib.TwistedBoundaryBasic

/-!
# Obstructions to actions on anyon labels

A braided linear autoequivalence acts on the complete list of simples and
preserves the categorical kink and inverse Hopf link. A checked encoding of
those complex numbers by finite labels permits exhaustive search. Fixing
a multiplicity vector says nothing about the algebra structures on it.
-/
namespace WeylLib.Topo.Symmetry
open CategoryTheory MonoidalCategory BraidedCategory ModularCategory
open DoubleRep RibbonCheck
noncomputable section
universe v u
variable {r m : ℕ} [NeZero r] {C : Type u} [M : ModularCategory.{v} C]

variable {P : Fin r → C} {T : Fin r → ℂ} {S : Fin r → Fin r → ℂ}
  (R : Presentation P T S)
  (F : C ⥤ C) [F.IsEquivalence] [F.Braided] [F.Additive] [Functor.Linear ℂ F]

def ofDouble {G : Type} [Group G] [Fintype G] [DecidableEq G] {D : TraceTable G (Fin r)}
    (A : D.Realization)
    (vac : Nonempty (TraceTable.simpleObject (A.labels 0) ≅ 𝟙_ (DoubleRep G))) :
    Presentation (fun i => TraceTable.simpleObject (A.labels i)) D.T D.S where
  labels := A.labels
  iso _ := Iso.refl _
  complete X h := by
    obtain ⟨j,⟨e⟩⟩ := (DoubleRep.labelsExist G).some.cover X
    obtain ⟨i,rfl⟩ := A.labels.surjective j
    exact ⟨i,⟨e.symm⟩⟩
  unit := vac
  spin := A.T_eq
  link := .inl A.S_eq

section Twisted
open WeylLib.Cohomology WeylLib.Cohomology.TwistedDouble
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {ω : Twist G}

omit [Fintype G] [DecidableEq G] in
private theorem kink (X : TwistedDouble ω) :
    TwistedDouble.trace _ (β_ X X).hom = TwistedDouble.trace X (rotation X) := by
  change (∑ i : X.1.I × X.1.I, (X.2.β X.1).hom.mat i i) =
    ∑ i, act X (X.1.deg i) i i
  rw [Fintype.sum_prod_type]
  simp [braid_entry]

private theorem trace_congr {X Y : TwistedDouble ω} (e : X ≅ Y) (f : X ⟶ X) (g : Y ⟶ Y)
    (h : f ≫ e.hom = e.hom ≫ g) : linkTrace f = TwistedDouble.trace Y g := by
  rw [linkTrace_of_dimension (TwistedDouble.dimension ω) (fun _ => rfl)]
  change TwistedDouble.trace X f = _
  rw [← Category.comp_id f,← e.hom_inv_id,← Category.assoc,h,Category.assoc,
    TwistedDouble.cyclic,Category.assoc,e.inv_hom_id,Category.comp_id]

omit [Fintype G] [DecidableEq G] in
private theorem inv_nat {X Y X' Y' : TwistedDouble ω} (e : X ≅ X') (u : Y ≅ Y') :
    (β_ Y X).inv ≫ (u.hom ⊗ₘ e.hom) = (e.hom ⊗ₘ u.hom) ≫ (β_ Y' X').inv := by
  rw [← cancel_mono (β_ Y' X').hom,Category.assoc,Category.assoc,Iso.inv_hom_id,
    Category.comp_id,braiding_naturality,Iso.inv_hom_id_assoc]

def ofTwisted (X : Fin r → TwistedDouble ω)
    (simple : ∀ i, Simple (X i)) (complete : ∀ Y, Simple Y → ∃ i, Nonempty (Y ≅ X i))
    (distinct : ∀ i j, (X i ≅ X j) → i = j) (unit : Nonempty (X 0 ≅ 𝟙_ (TwistedDouble ω)))
    (spin : ∀ i, rotation (X i) = T i • 𝟙 _)
    (link : ∀ i j, TwistedDouble.trace _ ((β_ (X j) (X i)).inv ≫
      (β_ (X i) (X j)).inv) = S i j) : Presentation X T S := by
  let N := TwistedDouble.modular (ω := ω)
  choose l hl using fun i => @simple_label G _ ω _ _ (X i) (simple i)
  let e i := (hl i).some
  have bij : Function.Bijective l := by
    refine ⟨fun i j h => distinct i j (e i ≪≫ eqToIso (congrArg N.representative h) ≪≫
      (e j).symm),?_⟩
    intro j
    obtain ⟨i,⟨u⟩⟩ := complete _ (N.simple j)
    exact ⟨i,N.distinct _ _ ⟨(u ≪≫ e i).symm⟩⟩
  refine ⟨Equiv.ofBijective l bij,e,complete,unit,?_,Or.inl ?_⟩
  · intro i
    change linkT (l i) = _
    have pos : (N.fpdim (N.representative (l i)) : ℂ) ≠ 0 :=
      Complex.ofReal_ne_zero.mpr (N.dim_positive _).ne'
    unfold linkT
    apply (div_eq_iff pos).mpr
    rw [trace_congr ((e i).symm ⊗ᵢ (e i).symm) _ (β_ (X i) (X i)).hom
      (by simp [braiding_naturality]),kink,spin,map_smul,TwistedDouble.trace_id,smul_eq_mul]
    rw [← N.dim_iso (e i)]
    exact congrArg (T i * ·) (Complex.ofReal_natCast _).symm
  · intro i j
    change inverseLinkS (l i) (l j) = _
    rw [← link]
    apply trace_congr ((e i).symm ⊗ᵢ (e j).symm)
    change _ ≫ ((e i).symm.hom ⊗ₘ (e j).symm.hom) = ((e i).symm.hom ⊗ₘ (e j).symm.hom) ≫ _
    rw [Category.assoc,inv_nat (e j).symm (e i).symm,← Category.assoc,
      inv_nat (e i).symm (e j).symm,Category.assoc]

end Twisted

/-- Identify the tensor unit from its submitted fusion row. -/
theorem unit_of_fusion (P : Fin r → C)
    (complete : ∀ X, Simple X → ∃ i, Nonempty (X ≅ P i))
    (fusion : ∀ i, Nonempty (P 0 ⊗ P i ≅ P i)) : Nonempty (P 0 ≅ 𝟙_ C) := by
  obtain ⟨i,⟨u⟩⟩ := complete (𝟙_ C) M.unitSimple
  exact ⟨(ρ_ (P 0)).symm ≪≫ whiskerLeftIso (P 0) u ≪≫ (fusion i).some ≪≫ u.symm⟩

theorem unit_of_channels (P : Fin r → C) (simple : ∀ i, Simple (P i))
    (complete : ∀ X, Simple X → ∃ i, Nonempty (X ≅ P i))
    (fusion : ∀ i, Module.finrank ℂ (P 0 ⊗ P i ⟶ P i) = 1) :
    Nonempty (P 0 ≅ 𝟙_ C) := by
  obtain ⟨i,⟨u⟩⟩ := complete (𝟙_ C) M.unitSimple
  let e := (ρ_ (P 0)).symm ≪≫ whiskerLeftIso (P 0) u
  have h := fusion i
  rw [← (Linear.homCongr ℂ e u).finrank_eq] at h
  let := M.unitSimple
  let := simple 0
  have := Module.nontrivial_of_finrank_pos (Nat.pos_of_ne_zero (h.trans_ne one_ne_zero))
  obtain ⟨f,hf⟩ := exists_ne (0 : P 0 ⟶ 𝟙_ C)
  let := isIso_of_hom_simple hf
  exact ⟨asIso f⟩

/-- A single nonzero difference already prevents preservation of a
twist or Hopf link. Only this inverse is needed for a proposed map. -/
theorem separate {φ : Value} {z : ℂ} (root : Scalar.eval z φ + z ^ φ.length = 0)
    (pos : 0 < φ.length) (a b inv : Value)
    (check : a.length = b.length ∧ inv.length = φ.length ∧
      RibbonCheck.mul φ (RibbonCheck.add a (b.map ((-1 : ℚ) * ·))) inv =
        1 :: List.replicate (φ.length - 1) 0) :
    Scalar.eval z a ≠ Scalar.eval z b := by
  intro eq
  obtain ⟨len,size,ok⟩ := check
  have h := congrArg (Scalar.eval z) ok
  rw [(Scalar.product z root pos _ _ size).2, Scalar.sum z (by simp [len]),Scalar.scale] at h
  simp [eq,Scalar.eval,Scalar.zero] at h

/-- A finite alphabet faithfully represents the complex entries. The
inverse witnesses are computed outside the kernel, and checked here. -/
theorem faithful {φ : Value} {z : ℂ} (root : Scalar.eval z φ + z ^ φ.length = 0)
    (pos : 0 < φ.length) (a : Fin m → Value) (inv : Fin m → Fin m → Value)
    (len : ∀ i, (a i).length = φ.length)
    (check : ∀ i j, i ≠ j → (inv i j).length = φ.length ∧
      RibbonCheck.mul φ (RibbonCheck.add (a i) ((a j).map ((-1 : ℚ) * ·))) (inv i j) =
        1 :: List.replicate (φ.length - 1) 0) :
    Function.Injective (fun i => Scalar.eval z (a i)) := by
  intro i j eq
  by_contra ne
  exact separate root pos (a i) (a j) (inv i j)
    ⟨(len i).trans (len j).symm,check i j ne⟩ eq

variable (d : ModularCheck.ExchangeData (Fin m))

abbrev Compatible (p : Fin r → Fin r) : Prop :=
  (∀ i j, p i = p j → i = j) ∧ p 0 = 0 ∧
    (∀ i, d.t (p i).val = d.t i.val) ∧
    (∀ i j, d.s (p i).val (p j).val = d.s i.val j.val)

structure Encodes (T : Fin r → ℂ) (S : Fin r → Fin r → ℂ)
    (d : ModularCheck.ExchangeData (Fin m)) where
  value : Fin m → ℂ
  inj : Function.Injective value
  rank : d.n = r
  spin : ∀ i, T i = value (d.t i.val)
  link : ∀ i j, S i j = value (d.s i.val j.val)

variable {d} (E : Encodes T S d)

include R E in
theorem compatible {p : Fin r → Fin r} (a : Acts P F p) : Compatible d p := by
  obtain ⟨inj,vac,spin,link⟩ := R.necessary F a
  exact ⟨fun _ _ => @inj _ _,vac,fun i => E.inj (by rw [← E.spin,← E.spin,spin]),
    fun i j => E.inj (by rw [← E.link,← E.link,link])⟩

/-- No braided linear autoequivalence induces this map on the simples
of the given presentation. -/
def Presentation.Excluded (_ : Presentation P T S) (p : Fin r → Fin r) : Prop :=
  ∀ (G : C ⥤ C) [G.IsEquivalence] [G.Braided] [G.Additive] [Functor.Linear ℂ G], ¬ Acts P G p

include R in
theorem invalid_labels (p : Fin r → Fin r)
    (bad : ¬ ((∀ i j, p i = p j → i = j) ∧ p 0 = 0)) : R.Excluded p := by
  intro G _ _ _ _ a
  obtain ⟨inj,vac,_⟩ := R.necessary G a
  exact bad ⟨fun _ _ => @inj _ _,vac⟩

/-- Each listed multiplicity is constant on isomorphism classes related by
a braided linear autoequivalence, with no choice of permutation required. -/
def Presentation.Fixed (_ : Presentation P T S) (vs : List (Array Nat)) : Prop :=
  ∀ (G : C ⥤ C) [G.IsEquivalence] [G.Braided] [G.Additive] [Functor.Linear ℂ G],
    ∀ i j, Nonempty (G.obj (P i) ≅ P j) → ∀ v ∈ vs, v[i.val]! = v[j.val]!

include R E in
theorem refuses (p : Fin r → Fin r) (bad : ¬ Compatible d p) : R.Excluded p := by
  intro G _ _ _ _ a
  exact bad (compatible R G E a)

include R E in
theorem fixed {vs : List (Array Nat)} (ok : d.noExchange vs = true) : R.Fixed vs := by
  intro F _ _ _ _ i j e
  obtain ⟨p,a⟩ := R.action F
  have eq : p i = j := R.labels.injective (M.distinct _ _
    ⟨(R.iso _).symm ≪≫ (a i).some.symm ≪≫ e.some ≪≫ R.iso j⟩)
  subst j
  obtain ⟨inj,vac,spin,link⟩ := compatible R F E a
  let f (k : ℕ) := if h : k < r then (p ⟨k,h⟩).val else 0
  have app (k : Fin r) : f k.val = (p k).val := dite_eq_left k.isLt
  have hf : d.Preserves f := by
    unfold ModularCheck.ExchangeData.Preserves
    rw [E.rank]
    refine ⟨(app 0).trans (by rw [vac]; rfl),?_,?_,?_,?_⟩
    · intro k hk
      rw [show f k = _ from app ⟨k,hk⟩]
      exact Fin.isLt _
    · intro k l hk hl h
      exact congrArg Fin.val (inj ⟨k,hk⟩ ⟨l,hl⟩ (Fin.ext
        ((app ⟨k,hk⟩).symm.trans (h.trans (app ⟨l,hl⟩)))))
    · intro k hk
      rw [show f k = _ from app ⟨k,hk⟩]
      exact spin ⟨k,hk⟩
    · intro k l hk hl
      rw [show f k = _ from app ⟨k,hk⟩,show f l = _ from app ⟨l,hl⟩]
      exact link ⟨k,hk⟩ ⟨l,hl⟩
  rw [← app]
  exact ModularCheck.ExchangeData.fixed_of_noExchange ok f hf _ (E.rank.symm ▸ i.isLt)

end
end WeylLib.Topo.Symmetry
