import WeylLib.TwistedLiftTensor

/-! A finite permutation and exponent table give a lift to the actual
twisted center, with the permutation checked on the input simple labels. -/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Topo RibbonCheck
noncomputable section
variable {G A I : Type} [Group G] [Group A] [Fintype G] [DecidableEq G]
  [Fintype A] [DecidableEq A] {n : ℕ} {z : ℂˣ} {phi : Value} {D : PointedData G I}

namespace Plane.Lift
variable {ω : Twist G} {S : Plane ω A} (L : S.Lift)

abbrev central : TwistedDouble ω ⥤ TwistedDouble ω :=
  S.standard.functor.asEquivalence.inverse ⋙ L.functor

@[instance_reducible] def centralBraided : L.central.Braided := by
  letI := braided S
  letI := L.braidedFunctor
  let e := S.standard.functor.asEquivalence
  letI : e.functor.Braided := S.standard.braidedFunctor
  letI := e.inverseMonoidal
  letI := ModularCategory.braidedInverse e
  exact inferInstanceAs (e.inverse ⋙ L.functor).Braided

theorem braidedLift : Nonempty L.central.Braided ∧ L.central.IsEquivalence ∧ L.central.Linear ℂ := by
  let e := S.standard.functor.asEquivalence
  let _ : e.functor.Additive := inferInstanceAs S.standard.functor.Additive
  let _ : e.functor.Linear ℂ := inferInstanceAs (S.standard.functor.Linear ℂ)
  exact ⟨⟨L.centralBraided⟩,inferInstance,inferInstanceAs ((e.inverse ⋙ L.functor).Linear ℂ)⟩

def onSimple (a : A) : L.central.obj (S.c a).obj ≅ (S.c (L.p a)).obj :=
  L.central.mapIso (S.standard.onLine a).symm ≪≫
    L.functor.mapIso (S.standard.functor.asEquivalence.unitIso.app (line S.twist a)).symm ≪≫ L.onLine a

end Plane.Lift

namespace PointedData
structure Index (D : PointedData G I) (A : Type) [Group A] where
  id : A ≃ I
  unit : D.flux (id 1) = 1
  trivial : ∀ t, D.χ (id 1) t = 0
  product : ∀ a b, D.product (id a) (id b) = id (a*b)
  comm : ∀ a b : A, a*b = b*a

variable (T : D.Index A) (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n)
  (R : D.Realization z (h.X ζ))

def Index.plane (T : D.Index A) (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n)
    (R : D.Realization z (h.X ζ)) : Plane (h.twist ζ) A where
  c a := h.charge ζ (T.id a)
  unit := T.unit
  counit t := by change z ^ D.χ _ _ = 1; rw [T.trivial,pow_zero]
  product a b := (h.flux_product _ _).trans (congrArg _ (T.product a b))
  tensor a b t := by
    have eq := h.tensor_character ζ (T.id a) (T.id b) t
    rw [T.product] at eq
    exact eq
  distinct a b g e := T.id.injective (h.distinct _ _ g (fun x => by
    apply ζ.pow_inj (h.bounded _ _) (h.bounded _ _)
    rw [← Units.val_pow_eq_pow_val,← Units.val_pow_eq_pow_val]
    exact congrArg Units.val (congrFun e x)))
  comm := T.comm
  cover X hs := by
    obtain ⟨i,hi⟩ := R.complete X hs
    exact ⟨T.id.symm i,by rw [T.id.apply_symm_apply]; exact hi⟩

structure Tensorator (D : PointedData G I) (p : I → I) (j : I → I → ℕ) (n d : ℕ)
    (unit : I) : Prop where
  injective : Function.Injective p
  product : ∀ a b, p (D.product a b) = D.product (p a) (p b)
  left : ∀ i, j unit i = 0
  right : ∀ i, j i unit = 0
  pentagon : ∀ a b c,
    (j a b + j (D.product a b) c + d*D.phase (D.flux a) (D.flux b) (D.flux c)) % (n*d) =
    (d*D.phase (D.flux (p a)) (D.flux (p b)) (D.flux (p c)) +
      (j b c + j a (D.product b c))) % (n*d)
  square : ∀ a b, (j a b + d*D.χ a (D.flux b)) % (n*d) =
    (d*D.χ (p a) (D.flux (p b)) + j b a) % (n*d)

variable {p : I → I} {j : I → I → ℕ} {d : ℕ} {y : ℂˣ}
  (u : IsPrimitiveRoot (y:ℂ) (n*d)) (ext : y ^ d = z)

lemma extend (n d : ℕ) (hn : n ≠ 0) (hd : d ≠ 0) :
    Complex.exp (2 * Real.pi * Complex.I / (↑(n*d:ℕ) : ℂ)) ^ d =
      Complex.exp (2 * Real.pi * Complex.I / (n:ℂ)) := by
  rw [← Complex.exp_nat_mul]
  congr 1
  push_cast
  field_simp

namespace Tensorator
variable [Finite I] (w : D.Tensorator p j n d (T.id 1))
def perm (w : D.Tensorator p j n d (T.id 1)) : A ≃* A where
  toEquiv := T.id.trans ((Equiv.ofBijective p (Finite.injective_iff_bijective.mp w.injective)).trans T.id.symm)
  map_mul' a b := by
    apply T.id.injective
    change T.id (T.id.symm (p (T.id (a*b)))) =
      T.id (T.id.symm (p (T.id a)) * T.id.symm (p (T.id b)))
    rw [← T.product]
    simp only [Equiv.apply_symm_apply,← T.product,w.product]

lemma perm_eq (a : A) : T.id (w.perm T a) = p (T.id a) := T.id.apply_symm_apply _

def lift (w : D.Tensorator p j n d (T.id 1)) (u : IsPrimitiveRoot (y:ℂ) (n*d))
    (ext : y ^ d = z) : (T.plane h ζ R).Lift where
  p := w.perm T
  J a b := y ^ j (T.id a) (T.id b)
  left a := by rw [w.left,pow_zero]
  right a := by rw [w.right,pow_zero]
  pentagon a b c := by
    simp only [Plane.twist,Index.plane,Valid.twist,Valid.charge,perm_eq,← T.product,
      ← ext,← pow_mul,← pow_add]
    exact Valid.same u (w.pentagon _ _ _)
  square a b := by
    simp only [Plane.R,Index.plane,Valid.charge,perm_eq,← ext,← pow_mul,← pow_add]
    exact Valid.same u (w.square _ _)

theorem onSimples (i : I) : Nonempty ((w.lift T h ζ R u ext).central.obj (h.X ζ i) ≅
    h.X ζ (p i)) := by
  obtain ⟨a,rfl⟩ := T.id.surjective i
  have e := (w.lift T h ζ R u ext).onSimple a
  change (w.lift T h ζ R u ext).central.obj (h.X ζ (T.id a)) ≅ h.X ζ (T.id (w.perm T a)) at e
  rw [w.perm_eq] at e
  exact ⟨e⟩

end Tensorator
end PointedData
end
end WeylLib.Cohomology.TwistedDouble
