import WeylLib.TwistedDoubleStabilizerGauge
import WeylLib.BoundaryObstruction
import WeylLib.SymmetryObstruction

/-!
# Points of the image of the electric algebra

If a braided autoequivalence sends the electric algebra to an object of
trivial flux, the image is a finite-dimensional commutative algebra over `ℂ`
in the ordinary sense. It has a character, and the equivariant map induced by
that character is an isomorphism of algebras onto the electric algebra.
-/
namespace WeylLib.Cohomology.TwistedDouble.Stabilizer
open CategoryTheory MonoidalCategory BraidedCategory Graded Twist Topo Induction
open Topo.CentralPoint
open scoped MonObj
noncomputable section
attribute [local instance] Functor.monObjObj
variable {G : Type} [Group G] {ω : Twist G} [Fintype G] [DecidableEq G]

/-- A nonzero finite-dimensional commutative algebra has a character. -/
theorem exists_character (A : Type) [CommRing A] [Algebra ℂ A] [Nontrivial A]
    [FiniteDimensional ℂ A] : Nonempty (A →ₐ[ℂ] ℂ) := by
  obtain ⟨m,hm⟩ := Ideal.exists_maximal A
  let : Field (A ⧸ m) := Ideal.Quotient.field m
  have : Algebra.IsIntegral ℂ (A ⧸ m) := Algebra.IsIntegral.of_finite _ _
  have b := IsAlgClosed.algebraMap_bijective_of_isIntegral (k := ℂ) (K := A ⧸ m)
  exact ⟨(AlgEquiv.ofBijective (Algebra.ofId ℂ (A ⧸ m)) b).symm.toAlgHom.comp
    (Ideal.Quotient.mkₐ ℂ m)⟩

/-- Structure constants of a commutative algebra yield a character. -/
theorem character_of_constants {I : Type} [Fintype I] [DecidableEq I] [Nonempty I]
    (u : I → ℂ) (m : I → I → I → ℂ)
    (unit : ∀ j l, ∑ k, u k * m k j l = if j = l then 1 else 0)
    (comm : ∀ i j k, m i j k = m j i k)
    (assoc : ∀ i j l t, ∑ k, m i j k * m k l t = ∑ k, m j l k * m i k t) :
    ∃ c : I → ℂ, ∑ k, u k * c k = 1 ∧ ∀ i j, ∑ k, m i j k * c k = c i * c j := by
  let L (i : I) : Matrix I I ℂ := Matrix.of (m i)
  have prod (i j) : L j * L i = ∑ k, m i j k • L k := by
    ext l t
    simp only [Matrix.mul_apply, Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul, L,
      Matrix.of_apply]
    exact (assoc i j l t).symm
  have com (i j) : L i * L j = L j * L i := by
    rw [prod, prod]
    exact Finset.sum_congr rfl fun k _ => by rw [comm]
  have one : ∑ k, u k • L k = 1 := by
    ext j l
    simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul, L, Matrix.of_apply, unit,
      Matrix.one_apply]
  let S := Algebra.adjoin ℂ (Set.range L)
  have sc (x y : S) : x * y = y * x := Subtype.ext
    (Algebra.commute_of_mem_adjoin_of_forall_mem_commute y.2 (by
      rintro _ ⟨j,rfl⟩
      exact (Algebra.commute_of_mem_adjoin_of_forall_mem_commute x.2 (by
        rintro _ ⟨i,rfl⟩
        exact com j i)).symm))
  let : CommRing S := { (inferInstance : Ring S) with mul_comm := sc }
  obtain ⟨χ⟩ := exists_character S
  let q (i : I) : S := ⟨L i, Algebra.subset_adjoin ⟨i,rfl⟩⟩
  refine ⟨fun i => χ (q i), ?_, fun i j => ?_⟩
  · have e : ∑ k, u k • q k = (1 : S) := Subtype.ext
      ((map_sum S.val _ _).trans one)
    simpa only [map_sum, map_smul, map_one, smul_eq_mul] using congrArg χ e
  · have e : ∑ k, m i j k • q k = q j * q i := Subtype.ext
      ((map_sum S.val _ _).trans (prod i j).symm)
    have t := congrArg χ e
    simp only [map_sum, map_smul, map_mul, smul_eq_mul] at t
    rw [t, mul_comm]

omit [Fintype G] [DecidableEq G] in
/-- A commutative algebra of trivial flux in the center has a point. -/
theorem exists_point (B : TwistedDouble ω) [MonObj B] [IsCommMonObj B] [Nonempty B.1.I]
    (deg : ∀ i, B.1.deg i = 1) : Nonempty (Point B) := by
  have unit (j l : B.1.I) : ∑ k, (η[B]).f.mat () k * (μ[B]).f.mat (k,j) l =
      if j = l then 1 else 0 := by
    have e := congrArg (fun f => f.f.mat ((),j) l) (MonObj.one_mul B)
    have t : (∑ p : B.1.I × B.1.I, ((η[B]).f.mat () p.1 * (if j = p.2 then 1 else 0)) *
        (μ[B]).f.mat p l) = if j = l then ((1:ℂˣ) : ℂ) else 0 := e
    rw [Fintype.sum_prod_type] at t
    simpa only [mul_ite, mul_one, mul_zero, ite_mul, zero_mul, Finset.sum_ite_eq,
      Finset.mem_univ, ite_true, Units.val_one] using t
  have comm (i j k : B.1.I) : (μ[B]).f.mat (i,j) k = (μ[B]).f.mat (j,i) k := by
    have e := congrArg (fun f => f.f.mat (i,j) k) (IsCommMonObj.mul_comm B)
    refine Eq.trans e.symm ((Pointed.crossing B (μ[B]).f i j k).trans ?_)
    rw [deg, act_one]
    simp [Matrix.one_apply]
  have assoc (i j l t : B.1.I) : ∑ k, (μ[B]).f.mat (i,j) k * (μ[B]).f.mat (k,l) t =
      ∑ k, (μ[B]).f.mat (j,l) k * (μ[B]).f.mat (i,k) t := by
    have e := congrArg (fun f => f.f.mat ((i,j),l) t) (MonObj.mul_assoc B)
    refine (Pointed.left_entry (μ[B]).f (μ[B]).f (i,j) l t).symm.trans (e.trans ?_)
    refine (assoc_before B.1 B.1 B.1 B.1 (B.1 ◁ (μ[B]).f ≫ (μ[B]).f) i j l t).trans ?_
    rw [deg, deg, deg, first_one, Units.val_one, one_mul]
    exact Pointed.right_entry (μ[B]).f (μ[B]).f (j,l) i t
  obtain ⟨c,c1,cm⟩ := character_of_constants (fun k => (η[B]).f.mat () k)
    (fun i j k => (μ[B]).f.mat (i,j) k) unit comm assoc
  refine ⟨⟨⟨fun i _ => c i, fun i _ _ => deg i⟩, ?_, ?_⟩⟩
  · apply Map.ext
    rintro ⟨⟩ ⟨⟩
    exact c1
  · apply Map.ext
    rintro ⟨i,j⟩ ⟨⟩
    refine (cm i j).trans ?_
    change _ = ∑ p : Unit × Unit, (c i * c j) * (if p.2 = () then ((1:ℂˣ):ℂ) else 0)
    simp

theorem restrict_eq (X : TwistedDouble ω) (V : Graded ω) (f : X ⟶ obj V) :
    restrict f = f.f ≫ Electric.first V := by
  apply Map.ext
  intro i j
  change f.f.mat i (j,1) = ∑ p : V.I × G, f.f.mat i p * (if p = (j,1) then 1 else 0)
  rw [Fintype.sum_eq_single (j,1)]
  · rw [ite_eq_left rfl, mul_one]
  · intro p ne
    rw [ite_eq_right ne, mul_zero]

/-- The equivariant map induced by a point. -/
def induced {B : TwistedDouble ω} [MonObj B] (c : Point B) : B ⟶ Electric.bulk ω := lift c.hom

theorem induced_first {B : TwistedDouble ω} [MonObj B] (c : Point B) :
    (induced c).f ≫ (evaluate ω).hom = c.hom :=
  (restrict_eq _ _ _).symm.trans (restrict_lift _)

theorem induced_one {B : TwistedDouble ω} [MonObj B] (c : Point B) :
    η[B] ≫ induced c = η[Electric.bulk ω] := by
  apply (homEquiv _ (𝟙_ (Graded ω))).injective
  refine (restrict_eq _ _ _).trans (Eq.trans ?_ (restrict_eq _ _ _).symm)
  refine Eq.trans ?_ (evaluate ω).one.symm
  refine (Category.assoc _ _ _).trans ((congrArg (η[B].f ≫ ·) (induced_first c)).trans c.one)

theorem induced_mul {B : TwistedDouble ω} [MonObj B] (c : Point B) :
    μ[B] ≫ induced c = (induced c ⊗ₘ induced c) ≫ μ[Electric.bulk ω] := by
  apply (homEquiv _ (𝟙_ (Graded ω))).injective
  refine (restrict_eq _ _ _).trans (Eq.trans ?_ (restrict_eq _ _ _).symm)
  refine (Category.assoc _ _ _).trans ((congrArg (μ[B].f ≫ ·) (induced_first c)).trans ?_)
  refine c.mul.trans ?_
  refine Eq.trans ?_ (Category.assoc _ _ _).symm
  refine Eq.trans ?_ (congrArg (((induced c).f ⊗ₘ (induced c).f) ≫ ·) (evaluate ω).mul.symm)
  refine Eq.trans ?_ (Category.assoc _ _ _)
  refine congrArg (· ≫ (λ_ (𝟙_ (Graded ω))).hom) ?_
  refine Eq.trans ?_ (tensorHom_comp_tensorHom _ _ _ _).symm
  rw [induced_first]

variable (F : TwistedDouble ω ⥤ TwistedDouble ω) [F.IsEquivalence] [F.Braided]
  [F.Additive] [Functor.Linear ℂ F]

omit [Functor.Linear ℂ F] in
theorem induced_mono (c : Point (F.obj (Electric.bulk ω))) : Mono (induced c) := by
  rw [Preadditive.mono_iff_cancel_zero]
  intro Z f h
  by_contra nf
  let Y := F.objPreimage Z
  let e := F.objObjPreimageIso Z
  let g : Y ⟶ Electric.bulk ω := F.preimage (e.hom ≫ f)
  have hg : F.map g = e.hom ≫ f := F.map_preimage _
  have ne : g ≠ 0 := by
    intro z
    apply nf
    rw [z, F.map_zero] at hg
    exact (cancel_epi e.hom).mp (by rw [← hg, Limits.comp_zero])
  obtain ⟨s,hs⟩ := (Electric.algebra ω).toCondensableAlgebra.generates ne
  have im := congrArg F.map hs
  have key : F.map (Electric.bulk ω ◁ g ≫ μ[Electric.bulk ω]) ≫ induced c = 0 := by
    have m : F.map (Electric.bulk ω ◁ g ≫ μ[Electric.bulk ω]) =
        Functor.OplaxMonoidal.δ F _ _ ≫ F.obj (Electric.bulk ω) ◁ F.map g ≫
          μ[F.obj (Electric.bulk ω)] := by
      rw [Functor.obj.μ_def, F.map_comp, Functor.Monoidal.map_whiskerLeft]
      simp only [Category.assoc]
    rw [m, Category.assoc, Category.assoc, induced_mul, ← id_tensorHom,
      tensorHom_comp_tensorHom_assoc, hg, Category.assoc, h, Limits.comp_zero,
      show (𝟙 (F.obj (Electric.bulk ω)) ≫ induced c ⊗ₘ (0 : F.obj Y ⟶ Electric.bulk ω)) = 0 from
        MonoidalPreadditive.tensor_zero _, Limits.zero_comp, Limits.comp_zero]
  have z : induced c = 0 := by
    rw [← Category.id_comp (induced c), ← F.map_id]
    refine (congrArg (· ≫ induced c) im.symm).trans ?_
    refine (congrArg (· ≫ induced c) (F.map_comp _ _)).trans ?_
    refine (Category.assoc _ _ _).trans ((congrArg (F.map s ≫ ·) key).trans ?_)
    exact Limits.comp_zero
  have o := induced_one c
  rw [z, Limits.comp_zero] at o
  exact (Electric.algebra ω).unit_ne_zero o.symm

omit [Functor.Linear ℂ F] in
theorem preserves_card (X : TwistedDouble ω) :
    Fintype.card (F.obj X).1.I = Fintype.card X.1.I := by
  have h (i) : Simple (F.obj (FusionCategory.representative (C := TwistedDouble ω) i)) :=
    have := (modular (ω := ω)).simple i
    simple_obj F _
  choose p hp using fun i => @simple_label G _ ω _ _ _ (h i)
  exact Nat.cast_injective (R := ℝ)
    (ModularCategory.preserves_dimension F p (fun i => (hp i).some) X)

omit [F.IsEquivalence] [F.Braided] [F.Additive] [Functor.Linear ℂ F] in
theorem contract_whisker {B X Y : TwistedDouble ω} [MonObj B] (c : Point B) (f : X ⟶ B ⊗ Y) :
    contract (evaluate ω) (f ≫ induced c ▷ Y) = contract c f := by
  have e : (f ≫ induced c ▷ Y).f = f.f ≫ (induced c).f ▷ Y.1 := by
    simp only [Center.comp_f, Center.whiskerRight_f]
    rfl
  unfold contract
  rw [e]
  refine (Category.assoc _ _ _).trans (congrArg (f.f ≫ ·) ?_)
  refine (Category.assoc _ _ _).symm.trans (congrArg (· ≫ (λ_ Y.1).hom) ?_)
  exact (comp_whiskerRight _ _ _).symm.trans (congrArg (· ▷ Y.1) (induced_first c))

/-- A point of the image algebra puts the functor in general position. -/
def pointed (c : Point (F.obj (Electric.bulk ω))) : Pointed F where
  point := c
  card := preserves_card F
  bijective X Y := by
    have := induced_mono F c
    have sq : Fintype.card (F.obj (Electric.bulk ω)).1.I =
        Fintype.card (Electric.bulk ω).1.I := preserves_card F _
    have iso : IsIso (induced c) := by
      obtain ⟨r,hr⟩ := FusionCategory.mono_retraction (induced c)
      have m : (induced c).f.mat * r.f.mat = 1 := congrArg (fun f => f.f.mat) hr
      have m' : r.f.mat * (induced c).f.mat = 1 :=
        (Matrix.mul_eq_one_comm_of_card_eq _ _ _ sq).mp m
      exact ⟨r, hr, Center.ext _ _ (Map.ext (congrFun₂ m'))⟩
    have e (f : F.obj X ⟶ F.obj (Electric.bulk ω) ⊗ F.obj Y) :
        contract c f = contract (evaluate ω) (f ≫ induced c ▷ F.obj Y) := by
      refine Eq.trans ?_ (contract_whisker c f).symm
      rfl
    have w : (contract c : (F.obj X ⟶ F.obj (Electric.bulk ω) ⊗ F.obj Y) → _) =
        contract (evaluate ω) ∘ fun f => f ≫ induced c ▷ F.obj Y := funext e
    rw [w]
    refine Function.Bijective.comp ⟨contract_injective, fun m => ⟨hat m, contract_hat m⟩⟩ ⟨?_, ?_⟩
    · intro f g h
      exact (cancel_mono (induced c ▷ F.obj Y)).mp h
    · intro f
      exact ⟨f ≫ inv (induced c ▷ F.obj Y), by simp⟩

end
end WeylLib.Cohomology.TwistedDouble.Stabilizer
