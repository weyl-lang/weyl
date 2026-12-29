import WeylLib.TwistedDoubleDualityFunctor
import WeylLib.TwistedBoundaryAlgebra
import WeylLib.ModularObstructions

/-!
# Recognizing the electric boundary algebra

A commutative algebra on the object of the electric boundary has a character.
Its translates give a homomorphism to the functions on the group. For the image
of the electric algebra under a braided equivalence this is an isomorphism, so
an equivalence which preserves the electric multiplicities preserves the algebra.
-/

namespace WeylLib.Cohomology.TwistedDouble.Electric

open CategoryTheory MonoidalCategory Graded Twist Topo Induction
open scoped MonObj
open Functor.LaxMonoidal
noncomputable section

section Character

/-- A nonzero finite-dimensional commutative algebra over `ℂ` has a character. -/
theorem exists_character (A : Type) [CommRing A] [Algebra ℂ A] [Module.Finite ℂ A]
    [Nontrivial A] : Nonempty (A →ₐ[ℂ] ℂ) := by
  obtain ⟨m, hm⟩ := Ideal.exists_maximal A
  let : Field (A ⧸ m) := Ideal.Quotient.field m
  let e := IsAlgClosed.algebraMap_bijective_of_isIntegral (k := ℂ) (K := A ⧸ m)
  exact ⟨(AlgEquiv.ofBijective (Algebra.ofId ℂ (A ⧸ m)) e).symm.toAlgHom.comp
    (Ideal.Quotient.mkₐ ℂ m)⟩

/-- Coefficient vectors without the pointwise product. -/
private def Space (I : Type) := I → ℂ

private instance (I : Type) : AddCommGroup (Space I) := inferInstanceAs (AddCommGroup (I → ℂ))
private instance (I : Type) : Module ℂ (Space I) := inferInstanceAs (Module ℂ (I → ℂ))
private instance (I : Type) [Finite I] : Module.Finite ℂ (Space I) :=
  inferInstanceAs (Module.Finite ℂ (I → ℂ))
private instance (I : Type) [Nonempty I] : Nontrivial (Space I) :=
  inferInstanceAs (Nontrivial (I → ℂ))

variable {I : Type} [Fintype I] [DecidableEq I]

/-- Structure constants of a commutative algebra have a multiplicative functional. -/
theorem exists_functional [Nonempty I] (m : I → I → I → ℂ) (u : I → ℂ)
    (one : ∀ j k, ∑ a, u a * m a j k = if j = k then 1 else 0)
    (comm : ∀ i j k, m i j k = m j i k)
    (assoc : ∀ i j l k, ∑ a, m i j a * m a l k = ∑ a, m j l a * m i a k) :
    ∃ c : I → ℂ, (∑ a, u a * c a = 1) ∧ ∀ i j, ∑ a, m i j a * c a = c i * c j := by
  let prod : (I → ℂ) → (I → ℂ) → I → ℂ := fun v w k => ∑ i, ∑ j, v i * w j * m i j k
  have pc (v w) : prod v w = prod w v := by
    funext k
    change ∑ i, ∑ j, _ = ∑ i, ∑ j, _
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by
      rw [comm]; ring
  have po (v) : prod u v = v := by
    funext k
    change ∑ i, ∑ j, _ = _
    rw [Finset.sum_comm]
    calc
      _ = ∑ j, v j * ∑ a, u a * m a j k := Finset.sum_congr rfl fun j _ => by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun a _ => by ring
      _ = _ := by simp [one]
  have pa (v w x) : prod (prod v w) x = prod v (prod w x) := by
    funext k
    calc
      _ = ∑ l, ∑ i, ∑ j, v i * w j * x l * ∑ a, m i j a * m a l k := by
        change ∑ a, ∑ l, (∑ i, ∑ j, _) * _ * _ = _
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun l _ => ?_
        simp only [Finset.sum_mul, Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun a _ => by ring
      _ = ∑ l, ∑ i, ∑ j, v i * w j * x l * ∑ a, m j l a * m i a k := by simp only [assoc]
      _ = _ := by
        change _ = ∑ i, ∑ a, _ * (∑ j, ∑ l, _) * _
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => ?_
        simp only [Finset.sum_mul, Finset.mul_sum]
        conv_rhs => rw [Finset.sum_comm]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun j _ => ?_
        conv_rhs => rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun a _ => by ring
  have pl (v w x) : prod (v + w) x = prod v x + prod w x := by
    funext k
    change ∑ i, ∑ j, (v i + w i) * _ * _ = (∑ i, ∑ j, _) + ∑ i, ∑ j, _
    simp only [add_mul, Finset.sum_add_distrib]
  have pz (v) : prod 0 v = 0 := by
    funext k
    change ∑ i, ∑ j, 0 * _ * _ = 0
    simp
  have ps (r : ℂ) (v w) : prod (r • v) w = r • prod v w := by
    funext k
    change ∑ i, ∑ j, (r * v i) * _ * _ = r * ∑ i, ∑ j, _
    simp only [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  let ring : CommRing (Space I) :=
    { (inferInstance : AddCommGroup (Space I)) with
      mul := prod
      one := u
      mul_comm := pc
      mul_assoc := pa
      one_mul := po
      mul_one := fun v => (pc v u).trans (po v)
      left_distrib := fun a b c => (pc a (b + c)).trans ((pl b c a).trans
        (congrArg₂ (· + ·) (pc b a) (pc c a)))
      right_distrib := pl
      zero_mul := pz
      mul_zero := fun a => (pc a 0).trans (pz a) }
  let alg : Algebra ℂ (Space I) := Algebra.ofModule ps
    (fun r v w => (pc v (r • w)).trans ((ps r w v).trans (congrArg (r • ·) (pc w v))))
  obtain ⟨χ⟩ := exists_character (Space I)
  let l : (I → ℂ) →ₗ[ℂ] ℂ :=
    { toFun := fun v => χ (show Space I from v)
      map_add' := fun a b => χ.map_add (show Space I from a) (show Space I from b)
      map_smul' := fun r a => χ.toLinearMap.map_smul r (show Space I from a) }
  have expand (v : I → ℂ) : l v = ∑ a, v a * l (Pi.single a 1) := by
    conv_lhs => rw [← Finset.univ_sum_single v]
    rw [map_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [← smul_eq_mul, ← map_smul]
    congr 1
    ext b
    by_cases h : b = a
    · subst h; simp
    · simp [h]
  refine ⟨fun a => l (Pi.single a 1), ?_, fun i j => ?_⟩
  · rw [← expand]; exact χ.map_one
  · rw [← expand]
    refine (congrArg l ?_).trans (χ.map_mul (show Space I from Pi.single i 1) (show Space I from Pi.single j 1))
    funext k
    change m i j k = ∑ a, ∑ b, (Pi.single i 1 : I → ℂ) a * (Pi.single j 1 : I → ℂ) b * m a b k
    rw [Fintype.sum_eq_single i, Fintype.sum_eq_single j]
    · simp
    · intro b hb; simp [hb]
    · intro a ha; simp [ha]

end Character

variable {G : Type} [Group G] {ω : Twist G} [Fintype G] [DecidableEq G]

section Point
variable (A : TwistedDouble ω) [MonObj A] [IsCommMonObj A]

omit [Fintype G] [DecidableEq G] in
/-- A commutative algebra of trivial flux has a character on its underlying space. -/
theorem exists_point (flat : ∀ i, A.1.deg i = 1) [Nonempty A.1.I] :
    ∃ c : A.1.I → ℂ, (∑ a, η[A].f.mat () a * c a = 1) ∧
      ∀ i j, ∑ a, μ[A].f.mat (i, j) a * c a = c i * c j := by
  apply exists_functional (fun i j k => μ[A].f.mat (i, j) k) (fun a => η[A].f.mat () a)
  · intro j k
    have h := congrFun₂ (congrArg (fun f => f.f.mat) (MonObj.one_mul A)) ((), j) k
    change (∑ p : A.1.I × A.1.I, (η[A].f.mat () p.1 * (if j = p.2 then (1 : ℂ) else 0)) *
      μ[A].f.mat p k) = if j = k then (((1 : ℂˣ)) : ℂ) else 0 at h
    rw [Fintype.sum_prod_type] at h
    simpa using h
  · intro i j k
    have h := congrFun₂ (congrArg (fun f => f.f.mat) (IsCommMonObj.mul_comm A)) (i, j) k
    change (∑ p : A.1.I × A.1.I, (A.2.β A.1).hom.mat (i, j) p * μ[A].f.mat p k) = _ at h
    rw [← h, Fintype.sum_eq_single (j, i)]
    · rw [braid_entry, flat, act_one]
      simp
    · rintro ⟨a, b⟩ ne
      rw [braid_entry, flat, act_one]
      by_cases ha : j = a
      · have hb : i ≠ b := fun e => ne (by rw [ha, e])
        simp [hb]
      · simp [ha]
  · intro i j l k
    have h := congrFun₂ (congrArg (fun f => f.f.mat) (MonObj.mul_assoc A)) ((i, j), l) k
    have r := assoc_before A.1 A.1 A.1 A.1 (A.1 ◁ μ[A].f ≫ μ[A].f) i j l k
    rw [flat, flat, flat, first_one, Units.val_one, one_mul] at r
    have t := h.trans r
    change (∑ p : A.1.I × A.1.I, (μ[A].f.mat (i, j) p.1 * (if l = p.2 then (1 : ℂ) else 0)) *
      μ[A].f.mat p k) = ∑ p : A.1.I × A.1.I, ((if i = p.1 then (1 : ℂ) else 0) *
        μ[A].f.mat (j, l) p.2) * μ[A].f.mat p k at t
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type] at t
    simpa using t

/-- The homomorphism to functions on the group given by the translates of a character. -/
theorem exists_hom (flat : ∀ i, A.1.deg i = 1) [Nonempty A.1.I] :
    ∃ f : A ⟶ bulk ω, IsMonHom f := by
  obtain ⟨c, one, mult⟩ := exists_point A flat
  let r : A.1 ⟶ 𝟙_ (Graded ω) := ⟨fun i _ => c i, fun i _ _ => flat i⟩
  let f : A ⟶ bulk ω := (homEquiv A (𝟙_ (Graded ω))).symm r
  have e (i : A.1.I) : f.f.mat i ((), 1) = c i :=
    congrArg (fun g : A.1 ⟶ 𝟙_ (Graded ω) => g.mat i ()) ((homEquiv A _).apply_symm_apply r)
  refine ⟨f, ⟨Induction.ext fun i j => ?_, Induction.ext fun i j => ?_⟩⟩
  · change ∑ a, η[A].f.mat i a * f.f.mat a ((), 1) = 1
    simp only [e]
    exact one
  · obtain ⟨i, k⟩ := i
    change ∑ a, μ[A].f.mat (i, k) a * f.f.mat a ((), 1) =
      ∑ p : (Unit × G) × (Unit × G), (f.f.mat i p.1 * f.f.mat k p.2) *
        (if p.1.2 = p.2.2 ∧ p.2 = ((), 1) then (1 : ℂ) else 0)
    rw [Fintype.sum_eq_single (((), 1), ((), 1))]
    · rw [ite_eq_left ⟨rfl, rfl⟩, mul_one]
      simp only [e]
      exact (mult i k).trans (congrArg₂ (· * ·) (e i) (e k)).symm
    · rintro ⟨⟨⟨⟩, a⟩, p⟩ ne
      rw [ite_eq_right (by rintro ⟨h, rfl⟩; exact ne (by simp_all)), mul_zero]

end Point

/-- The electric algebra has no proper quotient: a homomorphism to an algebra
with nonzero unit is a monomorphism. -/
theorem mono_of_hom {Y : TwistedDouble ω} [MonObj Y] (g : bulk ω ⟶ Y) [IsMonHom g]
    (ne : η[Y] ≠ 0) : Mono g := by
  have row (t x : G) (y : Y.1.I) (h : ∀ y, g.f.mat ((), t) y = 0) : g.f.mat ((), t * x) y = 0 := by
    have e := congrFun₂ ((commute _ _ g.f).mp g.comm x) ((), t) y
    change ∑ a, g.f.mat ((), t) a * act Y x a y =
      ∑ p : Unit × G, act (bulk ω) x ((), t) p * g.f.mat p y at e
    have r : ∑ p : Unit × G, act (bulk ω) x ((), t) p * g.f.mat p y = g.f.mat ((), t * x) y := by
      refine (Fintype.sum_eq_single ((), t * x) ?_).trans ?_
      · rintro ⟨⟨⟩, a⟩ na
        refine (congrArg (· * _) (shift x t a)).trans ?_
        rw [ite_eq_right (fun e => na (by rw [e])), zero_mul]
      · refine (congrArg (· * _) (shift x t (t * x))).trans ?_
        rw [ite_eq_left rfl, one_mul]
        rfl
    rw [← r, ← e]
    exact Finset.sum_eq_zero fun a _ => by rw [h, zero_mul]
  have zero (t : G) (h : ∀ y, g.f.mat ((), t) y = 0) : False := by
    apply ne
    rw [← IsMonHom.one_hom g]
    apply Center.ext
    apply Map.ext
    intro i y
    change ∑ p : Unit × G, (1 : ℂ) * g.f.mat p y = 0
    refine Finset.sum_eq_zero fun p _ => ?_
    have := row t (t⁻¹ * p.2) y h
    rw [mul_inv_cancel_left] at this
    rw [one_mul]
    exact this
  refine Preadditive.mono_of_cancel_zero _ fun {Z} v hv => ?_
  apply Center.ext
  apply Map.ext
  rintro z ⟨⟨⟩, t⟩
  by_contra nz
  apply zero t
  intro y
  have hs (b : Y.1.I) : ∑ s : Unit × G, v.f.mat z s * g.f.mat s b = 0 :=
    congrFun₂ (congrArg (fun f => f.f.mat) hv) z b
  have mult (s : G) : (if s = t then g.f.mat ((), t) y else 0) =
      ∑ p : Y.1.I × Y.1.I, (g.f.mat ((), s) p.1 * g.f.mat ((), t) p.2) * μ[Y].f.mat p y := by
    have e := congrFun₂ (congrArg (fun f => f.f.mat) (IsMonHom.mul_hom g)) (((), s), ((), t)) y
    refine Eq.trans ?_ e
    exact (action_comp (V := 𝟙_ (Graded ω)) g s t () y).symm
  have total : v.f.mat z ((), t) * g.f.mat ((), t) y = 0 := by
    calc
      _ = ∑ s : Unit × G, v.f.mat z s * (if s.2 = t then g.f.mat ((), t) y else 0) := by
        rw [Fintype.sum_eq_single ((), t)]
        · rw [ite_eq_left rfl]
          rfl
        · rintro ⟨⟨⟩, a⟩ na
          rw [ite_eq_right (fun e => na (by rw [show a = t from e])), mul_zero]
      _ = ∑ p : Y.1.I × Y.1.I, (∑ s : Unit × G, v.f.mat z s * g.f.mat s p.1) *
          g.f.mat ((), t) p.2 * μ[Y].f.mat p y := by
        simp only [mult, Finset.mul_sum, Finset.sum_mul]
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl
          fun ⟨⟨⟩, s⟩ _ => by
            change v.f.mat z ((), s) * _ = v.f.mat z ((), s) * g.f.mat ((), s) p.1 * _ * _
            ring
      _ = 0 := Finset.sum_eq_zero fun p _ => by rw [hs, zero_mul, zero_mul]
  exact (mul_eq_zero.mp total).resolve_left nz

section Image
open scoped Obj
attribute [local instance] FusionCategory.homFinite

/-- The image of the electric algebra under a braided equivalence is determined
by its underlying object. -/
theorem unique (F : TwistedDouble ω ⥤ TwistedDouble ω) [F.Braided] [F.IsEquivalence]
    (e : F.obj (bulk ω) ≅ bulk ω) :
    Nonempty (F.mapMon.obj (Mon.mk (bulk ω)) ≅ Mon.mk (bulk ω)) := by
  have ec : e.hom.f.mat * e.inv.f.mat = 1 := congrArg (fun f => f.f.mat) e.hom_inv_id
  have ec' : e.inv.f.mat * e.hom.f.mat = 1 := congrArg (fun f => f.f.mat) e.inv_hom_id
  have flat (i) : (F.obj (bulk ω)).1.deg i = 1 := by
    have d := congrFun₂ ec i i
    rw [Matrix.one_apply_eq] at d
    obtain ⟨b, _, h⟩ := Finset.exists_ne_zero_of_sum_ne_zero (show
      ∑ b, e.hom.f.mat i b * e.inv.f.mat b i ≠ 0 from fun z => one_ne_zero (d.symm.trans z))
    exact (e.hom.f.preserves i b (left_ne_zero_of_mul h)).trans (neutral b.2)
  have : Nonempty (F.obj (bulk ω)).1.I := by
    have d : ∑ b, e.inv.f.mat ((), 1) b * e.hom.f.mat b ((), 1) = 1 :=
      (congrFun₂ ec' ((), 1) ((), 1)).trans (Matrix.one_apply_eq _)
    obtain ⟨b, _, _⟩ := Finset.exists_ne_zero_of_sum_ne_zero (show
      ∑ b, e.inv.f.mat ((), 1) b * e.hom.f.mat b ((), 1) ≠ 0 from
        fun z => one_ne_zero (d.symm.trans z))
    exact ⟨b⟩
  obtain ⟨f, hf⟩ : ∃ f : F.obj (bulk ω) ⟶ bulk ω, IsMonHom f := exists_hom _ flat
  obtain ⟨N, ⟨u⟩⟩ := (F.essImage_mapMon (M := Mon.mk (bulk ω))).mpr (Functor.EssSurj.mem_essImage (F := F) _)
  let f' : F.mapMon.obj (Mon.mk (bulk ω)) ⟶ Mon.mk (bulk ω) :=
    @Mon.Hom.mk _ _ _ (F.mapMon.obj (Mon.mk (bulk ω))) (Mon.mk (bulk ω)) f hf
  obtain ⟨g, hg⟩ := F.mapMon.map_surjective (f' ≫ u.inv)
  have ne : η[N.X] ≠ 0 := by
    intro z
    have a : η[(F.mapMon.obj N).X] = 0 := by
      change ε F ≫ F.map η[N.X] = 0
      rw [z, F.map_zero, Limits.comp_zero]
    have b := IsMonHom.one_hom u.hom.hom
    rw [a, Limits.zero_comp] at b
    exact one_ne_zero (congrFun₂ (congrArg (fun f => f.f.mat) b) () ((), 1)).symm
  have := mono_of_hom g.hom ne
  have h : f = F.map g.hom ≫ u.hom.hom := by
    have t := congrArg (fun v => Mon.Hom.hom v ≫ u.hom.hom) hg
    refine Eq.trans ?_ t.symm
    have c : u.inv.hom ≫ u.hom.hom = 𝟙 _ := congrArg Mon.Hom.hom u.inv_hom_id
    refine Eq.trans ?_ (show f ≫ u.inv.hom ≫ u.hom.hom = (f' ≫ u.inv).hom ≫ u.hom.hom from
      (Category.assoc f u.inv.hom u.hom.hom).symm)
    exact (Category.comp_id f).symm.trans (congrArg (f ≫ ·) c.symm)
  have : IsIso u.hom.hom := inferInstanceAs (IsIso ((Mon.forget _).map u.hom))
  have : Mono (F.map g.hom) := inferInstance
  have : Mono f := by rw [h]; exact @mono_comp _ _ _ _ _ _ this _ (@IsIso.mono_of_iso _ _ _ _ _ ‹IsIso u.hom.hom›)
  let v : F.obj (bulk ω) ⟶ F.obj (bulk ω) := f ≫ e.inv
  have inj : Function.Injective (Linear.rightComp ℂ (F.obj (bulk ω)) v) := fun a b h => (cancel_mono v).mp h
  obtain ⟨s, hs⟩ := (LinearMap.injective_iff_surjective.mp inj) (𝟙 _)
  have : IsSplitEpi v := ⟨⟨⟨s, hs⟩⟩⟩
  have : IsIso v := isIso_of_mono_of_isSplitEpi v
  have iso : IsIso f := by
    have t : f = v ≫ e.hom := by simp [v]
    rw [t]
    infer_instance
  exact ⟨Mon.mkIso (M := F.mapMon.obj (Mon.mk (bulk ω))) (N := Mon.mk (bulk ω)) (@asIso _ _ _ _ f iso)
    (IsMonHom.one_hom f) (IsMonHom.mul_hom f)⟩

end Image

/-- Two objects with the same multiplicities are isomorphic. -/
theorem iso_of_multiplicities {X Y : TwistedDouble ω}
    (h : ∀ i, Module.finrank ℂ (FusionCategory.representative (C := TwistedDouble ω) i ⟶ X) =
      Module.finrank ℂ (FusionCategory.representative (C := TwistedDouble ω) i ⟶ Y)) :
    Nonempty (X ≅ Y) := by
  let C := FusionCategory.representative (C := TwistedDouble ω)
  obtain ⟨n, f, ⟨a⟩⟩ := FusionCategory.decompose X
  obtain ⟨m, g, ⟨b⟩⟩ := FusionCategory.decompose Y
  have count {n : ℕ} (f : Fin n → Fin (FusionCategory.rank (TwistedDouble ω)))
      {Z : TwistedDouble ω} (e : Z ≅ ⨁ (fun i => C (f i))) (i) :
      Module.finrank ℂ (C i ⟶ Z) = Fintype.card {j // f j = i} := by
    rw [(Linear.homCongr ℂ (Iso.refl _) e).finrank_eq, (FusionCategory.toSum _ _).finrank_eq,
      Module.finrank_pi_fintype, Fintype.card_subtype, Finset.card_filter]
    refine Finset.sum_congr rfl fun j _ => ?_
    have := FusionCategory.simple (C := TwistedDouble ω) i
    have := FusionCategory.simple (C := TwistedDouble ω) (f j)
    by_cases h : f j = i
    · subst h
      rw [ite_eq_left rfl]
      exact finrank_endomorphism_simple_eq_one ℂ _
    · rw [ite_eq_right h]
      exact finrank_hom_simple_simple_eq_zero_of_not_iso ℂ
        (fun e => h (FusionCategory.distinct _ _ ⟨e⟩).symm)
  let fib (i) : {j // f j = i} ≃ {j // g j = i} :=
    Fintype.equivOfCardEq ((count f a i).symm.trans ((h i).trans (count g b i)))
  let e : Fin n ≃ Fin m := (Equiv.sigmaFiberEquiv f).symm.trans
    ((Equiv.sigmaCongrRight fib).trans (Equiv.sigmaFiberEquiv g))
  have he (j) : g (e j) = f j := (fib (f j) ⟨j, rfl⟩).property
  exact ⟨a ≪≫ Limits.biproduct.whiskerEquiv e (fun j => eqToIso (congrArg C (he j))) ≪≫ b.symm⟩

section Push
open Functor.OplaxMonoidal Functor.Monoidal
universe v v' u u'
variable {C : Type u} [Category.{v} C] [MonoidalCategory C] {D : Type u'} [Category.{v'} D]
  [MonoidalCategory D] (F : C ⥤ D) [F.Monoidal] {X : C} (m : X ⊗ X ⟶ X) (s : X ⟶ X ⊗ X)

theorem push_split (h : s ≫ m = 𝟙 X) :
    (F.map s ≫ δ F X X) ≫ Functor.LaxMonoidal.μ F X X ≫ F.map m = 𝟙 (F.obj X) := by
  rw [Category.assoc, δ_μ_assoc, ← F.map_comp, h, F.map_id]

theorem push_left (h : m ≫ s = (X ◁ s) ≫ (α_ X X X).inv ≫ (m ▷ X)) :
    (Functor.LaxMonoidal.μ F X X ≫ F.map m) ≫ F.map s ≫ δ F X X =
      (F.obj X ◁ (F.map s ≫ δ F X X)) ≫ (α_ _ _ _).inv ≫
        ((Functor.LaxMonoidal.μ F X X ≫ F.map m) ▷ F.obj X) := by
  have e := congrArg F.map h
  rw [F.map_comp, F.map_comp, F.map_comp, map_whiskerLeft, map_associator_inv,
    map_whiskerRight] at e
  rw [Category.assoc, ← Category.assoc (F.map m), e]
  simp only [Category.assoc, μ_δ_assoc, μ_δ, Category.comp_id, MonoidalCategory.whiskerLeft_comp,
    comp_whiskerRight]

theorem push_right (h : m ≫ s = (s ▷ X) ≫ (α_ X X X).hom ≫ (X ◁ m)) :
    (Functor.LaxMonoidal.μ F X X ≫ F.map m) ≫ F.map s ≫ δ F X X =
      ((F.map s ≫ δ F X X) ▷ F.obj X) ≫ (α_ _ _ _).hom ≫
        (F.obj X ◁ (Functor.LaxMonoidal.μ F X X ≫ F.map m)) := by
  have e := congrArg F.map h
  rw [F.map_comp, F.map_comp, F.map_comp, map_whiskerLeft, map_associator,
    map_whiskerRight] at e
  rw [Category.assoc, ← Category.assoc (F.map m), e]
  simp only [Category.assoc, μ_δ_assoc, μ_δ, Category.comp_id, MonoidalCategory.whiskerLeft_comp,
    comp_whiskerRight]

end Push

section Orbit
open Functor.OplaxMonoidal Functor.Monoidal
variable (F : TwistedDouble ω ⥤ TwistedDouble ω) [F.Braided] [F.IsEquivalence]
  [F.Additive] [F.Linear ℂ]

omit [F.Linear ℂ] in
/-- A braided equivalence preserves dimensions. -/
theorem dimension_image (X : TwistedDouble ω) :
    FusionCategory.fpdim (F.obj X) = FusionCategory.fpdim X := by
  have image (i : Fin (FusionCategory.rank (TwistedDouble ω))) :
      ∃ j, Nonempty (F.obj (FusionCategory.representative i) ≅
        FusionCategory.representative j) := by
    have := FusionCategory.simple (C := TwistedDouble ω) i
    have := simple_obj F (FusionCategory.representative i)
    exact simple_label _
  choose p hp using image
  exact ModularCategory.preserves_dimension (M := modular (ω := ω)) F p
    (fun i => (hp i).some) X

/-- The image of a Lagrangian algebra under a braided equivalence. -/
def push (A : LagrangianAlgebra (TwistedDouble ω)) : LagrangianAlgebra (TwistedDouble ω) where
  __ := F.mapCommMon.obj A.toCommMon
  connected := by
    refine Eq.trans ?_ A.connected
    exact ((LinearEquiv.ofBijective (F.mapLinearMap ℂ) ⟨F.map_injective, F.map_surjective⟩).trans
      (Linear.homCongr ℂ (εIso F).symm (Iso.refl _))).finrank_eq.symm
  splitMul := F.map A.splitMul ≫ δ F _ _
  split_id := push_split F _ _ A.split_id
  linear_left := push_left F _ _ A.linear_left
  linear_right := push_right F _ _ A.linear_right
  maximal := by
    change FusionCategory.fpdim (F.obj A.X) ^ 2 = _
    rw [dimension_image, A.maximal]

/-- The Lagrangian algebras obtained from the electric boundary by iterating a
braided equivalence. -/
def orbit : ℕ → LagrangianAlgebra (TwistedDouble ω)
  | 0 => algebra ω
  | k + 1 => push F (orbit k)

/-- Each algebra of the orbit is transported to the next one. -/
def orbitStep (k : ℕ) : F.mapMon.obj (Mon.mk (orbit F k).X) ≅ Mon.mk (orbit F (k + 1)).X :=
  Iso.refl _

variable {I : Type} (X : I → TwistedDouble ω) (π : I → I)
  (image : ∀ i, Nonempty (F.obj (X i) ≅ X (π i)))

include image in
/-- Multiplicities of the algebras in the orbit. -/
theorem orbit_multiplicity (k : ℕ) (i : I) :
    Module.finrank ℂ (X (π^[k] i) ⟶ (orbit F k).X) =
      Module.finrank ℂ (X i ⟶ (algebra ω).X) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [← ih, Function.iterate_succ_apply']
    exact ((LinearEquiv.ofBijective (F.mapLinearMap ℂ)
      ⟨F.map_injective, F.map_surjective⟩).trans
        (Linear.homCongr ℂ (image (π^[k] i)).some (Iso.refl _))).finrank_eq.symm

omit [Fintype G] [DecidableEq G] [F.Additive] [F.Linear ℂ] in
private theorem power (k : ℕ) (A : Mon (TwistedDouble ω)) :
    ∃ (E : TwistedDouble ω ⥤ TwistedDouble ω) (_ : E.Braided) (_ : E.IsEquivalence),
      Nonempty (E.mapMon.obj A ≅ (F.mapMon.obj)^[k] A) := by
  induction k with
  | zero => exact ⟨𝟭 _, inferInstance, inferInstance, ⟨Functor.mapMonIdIso.app A⟩⟩
  | succ k ih =>
    obtain ⟨E, _, _, ⟨e⟩⟩ := ih
    refine ⟨E ⋙ F, inferInstance, inferInstance, ⟨?_⟩⟩
    rw [Function.iterate_succ_apply']
    exact Functor.mapMonCompIso.app A ≪≫ F.mapMon.mapIso e

theorem orbit_mon (k : ℕ) :
    Mon.mk (orbit F k).X = (F.mapMon.obj)^[k] (Mon.mk (algebra ω).X) := by
  induction k with
  | zero => rfl
  | succ k ih => rw [Function.iterate_succ_apply', ← ih]; rfl

include image in
/-- The orbit closes as soon as the multiplicities do. -/
theorem orbit_closed (complete : ∀ Y : TwistedDouble ω, Simple Y → ∃ i, Nonempty (Y ≅ X i))
    (onto : Function.Surjective π) (m : ℕ)
    (same : ∀ i, Module.finrank ℂ (X (π^[m] i) ⟶ (algebra ω).X) =
      Module.finrank ℂ (X i ⟶ (algebra ω).X)) :
    Nonempty (Mon.mk (orbit F m).X ≅ Mon.mk (algebra ω).X) := by
  have object : Nonempty ((orbit F m).X ≅ bulk ω) := by
    apply iso_of_multiplicities
    intro r
    obtain ⟨j, ⟨e⟩⟩ := complete _ (FusionCategory.simple r)
    obtain ⟨i, rfl⟩ := onto.iterate m j
    rw [(Linear.homCongr ℂ e (Iso.refl _)).finrank_eq,
      (Linear.homCongr ℂ e (Iso.refl (bulk ω))).finrank_eq, orbit_multiplicity F X π image]
    exact (same i).symm
  obtain ⟨E, _, _, ⟨e⟩⟩ := power F m (Mon.mk (algebra ω).X)
  have e' := e ≪≫ eqToIso (orbit_mon F m).symm
  obtain ⟨u⟩ := unique E ((Mon.forget _).mapIso e' ≪≫ object.some)
  exact ⟨e'.symm ≪≫ u⟩

end Orbit

end
end WeylLib.Cohomology.TwistedDouble.Electric
