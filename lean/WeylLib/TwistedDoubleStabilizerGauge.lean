import WeylLib.TwistedDoubleStabilizerFrame

/-!
# An autoequivalence with a point of the image algebra is a gauge automorphism

The scalars comparing products of transported bases form a 2-cochain.
Associativity gives its coboundary equation, the unit object normalizes it,
and the braiding identifies the half-braidings of the image.
-/
namespace WeylLib.Cohomology.TwistedDouble.Stabilizer
open CategoryTheory MonoidalCategory Graded Twist Topo Induction Topo.CentralPoint
open scoped MonObj
noncomputable section
attribute [local instance] Functor.monObjObj
variable {G : Type} [Group G] {ω : Twist G} [Fintype G] [DecidableEq G]
variable {X Y Z W : TwistedDouble ω}

namespace Pointed
variable {F : TwistedDouble ω ⥤ TwistedDouble ω} [F.Braided] (P : Pointed F)
variable [F.Additive] [Functor.Linear ℂ F] [F.Faithful]

theorem coframe_support (X : TwistedDouble ω) (l : (F.obj X).1.I) (i : X.1.I)
    (h : P.coframe X l i ≠ 0) : (F.obj X).1.deg l = P.shift (X.1.deg i) :=
  (P.act (coline X i)).preserves _ _ (left_ne_zero_of_mul h)

attribute [local irreducible] raw frame coframe site

theorem frame_map (h : X ⟶ Y) : P.frame X * (F.map h).f.mat = h.f.mat * P.frame Y := by
  rw [P.frame_natural h.f, P.act_map]

theorem join_after (n : (F.obj (X ⊗ Y)).1 ⟶ (F.obj Z).1) (i : X.1.I) (j : Y.1.I)
    (q : (F.obj Z).1.I) : (P.join X Y ≫ n).mat (i,j) q =
      P.raw (X.1.deg i) (Y.1.deg j) * (P.frame (X ⊗ Y) * n.mat) (i,j) q := by
  change (∑ p, (P.join X Y).mat (i,j) p * n.mat p q) =
    _ * ∑ p, P.frame (X ⊗ Y) (i,j) p * n.mat p q
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun p _ =>
    (congrArg (· * n.mat p q) (P.join_eq X Y i j p)).trans (mul_assoc _ _ _)

theorem join_left {V T U : Graded ω} (v : V ⟶ T) (n : (F.obj (X ⊗ Y)).1 ⊗ T ⟶ U)
    (i : X.1.I) (j : Y.1.I) (k : V.I) (q : U.I) :
    ((P.join X Y ⊗ₘ v) ≫ n).mat ((i,j),k) q =
      P.raw (X.1.deg i) (Y.1.deg j) * ((P.frameMap (X ⊗ Y) ⊗ₘ v) ≫ n).mat ((i,j),k) q := by
  change (∑ p : (F.obj (X ⊗ Y)).1.I × T.I, ((P.join X Y).mat (i,j) p.1 * v.mat k p.2) * n.mat p q) =
    _ * ∑ p : (F.obj (X ⊗ Y)).1.I × T.I, (P.frame (X ⊗ Y) (i,j) p.1 * v.mat k p.2) * n.mat p q
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  refine (congrArg (fun z => z * v.mat k p.2 * n.mat p q) (P.join_eq X Y i j p.1)).trans ?_
  ring

theorem join_right {V T U : Graded ω} (v : V ⟶ T) (n : T ⊗ (F.obj (X ⊗ Y)).1 ⟶ U)
    (i : X.1.I) (j : Y.1.I) (k : V.I) (q : U.I) :
    ((v ⊗ₘ P.join X Y) ≫ n).mat (k,(i,j)) q =
      P.raw (X.1.deg i) (Y.1.deg j) * ((v ⊗ₘ P.frameMap (X ⊗ Y)) ≫ n).mat (k,(i,j)) q := by
  change (∑ p : T.I × (F.obj (X ⊗ Y)).1.I, (v.mat k p.1 * (P.join X Y).mat (i,j) p.2) * n.mat p q) =
    _ * ∑ p : T.I × (F.obj (X ⊗ Y)).1.I, (v.mat k p.1 * P.frame (X ⊗ Y) (i,j) p.2) * n.mat p q
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  refine (congrArg (fun z => v.mat k p.1 * z * n.mat p q) (P.join_eq X Y i j p.2)).trans ?_
  ring

theorem join_assoc (X Y Z : TwistedDouble ω) :
    ((P.join X Y ⊗ₘ P.frameMap Z) ≫ laxator F (X ⊗ Y) Z) ≫ (F.map (α_ X Y Z).hom).f =
      (α_ (push P.shift X.1) (push P.shift Y.1) (push P.shift Z.1)).hom ≫
        (P.frameMap X ⊗ₘ P.join Y Z) ≫ laxator F X (Y ⊗ Z) := by
  have nat := congrArg (fun f => f.f) (Functor.LaxMonoidal.associativity F X Y Z)
  have a : (P.join X Y ⊗ₘ P.frameMap Z) =
      ((P.frameMap X ⊗ₘ P.frameMap Y) ⊗ₘ P.frameMap Z) ≫ laxator F X Y ▷ (F.obj Z).1 := by
    rw [← tensorHom_id, tensorHom_comp_tensorHom, Category.comp_id]; rfl
  have b : (P.frameMap X ⊗ₘ P.join Y Z) =
      (P.frameMap X ⊗ₘ (P.frameMap Y ⊗ₘ P.frameMap Z)) ≫ (F.obj X).1 ◁ laxator F Y Z := by
    rw [← id_tensorHom, tensorHom_comp_tensorHom, Category.comp_id]; rfl
  rw [a, b]
  refine (Category.assoc _ _ _).trans ((Category.assoc _ _ _).trans
    ((congrArg (((P.frameMap X ⊗ₘ P.frameMap Y) ⊗ₘ P.frameMap Z) ≫ ·) nat).trans ?_))
  refine (Category.assoc _ _ _).symm.trans ?_
  refine (congrArg (· ≫ _) (associator_naturality _ _ _)).trans ?_
  refine (Category.assoc _ _ _).trans ?_
  exact congrArg ((α_ _ _ _).hom ≫ ·) (Category.assoc _ _ _).symm

theorem assoc_left (X Y Z : TwistedDouble ω) (i : X.1.I) (j : Y.1.I) (k : Z.1.I)
    (q : (F.obj (X ⊗ (Y ⊗ Z))).1.I) :
    (((P.join X Y ⊗ₘ P.frameMap Z) ≫ laxator F (X ⊗ Y) Z) ≫ (F.map (α_ X Y Z).hom).f).mat
      ((i,j),k) q = P.raw (X.1.deg i) (Y.1.deg j) *
        (P.raw (X.1.deg i * Y.1.deg j) (Z.1.deg k) *
          ((ω.phase (X.1.deg i) (Y.1.deg j) (Z.1.deg k) : ℂ) *
            P.frame (X ⊗ (Y ⊗ Z)) (i,(j,k)) q)) := by
  rw [Category.assoc]
  refine (P.join_left (P.frameMap Z) _ i j k q).trans (congrArg (_ * ·) ?_)
  rw [← Category.assoc]
  refine (P.join_after (X := X ⊗ Y) (Y := Z) (F.map (α_ X Y Z).hom).f (i,j) k q).trans ?_
  refine congrArg (_ * ·) ?_
  refine (congrFun₂ (P.frame_map (α_ X Y Z).hom) ((i,j),k) q).trans ?_
  change (∑ p, (if (i,(j,k)) = p then
    (ω.phase (X.1.deg i) (Y.1.deg j) (Z.1.deg k) : ℂ) else 0) * P.frame (X ⊗ (Y ⊗ Z)) p q) = _
  simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  rfl

theorem assoc_right (X Y Z : TwistedDouble ω) (i : X.1.I) (j : Y.1.I) (k : Z.1.I)
    (q : (F.obj (X ⊗ (Y ⊗ Z))).1.I) :
    ((α_ (push P.shift X.1) (push P.shift Y.1) (push P.shift Z.1)).hom ≫
        (P.frameMap X ⊗ₘ P.join Y Z) ≫ laxator F X (Y ⊗ Z)).mat ((i,j),k) q =
      (ω.phase (P.shift (X.1.deg i)) (P.shift (Y.1.deg j)) (P.shift (Z.1.deg k)) : ℂ) *
        (P.raw (Y.1.deg j) (Z.1.deg k) * (P.raw (X.1.deg i) (Y.1.deg j * Z.1.deg k) *
          P.frame (X ⊗ (Y ⊗ Z)) (i,(j,k)) q)) := by
  refine (assoc_before (push P.shift X.1) (push P.shift Y.1) (push P.shift Z.1)
    (F.obj (X ⊗ (Y ⊗ Z))).1 ((P.frameMap X ⊗ₘ P.join Y Z) ≫ laxator F X (Y ⊗ Z))
    i j k q).trans (congrArg (_ * ·) ?_)
  refine (P.join_right (P.frameMap X) (laxator F X (Y ⊗ Z)) j k i q).trans
    (congrArg (_ * ·) ?_)
  exact P.join_eq X (Y ⊗ Z) i (j,k) q

theorem raw_coboundary (g h k : G) :
    P.raw g h * P.raw (g*h) k * (ω.phase g h k : ℂ) =
      (ω.phase (P.shift g) (P.shift h) (P.shift k) : ℂ) * P.raw h k * P.raw g (h*k) := by
  have key (X Y Z : TwistedDouble ω) (i : X.1.I) (j : Y.1.I) (k : Z.1.I) :
      P.raw (X.1.deg i) (Y.1.deg j) * P.raw (X.1.deg i * Y.1.deg j) (Z.1.deg k) *
        (ω.phase (X.1.deg i) (Y.1.deg j) (Z.1.deg k) : ℂ) =
      (ω.phase (P.shift (X.1.deg i)) (P.shift (Y.1.deg j)) (P.shift (Z.1.deg k)) : ℂ) *
        P.raw (Y.1.deg j) (Z.1.deg k) * P.raw (X.1.deg i) (Y.1.deg j * Z.1.deg k) := by
    obtain ⟨q,hq⟩ := P.frame_row (X ⊗ (Y ⊗ Z)) (i,(j,k))
    have t := (P.assoc_left X Y Z i j k q).symm.trans
      ((congrArg (fun m : (push P.shift X.1 ⊗ push P.shift Y.1) ⊗ push P.shift Z.1 ⟶ _ =>
        m.mat ((i,j),k) q) (P.join_assoc X Y Z)).trans (P.assoc_right X Y Z i j k q))
    apply mul_right_cancel₀ hq
    linear_combination t
  have t := key ω.regularObject ω.regularObject ω.regularObject (base ω g) (base ω h) (base ω k)
  simpa only [base_deg] using t

/-- The value of the cochain at the identity. -/
def origin : ℂ := (P.frame (𝟙_ (TwistedDouble ω)) * (Functor.OplaxMonoidal.η F).f.mat) () ()

theorem frame_unit (q : (F.obj (𝟙_ (TwistedDouble ω))).1.I) :
    P.frame (𝟙_ (TwistedDouble ω)) () q =
      P.origin * (Functor.LaxMonoidal.ε F).f.mat () q := by
  have e : (Functor.OplaxMonoidal.η F).f.mat * (Functor.LaxMonoidal.ε F).f.mat = 1 :=
    congrArg (fun f => f.f.mat) (Functor.Monoidal.η_ε F)
  have h : P.frame (𝟙_ (TwistedDouble ω)) =
      P.frame (𝟙_ (TwistedDouble ω)) * (Functor.OplaxMonoidal.η F).f.mat *
        (Functor.LaxMonoidal.ε F).f.mat := by
    rw [Matrix.mul_assoc, e, Matrix.mul_one]
  refine (congrFun₂ h () q).trans ?_
  change (∑ p : Unit, (P.frame (𝟙_ (TwistedDouble ω)) *
    (Functor.OplaxMonoidal.η F).f.mat) () p * _) = _
  exact Fintype.sum_unique _

theorem raw_left (h : G) : P.raw 1 h = P.origin := by
  let R := ω.regularObject
  let I := 𝟙_ (TwistedDouble ω)
  obtain ⟨q,hq⟩ := P.frame_row R (base ω h)
  have nat := congrArg (fun f => f.f.mat) (Functor.LaxMonoidal.left_unitality F R)
  let n := laxator F I R ≫ (F.map (λ_ R).hom).f
  have a : (P.join I R ≫ (F.map (λ_ R).hom).f).mat ((), base ω h) q =
      P.raw 1 h * P.frame R (base ω h) q := by
    refine (P.join_after (X := I) (Y := R) (F.map (λ_ R).hom).f () (base ω h) q).trans ?_
    refine congrArg₂ (· * ·) (congrArg (P.raw 1) (base_deg h)) ?_
    refine (congrFun₂ (P.frame_map (λ_ R).hom) ((), base ω h) q).trans ?_
    change (∑ p, (if base ω h = p then ((1:ℂˣ) : ℂ) else 0) * P.frame R p q) = _
    simp
  have b : (P.join I R ≫ (F.map (λ_ R).hom).f).mat ((), base ω h) q =
      P.origin * P.frame R (base ω h) q := by
    have c : (P.join I R ≫ (F.map (λ_ R).hom).f) = (P.frameMap I ⊗ₘ P.frameMap R) ≫ n :=
      Category.assoc _ _ _
    rw [c]
    change (∑ p : (F.obj I).1.I × (F.obj R).1.I,
      (P.frame I () p.1 * P.frame R (base ω h) p.2) * n.mat p q) = _
    have m (r : (F.obj R).1.I) : (∑ p, (Functor.LaxMonoidal.ε F).f.mat () p * n.mat (p,r) q) =
        if r = q then 1 else 0 := by
      have z := congrFun₂ nat ((), r) q
      have z' : (if r = q then ((1:ℂˣ) : ℂ) else 0) =
          ∑ p : (F.obj I).1.I × (F.obj R).1.I, ((Functor.LaxMonoidal.ε F).f.mat () p.1 *
            (if r = p.2 then 1 else 0)) * n.mat p q := z
      rw [Fintype.sum_prod_type] at z'
      simp only [mul_ite, mul_one, mul_zero, ite_mul, zero_mul, Finset.sum_ite_eq,
        Finset.mem_univ, ite_true, Units.val_one] at z'
      exact z'.symm
    rw [Fintype.sum_prod_type, Finset.sum_comm]
    calc
      _ = ∑ r, P.origin * P.frame R (base ω h) r *
          ∑ p, (Functor.LaxMonoidal.ε F).f.mat () p * n.mat (p,r) q := by
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [P.frame_unit]
        ring
      _ = _ := by simp only [m, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq',
        Finset.mem_univ, ite_true]
  exact mul_right_cancel₀ hq (a.symm.trans b)

theorem raw_right (h : G) : P.raw h 1 = P.origin := by
  let R := ω.regularObject
  let I := 𝟙_ (TwistedDouble ω)
  obtain ⟨q,hq⟩ := P.frame_row R (base ω h)
  have nat := congrArg (fun f => f.f.mat) (Functor.LaxMonoidal.right_unitality F R)
  let n := laxator F R I ≫ (F.map (ρ_ R).hom).f
  have a : (P.join R I ≫ (F.map (ρ_ R).hom).f).mat (base ω h, ()) q =
      P.raw h 1 * P.frame R (base ω h) q := by
    refine (P.join_after (X := R) (Y := I) (F.map (ρ_ R).hom).f (base ω h) () q).trans ?_
    refine congrArg₂ (· * ·) (congrArg (P.raw · 1) (base_deg h)) ?_
    refine (congrFun₂ (P.frame_map (ρ_ R).hom) (base ω h, ()) q).trans ?_
    change (∑ p, (if base ω h = p then ((1:ℂˣ) : ℂ) else 0) * P.frame R p q) = _
    simp
  have b : (P.join R I ≫ (F.map (ρ_ R).hom).f).mat (base ω h, ()) q =
      P.origin * P.frame R (base ω h) q := by
    have c : (P.join R I ≫ (F.map (ρ_ R).hom).f) = (P.frameMap R ⊗ₘ P.frameMap I) ≫ n :=
      Category.assoc _ _ _
    rw [c]
    change (∑ p : (F.obj R).1.I × (F.obj I).1.I,
      (P.frame R (base ω h) p.1 * P.frame I () p.2) * n.mat p q) = _
    have m (r : (F.obj R).1.I) : (∑ p, (Functor.LaxMonoidal.ε F).f.mat () p * n.mat (r,p) q) =
        if r = q then 1 else 0 := by
      have z := congrFun₂ nat (r, ()) q
      have z' : (if r = q then ((1:ℂˣ) : ℂ) else 0) =
          ∑ p : (F.obj R).1.I × (F.obj I).1.I, ((if r = p.1 then 1 else 0) *
            (Functor.LaxMonoidal.ε F).f.mat () p.2) * n.mat p q := z
      rw [Fintype.sum_prod_type, Finset.sum_comm] at z'
      simp only [ite_mul, one_mul, zero_mul, Finset.sum_ite_eq,
        Finset.mem_univ, ite_true, Units.val_one] at z'
      exact z'.symm
    rw [Fintype.sum_prod_type]
    calc
      _ = ∑ r, P.origin * P.frame R (base ω h) r *
          ∑ p, (Functor.LaxMonoidal.ε F).f.mat () p * n.mat (r,p) q := by
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [P.frame_unit]
        ring
      _ = _ := by simp only [m, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq',
        Finset.mem_univ, ite_true]
  exact mul_right_cancel₀ hq (a.symm.trans b)

theorem origin_ne : P.origin ≠ 0 := P.raw_left 1 ▸ P.raw_ne 1 1

variable [F.Full]

/-- The gauge automorphism read off from the transported lines. -/
def gauge : GaugeAuto ω where
  e := MulEquiv.ofBijective (MonoidHom.mk' P.shift P.shift_mul)
    (Finite.injective_iff_bijective.mp P.shift_injective)
  «η» g h := Units.mk0 (P.raw g h / P.origin) (div_ne_zero (P.raw_ne g h) P.origin_ne)
  left g := Units.ext (by
    rw [Units.val_mk0, raw_left, div_self P.origin_ne]; rfl)
  right g := Units.ext (by
    rw [Units.val_mk0, raw_right, div_self P.origin_ne]; rfl)
  coboundary g h k := Units.ext (by
    have e := P.raw_coboundary g h k
    simp only [Units.val_mul, Units.val_mk0]
    change _ = (ω.phase (P.shift g) (P.shift h) (P.shift k) : ℂ) * _ * _
    have nz := P.origin_ne
    field_simp
    linear_combination e)

theorem gauge_apply (g : G) : P.gauge.e g = P.shift g := rfl

theorem gauge_cochain (g h : G) : (P.gauge.η g h : ℂ) = P.raw g h / P.origin := rfl

omit [Fintype G] [DecidableEq G] in
theorem left_entry {U V T W : Graded ω} (f : U ⟶ V) (n : V ⊗ T ⟶ W) (i : U.I) (j : T.I)
    (q : W.I) : (f ▷ T ≫ n).mat (i,j) q = ∑ l, f.mat i l * n.mat (l,j) q := by
  change (∑ p : V.I × T.I, (f.mat i p.1 * (if j = p.2 then (1:ℂ) else 0)) * n.mat p q) = _
  simp [Fintype.sum_prod_type, mul_ite, ite_mul]

omit [Fintype G] [DecidableEq G] in
theorem right_entry {U V T W : Graded ω} (f : U ⟶ V) (n : T ⊗ V ⟶ W) (i : U.I) (j : T.I)
    (q : W.I) : (T ◁ f ≫ n).mat (j,i) q = ∑ l, f.mat i l * n.mat (j,l) q := by
  change (∑ p : T.I × V.I, ((if j = p.1 then (1:ℂ) else 0) * f.mat i p.2) * n.mat p q) = _
  simp [Fintype.sum_prod_type, ite_mul]

omit [Fintype G] [DecidableEq G] in
theorem crossing (X : TwistedDouble ω) {T W : Graded ω} (n : T ⊗ X.1 ⟶ W) (i : X.1.I) (j : T.I)
    (q : W.I) : ((X.2.β T).hom ≫ n).mat (i,j) q =
      ∑ l, TwistedDouble.act X (T.deg j) i l * n.mat (j,l) q := by
  change (∑ p : T.I × X.1.I, (X.2.β T).hom.mat (i,j) p * n.mat p q) = _
  simp [Fintype.sum_prod_type, braid_entry, ite_mul]

omit [F.Full] in
theorem crossing_frame (X Y : TwistedDouble ω) (i : X.1.I) (j : Y.1.I)
    (q : (F.obj (Y ⊗ X)).1.I) : ((β_ X Y).hom.f.mat * P.frame (Y ⊗ X)) (i,j) q =
      ∑ l, TwistedDouble.act X (Y.1.deg j) i l * P.frame (Y ⊗ X) (j,l) q := by
  change (∑ p : Y.1.I × X.1.I, (X.2.β Y.1).hom.mat (i,j) p * P.frame (Y ⊗ X) p q) = _
  simp [Fintype.sum_prod_type, braid_entry, ite_mul]

omit [F.Full] in
theorem braid_left (X Y : TwistedDouble ω) (i : X.1.I) (j : Y.1.I) (q : (F.obj (Y ⊗ X)).1.I) :
    (P.join X Y ≫ (F.map (β_ X Y).hom).f).mat (i,j) q =
      ∑ k, (P.raw (X.1.deg i) (Y.1.deg j) * TwistedDouble.act X (Y.1.deg j) i k) *
        P.frame (Y ⊗ X) (j,k) q := by
  refine (P.join_after (F.map (β_ X Y).hom).f i j q).trans ?_
  refine (congrArg (_ * ·) ((congrFun₂ (P.frame_map (β_ X Y).hom) (i,j) q).trans
    (P.crossing_frame X Y i j q))).trans ?_
  refine (Finset.mul_sum _ _ _).trans (Finset.sum_congr rfl fun k _ => ?_)
  exact (mul_assoc _ _ _).symm

omit [F.Full] in
theorem slide_entry (X Y : TwistedDouble ω) (k : X.1.I) (j : Y.1.I) (q : (F.obj (Y ⊗ X)).1.I) :
    (∑ l, P.frame X k l * ((P.frameMap Y ⊗ₘ 𝟙 (F.obj X).1) ≫ laxator F Y X).mat (j,l) q) =
      P.raw (Y.1.deg j) (X.1.deg k) * P.frame (Y ⊗ X) (j,k) q := by
  have u : P.join Y X = push P.shift Y.1 ◁ P.frameMap X ≫
      (P.frameMap Y ⊗ₘ 𝟙 (F.obj X).1) ≫ laxator F Y X := by
    unfold join
    rw [tensorHom_def', ← tensorHom_id]
    exact Category.assoc _ _ _
  refine (right_entry (P.frameMap X) ((P.frameMap Y ⊗ₘ 𝟙 (F.obj X).1) ≫ laxator F Y X)
    k j q).symm.trans ?_
  refine (congrArg (fun m : push P.shift Y.1 ⊗ push P.shift X.1 ⟶ _ => m.mat (j,k) q)
    u.symm).trans ?_
  exact P.join_eq Y X j k q

omit [F.Full] in
theorem braid_right (X Y : TwistedDouble ω) (i : X.1.I) (j : Y.1.I) (q : (F.obj (Y ⊗ X)).1.I) :
    (P.join X Y ≫ (F.map (β_ X Y).hom).f).mat (i,j) q =
      ∑ k, ((P.frame X * TwistedDouble.act (F.obj X) (P.shift (Y.1.deg j)) * P.coframe X) i k *
        P.raw (Y.1.deg j) (X.1.deg k)) * P.frame (Y ⊗ X) (j,k) q := by
  let act' := TwistedDouble.act (F.obj X) (P.shift (Y.1.deg j))
  let M := P.frame X * act' * P.coframe X
  have hM : P.frame X * act' = M * P.frame X := by
    change _ = _ * P.coframe X * P.frame X
    rw [Matrix.mul_assoc _ (P.coframe X), P.coframe_frame, Matrix.mul_one]
  let n := (P.frameMap Y ⊗ₘ 𝟙 (F.obj X).1) ≫ laxator F Y X
  have e : P.join X Y ≫ (F.map (β_ X Y).hom).f =
      P.frameMap X ▷ push P.shift Y.1 ≫ ((F.obj X).2.β (push P.shift Y.1)).hom ≫ n := by
    have nat := congrArg (fun f => f.f) (Functor.LaxBraided.braided (F := F) X Y)
    have s := (F.obj X).2.naturality (P.frameMap Y)
    refine (Category.assoc _ _ _).trans ((congrArg (_ ≫ ·) nat).trans ?_)
    rw [tensorHom_def]
    refine (Category.assoc _ _ _).trans (congrArg (_ ≫ ·) ?_)
    refine (Category.assoc _ _ _).symm.trans ((congrArg (· ≫ _) s).trans ?_)
    rw [← tensorHom_id]
    exact Category.assoc _ _ _
  rw [e]
  calc
    _ = ∑ l, P.frame X i l * ∑ m, act' l m * n.mat (j,m) q := by
      refine (left_entry (P.frameMap X) (((F.obj X).2.β (push P.shift Y.1)).hom ≫ n)
        i j q).trans ?_
      exact Finset.sum_congr rfl fun l _ => congrArg (_ * ·) (crossing (F.obj X) n l j q)
    _ = ∑ m, (P.frame X * act') i m * n.mat (j,m) q := by
      simp only [Matrix.mul_apply, Finset.mul_sum, Finset.sum_mul, mul_assoc]
      exact Finset.sum_comm
    _ = ∑ k, M i k * ∑ m, P.frame X k m * n.mat (j,m) q := by
      rw [hM]
      simp only [Matrix.mul_apply, Finset.mul_sum, Finset.sum_mul, mul_assoc]
      exact Finset.sum_comm
    _ = _ := Finset.sum_congr rfl fun k _ =>
      (congrArg (M i k * ·) (P.slide_entry X Y k j q)).trans (mul_assoc _ _ _).symm

omit [F.Full] in
theorem frame_cancel_right (X Y : TwistedDouble ω) (j : Y.1.I) {v w : X.1.I → ℂ}
    (h : ∀ q, ∑ k, v k * P.frame (Y ⊗ X) (j,k) q = ∑ k, w k * P.frame (Y ⊗ X) (j,k) q) :
    v = w := by
  have ext (u : X.1.I → ℂ) (q) : (∑ p : Y.1.I × X.1.I, (if p.1 = j then u p.2 else 0) *
      P.frame (Y ⊗ X) p q) = ∑ k, u k * P.frame (Y ⊗ X) (j,k) q := by
    rw [Fintype.sum_prod_type, Fintype.sum_eq_single j (fun a ne => by simp [ne])]
    simp only [ite_true]
  have c := P.frame_cancel (Y ⊗ X) (v := fun p : Y.1.I × X.1.I => if p.1 = j then v p.2 else 0)
    (w := fun p : Y.1.I × X.1.I => if p.1 = j then w p.2 else 0)
    (fun q => (ext v q).trans ((h q).trans (ext w q).symm))
  funext k
  have d := congrFun c (j,k)
  simpa only [ite_true] using d

omit [F.Full] in
/-- The half-braiding of the image in the transported basis. -/
theorem braid (X : TwistedDouble ω) (h : G) (i k : X.1.I) :
    P.raw (X.1.deg i) h * TwistedDouble.act X h i k =
      (P.frame X * TwistedDouble.act (F.obj X) (P.shift h) * P.coframe X) i k *
        P.raw h (X.1.deg k) := by
  have key (Y : TwistedDouble ω) (j : Y.1.I) := congrFun (P.frame_cancel_right X Y j
    (fun q => (P.braid_left X Y i j q).symm.trans (P.braid_right X Y i j q))) k
  have t := key ω.regularObject (base ω h)
  simpa only [base_deg] using t

/-- The transported basis intertwines the half-braidings of the gauge functor. -/
theorem frame_act (X : TwistedDouble ω) (g : G) :
    P.frame X * TwistedDouble.act (F.obj X) g =
      TwistedDouble.act (P.gauge.centerObj X) g * P.frame X := by
  obtain ⟨h,rfl⟩ := P.gauge.e.surjective g
  rw [P.gauge_apply]
  have e : P.frame X * TwistedDouble.act (F.obj X) (P.shift h) * P.coframe X =
      TwistedDouble.act (P.gauge.centerObj X) (P.shift h) := by
    ext i k
    have b := P.braid X h i k
    refine Eq.trans ?_ (GaugeAuto.act_centerObj P.gauge X (P.shift h) i k).symm
    rw [← P.gauge_apply, MulEquiv.symm_apply_apply, P.gauge_cochain, P.gauge_cochain,
      P.gauge_apply]
    have nz := P.origin_ne
    have nr := P.raw_ne h (X.1.deg k)
    field_simp
    exact b.symm
  rw [← e, Matrix.mul_assoc _ (P.coframe X), P.coframe_frame, Matrix.mul_one]

/-- The transported basis, normalized at the unit object. -/
def compare (X : TwistedDouble ω) : P.gauge.centerObj X ⟶ F.obj X where
  f := {
    mat := P.origin⁻¹ • P.frame X
    preserves := fun i l h => (P.frameMap X).preserves i l
      (right_ne_zero_of_mul (show P.origin⁻¹ * P.frame X i l ≠ 0 from h)) }
  comm := (commute _ _ _).mpr fun g => by
    change (P.origin⁻¹ • P.frame X) * _ = _ * (P.origin⁻¹ • P.frame X)
    rw [Matrix.smul_mul, Matrix.mul_smul, P.frame_act]

def compareInv (X : TwistedDouble ω) : (F.obj X).1 ⟶ (P.gauge.centerObj X).1 where
  mat := P.origin • P.coframe X
  preserves l i h := by
    exact P.coframe_support X l i
      (right_ne_zero_of_mul (show P.origin * P.coframe X l i ≠ 0 from h))

instance (X : TwistedDouble ω) : IsIso (P.compare X) := by
  have h : IsIso (P.compare X).f := by
    refine ⟨P.compareInv X, Map.ext (congrFun₂ ?_), Map.ext (congrFun₂ ?_)⟩
    · change (P.origin⁻¹ • P.frame X) * (P.origin • P.coframe X) = 1
      rw [Matrix.smul_mul, Matrix.mul_smul, P.frame_coframe, smul_smul,
        inv_mul_cancel₀ P.origin_ne, one_smul]
    · change (P.origin • P.coframe X) * (P.origin⁻¹ • P.frame X) = 1
      rw [Matrix.smul_mul, Matrix.mul_smul, P.coframe_frame, smul_smul,
        mul_inv_cancel₀ P.origin_ne, one_smul]
  infer_instance

/-- The functor is the one induced by its gauge automorphism. -/
def natIso : P.gauge.centerFunctor ≅ F :=
  NatIso.ofComponents (fun X => asIso (P.compare X)) (by
    intro X Y f
    apply Center.ext
    apply Map.ext
    refine congrFun₂ ?_
    change f.f.mat * (P.origin⁻¹ • P.frame Y) = (P.origin⁻¹ • P.frame X) * (F.map f).f.mat
    rw [Matrix.smul_mul, Matrix.mul_smul, P.frame_map])

instance natIso_monoidal : NatTrans.IsMonoidal P.natIso.hom where
  unit := by
    apply Center.ext
    apply Map.ext
    rintro ⟨⟩ q
    refine (Fintype.sum_unique (fun p : Unit => ((1 : Matrix Unit Unit ℂ) () p) *
      (P.origin⁻¹ * P.frame (𝟙_ (TwistedDouble ω)) p q))).trans ?_
    refine (congrArg (_ * ·) (congrArg (_ * ·) (P.frame_unit q))).trans ?_
    rw [show (1 : Matrix Unit Unit ℂ) () default = 1 from Matrix.one_apply_eq _, one_mul,
      inv_mul_cancel_left₀ P.origin_ne]
  tensor X Y := by
    apply Center.ext
    apply Map.ext
    rintro ⟨i,j⟩ q
    have left : (∑ p : X.1.I × Y.1.I, (if (i,j) = p then
        (P.gauge.η (X.1.deg i) (Y.1.deg j) : ℂ) else 0) *
          (P.origin⁻¹ * P.frame (X ⊗ Y) p q)) =
        P.origin⁻¹ * P.origin⁻¹ * (P.raw (X.1.deg i) (Y.1.deg j) * P.frame (X ⊗ Y) (i,j) q) := by
      simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
      rw [P.gauge_cochain, div_eq_mul_inv]
      ring
    refine left.trans ((congrArg (_ * ·) (P.join_eq X Y i j q).symm).trans ?_)
    change _ * (∑ p : (F.obj X).1.I × (F.obj Y).1.I,
      (P.frame X i p.1 * P.frame Y j p.2) * (laxator F X Y).mat p q) =
      ∑ p : (F.obj X).1.I × (F.obj Y).1.I,
        ((P.origin⁻¹ * P.frame X i p.1) * (P.origin⁻¹ * P.frame Y j p.2)) *
          (laxator F X Y).mat p q
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun p _ => by ring

end Pointed
end
end WeylLib.Cohomology.TwistedDouble.Stabilizer
