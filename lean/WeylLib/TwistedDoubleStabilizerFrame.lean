import WeylLib.TwistedDoubleStabilizerFiber

/-!
# Transported bases of an autoequivalence fixing the electric algebra

The functor acts on degree-preserving maps between underlying spaces. Applied
to matrix units of the regular object it moves the lines of degree `g` to
lines of degree `shift g`. Each image object therefore has a basis indexed by
the original one. Products of these bases agree up to scalars `raw g h`.
-/
namespace WeylLib.Cohomology.TwistedDouble.Stabilizer
open CategoryTheory MonoidalCategory Graded Twist Topo Induction Topo.CentralPoint
open scoped MonObj
noncomputable section
attribute [local instance] Functor.monObjObj
variable {G : Type} [Group G] {ω : Twist G} [Fintype G] [DecidableEq G]
variable {X Y Z W : TwistedDouble ω}

/-- A braided functor with a point of its image algebra, in general position. -/
structure Pointed (F : TwistedDouble ω ⥤ TwistedDouble ω) [F.Braided] where
  point : Point (F.obj (Electric.bulk ω))
  bijective : ∀ X Y : TwistedDouble ω, Function.Bijective
    (contract point : (F.obj X ⟶ F.obj (Electric.bulk ω) ⊗ F.obj Y) → _)
  card : ∀ X : TwistedDouble ω, Fintype.card (F.obj X).1.I = Fintype.card X.1.I

namespace Pointed
variable {F : TwistedDouble ω ⥤ TwistedDouble ω} [F.Braided] (P : Pointed F)

/-- The action of the functor on a degree-preserving map. -/
def act (m : X.1 ⟶ Y.1) : (F.obj X).1 ⟶ (F.obj Y).1 :=
  contract P.point (image F (hat m))

theorem act_comp (m : X.1 ⟶ Y.1) (k : Y.1 ⟶ Z.1) : P.act (m ≫ k) = P.act m ≫ P.act k := by
  have e : hat (m ≫ k) = star (hat m) (hat k) := contract_injective (by
    rw [contract_star, contract_hat, contract_hat, contract_hat])
  unfold act
  rw [e, image_star, contract_star]

theorem act_map (h : X ⟶ Y) : P.act h.f = (F.map h).f := by
  have e : hat h.f = h ≫ (λ_ Y).inv ≫ η[Electric.bulk ω] ▷ Y := contract_injective (by
    rw [contract_hat, contract_unit])
  unfold act
  rw [e, image_unit, contract_unit]

theorem act_tensor (m : X.1 ⟶ Y.1) (k : Z.1 ⟶ W.1) :
    (Functor.LaxMonoidal.μ F X Z).f ≫ P.act (X := X ⊗ Z) (Y := Y ⊗ W) (m ⊗ₘ k) =
      (P.act m ⊗ₘ P.act k) ≫ (Functor.LaxMonoidal.μ F Y W).f := by
  have e : hat (X := X ⊗ Z) (Y := Y ⊗ W) (m ⊗ₘ k) = pair (hat m) (hat k) :=
    contract_injective ((contract_hat (X := X ⊗ Z) (Y := Y ⊗ W) (m ⊗ₘ k)).trans (by
      rw [contract_pair, contract_hat, contract_hat]))
  unfold act
  rw [e, ← contract_before, image_pair, contract_after, contract_pair]
  rfl

omit [Fintype G] [DecidableEq G] in
theorem contract_add {B : TwistedDouble ω} [MonObj B] (c : Point B) (f g : X ⟶ B ⊗ Y) :
    contract c (f + g) = contract c f + contract c g :=
  Preadditive.add_comp _ _ _ f.f g.f _

omit [Fintype G] [DecidableEq G] in
theorem contract_smul {B : TwistedDouble ω} [MonObj B] (c : Point B) (r : ℂ) (f : X ⟶ B ⊗ Y) :
    contract c (r • f) = r • contract c f :=
  Linear.smul_comp _ _ _ r f.f _

theorem hat_add (m k : X.1 ⟶ Y.1) : hat (m + k) = hat m + hat k := contract_injective (by
  rw [contract_add, contract_hat, contract_hat, contract_hat])

theorem hat_smul (r : ℂ) (m : X.1 ⟶ Y.1) : hat (r • m) = r • hat m := contract_injective (by
  rw [contract_smul, contract_hat, contract_hat])

variable [F.Additive] [Functor.Linear ℂ F]

def actLinear (X Y : TwistedDouble ω) : (X.1 ⟶ Y.1) →ₗ[ℂ] ((F.obj X).1 ⟶ (F.obj Y).1) where
  toFun := P.act
  map_add' m k := by
    unfold act image
    rw [hat_add, F.map_add, Preadditive.add_comp, contract_add]
  map_smul' r m := by
    unfold act image
    rw [hat_smul, F.map_smul, Linear.smul_comp, contract_smul]
    rfl

omit [F.Additive] [Functor.Linear ℂ F] in
theorem act_surjective [F.Full] : Function.Surjective (P.act (X := X) (Y := Y)) := by
  intro k
  obtain ⟨f,hf⟩ := (P.bijective X Y).2 k
  let u : X ⟶ Electric.bulk ω ⊗ Y := F.preimage (f ≫ Functor.LaxMonoidal.μ F _ _)
  refine ⟨contract (evaluate ω) u, ?_⟩
  have e : hat (contract (evaluate ω) u) = u := contract_injective (contract_hat _)
  unfold act image
  rw [e, F.map_preimage, Category.assoc, Functor.Monoidal.μ_δ, Category.comp_id, hf]

/-- A matrix unit between lines of equal degree. -/
def elem (U V : Graded ω) (i : U.I) (j : V.I) (h : U.deg i = V.deg j) : U ⟶ V where
  mat a b := if a = i ∧ b = j then 1 else 0
  preserves a b n := by
    by_cases e : a = i ∧ b = j
    · rw [e.1, e.2, h]
    · exact (n (ite_eq_right e)).elim

omit [Fintype G] [DecidableEq G] in
theorem elem_comp {U V T : Graded ω} (i : U.I) (j : V.I) (h : U.deg i = V.deg j) (m : V ⟶ T)
    (a : U.I) (b : T.I) : (elem U V i j h ≫ m).mat a b = if a = i then m.mat j b else 0 := by
  change (∑ k, (if a = i ∧ k = j then (1:ℂ) else 0) * m.mat k b) = _
  by_cases e : a = i <;> simp [e, ite_mul]

abbrev base (ω : Twist G) (g : G) : ω.regularObject.1.I := (g,1)

theorem base_deg (g : G) : ω.regularObject.1.deg (base ω g) = g := by
  change conjugate g 1 = g
  simp [conjugate]

/-- The projection of the regular object onto its chosen line of degree `g`. -/
def spot (ω : Twist G) (g : G) : ω.regularObject.1 ⟶ ω.regularObject.1 :=
  elem _ _ (base ω g) (base ω g) rfl

theorem spot_idem (g : G) : spot ω g ≫ spot ω g = spot ω g := by
  apply Map.ext
  intro a b
  unfold spot
  rw [elem_comp]
  change _ = if a = base ω g ∧ b = base ω g then (1:ℂ) else 0
  by_cases h : a = base ω g <;> simp [elem, h]

omit [F.Additive] [Functor.Linear ℂ F] in
theorem act_injective [F.Faithful] : Function.Injective (P.act (X := X) (Y := Y)) := by
  intro m k h
  have e := (P.bijective X Y).1 h
  have e' : F.map (hat m) = F.map (hat k) := by
    rw [← cancel_mono (Functor.OplaxMonoidal.δ F _ _)]; exact e
  rw [← contract_hat m, F.map_injective e', contract_hat]

variable [F.Faithful]

theorem exists_site (g : G) : ∃ a, (P.act (spot ω g)).mat a a ≠ 0 := by
  by_contra! h
  let M : Matrix (F.obj ω.regularObject).1.I (F.obj ω.regularObject).1.I ℂ :=
    (P.act (spot ω g)).mat
  have idem : M * M = M :=
    congrArg Map.mat ((P.act_comp (spot ω g) (spot ω g)).symm.trans
      (congrArg P.act (spot_idem g)))
  have tr : Matrix.trace M = 0 := Finset.sum_eq_zero fun a _ => h a
  have z : M = 0 := by
    apply Matrix.toLin'.injective
    rw [map_zero]
    refine (LinearMap.IsIdempotentElem.trace_eq_zero_iff ?_).mp ?_
    · change Matrix.toLin' M * Matrix.toLin' M = _
      rw [Module.End.mul_eq_comp, ← Matrix.toLin'_mul, idem]
    · rw [Matrix.trace_toLin'_eq, tr]
  have z' : P.act (spot ω g) = P.act 0 := by
    apply Map.ext
    intro i j
    refine (congrFun₂ z i j).trans (Eq.symm ?_)
    exact congrFun₂ (congrArg Map.mat (P.actLinear _ _).map_zero) i j
  have s := congrArg (fun m : ω.regularObject.1 ⟶ ω.regularObject.1 =>
    m.mat (base ω g) (base ω g)) (P.act_injective z')
  change (if base ω g = base ω g ∧ base ω g = base ω g then (1:ℂ) else 0) = 0 at s
  simp at s

def site (g : G) := (P.exists_site g).choose

def height (g : G) : ℂ := (P.act (spot ω g)).mat (P.site g) (P.site g)

theorem height_ne (g : G) : P.height g ≠ 0 := (P.exists_site g).choose_spec

/-- The image of the line of degree `g` lies in degree `shift g`. -/
def shift (g : G) : G := (F.obj ω.regularObject).1.deg (P.site g)

def line (X : TwistedDouble ω) (i : X.1.I) : ω.regularObject.1 ⟶ X.1 :=
  elem _ _ (base ω (X.1.deg i)) i (base_deg _)

def coline (X : TwistedDouble ω) (i : X.1.I) : X.1 ⟶ ω.regularObject.1 :=
  elem _ _ i (base ω (X.1.deg i)) (base_deg _).symm

theorem line_coline (X : TwistedDouble ω) (i j : X.1.I) :
    line X i ≫ coline X j = if i = j then spot ω (X.1.deg i) else 0 := by
  apply Map.ext
  intro a b
  unfold line
  rw [elem_comp]
  by_cases h : i = j
  · subst h
    rw [ite_eq_left rfl]
    change _ = if a = base ω (X.1.deg i) ∧ b = base ω (X.1.deg i) then (1:ℂ) else 0
    by_cases k : a = base ω (X.1.deg i) <;> simp [coline, elem, k]
  · rw [ite_eq_right h]
    change _ = (0:ℂ)
    simp [coline, elem, h]

/-- The transported basis of the underlying space of `F.obj X`. -/
def frame (X : TwistedDouble ω) : Matrix X.1.I (F.obj X).1.I ℂ :=
  fun i l => (P.act (line X i)).mat (P.site (X.1.deg i)) l

def coframe (X : TwistedDouble ω) : Matrix (F.obj X).1.I X.1.I ℂ :=
  fun l i => (P.act (coline X i)).mat l (P.site (X.1.deg i)) * (P.height (X.1.deg i))⁻¹

omit [F.Faithful] in
theorem act_zero : P.act (0 : X.1 ⟶ Y.1) = 0 := (P.actLinear X Y).map_zero

theorem frame_coframe (X : TwistedDouble ω) : P.frame X * P.coframe X = 1 := by
  ext i j
  have e : (P.frame X * P.coframe X) i j =
      (P.act (line X i ≫ coline X j)).mat (P.site (X.1.deg i)) (P.site (X.1.deg j)) *
        (P.height (X.1.deg j))⁻¹ := by
    rw [P.act_comp, Matrix.mul_apply]
    change _ = (∑ k, _) * _
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun k _ => (mul_assoc _ _ _).symm
  rw [e, line_coline, Matrix.one_apply]
  by_cases h : i = j
  · subst h
    rw [ite_eq_left rfl, ite_eq_left rfl]
    exact mul_inv_cancel₀ (P.height_ne _)
  · rw [ite_eq_right h, ite_eq_right h, P.act_zero]
    exact zero_mul _

theorem coframe_frame (X : TwistedDouble ω) : P.coframe X * P.frame X = 1 :=
  (Matrix.mul_eq_one_comm_of_card_eq _ _ _ (P.card X).symm).mp (P.frame_coframe X)

theorem line_comp (m : X.1 ⟶ Y.1) (i : X.1.I) :
    line X i ≫ m = ∑ j, m.mat i j • line Y j := by
  have coe : ∀ (s : Finset Y.1.I) (f : Y.1.I → (ω.regularObject.1 ⟶ Y.1)) a b,
      (∑ j ∈ s, f j).mat a b = ∑ j ∈ s, (f j).mat a b := by
    classical
    intro s f a b
    induction s using Finset.induction_on with
    | empty => rfl
    | insert x s hx ih => rw [Finset.sum_insert hx, Finset.sum_insert hx, ← ih]; rfl
  apply Map.ext
  intro a b
  unfold line
  rw [elem_comp, coe, Fintype.sum_eq_single b]
  · change _ = m.mat i b * (if a = base ω (Y.1.deg b) ∧ b = b then 1 else 0)
    by_cases h : m.mat i b = 0
    · simp [h]
    · rw [m.preserves i b h]; simp
  · intro j ne
    change m.mat i j * (if a = base ω (Y.1.deg j) ∧ b = j then (1:ℂ) else 0) = 0
    simp [Ne.symm ne]

theorem frame_natural (m : X.1 ⟶ Y.1) :
    m.mat * P.frame Y = P.frame X * (P.act m).mat := by
  ext i l
  have coe : ∀ (s : Finset Y.1.I) (f : Y.1.I → ((F.obj ω.regularObject).1 ⟶ (F.obj Y).1)) a b,
      (∑ j ∈ s, f j).mat a b = ∑ j ∈ s, (f j).mat a b := by
    classical
    intro s f a b
    induction s using Finset.induction_on with
    | empty => rfl
    | insert x s hx ih => rw [Finset.sum_insert hx, Finset.sum_insert hx, ← ih]; rfl
  symm
  calc
    _ = (P.act (line X i ≫ m)).mat (P.site (X.1.deg i)) l := by rw [P.act_comp]; rfl
    _ = ∑ j, m.mat i j * (P.act (line Y j)).mat (P.site (X.1.deg i)) l := by
      rw [line_comp]
      have e := map_sum (P.actLinear ω.regularObject Y) (fun j => m.mat i j • line Y j) Finset.univ
      change P.act _ = _ at e
      rw [e, coe]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [map_smul]; rfl
    _ = _ := by
      rw [Matrix.mul_apply]
      refine Finset.sum_congr rfl fun j _ => ?_
      by_cases h : m.mat i j = 0
      · rw [h, zero_mul, zero_mul]
      · unfold frame; rw [m.preserves i j h]

theorem act_eq (m : X.1 ⟶ Y.1) :
    (P.act m).mat = P.coframe X * m.mat * P.frame Y := by
  rw [Matrix.mul_assoc, P.frame_natural, ← Matrix.mul_assoc, P.coframe_frame, Matrix.one_mul]

theorem shift_injective [F.Full] : Function.Injective P.shift := by
  intro g h eq
  by_contra ne
  obtain ⟨m,hm⟩ := P.act_surjective (elem (F.obj ω.regularObject).1 (F.obj ω.regularObject).1
    (P.site g) (P.site h) eq)
  have z : spot ω g ≫ m ≫ spot ω h = 0 := by
    apply Map.ext
    intro a b
    unfold spot
    rw [elem_comp]
    change (if a = base ω g then (∑ k, m.mat (base ω g) k *
      (if k = base ω h ∧ b = base ω h then (1:ℂ) else 0)) else 0) = 0
    have mz : m.mat (base ω g) (base ω h) = 0 := by
      by_contra hn
      exact ne (by simpa only [base_deg] using m.preserves _ _ hn)
    by_cases hb : b = base ω h <;> simp [hb, mz]
  have q := congrArg (fun f => f.mat (P.site g) (P.site h)) (congrArg P.act z)
  rw [P.act_comp, P.act_comp, hm, P.act_zero] at q
  have e : (∑ k, (P.act (spot ω g)).mat (P.site g) k *
      (if k = P.site g then (P.act (spot ω h)).mat (P.site h) (P.site h) else 0)) = 0 :=
    (Finset.sum_congr rfl fun k _ => congrArg (_ * ·) (elem_comp _ _ eq _ k _).symm).trans q
  rw [Fintype.sum_eq_single (P.site g) (fun k ne => by rw [ite_eq_right ne, mul_zero]),
    ite_eq_left rfl] at e
  exact mul_ne_zero (P.height_ne g) (P.height_ne h) e

/-- Move every degree by an arbitrary map of the group. -/
def push (s : G → G) (U : Graded ω) : Graded ω where
  I := U.I
  deg i := s (U.deg i)

def frameMap (X : TwistedDouble ω) : push P.shift X.1 ⟶ (F.obj X).1 where
  mat := P.frame X
  preserves i _ h := (P.act (line X i)).preserves _ _ h

theorem frame_row (X : TwistedDouble ω) (i : X.1.I) : ∃ l, P.frame X i l ≠ 0 := by
  by_contra! h
  have e := congrFun₂ (P.frame_coframe X) i i
  rw [Matrix.mul_apply, Matrix.one_apply_eq] at e
  simp [h] at e

/-- Two combinations of frame rows with the same value have the same coefficients. -/
theorem frame_cancel (X : TwistedDouble ω) {v w : X.1.I → ℂ}
    (h : ∀ l, ∑ i, v i * P.frame X i l = ∑ i, w i * P.frame X i l) : v = w := by
  have e : Matrix.vecMul v (P.frame X) = Matrix.vecMul w (P.frame X) := funext h
  have q := congrArg (Matrix.vecMul · (P.coframe X)) e
  simpa only [Matrix.vecMul_vecMul, P.frame_coframe, Matrix.vecMul_one] using q

abbrev laxator (F : TwistedDouble ω ⥤ TwistedDouble ω) [F.Braided] (X Y : TwistedDouble ω) :
    (F.obj X).1 ⊗ (F.obj Y).1 ⟶ (F.obj (X ⊗ Y)).1 := (Functor.LaxMonoidal.μ F X Y).f

/-- The scalar comparing products of transported lines with transported products. -/
def raw (g h : G) : ℂ :=
  ((laxator F ω.regularObject ω.regularObject).mat *
    P.coframe (ω.regularObject ⊗ ω.regularObject)) (P.site g, P.site h) (base ω g, base ω h)

omit [Fintype G] [DecidableEq G] in
private theorem expand {a b c d e : Type} [Fintype b] [Fintype c] [Fintype d]
    (A : Matrix a b ℂ) (B : Matrix b c ℂ) (M : Matrix c d ℂ) (D : Matrix d e ℂ) (i : a) (j : e) :
    (A * (B * M * D)) i j = ∑ p, (A * B) i p * ∑ r, M p r * D r j := by
  rw [Matrix.mul_assoc, ← Matrix.mul_assoc]
  rfl

/-- Products of transported lines. -/
def join (X Y : TwistedDouble ω) :
    push P.shift X.1 ⊗ push P.shift Y.1 ⟶ (F.obj (X ⊗ Y)).1 :=
  (P.frameMap X ⊗ₘ P.frameMap Y) ≫ laxator F X Y

theorem join_eq (X Y : TwistedDouble ω) (i : X.1.I) (j : Y.1.I) (q : (F.obj (X ⊗ Y)).1.I) :
    (P.join X Y).mat (i,j) q =
      P.raw (X.1.deg i) (Y.1.deg j) * P.frame (X ⊗ Y) (i,j) q := by
  let R := ω.regularObject
  have h := congrArg (fun f => f.mat (P.site (X.1.deg i), P.site (Y.1.deg j)) q)
    (P.act_tensor (line X i) (line Y j))
  refine Eq.trans (show _ = _ from rfl) (h.symm.trans ?_)
  refine (congrArg (fun M : Matrix (F.obj (R ⊗ R)).1.I (F.obj (X ⊗ Y)).1.I ℂ =>
    ((laxator F R R).mat * M) (P.site (X.1.deg i), P.site (Y.1.deg j)) q)
    (P.act_eq (X := R ⊗ R) (Y := X ⊗ Y) (line X i ⊗ₘ line Y j))).trans ?_
  refine (expand _ _ _ _ _ _).trans ?_
  change (∑ p : R.1.I × R.1.I, _ * (∑ r : X.1.I × Y.1.I,
    ((if p.1 = base ω (X.1.deg i) ∧ r.1 = i then (1:ℂ) else 0) *
      (if p.2 = base ω (Y.1.deg j) ∧ r.2 = j then 1 else 0)) * P.frame (X ⊗ Y) r q)) = _
  rw [Fintype.sum_eq_single (base ω (X.1.deg i), base ω (Y.1.deg j)),
    Fintype.sum_eq_single (i,j)]
  · simp only [and_self, ite_true, one_mul]
    rfl
  · rintro ⟨a,b⟩ ne
    by_cases ha : a = i
    · subst ha
      have hb : b ≠ j := fun e => ne (by rw [e])
      simp [hb]
    · simp [ha]
  · rintro ⟨a,b⟩ ne
    refine mul_eq_zero_of_right _ (Finset.sum_eq_zero fun r _ => ?_)
    by_cases ha : a = base ω (X.1.deg i)
    · subst ha
      have hb : b ≠ base ω (Y.1.deg j) := fun e => ne (by rw [e])
      simp only [hb, false_and, ite_false, mul_zero, zero_mul]
    · simp only [ha, false_and, ite_false, zero_mul]

theorem raw_ne (g h : G) : P.raw g h ≠ 0 := by
  intro z
  let R := ω.regularObject
  obtain ⟨k,hk⟩ := P.frame_row R (base ω g)
  obtain ⟨l,hl⟩ := P.frame_row R (base ω h)
  have e : P.join R R ≫ (Functor.OplaxMonoidal.δ F R R).f = P.frameMap R ⊗ₘ P.frameMap R := by
    have u : laxator F R R ≫ (Functor.OplaxMonoidal.δ F R R).f = 𝟙 _ :=
      congrArg (fun f => f.f) (Functor.Monoidal.μ_δ F R R)
    exact (Category.assoc _ _ _).trans
      ((congrArg ((P.frameMap R ⊗ₘ P.frameMap R) ≫ ·) u).trans (Category.comp_id _))
  have q := congrArg (fun f => f.mat (base ω g, base ω h) (k,l)) e
  refine mul_ne_zero hk hl (Eq.trans q.symm ?_)
  refine Finset.sum_eq_zero fun p _ => ?_
  have t : (P.join R R).mat (base ω g, base ω h) p = 0 := by
    refine (P.join_eq R R _ _ p).trans ?_
    rw [base_deg, base_deg, z, zero_mul]
  exact mul_eq_zero_of_left t _

theorem shift_mul (g h : G) : P.shift (g*h) = P.shift g * P.shift h := by
  let R := ω.regularObject
  obtain ⟨q,hq⟩ := P.frame_row (R ⊗ R) (base ω g, base ω h)
  have a : P.shift ((R ⊗ R).1.deg (base ω g, base ω h)) = (F.obj (R ⊗ R)).1.deg q :=
    (P.frameMap (R ⊗ R)).preserves _ _ hq
  have b := (P.join R R).preserves (base ω g, base ω h) q (by
    refine ne_of_eq_of_ne (P.join_eq R R _ _ q) ?_
    rw [base_deg, base_deg]
    exact mul_ne_zero (P.raw_ne g h) hq)
  change P.shift (R.1.deg (base ω g)) * P.shift (R.1.deg (base ω h)) = _ at b
  change P.shift (R.1.deg (base ω g) * R.1.deg (base ω h)) = _ at a
  rw [base_deg, base_deg] at a b
  exact a.trans b.symm

end Pointed
end
end WeylLib.Cohomology.TwistedDouble.Stabilizer
