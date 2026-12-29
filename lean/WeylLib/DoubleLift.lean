import WeylLib.DoubleCategory

/-!
# Partial Fourier symmetry of a finite quantum double

An exchange of flux and charge changes the coproduct. This file gives the
finite coefficient identities sufficient to pull back every double module,
and constructs the tensorator on actual vector spaces. The convention is
the right action of `DoubleModule`. On a split dihedral group, writing
`a = (r,k)`, the key is the rotation `k r`, the projection is `(0,k)`,
the action phase is `ζ^(k r s)` for a translating element `(s,l)`, and
the new grade `(t,k)` is Fourier projection onto rotation weight `t`.
-/

namespace WeylLib.Topo.DoubleRep

open CategoryTheory MonoidalCategory DoubleModule
open WeylLib.Ribbon.Loop
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]

/-- Coefficients for a change of presentation of the double. The equations
are the relations on free homogeneous vectors, independent of the module.
`P a b t` is the coefficient of `x ▷ t` in the new b-grade of a vector x
of old grade a. The new action of t is `phase a t • (x ▷ proj t)`. -/
structure FourierLift (G : Type) [Group G] [Fintype G] [DecidableEq G] where
  key : G → G
  proj : G →* G
  phase : G → G → ℂ
  P : G → G → G → ℂ
  split : ∀ a, proj a * key a = a
  stable : ∀ a t, proj (source a t) = source (proj a) (proj t)
  idem : ∀ a, proj (proj a) = proj a
  unitKey : key 1 = 1
  unitPhase : ∀ t, phase 1 t = 1
  neutral : ∀ a t, phase a (proj t) = 1
  sector : ∀ a b u, P a b u ≠ 0 → proj u = 1 ∧ proj b = proj a
  constant : ∀ a c, proj c = proj a → ∀ b u, P c b u = P a b u
  total : ∀ a u, ∑ b, P a b u = if u = 1 then 1 else 0
  orthogonal : ∀ a b c u, ∑ t, P a b t * P (source a t) c (t⁻¹ * u) =
    if c = b then P a b u else 0
  product : ∀ a t u, phase a t * phase (source a (proj t)) u = phase a (t*u)
  covariance : ∀ a b t u, phase a t * P (source a (proj t)) (source b t) u =
    P a b (proj t * u * (proj t)⁻¹) * phase (source a (proj t * u * (proj t)⁻¹)) t
  vacuum : ∀ b, ∑ u, P 1 b u = if b = 1 then 1 else 0
  twiceGrade : ∀ a b, ∑ u, P a b u * phase a u = if b = source a (proj a) then 1 else 0
  twiceAct : ∀ a t u, ∑ c, P a c u * phase c t =
    if u = proj a * (t * (proj t)⁻¹) * (proj a)⁻¹ then 1 else 0
  pentagon : ∀ a b, key (a * source b (key a)) = key b * key a
  tensorAct : ∀ a b t, phase (a * source b (key a)) t = phase a t * phase b t
  keyAct : ∀ a t, key a * proj t = proj t * key (source a (proj t))
  tensorGrade : ∀ a b h u v, ∑ c, P a c u * P b (c⁻¹*h) v =
    if v = key a * u * (key (source a u))⁻¹ then P (a * source b (key a)) h u else 0
  crossing : ∀ a b u, ∑ c, P b c u * phase a c = if u = key a then 1 else 0

namespace FourierLift

variable (L : FourierLift G) {X Y Z : DoubleRep G}

lemma homogeneous_ext {V : Type} [AddCommGroup V] [Module ℂ V]
    {f g : X.carrier →ₗ[ℂ] V}
    (h : ∀ a x, X.data.grade a x = x → f x = g x) : f = g := by
  apply LinearMap.ext
  intro x
  rw [← X.data.total x (X.mem x), map_sum, map_sum]
  exact Finset.sum_congr rfl fun a _ =>
    h a _ ((X.data.orthogonal a a x (X.mem x)).trans (ite_eq_left rfl))

lemma moved {a : G} {x : X.carrier} (h : X.data.grade a x = x) (t : G) :
    X.data.grade (source a t) (X.data.act t x) = X.data.act t x := by
  rw [X.data.covariance a t x (X.mem x),h]

lemma delta {V : Type} [AddCommGroup V] [Module ℂ V]
    (A : G → X.carrier →ₗ[ℂ] V) {a : G} {x : X.carrier} (h : X.data.grade a x = x) :
    (∑ b, (A b).comp (X.data.grade b)) x = A a x := by
  rw [LinearMap.sum_apply,Finset.sum_eq_single_of_mem a (Finset.mem_univ _)]
  · rw [LinearMap.comp_apply,h]
  · intro b _ ne
    have zero := X.data.orthogonal b a x (X.mem x)
    rw [h,ite_eq_right ne] at zero
    rw [LinearMap.comp_apply,zero,map_zero]

/-- Fourier projectors on the old underlying module. -/
def grade (X : DoubleRep G) (b : G) : Module.End ℂ X.carrier :=
  ∑ a, (∑ t, L.P a b t • X.data.act t).comp (X.data.grade a)

/-- Action of the complement with the new rotation phases. -/
def act (X : DoubleRep G) (t : G) : Module.End ℂ X.carrier :=
  ∑ a, (L.phase a t • X.data.act (L.proj t)).comp (X.data.grade a)

lemma grade_apply {a : G} {x : X.carrier} (h : X.data.grade a x = x) (b : G) :
    L.grade X b x = ∑ t, L.P a b t • X.data.act t x := by
  rw [grade,delta (fun a => ∑ t, L.P a b t • X.data.act t) h]
  simp only [LinearMap.sum_apply,LinearMap.smul_apply]

lemma act_apply {a : G} {x : X.carrier} (h : X.data.grade a x = x) (t : G) :
    L.act X t x = L.phase a t • X.data.act (L.proj t) x := by
  exact delta (fun a => L.phase a t • X.data.act (L.proj t)) h

private lemma sumGrade (X : DoubleRep G) :
    ∑ b, L.grade X b = LinearMap.id := by
  apply homogeneous_ext (X := X)
  intro a x h
  simp only [LinearMap.sum_apply,L.grade_apply h,LinearMap.id_apply]
  rw [Finset.sum_comm]
  simp only [← Finset.sum_smul,L.total,ite_smul,one_smul,zero_smul]
  simp [X.data.identity x (X.mem x)]

private lemma compGrade (X : DoubleRep G) (c b : G) :
    (L.grade X c).comp (L.grade X b) = (if c = b then L.grade X b else 0) := by
  apply homogeneous_ext (X := X)
  intro a x h
  simp only [LinearMap.comp_apply,L.grade_apply h,map_sum,map_smul,L.grade_apply (moved h _),
    Finset.smul_sum,smul_smul,X.data.product _ _ x (X.mem x)]
  have reindex (t : G) :
      ∑ u, (L.P a b t * L.P (source a t) c u) • X.data.act (t*u) x =
        ∑ u, (L.P a b t * L.P (source a t) c (t⁻¹*u)) • X.data.act u x := by
    apply Fintype.sum_equiv (Equiv.mulLeft t)
    intro u
    simp
  simp only [reindex]
  rw [Finset.sum_comm]
  simp only [← Finset.sum_smul,L.orthogonal]
  split <;> simp [L.grade_apply h]

private lemma compAct (X : DoubleRep G) (t u : G) :
    (L.act X u).comp (L.act X t) = L.act X (t*u) := by
  apply homogeneous_ext (X := X)
  intro a x h
  rw [LinearMap.comp_apply,L.act_apply h,map_smul,L.act_apply (moved h _),smul_smul,
    L.product,X.data.product _ _ x (X.mem x),L.act_apply h,map_mul]

private lemma cov (X : DoubleRep G) (b t : G) :
    (L.grade X (source b t)).comp (L.act X t) = (L.act X t).comp (L.grade X b) := by
  apply homogeneous_ext (X := X)
  intro a x h
  simp only [LinearMap.comp_apply,L.grade_apply h,L.act_apply h,map_sum,map_smul,
    L.grade_apply (moved h _),L.act_apply (moved h _),Finset.smul_sum,smul_smul,
    X.data.product _ _ x (X.mem x)]
  apply Fintype.sum_equiv ((Equiv.mulLeft (L.proj t)).trans (Equiv.mulRight (L.proj t)⁻¹))
  intro u
  simp [L.covariance,mul_assoc]

/-- The pullback representation on the original vector space. -/
abbrev obj (X : DoubleRep G) : DoubleRep G where
  carrier := X.carrier
  data := {
    space := ⊤
    grade := L.grade X
    act := L.act X
    grade_mem := by simp
    act_mem := by simp
    total := by
      intro x _
      rw [← LinearMap.sum_apply,L.sumGrade]
      rfl
    orthogonal := by
      intro c b x _
      rw [← LinearMap.comp_apply,L.compGrade]
      split <;> rfl
    identity := by
      intro x _
      suffices L.act X 1 = LinearMap.id by rw [this]; rfl
      apply homogeneous_ext (X := X)
      intro a y h
      have e := L.neutral a 1
      rw [map_one] at e
      rw [L.act_apply h,e,one_smul,map_one,X.data.identity y (X.mem y)]
      rfl
    product := by
      intro t u x _
      exact LinearMap.congr_fun (L.compAct X t u) x
    covariance := by
      intro a t x _
      exact LinearMap.congr_fun (L.cov X a t) x }
  full := rfl

/-- Intertwiners are unchanged as linear maps. -/
abbrev functor : DoubleRep G ⥤ DoubleRep G where
  obj := L.obj
  map {X Y} f := ⟨f.val, by
    constructor
    · intro b x
      change lin f (L.grade X b x) = L.grade Y b (lin f x)
      simp only [grade, LinearMap.sum_apply,LinearMap.comp_apply, LinearMap.smul_apply,
        map_sum,map_smul,lin,f.property.1,f.property.2]
    · intro t x
      change lin f (L.act X t x) = L.act Y t (lin f x)
      simp only [act,LinearMap.sum_apply,LinearMap.comp_apply,LinearMap.smul_apply,
        map_sum,map_smul,lin,f.property.1,f.property.2]⟩
  map_id _ := rfl
  map_comp _ _ := rfl

instance : L.functor.Additive where map_add := by intros; rfl
instance : L.functor.Linear ℂ where map_smul := by intros; rfl

private lemma twiceGradeTerm {a : G} {x : X.carrier} (h : X.data.grade a x = x)
    (b c u : G) :
    L.P a c u • (∑ z, L.P c b z • L.act X z (X.data.act u x)) =
      L.P a c u • (∑ z, L.P a b z * L.phase (source a u) z) • X.data.act u x := by
  by_cases e : L.P a c u = 0
  · simp [e]
  rw [Finset.sum_smul]
  congr 1
  apply Finset.sum_congr rfl
  intro z _
  rw [L.constant a c (L.sector a c u e).2, L.act_apply (moved h u),smul_smul]
  by_cases w : L.P a b z = 0
  · simp [w]
  rw [(L.sector a b z w).1,X.data.identity _ (X.mem _)]

private lemma doubleGrade {a : G} {x : X.carrier} (h : X.data.grade a x = x) (b : G) :
    L.grade (L.obj X) b x = if b = source a (L.proj a) then x else 0 := by
  change (∑ c, (∑ z, L.P c b z • L.act X z).comp (L.grade X c)) x = _
  simp only [LinearMap.sum_apply,LinearMap.comp_apply,L.grade_apply h,map_sum,map_smul,
    LinearMap.smul_apply]
  simp only [L.twiceGradeTerm h]
  rw [Finset.sum_comm]
  simp only [← Finset.sum_smul,L.total,ite_smul,one_smul,zero_smul]
  simp [source,X.data.identity x (X.mem x),L.twiceGrade]
  by_cases e : b = (L.proj a)⁻¹ * a * L.proj a <;> simp [e]

private lemma doubleAct {a : G} {x : X.carrier} (h : X.data.grade a x = x) (t : G) :
    L.act (L.obj X) t x =
      X.data.act (L.proj a * (t * (L.proj t)⁻¹) * (L.proj a)⁻¹ * L.proj t) x := by
  change (∑ c, (L.phase c t • L.act X (L.proj t)).comp (L.grade X c)) x = _
  simp only [LinearMap.sum_apply,LinearMap.comp_apply,L.grade_apply h,map_sum,map_smul,
    LinearMap.smul_apply,L.act_apply (moved h _),L.neutral,one_smul,L.idem,
    X.data.product _ _ x (X.mem x),smul_smul]
  rw [Finset.sum_comm]
  simp only [← Finset.sum_smul,L.twiceAct,ite_smul,one_smul,zero_smul]
  simp

/-- Controlled action of a grade-dependent group element. -/
def control (X : DoubleRep G) (f : G → G) : Module.End ℂ X.carrier :=
  ∑ a, (X.data.act (f a)).comp (X.data.grade a)

private lemma control_apply (f : G → G) {a : G} {x : X.carrier} (h : X.data.grade a x = x) :
    control X f x = X.data.act (f a) x := delta (fun b => X.data.act (f b)) h

private lemma undo (X : DoubleRep G) (f : G → G) (stable : ∀ a, f (source a (f a)⁻¹) = f a) :
    (control X f).comp (control X (fun a => (f a)⁻¹)) = LinearMap.id := by
  apply homogeneous_ext (X := X)
  intro a x h
  rw [LinearMap.comp_apply,control_apply _ h,control_apply _ (moved h _),stable,
    X.data.product _ _ x (X.mem x),inv_mul_cancel,X.data.identity x (X.mem x)]
  rfl

/-- Applying the Fourier functor twice is the controlled action of the
complement, giving a natural isomorphism to the identity. -/
def square (X : DoubleRep G) : L.obj (L.obj X) ≅ X :=
  isoOfEquiv (LinearEquiv.ofLinearMap (control X L.proj) (control X fun a => (L.proj a)⁻¹)
    (undo X L.proj (by simp [L.idem,source])) (by
      simpa using undo X (fun a => (L.proj a)⁻¹) (by simp [L.idem,source]))) (by
    apply maps_of_comp
    · intro b
      change (control X L.proj).comp (L.grade (L.obj X) b) =
        (X.data.grade b).comp (control X L.proj)
      apply homogeneous_ext (X := X)
      intro a x h
      rw [LinearMap.comp_apply,LinearMap.comp_apply,control_apply _ h,L.doubleGrade h]
      have e := X.data.orthogonal b (source a (L.proj a)) (X.data.act (L.proj a) x) (X.mem _)
      rw [moved h (L.proj a)] at e
      rw [e]
      split <;> simp [control_apply _ h]
    · intro t
      change (control X L.proj).comp (L.act (L.obj X) t) =
        (X.data.act t).comp (control X L.proj)
      apply homogeneous_ext (X := X)
      intro a x h
      rw [LinearMap.comp_apply,LinearMap.comp_apply,control_apply _ h,L.doubleAct h,
        control_apply _ (moved h _),L.stable,X.data.product _ _ x (X.mem x),
        X.data.product _ _ x (X.mem x)]
      congr 2
      simp [source,L.idem,mul_assoc])

/-- The Fourier transform is its own quasi-inverse. -/
def involutive : L.functor ⋙ L.functor ≅ 𝟭 _ :=
  NatIso.ofComponents (L.square ·) (by
    intro X Y f
    apply hom_ext
    intro x
    change control Y L.proj (lin f x) = lin f (control X L.proj x)
    simp only [control,LinearMap.sum_apply,LinearMap.comp_apply,map_sum,lin,
      f.property.1,f.property.2])

instance : L.functor.IsEquivalence :=
  (CategoryTheory.Equivalence.mk L.functor L.functor L.involutive.symm L.involutive).isEquivalence_functor

lemma pair_ext (X Y : DoubleRep G) {V : Type} [AddCommGroup V] [Module ℂ V]
    {f g : X.carrier ⊗[ℂ] Y.carrier →ₗ[ℂ] V}
    (h : ∀ a b x y, X.data.grade a x = x → Y.data.grade b y = y →
      f (x ⊗ₜ[ℂ] y) = g (x ⊗ₜ[ℂ] y)) : f = g := by
  apply TensorProduct.ext'
  intro x y
  rw [← X.data.total x (X.mem x),← Y.data.total y (Y.mem y),TensorProduct.sum_tmul,map_sum,map_sum]
  apply Finset.sum_congr rfl
  intro a _
  rw [TensorProduct.tmul_sum,map_sum,map_sum]
  exact Finset.sum_congr rfl fun b _ => h a b _ _
    ((X.data.orthogonal a a x (X.mem x)).trans (ite_eq_left rfl))
    ((Y.data.orthogonal b b y (Y.mem y)).trans (ite_eq_left rfl))

/-- Controlled action of the first factor's degree on the second factor. -/
def join (X Y : DoubleRep G) (k : G → G) : Module.End ℂ (X.carrier ⊗[ℂ] Y.carrier) :=
  ∑ a, TensorProduct.map (X.data.grade a) (Y.data.act (k a))

lemma join_apply (k : G → G) {a : G} {x : X.carrier} (h : X.data.grade a x = x)
    (y : Y.carrier) :
    join X Y k (x ⊗ₜ[ℂ] y) = x ⊗ₜ[ℂ] Y.data.act (k a) y := by
  rw [join,LinearMap.sum_apply,Finset.sum_eq_single_of_mem a (Finset.mem_univ _)]
  · rw [TensorProduct.map_tmul,h]
  · intro b _ ne
    have e := X.data.orthogonal b a x (X.mem x)
    rw [h,ite_eq_right ne] at e
    rw [TensorProduct.map_tmul,e,TensorProduct.zero_tmul]

private lemma unjoin (X Y : DoubleRep G) (k : G → G) :
    (join X Y k).comp (join X Y (fun a => (k a)⁻¹)) = LinearMap.id := by
  apply pair_ext X Y
  intro a b x y hx _
  rw [LinearMap.comp_apply,join_apply _ hx,join_apply _ hx,
    Y.data.product _ _ y (Y.mem y),inv_mul_cancel,Y.data.identity y (Y.mem y)]
  rfl

lemma pair_degree {a b : G} {x : X.carrier} {y : Y.carrier}
    (hx : X.data.grade a x = x) (hy : Y.data.grade b y = y) :
    (pair X Y).data.grade (a*b) (x ⊗ₜ[ℂ] y) = x ⊗ₜ[ℂ] y :=
  (pairGrade_apply X.data Y.data (X.mem x) (Y.mem y) hx hy _).trans (ite_eq_left rfl)

omit [Group G] [DecidableEq G] in
private lemma triple {M : Type} [AddCommMonoid M] (f : G → G → G → M) :
    ∑ c, ∑ v, ∑ u, f c v u = ∑ u, ∑ v, ∑ c, f c v u := by
  rw [Finset.sum_comm]
  conv_rhs => rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_comm

private lemma joinsGrade (X Y : DoubleRep G) (h : G) :
    (join X Y L.key).comp (pairGrade (L.obj X).data (L.obj Y).data h) =
      (L.grade (pair X Y) h).comp (join X Y L.key) := by
  apply pair_ext X Y
  intro a b x y hx hy
  change join X Y L.key ((∑ c, TensorProduct.map (L.grade X c) (L.grade Y (c⁻¹*h))) (x ⊗ₜ[ℂ] y)) =
    L.grade (pair X Y) h (join X Y L.key (x ⊗ₜ[ℂ] y))
  rw [join_apply _ hx,L.grade_apply (pair_degree hx (moved hy _))]
  simp only [LinearMap.sum_apply,TensorProduct.map_tmul,L.grade_apply hx,L.grade_apply hy,
    TensorProduct.sum_tmul,TensorProduct.tmul_sum,TensorProduct.smul_tmul,
    TensorProduct.tmul_smul,map_sum,map_smul,join_apply _ (moved hx _),
    Y.data.product _ _ y (Y.mem y)]
  simp only [Finset.smul_sum,smul_smul,mul_comm (L.P b _ _) (L.P a _ _)]
  rw [triple]
  apply Finset.sum_congr rfl
  intro u _
  simp only [← Finset.sum_smul,L.tensorGrade,ite_smul,zero_smul]
  change _ = _ • TensorProduct.map (X.data.act u) (Y.data.act u) _
  simp [TensorProduct.map_tmul,Y.data.product _ _ y (Y.mem y)]

private lemma joinsAct (X Y : DoubleRep G) (t : G) :
    (join X Y L.key).comp (TensorProduct.map (L.act X t) (L.act Y t)) =
      (L.act (pair X Y) t).comp (join X Y L.key) := by
  apply pair_ext X Y
  intro a b x y hx hy
  rw [LinearMap.comp_apply,LinearMap.comp_apply,join_apply _ hx,
    L.act_apply (pair_degree hx (moved hy _)),TensorProduct.map_tmul,
    L.act_apply hx,L.act_apply hy]
  simp only [TensorProduct.smul_tmul,TensorProduct.tmul_smul,map_smul, join_apply _ (moved hx _),smul_smul,L.tensorAct]
  change _ = (L.phase a t * L.phase b t) • TensorProduct.map (X.data.act (L.proj t)) (Y.data.act (L.proj t)) (x ⊗ₜ[ℂ] Y.data.act (L.key a) y)
  rw [TensorProduct.map_tmul,Y.data.product _ _ y (Y.mem y),Y.data.product _ _ y (Y.mem y),L.keyAct,mul_comm (L.phase b t)]

/-- The tensorator of partial Fourier duality, including its inverse. -/
def tensorator (X Y : DoubleRep G) : pair (L.obj X) (L.obj Y) ≅ L.obj (pair X Y) :=
  isoOfEquiv (LinearEquiv.ofLinearMap (join X Y L.key) (join X Y (fun a => (L.key a)⁻¹))
    (unjoin X Y L.key) (by simpa using unjoin X Y (fun a => (L.key a)⁻¹)))
    (maps_of_comp _ (L.joinsGrade X Y) (L.joinsAct X Y))

lemma unitDegree (x : ℂ) : (unit G).data.grade 1 x = x := by
  change (if (1:G) = 1 then (LinearMap.id : Module.End ℂ ℂ) else 0) x = x
  simp

/-- The one-dimensional vacuum is unchanged. -/
def vacuumIso : unit G ≅ L.obj (unit G) :=
  isoOfEquiv (LinearEquiv.refl ℂ ℂ) (by
    constructor
    · intro b x
      change (unit G).data.grade b x = L.grade (unit G) b x
      rw [L.grade_apply (unitDegree x)]
      change (if b = 1 then (LinearMap.id : Module.End ℂ ℂ) else 0) x =
        ∑ t, L.P 1 b t • x
      rw [← Finset.sum_smul,L.vacuum]
      split <;> simp
    · intro t x
      change x = L.act (unit G) t x
      rw [L.act_apply (unitDegree x),L.unitPhase,one_smul]
      rfl)

private lemma join_assoc (X Y Z : DoubleRep G) :
    (TensorProduct.assoc ℂ X.carrier Y.carrier Z.carrier).toLinearMap.comp
      ((join (pair X Y) Z L.key).comp (TensorProduct.map (join X Y L.key) LinearMap.id)) =
    (join X (pair Y Z) L.key).comp ((TensorProduct.map LinearMap.id (join Y Z L.key)).comp
      (TensorProduct.assoc ℂ X.carrier Y.carrier Z.carrier).toLinearMap) := by
  apply TensorProduct.ext_threefold
  intro x y z
  rw [← X.data.total x (X.mem x),← Y.data.total y (Y.mem y)]
  simp only [TensorProduct.sum_tmul,TensorProduct.tmul_sum,map_sum]
  apply Finset.sum_congr rfl
  intro b _
  apply Finset.sum_congr rfl
  intro a _
  have hx := (X.data.orthogonal a a x (X.mem x)).trans (ite_eq_left rfl)
  have hy := (Y.data.orthogonal b b y (Y.mem y)).trans (ite_eq_left rfl)
  simp only [LinearMap.comp_apply,TensorProduct.map_tmul,LinearMap.id_apply,
    LinearEquiv.coe_coe,TensorProduct.assoc_tmul]
  rw [join_apply _ hx, join_apply _ hy, join_apply _ (pair_degree hx (moved hy _)),
    TensorProduct.assoc_tmul, join_apply _ hx, L.pentagon]
  change _ = (X.data.grade a x) ⊗ₜ[ℂ] TensorProduct.map (Y.data.act (L.key a)) (Z.data.act (L.key a))
    ((Y.data.grade b y) ⊗ₜ[ℂ] Z.data.act (L.key b) z)
  rw [TensorProduct.map_tmul,Z.data.product _ _ z (Z.mem z)]

/-- Coherence holds on all tensor products, not only the simple rows. -/
def monoidal : L.functor.CoreMonoidal where
  εIso := L.vacuumIso
  μIso := L.tensorator
  μIso_hom_natural_left {X Y} f Z := by
    apply eq_of_lin
    apply TensorProduct.ext'
    intro x z
    change join Y Z L.key (TensorProduct.map (lin f) LinearMap.id (x ⊗ₜ[ℂ] z)) =
      TensorProduct.map (lin f) LinearMap.id (join X Z L.key (x ⊗ₜ[ℂ] z))
    simp only [join,TensorProduct.map_tmul,LinearMap.sum_apply,LinearMap.id_apply,map_sum,lin,f.property.1]
  μIso_hom_natural_right {X Y} Z f := by
    apply eq_of_lin
    apply TensorProduct.ext'
    intro z x
    change join Z Y L.key (TensorProduct.map LinearMap.id (lin f) (z ⊗ₜ[ℂ] x)) =
      TensorProduct.map LinearMap.id (lin f) (join Z X L.key (z ⊗ₜ[ℂ] x))
    simp only [join,TensorProduct.map_tmul,LinearMap.sum_apply,LinearMap.id_apply,map_sum,lin,f.property.2]
  associativity X Y Z := eq_of_lin (L.join_assoc X Y Z)
  left_unitality X := by
    apply eq_of_lin
    apply TensorProduct.ext'
    intro c x
    change (TensorProduct.lid ℂ X.carrier) (c ⊗ₜ[ℂ] x) =
      (TensorProduct.lid ℂ X.carrier) (join (unit G) X L.key (c ⊗ₜ[ℂ] x))
    rw [join_apply _ (unitDegree c), L.unitKey,X.data.identity x (X.mem x)]
  right_unitality X := by
    apply eq_of_lin
    apply pair_ext X (unit G)
    intro a b x c hx _
    change (TensorProduct.rid ℂ X.carrier) (x ⊗ₜ[ℂ] c) =
      (TensorProduct.rid ℂ X.carrier) (join X (unit G) L.key (x ⊗ₜ[ℂ] c))
    rw [join_apply _ hx]
    rfl

instance : L.functor.Monoidal := L.monoidal.toMonoidal

private lemma joinsBraid (X Y : DoubleRep G) :
    (DoubleModule.crossing X.data Y.data).comp (join X Y L.key) =
    (join Y X L.key).comp (DoubleModule.crossing (L.obj X).data (L.obj Y).data) := by
  apply pair_ext X Y
  intro a b x y hx hy
  rw [LinearMap.comp_apply,join_apply _ hx,LinearMap.comp_apply,
    (crossing_degree X.data Y.data x (X.mem _) _ (Y.mem _) a _ hx (moved hy (L.key a))).1,
    crossing_apply]
  change _ = join Y X L.key (∑ c, L.grade Y c y ⊗ₜ[ℂ] L.act X c x)
  simp only [L.grade_apply hy,L.act_apply hx,TensorProduct.sum_tmul,TensorProduct.smul_tmul,
    TensorProduct.tmul_smul,map_sum,map_smul,join_apply _ (moved hy _),Finset.smul_sum,smul_smul,
    mul_comm (L.phase _ _) (L.P _ _ _),X.data.product _ _ x (X.mem x)]
  symm
  rw [Finset.sum_comm]
  have flatten (u c : G) :
      (L.P b c u * L.phase a c) • (Y.data.act u y ⊗ₜ[ℂ]
        X.data.act (L.proj c * L.key (source b u)) x) =
      (L.P b c u * L.phase a c) • (Y.data.act u y ⊗ₜ[ℂ]
        X.data.act (source b u) x) := by
    by_cases e : L.P b c u = 0
    · simp [e]
    have h := L.split (source b u)
    rw [L.stable,(L.sector _ _ _ e).1,source,inv_one,one_mul,mul_one] at h
    rw [(L.sector _ _ _ e).2,h]
  simp only [flatten,← Finset.sum_smul,L.crossing,ite_smul,one_smul,zero_smul]
  simp

instance : L.functor.Braided where
  braided X Y := eq_of_lin (L.joinsBraid X Y)

end FourierLift
end
end WeylLib.Topo.DoubleRep
