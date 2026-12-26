import WeylLib.DoubleLift

/-!
# Braided automorphisms of the double from normalized group two-cocycles

Keep the grading. On the homogeneous piece of degree a, the action of t
acquires the factor ω(a,t) / ω(t,t⁻¹at). Multiplication of homogeneous
vectors of degrees a and b acquires the tensorator ω(a,b).
-/
namespace WeylLib.Topo.DoubleRep
open CategoryTheory MonoidalCategory DoubleModule
open WeylLib.Ribbon.Loop
open FourierLift (homogeneous_ext moved delta pair_ext pair_degree unitDegree)
open scoped TensorProduct
noncomputable section

structure CocycleLift (G : Type) [Group G] where
  ω : G → G → ℂˣ
  cocycle : ∀ a b t, ω a b * ω (a*b) t = ω b t * ω a (b*t)
  normalized : ∀ a, ω 1 a = 1

namespace CocycleLift
variable {G : Type} [Group G] (L : CocycleLift G)

lemma right (x : G) : L.ω x 1 = 1 := by
  simpa [L.normalized] using L.cocycle x 1 1

def inverse : CocycleLift G where
  ω a b := (L.ω a b)⁻¹
  cocycle := by intros; rw [← mul_inv,← mul_inv,L.cocycle]
  normalized := by simp [L.normalized]

lemma inverse_inverse : L.inverse.inverse = L := by
  cases L
  simp [inverse]

private lemma compatible_add {A : Type} [AddCommGroup A] (f : G → G → A)
    (c : ∀ a b t, f a b + f (a*b) t = f b t + f a (b*t)) (a b t : G) :
    f a b + (f (a*b) t - f t (source (a*b) t)) =
      (f a t - f t (source a t)) + (f b t - f t (source b t)) + f (source a t) (source b t) := by
  have move (x : G) : t * source x t = x * t := by simp [source,mul_assoc]
  have h := c a t (source b t)
  have k := c t (source a t) (source b t)
  rw [move] at h
  rw [move,show source a t * source b t = source (a*b) t by simp [source,mul_assoc]] at k
  linear_combination (norm := abel) c a b t - h + k

lemma compatible (a b t : G) :
    L.ω a b * phase L.ω (a*b) t =
      phase L.ω a t * phase L.ω b t * L.ω (source a t) (source b t) :=
  compatible_add (A := Additive ℂˣ) (fun i j => Additive.ofMul (L.ω i j))
    (fun i j k => congrArg Additive.ofMul (L.cocycle i j k)) a b t

variable [Fintype G] [DecidableEq G] {X Y : DoubleRep G}

def act (X : DoubleRep G) (t : G) : Module.End ℂ X.carrier :=
  ∑ a, ((phase L.ω a t : ℂ) • X.data.act t).comp (X.data.grade a)

lemma act_apply {a : G} {x : X.carrier} (h : X.data.grade a x = x) (t : G) :
    L.act X t x = (phase L.ω a t : ℂ) • X.data.act t x :=
  delta (fun a => (phase L.ω a t : ℂ) • X.data.act t) h

private lemma product (X : DoubleRep G) (t u : G) :
    (L.act X u).comp (L.act X t) = L.act X (t*u) := by
  apply homogeneous_ext (X := X)
  intro a x hx
  rw [LinearMap.comp_apply,L.act_apply hx,map_smul,L.act_apply (moved hx _),
    L.act_apply hx,smul_smul,X.data.product _ _ _ (X.mem _),phase_transport _ L.cocycle,
    Units.val_mul]

abbrev obj (X : DoubleRep G) : DoubleRep G where
  carrier := X.carrier
  data := {
    space := ⊤
    grade := X.data.grade
    act := L.act X
    grade_mem := by simp
    act_mem := by simp
    total := fun x _ => X.data.total x (X.mem x)
    orthogonal := fun a b x _ => X.data.orthogonal a b x (X.mem x)
    identity := by
      intro x _
      suffices L.act X 1 = LinearMap.id by rw [this]; rfl
      apply homogeneous_ext (X := X)
      intro a y hy
      rw [L.act_apply hy,(phase_transport _ L.cocycle).identity,Units.val_one,one_smul,
        X.data.identity y (X.mem _)]
      rfl
    product := fun t u x _ => LinearMap.congr_fun (L.product X t u) x
    covariance := by
      intro a t x _
      have h := (X.data.orthogonal a a x (X.mem _)).trans (ite_eq_left rfl)
      rw [L.act_apply h]
      simp only [act, LinearMap.sum_apply,LinearMap.comp_apply,LinearMap.smul_apply,map_sum,
        map_smul,X.data.covariance _ _ _ (X.mem _), X.data.orthogonal _ _ x (X.mem _),
        apply_ite (X.data.act t),map_zero,smul_ite,smul_zero,Finset.sum_ite_eq,Finset.mem_univ,ite_true] }
  full := rfl

abbrev functor : DoubleRep G ⥤ DoubleRep G where
  obj := L.obj
  map {X Y} f := ⟨f.val, f.property.1, by
    intro t x
    change lin f (L.act X t x) = L.act Y t (lin f x)
    simp only [act,LinearMap.sum_apply,LinearMap.comp_apply,LinearMap.smul_apply,
      map_sum,map_smul,lin,f.property.1,f.property.2]⟩
  map_id _ := rfl
  map_comp _ _ := rfl

instance : L.functor.Additive where map_add := by intros; rfl
instance : L.functor.Linear ℂ where map_smul := by intros; rfl

def cancel : L.functor ⋙ L.inverse.functor ≅ 𝟭 _ :=
  NatIso.ofComponents (fun X => isoOfEquiv (LinearEquiv.refl ℂ X.carrier) (by
    constructor
    · intros; rfl
    · intro t x
      change L.inverse.act (L.obj X) t x = X.data.act t x
      suffices L.inverse.act (L.obj X) t = X.data.act t from LinearMap.congr_fun this x
      apply homogeneous_ext (X := X)
      intro a y hy
      rw [L.inverse.act_apply (X := L.obj X) (a := a) hy]
      change _ • L.act X t y = _
      have h : phase L.inverse.ω a t * phase L.ω a t = 1 := by
        simp [phase,inverse,div_eq_mul_inv,mul_assoc,mul_left_comm,mul_comm]
      rw [L.act_apply hy,smul_smul,← Units.val_mul,h,Units.val_one,one_smul]))
    (by intro X Y f; apply eq_of_lin; rfl)

instance : L.functor.IsEquivalence :=
  (CategoryTheory.Equivalence.mk L.functor L.inverse.functor L.cancel.symm
    (by simpa only [L.inverse_inverse] using L.inverse.cancel)).isEquivalence_functor

def join (X Y : DoubleRep G) : Module.End ℂ (X.carrier ⊗[ℂ] Y.carrier) :=
  ∑ a, ∑ b, (L.ω a b : ℂ) • TensorProduct.map (X.data.grade a) (Y.data.grade b)

lemma join_apply {a b : G} {x : X.carrier} {y : Y.carrier}
    (hx : X.data.grade a x = x) (hy : Y.data.grade b y = y) :
    L.join X Y (x ⊗ₜ[ℂ] y) = (L.ω a b : ℂ) • (x ⊗ₜ[ℂ] y) := by
  simp only [join,LinearMap.sum_apply,LinearMap.smul_apply,TensorProduct.map_tmul]
  rw [Finset.sum_eq_single_of_mem a (Finset.mem_univ _)]
  · rw [Finset.sum_eq_single_of_mem b (Finset.mem_univ _),hx,hy]
    intro c _ ne
    have hc := Y.data.orthogonal c b y (Y.mem y)
    rw [hy,ite_eq_right ne] at hc
    simp [hc]
  · intro c _ ne
    have hc := X.data.orthogonal c a x (X.mem x)
    rw [hx,ite_eq_right ne] at hc
    simp [hc]

lemma unjoin (X Y : DoubleRep G) :
    (L.join X Y).comp (L.inverse.join X Y) = LinearMap.id := by
  apply pair_ext X Y
  intro a b x y hx hy
  rw [LinearMap.comp_apply,L.inverse.join_apply hx hy,map_smul,L.join_apply hx hy,smul_smul,
    ← Units.val_mul,show L.inverse.ω a b * L.ω a b = 1 from inv_mul_cancel _,Units.val_one,one_smul]
  rfl

private lemma joinsGrade (X Y : DoubleRep G) (h : G) :
    (L.join X Y).comp (pairGrade (L.obj X).data (L.obj Y).data h) =
      (pairGrade X.data Y.data h).comp (L.join X Y) := by
  apply pair_ext X Y
  intro a b x y hx hy
  rw [LinearMap.comp_apply,LinearMap.comp_apply,
    pairGrade_apply (L.obj X).data (L.obj Y).data ((L.obj X).mem _) ((L.obj Y).mem _)
      (a := a) (b := b) hx hy, L.join_apply hx hy,map_smul,
    pairGrade_apply X.data Y.data (X.mem _) (Y.mem _) hx hy]
  split <;> simp [L.join_apply hx hy]

private lemma joinsAct (X Y : DoubleRep G) (t : G) :
    (L.join X Y).comp (TensorProduct.map (L.act X t) (L.act Y t)) =
      (L.act (pair X Y) t).comp (L.join X Y) := by
  apply pair_ext X Y
  intro a b x y hx hy
  rw [LinearMap.comp_apply,LinearMap.comp_apply,L.join_apply hx hy,map_smul,
    L.act_apply (pair_degree hx hy),TensorProduct.map_tmul,L.act_apply hx,L.act_apply hy]
  change _ = _ • _ • TensorProduct.map (X.data.act t) (Y.data.act t) (x ⊗ₜ[ℂ] y)
  simp only [TensorProduct.smul_tmul,TensorProduct.tmul_smul,map_smul,
    L.join_apply (moved hx _) (moved hy _),TensorProduct.map_tmul,smul_smul,← Units.val_mul]
  rw [L.compatible]
  simp [mul_assoc,mul_comm]

def tensorator (X Y : DoubleRep G) : pair (L.obj X) (L.obj Y) ≅ L.obj (pair X Y) :=
  isoOfEquiv (LinearEquiv.ofLinearMap (L.join X Y) (L.inverse.join X Y)
    (L.unjoin X Y) (by simpa only [L.inverse_inverse] using L.inverse.unjoin X Y))
    (maps_of_comp _ (L.joinsGrade X Y) (L.joinsAct X Y))

def vacuumIso : unit G ≅ L.obj (unit G) :=
  isoOfEquiv (LinearEquiv.refl ℂ ℂ) (by
    constructor
    · intros; rfl
    · intro t x
      change x = L.act (unit G) t x
      rw [L.act_apply (X := unit G) (unitDegree x)]
      simp [phase,source,L.normalized,L.right])

private lemma join_assoc (X Y Z : DoubleRep G) :
    (TensorProduct.assoc ℂ X.carrier Y.carrier Z.carrier).toLinearMap.comp
      ((L.join (pair X Y) Z).comp (TensorProduct.map (L.join X Y) LinearMap.id)) =
    (L.join X (pair Y Z)).comp ((TensorProduct.map LinearMap.id (L.join Y Z)).comp
      (TensorProduct.assoc ℂ X.carrier Y.carrier Z.carrier).toLinearMap) := by
  apply TensorProduct.ext_threefold
  intro x y z
  rw [← X.data.total x (X.mem x),← Y.data.total y (Y.mem y),← Z.data.total z (Z.mem z)]
  simp only [TensorProduct.sum_tmul,TensorProduct.tmul_sum,map_sum]
  apply Finset.sum_congr rfl
  intro c _
  apply Finset.sum_congr rfl
  intro b _
  apply Finset.sum_congr rfl
  intro a _
  have hx := (X.data.orthogonal a a x (X.mem x)).trans (ite_eq_left rfl)
  have hy := (Y.data.orthogonal b b y (Y.mem y)).trans (ite_eq_left rfl)
  have hz := (Z.data.orthogonal c c z (Z.mem z)).trans (ite_eq_left rfl)
  simp only [LinearMap.comp_apply,TensorProduct.map_tmul,LinearMap.id_apply,
    LinearEquiv.coe_coe,TensorProduct.assoc_tmul,L.join_apply hx hy,L.join_apply hy hz,
    TensorProduct.smul_tmul,TensorProduct.tmul_smul,map_smul,
    L.join_apply (pair_degree hx hy) hz,L.join_apply hx (pair_degree hy hz),
    smul_smul,← Units.val_mul,L.cocycle]

def monoidal : L.functor.CoreMonoidal where
  εIso := L.vacuumIso
  μIso := L.tensorator
  μIso_hom_natural_left {X Y} f Z := by
    apply eq_of_lin
    apply TensorProduct.ext'
    intro x z
    change L.join Y Z (TensorProduct.map (lin f) LinearMap.id (x ⊗ₜ[ℂ] z)) =
      TensorProduct.map (lin f) LinearMap.id (L.join X Z (x ⊗ₜ[ℂ] z))
    simp only [join,TensorProduct.map_tmul,LinearMap.sum_apply,LinearMap.smul_apply,
      LinearMap.id_apply,map_sum,map_smul,lin,f.property.1]
  μIso_hom_natural_right {X Y} Z f := by
    apply eq_of_lin
    apply TensorProduct.ext'
    intro z x
    change L.join Z Y (TensorProduct.map LinearMap.id (lin f) (z ⊗ₜ[ℂ] x)) =
      TensorProduct.map LinearMap.id (lin f) (L.join Z X (z ⊗ₜ[ℂ] x))
    simp only [join,TensorProduct.map_tmul,LinearMap.sum_apply,LinearMap.smul_apply,
      LinearMap.id_apply,map_sum,map_smul,lin,f.property.1]
  associativity X Y Z := eq_of_lin (L.join_assoc X Y Z)
  left_unitality X := by
    apply eq_of_lin
    apply TensorProduct.ext'
    intro c x
    change (TensorProduct.lid ℂ X.carrier) (c ⊗ₜ[ℂ] x) =
      (TensorProduct.lid ℂ X.carrier) (L.join (unit G) X (c ⊗ₜ[ℂ] x))
    rw [← X.data.total x (X.mem x),TensorProduct.tmul_sum,map_sum,map_sum,map_sum]
    apply Finset.sum_congr rfl
    intro a _
    rw [L.join_apply (X := unit G) (unitDegree c)
      ((X.data.orthogonal a a x (X.mem _)).trans (ite_eq_left rfl)),L.normalized,Units.val_one,one_smul]
  right_unitality X := by
    apply eq_of_lin
    apply pair_ext X (unit G)
    intro a b x c hx _
    change (TensorProduct.rid ℂ X.carrier) (x ⊗ₜ[ℂ] c) =
      (TensorProduct.rid ℂ X.carrier) (L.join X (unit G) (x ⊗ₜ[ℂ] c))
    rw [L.join_apply hx (Y := unit G) (unitDegree c),L.right,Units.val_one,one_smul]

instance : L.functor.Monoidal := L.monoidal.toMonoidal

private lemma joinsBraid (X Y : DoubleRep G) :
    (DoubleModule.crossing X.data Y.data).comp (L.join X Y) =
    (L.join Y X).comp (DoubleModule.crossing (L.obj X).data (L.obj Y).data) := by
  apply pair_ext X Y
  intro a b x y hx hy
  rw [LinearMap.comp_apply,L.join_apply hx hy,map_smul,LinearMap.comp_apply,
    (crossing_degree X.data Y.data x (X.mem _) y (Y.mem _) a b hx hy).1,
    (crossing_degree (L.obj X).data (L.obj Y).data x ((L.obj X).mem _) y
      ((L.obj Y).mem _) a b hx hy).1]
  change _ = L.join Y X (y ⊗ₜ[ℂ] L.act X b x)
  rw [L.act_apply hx,TensorProduct.tmul_smul,map_smul,L.join_apply hy (moved hx _),
    smul_smul,← Units.val_mul,phase,div_mul_cancel]

instance : L.functor.Braided where
  braided X Y := eq_of_lin (L.joinsBraid X Y)

end CocycleLift
end
end WeylLib.Topo.DoubleRep
