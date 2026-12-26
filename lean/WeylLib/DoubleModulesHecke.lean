import WeylLib.DoubleModulesElectric

/-! The twisted subgroup category. Its objects carry a G-grading, a right H-action
and an action of the channel algebra supported on the identity block. The last
action amounts to the twisted group algebra of H, as shown by `multiply`,
`outside` and `inside` below. -/

namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct MonObj
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B : BoundaryData G}

structure Hecke {G : Type} [Group G] [Fintype G] [DecidableEq G] (B : BoundaryData G) where
  X : VecG G
  act : B.H → Module.End ℂ X.V
  identity : ∀ v, act 1 v = v
  product : ∀ h k v, act k (act h v) = act (h*k) v
  covariance : ∀ a h v, X.op (source a h.val) (act h v) = act h (X.op a v)
  rho : B.V →ₗ[ℂ] Module.End ℂ X.V
  fixed : ∀ v, rho (B.basis 1 1) v = v
  unital : ∀ v, rho (lin η[B.A.X] (1 : ℂ)) v = v
  assoc : ∀ x y v, rho x (rho y v) = rho (lin μ[B.A.X] (x ⊗ₜ[ℂ] y)) v
  grade : ∀ x g a v, X.op a (rho (B.basis x g) v) =
    rho (B.basis x g) (X.op ((source x.val g)⁻¹*a) v)
  equivariant : ∀ h x v, act h (rho x v) = rho (B.A.X.data.act h.val x) (act h v)

namespace Hecke
variable (Y : Hecke B)

theorem multiply (x y : B.H) (v : Y.X.V) :
    Y.rho (B.basis x 1) (Y.rho (B.basis y 1) v) =
    (B.ω x y : ℂ) • Y.rho (B.basis (x*y) 1) v := by
  rw [Y.assoc,B.product,map_smul]
  rfl

theorem vanish (x : B.H) {g : G} (hg : g ∉ B.H) :
    lin μ[B.A.X] (B.basis x g ⊗ₜ[ℂ] B.basis 1 1) = (0 : B.V) := by
  apply Subtype.ext
  rw [B.prod_eval]
  apply separate_cosets _ _ B.cocycle
  intro k e
  rw [mul_one] at e
  exact hg (e.symm ▸ k.property)

theorem outside (x : B.H) {g : G} (hg : g ∉ B.H) (v : Y.X.V) :
    Y.rho (B.basis x g) v = 0 := by
  rw [← Y.fixed v,Y.assoc,vanish x hg,map_zero,LinearMap.zero_apply]

theorem inside (x h : B.H) (v : Y.X.V) :
    Y.rho (B.basis x h.val) v =
    (phase B.ω x h : ℂ) • Y.rho (B.basis (source x h) 1) v := by
  have e := B.shift x h 1
  rw [mul_one] at e
  rw [e,map_smul]
  rfl

@[ext] structure Hom (M N : Hecke B) where
  map : M.X.V →ₗ[ℂ] N.X.V
  grade : ∀ a v, map (M.X.op a v) = N.X.op a (map v)
  act : ∀ h v, map (M.act h v) = N.act h (map v)
  rho : ∀ x v, map (M.rho x v) = N.rho x (map v)

instance : Category (Hecke B) where
  Hom := Hom
  id _ := ⟨LinearMap.id,by intros; rfl,by intros; rfl,by intros; rfl⟩
  comp f g := ⟨g.map.comp f.map,by intros; simp [f.grade,g.grade],
    by intros; simp [f.act,g.act],by intros; simp [f.rho,g.rho]⟩
  id_comp _ := by ext; rfl
  comp_id _ := by ext; rfl
  assoc _ _ _ := by ext; rfl

theorem central (x : B.V) :
    lin μ[B.A.X] (x ⊗ₜ[ℂ] B.basis 1 1) = lin μ[B.A.X] (B.basis 1 1 ⊗ₜ[ℂ] x) := by
  apply Subtype.ext
  rw [B.prod_eval,B.prod_eval]
  have e := braided B.H B.ω B.cocycle x.val x.property 1 1
  have u : rightAction B.H 1 x.val = x.val :=
    (DoubleModule.channels B.H B.ω B.cocycle).identity _ x.property
  simp only [Subgroup.coe_one, source,inv_one,one_mul,u] at e
  exact e

theorem stable (h : B.H) : B.basis 1 h.val = B.basis 1 1 := by
  have e := B.cocycle h 1 1
  simp only [mul_one,B.normalized,one_mul] at e
  have eq := mul_right_cancel (e.trans (one_mul _).symm)
  simpa [phase,source,eq,B.normalized] using B.shift 1 h 1

variable (M : B.Modules)

theorem commute (x : B.V) (v : M.X.carrier) :
    B.electric.proj M (operation M x v) = operation M x (B.electric.proj M v) := by
  change operation M _ _ = operation M _ (operation M _ _)
  rw [operation_mul,operation_mul,central x]

theorem invariant (h : B.H) (v : M.X.carrier) :
    B.electric.proj M (M.X.data.act h.val v) = M.X.data.act h.val (B.electric.proj M v) := by
  change actOn M 1 1 _ = M.X.data.act h.val (actOn M 1 1 _)
  rw [actOn_covariant,one_mul]
  unfold actOn
  rw [stable h]

def restrictRho : B.V →ₗ[ℂ] Module.End ℂ (B.electric.space M) where
  toFun x := (operation M x).restrict (fun _ h =>
    (commute M x _).trans (congrArg (operation M x) h))
  map_add' x y := by
    ext v
    exact congrArg (fun t : Module.End ℂ M.X.carrier => t v.val) (map_add (operation M) x y)
  map_smul' z x := by
    ext v
    exact congrArg (fun t : Module.End ℂ M.X.carrier => t v.val) (map_smul (operation M) z x)

theorem cov_op (h : B.H) (x : B.V) (v : M.X.carrier) :
    M.X.data.act h.val (operation M x v) =
      operation M (B.A.X.data.act h.val x) (M.X.data.act h.val v) :=
  ((γ[B.A.X,M.X]).property.2 h.val (x ⊗ₜ[ℂ] v)).symm

def restrict : Hecke B where
  X := B.electric.functor.obj M
  act h := (M.X.data.act h.val).restrict (p := B.electric.space M)
    (fun _ e => (invariant M h _).trans (congrArg (M.X.data.act h.val) e))
  identity _ := Subtype.ext (M.X.data.identity _ (M.X.mem _))
  product h k _ := Subtype.ext (M.X.data.product h.val k.val _ (M.X.mem _))
  covariance a h _ := Subtype.ext (M.X.data.covariance a h.val _ (M.X.mem _))
  rho := restrictRho M
  fixed v := Subtype.ext (B.electric.fixed M v)
  unital _ := Subtype.ext (operation_one M _)
  assoc x y _ := Subtype.ext (operation_mul M x y _)
  grade x g a _ := Subtype.ext (actOn_grade M x g a _)
  equivariant h x _ := Subtype.ext (cov_op M h x _)

theorem op_map {M N : B.Modules} (f : M ⟶ N) (x : B.V) (v : M.X.carrier) :
    lin f.hom (operation M x v) = operation N x (lin f.hom v) :=
  congrArg (fun l => lin l (x ⊗ₜ[ℂ] v)) f.isModHom.smul_hom

def functor (B : BoundaryData G) : B.Modules ⥤ Hecke B where
  obj := restrict
  map f := ⟨(B.electric.functor.map f).map,(B.electric.functor.map f).comm,
    fun h _ => Subtype.ext (f.hom.property.2 h.val _),
    fun x _ => Subtype.ext (op_map f x _)⟩
  map_id _ := rfl
  map_comp _ _ := rfl

end Hecke
end
end WeylLib.Topo.DoubleRep.BoundaryData
