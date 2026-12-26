import WeylLib.TwistedModular
import WeylLib.DoubleAbelian
import Mathlib.LinearAlgebra.Trace

namespace WeylLib.Topo.DoubleRep

open CategoryTheory Limits MonoidalCategory
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]

abbrev reg (G : Type) [Group G] [Fintype G] [DecidableEq G] : DoubleRep G where
  carrier := DoubleModule.RegularSpace G
  data := DoubleModule.regular G
  full := rfl

variable (X : DoubleRep G)

def regMaps : (reg G ⟶ X) ≃ₗ[ℂ] X.data.fromRegular where
  toFun f := ⟨lin f,fun x => X.mem (lin f x),f.property⟩
  invFun f := ⟨f.val,f.property.2⟩
  left_inv _ := rfl
  right_inv _ := rfl
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

def value : (reg G ⟶ X) ≃ₗ[ℂ] X.carrier :=
  (X.regMaps.trans X.data.evaluation).trans
    (LinearEquiv.ofBijective X.data.space.subtype
      ⟨Subtype.val_injective,fun x => ⟨⟨x,X.mem x⟩,rfl⟩⟩)

def dimension (G : Type) [Group G] [Fintype G] [DecidableEq G] :
    Split.Dimension (DoubleRep G) where
  inverse := inverse
  size X := Module.finrank ℂ X.carrier
  positive X h := by
    apply Module.finrank_pos_iff_exists_ne_zero.mpr
    by_contra! z
    exact h (hom_ext z)
  trace X := (LinearMap.trace ℂ X.carrier).comp linMap
  cyclic {X Y} f g := LinearMap.trace_comp_comm' (lin f) (lin g)
  trace_id X := LinearMap.trace_id ℂ X.carrier

theorem dim_pos (X : DoubleRep G) [Simple X] : 0 < Module.finrank ℂ X.carrier :=
  (dimension G).positive X (id_ne_zero X)

theorem labelsExist (G : Type) [Group G] [Fintype G] [DecidableEq G] :
    Nonempty (Split.Labels (DoubleRep G)) := by
  apply (dimension G).labelsExist (reg G)
  intro X sx
  obtain ⟨x,hx⟩ := Module.finrank_pos_iff_exists_ne_zero.mp (dim_pos X)
  exact ⟨X.value.symm x, (map_ne_zero_iff X.value.symm X.value.symm.injective).mpr hx⟩

end
noncomputable section
open DoubleModule WeylLib.Ribbon.Loop

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]

namespace CenterModel
open WeylLib.Cohomology TwistedDouble Twist Matrix
open scoped Matrix

def trivial (G : Type) [Group G] : Twist G where
  phase _ _ _ := 1
  cocycle := by intros a b c d; simp
  normalized := by intros; rfl

abbrev C (G : Type) [Group G] := TwistedDouble (trivial G)

variable {X Y : C G}

def proj (X : C G) (a : G) : Module.End ℂ (X.1.I → ℂ) where
  toFun x i := if X.1.deg i = a then x i else 0
  map_add' := by intros; funext i; split <;> simp_all
  map_smul' := by intros; funext i; simp

omit [Fintype G] in
theorem proj_apply (X : C G) (a : G) (x : X.1.I → ℂ) (i : X.1.I) :
    proj X a x i = if X.1.deg i = a then x i else 0 := rfl

omit [Fintype G] [Group G] in
theorem proj_mul {I J : Type} [Fintype I] (d : I → G) (e : J → G)
    (m : Matrix I J ℂ) (h : ∀ i j, m i j ≠ 0 → (d i = e j))
    (a : G) (x : I → ℂ) (j : J) :
    ((fun i => if d i = a then x i else 0) ᵥ* m) j =
      if e j = a then (x ᵥ* m) j else 0 := by
  simp only [vecMul,dotProduct,Finset.ite_sum_zero]
  apply Finset.sum_congr rfl
  intro i _
  by_cases z : m i j = 0
  · simp [z]
  · simp [h i j z,ite_mul]

def obj (X : C G) : DoubleRep G where
  carrier := X.1.I → ℂ
  data := {
    space := ⊤
    grade := proj X
    act g := (act X g).vecMulLinear
    grade_mem := by simp
    act_mem := by simp
    total := by intros; funext i; simp [Finset.sum_apply,proj_apply]
    orthogonal := by
      intro a b x _
      funext i
      by_cases h : a = b
      · subst b; by_cases e : X.1.deg i = a <;> simp [proj_apply,e]
      · rw [ite_eq_right h,proj_apply,proj_apply]
        split_ifs with e k <;> first | rfl | exact False.elim (h (e.symm.trans k))
    identity := by intros; simp [act_one]
    product := by
      intro t u x _
      have eq : act X t * act X u = act X (t*u) := by
        ext i j
        erw [projective]; simp [theta,trivial]
      simp only [vecMulLinear_apply,vecMul_vecMul,eq]
    covariance := by
      intro a t x _
      funext j
      have eq := proj_mul (fun i => source (X.1.deg i) t) X.1.deg (act X t)
        (fun i k h => (shifted X t i k h).symm) (source a t) x j
      have inj (b : G) : source b t = source a t ↔ b = a := by simp [source]
      simp only [inj] at eq
      exact eq.symm }
  full := rfl

def realize (G : Type) [Group G] [Fintype G] [DecidableEq G] : C G ⥤ DoubleRep G where
  obj := obj
  map {X Y} f := ⟨f.f.mat.vecMulLinear,by
    constructor
    · intro a x
      exact funext (proj_mul _ _ _ f.f.preserves a x)
    · intro t x
      change (x ᵥ* act X t) ᵥ* f.f.mat = (x ᵥ* f.f.mat) ᵥ* act Y t
      erw [vecMul_vecMul,vecMul_vecMul,(commute X Y f.f).mp f.comm t]⟩
  map_id X := hom_ext fun x => vecMul_one x
  map_comp f g := hom_ext fun x => (vecMul_vecMul x f.f.mat g.f.mat).symm

instance : (realize G).Faithful where
  map_injective {X Y} f g h := by
    apply CategoryTheory.Center.ext
    apply Graded.Map.ext
    exact fun i j => congrArg (fun m : Matrix X.1.I Y.1.I ℂ => m i j)
      (Matrix.toLinearMapRight'.injective (congrArg lin h))

instance : (realize G).Full where
  map_surjective {X Y} f := by
    let m : Matrix X.1.I Y.1.I ℂ := LinearMap.toMatrixRight' (lin f)
    have hm : m.vecMulLinear = lin f := Matrix.toLinearMapRight'.apply_symm_apply _
    let u : X.1 ⟶ Y.1 := {
      mat := m
      preserves := by
        intro i j nz
        by_contra ne
        have h := f.property.1 (Y.1.deg j) (Pi.single i 1)
        have z : proj X (Y.1.deg j) (Pi.single i 1) = 0 := by
          funext k
          by_cases e : k = i
          · subst k; simp [proj_apply,ne]
          · simp [proj_apply,Pi.single_eq_of_ne e]
        change lin f (proj X _ _) = proj Y _ (lin f _) at h
        erw [z,map_zero] at h
        apply nz
        have v := (congrFun h j).symm
        change (if Y.1.deg j = Y.1.deg j then m i j else 0) = 0 at v
        exact (ite_eq_left rfl).symm.trans v }
    have comm : ∀ t, m * act Y t = act X t * m := by
      intro t
      apply Matrix.toLinearMapRight'.injective
      apply LinearMap.ext
      intro x
      change x ᵥ* (m * act Y t) = x ᵥ* (act X t * m)
      rw [← vecMul_vecMul,← vecMul_vecMul]
      change (m.vecMulLinear x) ᵥ* act Y t = m.vecMulLinear (x ᵥ* act X t)
      rw [hm]
      exact (f.property.2 t x).symm
    exact ⟨⟨u,(commute X Y u).mpr comm⟩,eq_of_lin hm⟩

instance : (realize G).Additive where
  map_add {_ _} f g := hom_ext fun x =>
    show (x ᵥ* (f.f.mat + g.f.mat)) = _ from Matrix.vecMul_add _ _ _

def regularIso : (realize G).obj (trivial G).regularObject ≅ reg G :=
  isoOfEquiv (LinearEquiv.refl ℂ (RegularSpace G)) ⟨fun _ _ => rfl,by
    intro t x
    funext p
    change (∑ i : G × G, x i * (if ((),i.1,i.2*t) = ((),p) then
      ((↑((trivial G).theta i.1 i.2 t)) : ℂ) else 0)) = x (p.1,p.2*t⁻¹)
    rw [Finset.sum_eq_single_of_mem (p.1,p.2*t⁻¹) (Finset.mem_univ _)]
    · simp [theta,trivial]
    · rintro ⟨a,b⟩ _ ne
      have e : ((),a,b*t) ≠ ((),p) := by
        intro eq
        have h := Prod.mk.inj (Prod.mk.inj eq).2
        exact ne (Prod.ext h.1 (eq_mul_inv_iff_mul_eq.mpr h.2))
      rw [ite_eq_right e,mul_zero]⟩

theorem simpleImage (T : DoubleRep G) [Simple T] : (realize G).essImage T := by
  let F := realize G
  obtain ⟨x,hx⟩ := Module.finrank_pos_iff_exists_ne_zero.mp (dim_pos T)
  let f := (regularIso (G := G)).hom ≫ T.value.symm x
  have ne : f ≠ 0 := by
    intro hz
    have hz' : T.value.symm x = 0 := (cancel_epi (regularIso (G := G)).hom).mp (by rw [comp_zero]; exact hz)
    exact hx (T.value.symm.injective (by rw [hz',map_zero]))
  have := epi_of_ne_zero_to_simple ne
  obtain ⟨g,h⟩ := DoubleRep.inverse f
  have gf : g ≫ f = 𝟙 T := (cancel_epi f).mp (by rw [h,Category.comp_id])
  let p := F.preimage (f ≫ g)
  have hp : p ≫ p = p := by
    apply F.map_injective
    rw [F.map_comp,show F.map p = f ≫ g from F.map_preimage _,Category.assoc,← Category.assoc g,gf,Category.id_comp]
  obtain ⟨Z,i,r,ir,ri⟩ := IsIdempotentComplete.idempotents_split _ p hp
  have t : F.map r ≫ F.map i = f ≫ g := by rw [← F.map_comp,ri]; exact F.map_preimage _
  refine ⟨Z,⟨F.map i ≫ f,g ≫ F.map r,?_,?_⟩⟩
  · rw [Category.assoc,← Category.assoc f,← t,Category.assoc,
      ← F.map_comp i r,ir,F.map_id,Category.comp_id,← F.map_comp,ir,F.map_id]
  · rw [Category.assoc,← Category.assoc (F.map r),t,Category.assoc,gf,
      Category.comp_id,gf]

instance : (realize G).EssSurj where
  mem_essImage T := by
    let L := (DoubleRep.labelsExist G).some
    obtain ⟨n,f,⟨e⟩⟩ := (DoubleRep.dimension G).decomposition L T
    let h (i : Fin n) := @simpleImage G _ _ _ (L.obj (f i)) (L.simple _)
    let U := fun i => (h i).witness
    exact ⟨⨁ U,⟨(realize G).mapBiproduct U ≪≫ biproduct.mapIso (fun i => (h i).getIso)
      ≪≫ e.symm⟩⟩

instance : (realize G).IsEquivalence where

abbrev equivalence (G : Type) [Group G] [Fintype G] [DecidableEq G] :
    C G ≌ DoubleRep G := (realize G).asEquivalence

abbrev basis (X : C G) := Pi.basisFun ℂ X.1.I

def coordinates (X Y : C G) :
    ((X.1.I → ℂ) ⊗[ℂ] (Y.1.I → ℂ)) ≃ₗ[ℂ] (X.1.I × Y.1.I → ℂ) :=
  ((basis X).tensorProduct (basis Y)).equivFun

omit [Fintype G] [DecidableEq G] in
theorem coord (x : X.1.I → ℂ) (y : Y.1.I → ℂ) (i : X.1.I) (j : Y.1.I) :
    coordinates X Y (x ⊗ₜ[ℂ] y) (i,j) = x i * y j := by
  simp [coordinates,basis,Module.Basis.tensorProduct_repr_tmul_apply,mul_comm]

omit [Fintype G] [DecidableEq G] in
theorem coord_basis (i : X.1.I) (j : Y.1.I) :
    coordinates X Y (basis X i ⊗ₜ[ℂ] basis Y j) = basis (X ⊗ Y) (i,j) := by
  change ((basis X).tensorProduct (basis Y)).equivFun
    (basis X i ⊗ₜ[ℂ] basis Y j) = Pi.basisFun ℂ (X.1.I × Y.1.I) (i,j)
  rw [← Module.Basis.tensorProduct_apply]
  funext p
  rw [Module.Basis.equivFun_apply,Module.Basis.repr_self]
  simp [Pi.single_apply,Finsupp.single_apply,eq_comm]

theorem grade_basis (X : C G) (i : X.1.I) (a : G) :
    (obj X).data.grade a (basis X i) = if a = X.1.deg i then basis X i else 0 := by
  change proj X a _ = _
  funext j
  by_cases e : j = i
  · subst j; simp [proj_apply,eq_comm,ite_apply]
  · simp [proj_apply,basis,Pi.single_eq_of_ne e,ite_apply]

theorem act_basis (X : C G) (t : G) (i j : X.1.I) :
    ((obj X).data.act t (basis X i)) j = act X t i j := by
  change (basis X i ᵥ* act X t) j = _
  simp [basis]

set_option maxHeartbeats 800000 in
def tensorIso (X Y : C G) : obj X ⊗ obj Y ≅ obj (X ⊗ Y) :=
  isoOfEquiv (coordinates X Y) (by
    apply maps_of_comp
    · intro a
      apply ((basis X).tensorProduct (basis Y)).ext
      rintro ⟨i,j⟩
      rw [Module.Basis.tensorProduct_apply]
      change coordinates X Y (pairGrade _ _ a _) = (obj (X ⊗ Y)).data.grade a
        (coordinates X Y (basis X i ⊗ₜ[ℂ] basis Y j))
      have h := pairGrade_apply (obj X).data (obj Y).data ((obj X).mem (basis X i))
        ((obj Y).mem (basis Y j)) ((grade_basis X i _).trans (ite_eq_left rfl))
        ((grade_basis Y j _).trans (ite_eq_left rfl)) a
      refine (congrArg (coordinates X Y) h).trans ?_
      refine Eq.trans ?_ (congrArg ((obj (X ⊗ Y)).data.grade a) (coord_basis i j).symm)
      refine Eq.trans ?_ (grade_basis (X ⊗ Y) (i,j) a).symm
      change coordinates X Y (if a = X.1.deg i * Y.1.deg j then
        basis X i ⊗ₜ[ℂ] basis Y j else 0) =
        if a = X.1.deg i * Y.1.deg j then basis (X ⊗ Y) (i,j) else 0
      split
      · exact coord_basis i j
      · exact map_zero _
    · intro t
      apply ((basis X).tensorProduct (basis Y)).ext
      rintro ⟨i,j⟩
      rw [Module.Basis.tensorProduct_apply]
      change coordinates X Y (TensorProduct.map ((obj X).data.act t) ((obj Y).data.act t)
        (basis X i ⊗ₜ[ℂ] basis Y j)) = (obj (X ⊗ Y)).data.act t
        (coordinates X Y (basis X i ⊗ₜ[ℂ] basis Y j))
      refine (congrArg (coordinates X Y) (TensorProduct.map_tmul _ _ _ _)).trans ?_
      refine Eq.trans ?_ (congrArg ((obj (X ⊗ Y)).data.act t) (coord_basis i j).symm)
      funext ⟨k,l⟩
      exact (coord (X := X) (Y := Y) _ _ k l).trans ((congrArg₂ (· * ·) (act_basis X t i k)
        (act_basis Y t j l)).trans (by
          erw [act_basis (X ⊗ Y) t (i,j) (k,l),act_tensor]
          simp [gamma,trivial])))

def unitIso : unit G ≅ obj (𝟙_ (C G)) :=
  isoOfEquiv (LinearEquiv.funUnique Unit ℂ ℂ).symm ⟨by
    intro a x
    funext i
    change (if a = 1 then (LinearMap.id : Module.End ℂ ℂ) else 0) x =
      if (1 : G) = a then x else 0
    simp [grade_scalar,eq_comm],by
    intro t x
    have h : act (𝟙_ (C G)) t = 1 := by
      apply Matrix.ext
      rintro ⟨⟩ ⟨⟩
      exact Graded.unitor_right (line (trivial G) t) () ()
    change (fun _ : Unit => x) = (fun _ : Unit => x) ᵥ* act (𝟙_ (C G)) t
    erw [h,vecMul_one]⟩

theorem onBasis (f : X ⟶ Y) (i : X.1.I) (j : Y.1.I) :
    lin ((realize G).map f) (basis X i) j = f.f.mat i j := by
  change (basis X i ᵥ* f.f.mat) j = _
  simp [basis]

theorem tensorExt {T : DoubleRep G} {f g : obj X ⊗ obj Y ⟶ T}
    (h : ∀ (i : X.1.I) (j : Y.1.I), lin f (basis X i ⊗ₜ[ℂ] basis Y j) =
      lin g (basis X i ⊗ₜ[ℂ] basis Y j)) : f = g := by
  apply eq_of_lin
  apply ((basis X).tensorProduct (basis Y)).ext
  rintro ⟨i,j⟩
  rw [Module.Basis.tensorProduct_apply]
  exact h i j

theorem tensorBasis (i : X.1.I) (j : Y.1.I) :
    lin (tensorIso X Y).hom (basis X i ⊗ₜ[ℂ] basis Y j) = basis (X ⊗ Y) (i,j) :=
  coord_basis i j

theorem natural {A B : C G} (f : X ⟶ Y) (g : A ⟶ B) :
    ((realize G).map f ⊗ₘ (realize G).map g) ≫ (tensorIso Y B).hom =
      (tensorIso X A).hom ≫ (realize G).map (f ⊗ₘ g) := by
  apply tensorExt (X := X) (Y := A)
  intro i j
  refine Eq.trans ?_ (congrArg (lin ((realize G).map (f ⊗ₘ g))) (tensorBasis i j).symm)
  funext ⟨k,l⟩
  exact (coord (X := Y) (Y := B) (lin ((realize G).map f) (basis X i))
    (lin ((realize G).map g) (basis A j)) k l).trans
    ((congrArg₂ (· * ·) (onBasis f i k) (onBasis g j l)).trans
      (onBasis (f ⊗ₘ g) (i,j) (k,l)).symm)

theorem assoc_basis (X Y Z : C G) (i : X.1.I) (j : Y.1.I) (k : Z.1.I) :
    lin ((realize G).map (α_ X Y Z).hom) (basis ((X ⊗ Y) ⊗ Z) ((i,j),k)) =
      basis (X ⊗ Y ⊗ Z) (i,j,k) := by
  funext p
  refine (onBasis _ _ _).trans ?_
  change X.1.I × Y.1.I × Z.1.I at p
  change (if (i,j,k) = p then ↑(1:ℂˣ) else (0:ℂ)) =
    Pi.basisFun ℂ (X.1.I × Y.1.I × Z.1.I) (i,j,k) p
  simp [Pi.single_apply,eq_comm]

theorem left_basis (X : C G) (i : X.1.I) :
    lin ((realize G).map (λ_ X).hom) (basis (𝟙_ (C G) ⊗ X) ((),i)) = basis X i := by
  funext p
  refine (onBasis _ _ _).trans ?_
  change (if i = p then ↑(1:ℂˣ) else (0:ℂ)) = basis X i p
  simp [basis,Pi.single_apply,eq_comm]

theorem right_basis (X : C G) (i : X.1.I) :
    lin ((realize G).map (ρ_ X).hom) (basis (X ⊗ 𝟙_ (C G)) (i,())) = basis X i := by
  funext p
  refine (onBasis _ _ _).trans ?_
  change (if i = p then ↑(1:ℂˣ) else (0:ℂ)) = basis X i p
  simp [basis,Pi.single_apply,eq_comm]

theorem vacuum : lin (unitIso (G := G)).hom 1 = basis (𝟙_ (C G)) () := by
  change (fun _ : Unit => (1:ℂ)) = Pi.basisFun ℂ Unit ()
  funext u
  simp

set_option maxHeartbeats 800000 in
def monoidal : (realize G).CoreMonoidal where
  εIso := unitIso
  μIso := tensorIso
  μIso_hom_natural_left f X := by
    simpa using! natural f (𝟙 X)
  μIso_hom_natural_right X f := by
    simpa using! natural (𝟙 X) f
  associativity X Y Z := by
    apply eq_of_lin
    apply (((basis X).tensorProduct (basis Y)).tensorProduct (basis Z)).ext
    rintro ⟨⟨i,j⟩,k⟩
    rw [Module.Basis.tensorProduct_apply,Module.Basis.tensorProduct_apply]
    let a := lin ((realize G).map (α_ X Y Z).hom)
    have l := congrArg (fun x => a (coordinates (X ⊗ Y) Z (x ⊗ₜ[ℂ] basis Z k)))
      (coord_basis (X := X) (Y := Y) i j)
    have r := congrArg (fun y => coordinates X (Y ⊗ Z) (basis X i ⊗ₜ[ℂ] y))
      (coord_basis (X := Y) (Y := Z) j k)
    exact l.trans ((congrArg a (coord_basis (X := X ⊗ Y) (Y := Z) (i,j) k)).trans
      ((assoc_basis X Y Z i j k).trans
        ((coord_basis (X := X) (Y := Y ⊗ Z) i (j,k)).symm.trans r.symm)))
  left_unitality X := by
    apply eq_of_lin
    apply ((Module.Basis.singleton Unit ℂ).tensorProduct (basis X)).ext
    rintro ⟨⟨⟩,i⟩
    rw [Module.Basis.tensorProduct_apply,Module.Basis.singleton_apply]
    let a := lin ((realize G).map (λ_ X).hom)
    have h := congrArg (fun x => a (coordinates (𝟙_ (C G)) X (x ⊗ₜ[ℂ] basis X i)))
      (vacuum (G := G))
    exact (one_smul ℂ (basis X i)).trans (h.trans ((congrArg a
      (coord_basis (X := 𝟙_ (C G)) (Y := X) () i)).trans (left_basis X i))).symm
  right_unitality X := by
    apply eq_of_lin
    apply ((basis X).tensorProduct (Module.Basis.singleton Unit ℂ)).ext
    rintro ⟨i,⟨⟩⟩
    rw [Module.Basis.tensorProduct_apply,Module.Basis.singleton_apply]
    let a := lin ((realize G).map (ρ_ X).hom)
    have h := congrArg (fun y => a (coordinates X (𝟙_ (C G)) (basis X i ⊗ₜ[ℂ] y)))
      (vacuum (G := G))
    exact (one_smul ℂ (basis X i)).trans (h.trans ((congrArg a
      (coord_basis (X := X) (Y := 𝟙_ (C G)) i ())).trans (right_basis X i))).symm

instance : (realize G).Monoidal := monoidal.toMonoidal

theorem braid_basis (X Y : C G) (i : X.1.I) (j : Y.1.I) :
    lin (β_ (obj X) (obj Y)).hom (basis X i ⊗ₜ[ℂ] basis Y j) =
      basis Y j ⊗ₜ[ℂ] (obj X).data.act (Y.1.deg j) (basis X i) := by
  have e := (grade_basis Y j (Y.1.deg j)).trans (ite_eq_left rfl)
  have t := cross_grade (obj X).data (obj Y).data (basis X i) (basis Y j)
    ((obj Y).mem _) (Y.1.deg j)
  rw [e] at t
  exact t

instance : (realize G).Braided where
  braided X Y := by
    apply tensorExt (X := X) (Y := Y)
    intro i j
    refine (congrArg (lin ((realize G).map (β_ X Y).hom)) (tensorBasis i j)).trans ?_
    refine Eq.trans ?_ (congrArg (coordinates Y X) (braid_basis X Y i j).symm)
    funext ⟨l,k⟩
    refine (onBasis (β_ X Y).hom (i,j) (l,k)).trans ?_
    refine (braid_entry X Y.1 i k j l).trans ?_
    refine Eq.trans ?_ (coord (X := Y) (Y := X) (basis Y j)
      ((obj X).data.act (Y.1.deg j) (basis X i)) l k).symm
    rw [act_basis]
    by_cases h : j = l
    · subst l; simp [basis]
    · simp [h,basis]

abbrev toCenter (G : Type) [Group G] [Fintype G] [DecidableEq G] :
    DoubleRep G ⥤ C G := (realize G).inv

instance : (toCenter G).Braided :=
  @ModularCategory.braidedInverse (DoubleRep G) (C G) _ _ _ _ _ _
    (realize G).asEquivalence (inferInstanceAs (realize G).Braided)

instance : (equivalence G).functor.Braided :=
  inferInstanceAs (realize G).Braided

instance : (equivalence G).inverse.Monoidal :=
  (equivalence G).inverseMonoidal

instance : (equivalence G).inverse.Braided :=
  inferInstanceAs (toCenter G).Braided

instance : (equivalence G).IsMonoidal := by
  exact (show letI := (equivalence G).inverseMonoidal
              (equivalence G).IsMonoidal from by
    let _ := (equivalence G).inverseMonoidal
    infer_instance)

theorem rotation_formula (X : C G) :
    lin ((realize G).map (TwistedDouble.rotation X)) = (obj X).data.twist := by
  apply (basis X).ext
  intro i
  have h := twist_grade (obj X).data (basis X i) ((obj X).mem _)
    ((grade_basis X i _).trans (ite_eq_left rfl))
  refine Eq.trans ?_ h.symm
  funext j
  exact (onBasis (TwistedDouble.rotation X) i j).trans
    (act_basis X (X.1.deg i) i j).symm

end CenterModel
open CenterModel

instance : RigidCategory (DoubleRep G) := ModularCategory.pulledRigid (toCenter G)

@[instance_reducible] def fusion (L : Split.Labels (DoubleRep G)) :
    FusionCategory (DoubleRep G) :=
  Split.fusion (dimension G) L (Module.finrank_self ℂ)
    (fun X Y => by
      change Module.finrank ℂ (X.carrier ⊗[ℂ] Y.carrier) = _
      rw [Module.finrank_tensorProduct]; rfl)

instance : FusionCategory (DoubleRep G) := fusion (labelsExist G).some

instance modular : ModularCategory (DoubleRep G) where
  toFusionCategory := inferInstance
  twist := ModularCategory.pullTwist (toCenter G)
  balance := ModularCategory.pull_balance (toCenter G)
  dual_twist := ModularCategory.pull_dual (toCenter G)
  nondegenerate X _h := ModularCategory.pull_nondegenerate (toCenter G) X

theorem twist_formula (X : DoubleRep G) :
    lin (modular.twist.hom.app X) = X.data.twist := by
  let R := realize G
  let F := toCenter G
  let i : R.obj (F.obj X) ≅ X := R.asEquivalence.counitIso.app X
  have comm : R.map (WeylLib.Cohomology.TwistedDouble.rotation (F.obj X)) ≫ i.hom =
      i.hom ≫ modular.twist.hom.app X := by
    have t : F.map (modular.twist.hom.app X) =
        WeylLib.Cohomology.TwistedDouble.rotation (F.obj X) :=
      ModularCategory.map_pullTwist F X
    rw [← t]
    exact R.asEquivalence.counitIso.hom.naturality (modular.twist.hom.app X)
  apply LinearMap.ext
  intro x
  obtain ⟨y,rfl⟩ : ∃ y, lin i.hom y = x :=
    ⟨lin i.inv x,congrArg (fun f => lin f x) i.inv_hom_id⟩
  have t := congrArg (fun f => lin f y) comm.symm
  rw [lin_comp,lin_comp] at t
  refine t.trans ?_
  have act := rotation_formula (F.obj X)
  change lin i.hom (lin ((realize G).map
    (WeylLib.Cohomology.TwistedDouble.rotation (F.obj X))) y) = _
  erw [act]
  change lin i.hom ((R.obj (F.obj X)).data.twist y) = _
  simp only [DoubleModule.twist,LinearMap.sum_apply,LinearMap.comp_apply,map_sum,
    i.hom.property.2,i.hom.property.1]

end
end WeylLib.Topo.DoubleRep
