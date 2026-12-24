import WeylLib.LocalSpectrum
import WeylLib.Split

namespace WeylLib.Topo

open CategoryTheory CategoryTheory.Limits MonoidalCategory MonObj

universe v u

namespace ModuleStructure
noncomputable section
variable {C : Type u} [F : FusionCategory.{v} C] {R : C} [MonObj R]
open Preadditive

def maps (M N : Mod C R) : Submodule ℂ (M.X ⟶ N.X) where
  carrier := {f | γ[R,M.X] ≫ f = R ◁ f ≫ γ[R,N.X]}
  zero_mem' := by simp [MonoidalPreadditive.whiskerLeft_zero]
  add_mem' := by
    intro f g hf hg
    change γ[R,M.X] ≫ (f + g) = R ◁ (f + g) ≫ γ[R,N.X]
    rw [comp_add,MonoidalPreadditive.whiskerLeft_add,add_comp,hf,hg]
  smul_mem' := by
    intro z f hf
    change γ[R,M.X] ≫ (z • f) = R ◁ (z • f) ≫ γ[R,N.X]
    rw [Linear.comp_smul,MonoidalLinear.whiskerLeft_smul,Linear.smul_comp,hf]

def unpack (M N : Mod C R) : (M ⟶ N) ≃ maps M N where
  toFun f := ⟨f.hom,f.isModHom.smul_hom⟩
  invFun f := Mod.Hom.mk' f.val f.property
  left_inv _ := rfl
  right_inv _ := rfl

instance : Preadditive (Mod C R) where
  homGroup M N := (unpack M N).addCommGroup
  add_comp _ _ _ f g h := Mod.Hom.ext (add_comp _ _ _ f.hom g.hom h.hom)
  comp_add _ _ _ f g h := Mod.Hom.ext (comp_add _ _ _ f.hom g.hom h.hom)

instance : Linear ℂ (Mod C R) where
  homModule M N := (unpack M N).addEquiv.module ℂ
  smul_comp _ _ _ z f g := Mod.Hom.ext (Linear.smul_comp _ _ _ z f.hom g.hom)
  comp_smul _ _ _ f z g := Mod.Hom.ext (Linear.comp_smul _ _ _ f.hom z g.hom)

instance : IsIdempotentComplete (Mod C R) where
  idempotents_split M p hp := by
    have : IsIdempotentComplete C :=
      (Idempotents.isIdempotentComplete_iff_hasEqualizer_of_id_and_idempotent C).mpr
        (fun _ _ _ => inferInstance)
    obtain ⟨T,i,r,ir,ri⟩ := IsIdempotentComplete.idempotents_split M.X p.hom
      (congrArg Mod.Hom.hom hp)
    let a := R ◁ i ≫ γ[R,M.X] ≫ r
    have ip : i ≫ p.hom = i := by rw [← ri,← Category.assoc,ir,Category.id_comp]
    have pr : p.hom ≫ r = r := by rw [← ri,Category.assoc,ir,Category.comp_id]
    have lin : γ[R,M.X] ≫ p.hom = R ◁ p.hom ≫ γ[R,M.X] := p.isModHom.smul_hom
    have ai : a ≫ i = R ◁ i ≫ γ[R,M.X] := by
      unfold a
      rw [Category.assoc,Category.assoc,ri,lin,← Category.assoc,← whiskerLeft_comp,ip]
    have ra : γ[R,M.X] ≫ r = R ◁ r ≫ a := by
      unfold a
      rw [← Category.assoc,← whiskerLeft_comp,ri,← Category.assoc,← lin,Category.assoc,pr]
    have : Mono i := ⟨fun f g h => by
      simpa only [Category.assoc,ir,Category.comp_id] using congrArg (· ≫ r) h⟩
    let N : Mod C R := {
      X := T
      mod := {
        smul := a
        one_smul := by
          change η[R] ▷ T ≫ a = (λ_ T).hom
          apply (cancel_mono i).mp
          rw [Category.assoc,ai,← whisker_exchange_assoc,ModObj.one_smul_self,leftUnitor_naturality]
        mul_smul := by
          change μ[R] ▷ T ≫ a = (α_ R R T).hom ≫ R ◁ a ≫ a
          apply (cancel_mono i).mp
          rw [Category.assoc,ai,← whisker_exchange_assoc,Category.assoc,Category.assoc,ai,
            ← Category.assoc (R ◁ a),← whiskerLeft_comp,ai,whiskerLeft_comp,Category.assoc (R ◁ R ◁ i),ModObj.mul_smul_self_flip,
            associator_inv_naturality_right_assoc,Iso.hom_inv_id_assoc] } }
    exact ⟨N,Mod.Hom.mk' i ai,Mod.Hom.mk' r ra,Mod.Hom.ext ir,Mod.Hom.ext ri⟩

attribute [local instance] FusionCategory.homFinite

def underlying (M N : Mod C R) : (M ⟶ N) →ₗ[ℂ] (M.X ⟶ N.X) where
  toFun := Mod.Hom.hom
  map_add' := by intros; rfl
  map_smul' := by intros; rfl

instance homFinite (M N : Mod C R) : FiniteDimensional ℂ (M ⟶ N) :=
  FiniteDimensional.of_injective (underlying M N) (fun _ _ h => Mod.Hom.ext h)

def generator (C : Type u) [G : FusionCategory.{v} C] := ⨁ G.representative

def post {M N : Mod C R} (f : M ⟶ N) :
    (generator C ⟶ M.X) →ₗ[ℂ] (generator C ⟶ N.X) :=
  Linear.rightComp ℂ _ f.hom

theorem detects (M : Mod C R) (h : 𝟙 M ≠ 0) :
    0 < Module.finrank ℂ (generator C ⟶ M.X) := by
  by_contra! z
  have vanish := finrank_zero_iff_forall_zero.mp (Nat.eq_zero_of_le_zero z)
  obtain ⟨n,t,⟨e⟩⟩ := F.decompose M.X
  have he : e.inv = 0 := by
    apply biproduct.hom_ext'
    intro j
    have hz := vanish (biproduct.π F.representative (t j) ≫
      biproduct.ι (fun k => F.representative (t k)) j ≫ e.inv)
    have v := congrArg (biproduct.ι F.representative (t j) ≫ ·) hz
    unfold generator at v
    rw [← Category.assoc,biproduct.ι_π_self,Category.id_comp,comp_zero] at v
    rw [v,comp_zero]
  apply h
  apply Mod.Hom.ext
  change 𝟙 M.X = 0
  rw [← e.hom_inv_id,he,comp_zero]

def dimension [BraidedCategory C] (A : CondensableAlgebra C) : Split.Dimension A.Modules where
  inverse := A.inner_inverse
  size M := Module.finrank ℂ (generator C ⟶ M.X)
  positive := detects
  trace M := (LinearMap.trace ℂ (generator C ⟶ M.X)).comp ({
    toFun := fun f => post (M := M) (N := M) f
    map_add' := by
      intro f g
      apply LinearMap.ext
      intro x
      exact comp_add _ _ _ x f.hom g.hom
    map_smul' := by
      intro z f
      apply LinearMap.ext
      intro x
      exact Linear.comp_smul _ _ _ x z f.hom } : (M ⟶ M) →ₗ[ℂ] Module.End ℂ (generator C ⟶ M.X))
  cyclic {M N} f g := by
    have eq {X Y : A.Modules} (i : X ⟶ Y) (j : Y ⟶ X) :
        post (i ≫ j) = (post j).comp (post i) :=
      LinearMap.ext fun x => (Category.assoc x i.hom j.hom).symm
    change LinearMap.trace ℂ _ (post (f ≫ g)) = LinearMap.trace ℂ _ (post (g ≫ f))
    rw [eq,eq]
    exact LinearMap.trace_comp_comm' (post f) (post g)
  trace_id M := by
    have h : post (𝟙 M) = LinearMap.id := LinearMap.ext fun x => Category.comp_id x
    change LinearMap.trace ℂ _ (post (𝟙 M)) = _
    rw [h,LinearMap.trace_id]

theorem semisimple [BraidedCategory C] (A : CondensableAlgebra C) (M : A.Modules) :
    Nonempty (Split.Parts M) := (dimension A).semisimple M

open BraidedCategory

theorem local_retract [BraidedCategory C] (A : CondensableAlgebra C)
    {M N : A.Modules} (h : A.localModules M) (i : N ⟶ M) (r : M ⟶ N) (ir : i ≫ r = 𝟙 N) :
    A.localModules N := by
  have ir' : i.hom ≫ r.hom = 𝟙 N.X := congrArg Mod.Hom.hom ir
  have : Mono i.hom := ⟨fun f g e => by
    simpa only [Category.assoc,ir',Category.comp_id] using congrArg (· ≫ r.hom) e⟩
  have lin : γ[A.X,N.X] ≫ i.hom = A.X ◁ i.hom ≫ γ[A.X,M.X] := i.isModHom.smul_hom
  unfold CondensableAlgebra.localModules at *
  apply (cancel_mono i.hom).mp
  rw [Category.assoc,Category.assoc,lin,← braiding_naturality_left_assoc,
    ← braiding_naturality_right_assoc,h]

theorem local_semisimple [BraidedCategory C] (A : CondensableAlgebra C) (M : A.Local) :
    ∃ d : Split.Parts M.obj, ∀ j, A.localModules (d.obj j) := by
  obtain ⟨d⟩ := semisimple A M.obj
  exact ⟨d,fun j => local_retract A M.property (d.inc j) (d.pr j) (d.diag j)⟩

variable [BraidedCategory C] (A : CondensableAlgebra C)

theorem labels : Nonempty (Split.Labels A.Modules) := by
  let : HasKernels A.Modules := Split.kernels A.inner_inverse
  apply (dimension A).labelsExist (A.freeObj (generator C))
  intro X sx
  have := Module.nontrivial_of_finrank_pos (detects X (id_ne_zero X))
  obtain ⟨f,h⟩ := exists_ne (0 : generator C ⟶ X.X)
  let e := A.freeHom (generator C) X
  exact ⟨e.symm f,fun z => h (by
    rw [← e.apply_symm_apply f,z]
    change (λ_ _).inv ≫ η[A.X] ▷ _ ≫ 0 = 0
    simp)⟩

theorem regular_scalar (f : Mod.regular A.X ⟶ Mod.regular A.X) :
    ∃ z : ℂ, f = z • 𝟙 _ := by
  obtain ⟨z,h⟩ := (finrank_eq_one_iff_of_ne_zero' (K := ℂ) _ A.unit_ne_zero).mp
    A.connected (η[A.X] ≫ f.hom)
  have l : μ[A.X] ≫ f.hom = A.X ◁ f.hom ≫ μ[A.X] := f.isModHom.smul_hom
  refine ⟨z,Mod.Hom.ext ?_⟩
  change f.hom = z • 𝟙 A.X
  apply (cancel_epi (ρ_ A.X).hom).mp
  erw [← MonObj.mul_one,Category.assoc,l,← Category.assoc,← whiskerLeft_comp,← h,
    MonoidalLinear.whiskerLeft_smul,Linear.smul_comp,Linear.comp_smul,Category.comp_id]
  rfl

theorem regular_simple : Simple (Mod.regular A.X) where
  mono_isIso_iff_nonzero f _ := by
    constructor
    · intro iso hz
      have t : 𝟙 (Mod.regular A.X) = 0 := by
        exact (IsIso.inv_hom_id f).symm.trans ((congrArg (inv f ≫ ·) hz).trans comp_zero)
      have eq : 𝟙 A.X = 0 := congrArg Mod.Hom.hom t
      exact A.unit_ne_zero (by rw [← Category.comp_id η[A.X],eq,comp_zero])
    · intro ne
      obtain ⟨r,h⟩ := A.inner_inverse f
      have fr := (cancel_mono f).mp (show (f ≫ r) ≫ f = 𝟙 _ ≫ f by
        rw [Category.assoc,h,Category.id_comp])
      obtain ⟨z,hz⟩ := regular_scalar A (r ≫ f)
      rw [hz,Linear.comp_smul,Category.comp_id] at h
      have e : z = 1 := smul_left_injective ℂ ne (h.trans (one_smul ℂ f).symm)
      rw [e,one_smul] at hz
      exact ⟨r,fr,hz⟩

theorem split_into {n : ℕ} (T : Fin n → A.Modules)
    (cover : ∀ X : A.Modules, Simple X → A.localModules X → ∃ j, Nonempty (T j ≅ X))
    (M : A.Local) : A.SplitsOver M.obj T := by
  classical
  obtain ⟨d,hd⟩ := local_semisimple A M
  let e := (Fintype.equivFin d.I).symm
  choose f hf using fun i => cover (d.obj (e i)) (d.simple _) (hd _)
  let b := fun i => (hf i).some
  refine ⟨_,f,fun i => (b i).hom ≫ d.inc (e i),fun i => d.pr (e i) ≫ (b i).inv,?_,?_,?_⟩
  · have h : ∑ i, (d.pr (e i) ≫ (b i).inv) ≫ (b i).hom ≫ d.inc (e i) = 𝟙 M.obj := by
      simp only [Category.assoc,Iso.inv_hom_id_assoc]
      exact (Equiv.sum_comp e (fun i => d.pr i ≫ d.inc i)).trans d.full
    let U := underlying M.obj M.obj
    exact (map_sum U _ _).symm.trans (congrArg U h)
  · intro k
    apply congrArg Mod.Hom.hom (show ((b k).hom ≫ d.inc (e k)) ≫ d.pr (e k) ≫ (b k).inv =
      𝟙 (T (f k)) by rw [Category.assoc,← Category.assoc (d.inc _),d.diag,Category.id_comp,
        Iso.hom_inv_id])
  · intro k l ne
    exact congrArg Mod.Hom.hom (show ((b k).hom ≫ d.inc (e k)) ≫ d.pr (e l) ≫ (b l).inv =
      0 by rw [Category.assoc,← Category.assoc (d.inc _),d.off _ _ (fun h => ne (e.injective h)),
        zero_comp,comp_zero])

theorem weight_pos (M : A.Modules) [Simple M] : 0 < A.weight M := by
  apply div_pos _ A.positive
  obtain ⟨n,t,⟨e⟩⟩ := F.decompose M.X
  have : Nonempty (Fin n) := by
    by_contra! h
    have z := detects M (id_ne_zero M)
    rw [(Linear.homCongr ℂ (Iso.refl _) e).finrank_eq,(FusionCategory.toSum _ _).finrank_eq,
      Module.finrank_pi_fintype] at z
    simp at z
  rw [F.dim_iso e,F.dim_sum]
  exact Finset.sum_pos (fun i _ => F.dim_positive (t i)) Finset.univ_nonempty

theorem spectrum : Nonempty A.LocalSpectrum := by
  classical
  let : HasKernels A.Modules := Split.kernels A.inner_inverse
  obtain ⟨L⟩ := labels A
  have := regular_simple A
  obtain ⟨v,⟨hv⟩⟩ := L.cover (Mod.regular A.X)
  let J := {j : Fin L.n // A.localModules (L.obj j)}
  let e := (Fintype.equivFin J).symm
  let w : J := ⟨v,local_retract A A.regular_local hv.hom hv.inv hv.hom_inv_id⟩
  let a := e.symm w
  let T : Fin (Fintype.card J) → A.Local := fun j =>
    if j = a then ⟨Mod.regular A.X,A.regular_local⟩ else ⟨L.obj (e j).val,(e j).property⟩
  have iso (j) : Nonempty ((T j).obj ≅ L.obj (e j).val) := by
    unfold T
    split
    · subst j
      unfold a
      rw [Equiv.apply_symm_apply]
      exact ⟨hv.symm⟩
    · exact ⟨Iso.refl _⟩
  have simpT (j) : Simple (T j).obj := by
    have := L.simple (e j).val
    exact Simple.of_iso (iso j).some
  refine ⟨⟨_,T,?_,a,by simp [T],fun j => @weight_pos _ _ _ A _ (simpT j),?_,?_,?_⟩⟩
  · intro closed j f
    have := simpT j
    obtain ⟨z,h⟩ := endomorphism_simple_eq_smul_id ℂ f
    exact ⟨z,congrArg Mod.Hom.hom h.symm⟩
  · intro j zero
    have := simpT j
    exact id_ne_zero _ (Mod.Hom.ext zero : 𝟙 (T j).obj = 0)
  · intro j k ne f
    have := simpT j
    have := simpT k
    by_cases z : f = 0
    · subst f; rfl
    have := isIso_of_hom_simple z
    exact (ne (e.injective (Subtype.ext (L.distinct _ _
      ⟨(iso j).some.symm ≪≫ asIso f ≪≫ (iso k).some⟩)))).elim
  · apply split_into
    intro X sx loc
    obtain ⟨k,⟨b⟩⟩ := L.cover X
    let p : J := ⟨k,local_retract A loc b.hom b.inv b.hom_inv_id⟩
    refine ⟨e.symm p,⟨(iso _).some ≪≫ ?_⟩⟩
    rw [Equiv.apply_symm_apply]
    exact b

theorem resolution (L : Split.Labels A.Modules) (X : C) :
    ∃ p : ∀ j, A.FreeResolution (L.obj j) X,
      ∑ j, ∑ a, ((p j).proj a).hom ≫ ((p j).inc a).hom = 𝟙 (A.freeObj X).X := by
  classical
  let M := A.freeObj X
  obtain ⟨d⟩ := semisimple A M
  choose f hf using fun i => @Split.Labels.cover _ _ _ L (d.obj i) (d.simple i)
  let J (j) := {i // f i = j}
  let e (j) := (Fintype.equivFin (J j)).symm
  let k (j) (a : Fin (Fintype.card (J j))) := (e j a).val
  have iso (j) (a) : Nonempty (L.obj j ≅ d.obj (k j a)) := by
    have h := hf (k j a)
    rwa [show f (k j a) = j from (e j a).property] at h
  let b := fun j a => (iso j a).some
  let p (j) : A.FreeResolution (L.obj j) X := {
    n := Fintype.card (J j)
    inc := fun a => (b j a).hom ≫ d.inc (k j a)
    proj := fun a => d.pr (k j a) ≫ (b j a).inv
    orthogonal := by
      intro a c
      split
      · subst c
        exact congrArg Mod.Hom.hom (show ((b j a).hom ≫ d.inc (k j a)) ≫
          d.pr (k j a) ≫ (b j a).inv = 𝟙 _ by simp [← Category.assoc (d.inc _),d.diag])
      · next ne =>
        have h : k j a ≠ k j c := fun eq => ne ((e j).injective (Subtype.ext eq))
        exact congrArg Mod.Hom.hom (show ((b j a).hom ≫ d.inc (k j a)) ≫
          d.pr (k j c) ≫ (b j c).inv = 0 by
          rw [Category.assoc,← Category.assoc (d.inc _),d.off _ _ h,zero_comp,comp_zero]) }
  refine ⟨p,?_⟩
  let U := underlying M M
  have total := (Equiv.sum_comp (Equiv.sigmaFiberEquiv f)
    (fun i => d.pr i ≫ d.inc i)).trans d.full
  rw [Fintype.sum_sigma] at total
  refine Eq.trans ?_ (congrArg U total)
  rw [map_sum]
  apply Finset.sum_congr rfl
  intro j _
  rw [← Equiv.sum_comp (e j),map_sum]
  apply Finset.sum_congr rfl
  intro a _
  exact congrArg U (show (d.pr (k j a) ≫ (b j a).inv) ≫ (b j a).hom ≫ d.inc (k j a) =
    d.pr (k j a) ≫ d.inc (k j a) by simp)

theorem branching (closed : IsAlgClosed ℂ) : Nonempty A.Branching := by
  let := closed
  let : HasKernels A.Modules := Split.kernels A.inner_inverse
  obtain ⟨L⟩ := labels A
  choose p hp using fun i => resolution A L (F.representative i)
  refine ⟨⟨L.n,L.obj,p,?_,?_,?_,hp⟩⟩
  · intro j k f ne
    have := L.simple j
    have := L.simple k
    by_cases z : f = 0
    · subst f; rfl
    have := isIso_of_hom_simple z
    exact (ne (L.distinct j k ⟨asIso f⟩)).elim
  · intro j f
    let M := L.obj j
    let U := underlying M M
    have := L.simple j
    obtain ⟨z,h⟩ := endomorphism_simple_eq_smul_id ℂ f
    exact ⟨z,congrArg U h.symm⟩
  · intro j z
    have := L.simple j
    exact id_ne_zero _ (Mod.Hom.ext z : 𝟙 (L.obj j) = 0)

theorem module_dimension (closed : IsAlgClosed ℂ) :
    ∃ D : A.Branching, (∑ j, A.weight (D.obj j) ^ 2) * F.fpdim A.X =
      ∑ i, F.fpdim (F.representative i) ^ 2 := by
  obtain ⟨D⟩ := branching A closed
  exact ⟨D,D.module_dimension closed⟩

def vacuumMap (M N : A.Modules) : (M ⟶ N) →ₗ[ℂ]
    ((Mod.regular A.X ⟶ M) →ₗ[ℂ] (Mod.regular A.X ⟶ N)) where
  toFun := Linear.rightComp ℂ (Mod.regular A.X)
  map_add' f g := LinearMap.ext fun x => comp_add _ _ _ x f g
  map_smul' z f := LinearMap.ext fun x => Linear.comp_smul _ _ _ x z f

theorem fully_faithful (M N : A.Modules)
    (h : A.SplitsOver M (fun _ : Fin 1 => Mod.regular A.X)) :
    Function.Bijective (vacuumMap A M N) := by
  obtain ⟨m,_,u,v,total,_,_⟩ := h
  have sum : ∑ i, v i ≫ u i = 𝟙 M := by
    apply Mod.Hom.ext
    exact (map_sum (underlying M M) _ _).trans total
  constructor
  · intro f g eq
    have point (i) : u i ≫ f = u i ≫ g := LinearMap.congr_fun eq (u i)
    calc
      f = (∑ i, v i ≫ u i) ≫ f := by rw [sum,Category.id_comp]
      _ = (∑ i, v i ≫ u i) ≫ g := by simp only [sum_comp,Category.assoc,point]
      _ = g := by rw [sum,Category.id_comp]
  · intro L
    refine ⟨∑ i, v i ≫ L (u i),LinearMap.ext fun x => ?_⟩
    change x ≫ (∑ i, v i ≫ L (u i)) = L x
    have eq : x = ∑ i, (x ≫ v i) ≫ u i := by
      simp only [Category.assoc,← comp_sum,sum,Category.comp_id]
    conv => rhs; rw [eq,map_sum]
    rw [comp_sum]
    apply Finset.sum_congr rfl
    intro i _
    obtain ⟨z,hz⟩ := regular_scalar A (x ≫ v i)
    rw [← Category.assoc,hz,Linear.smul_comp,Linear.smul_comp,Category.id_comp,Category.id_comp,
      map_smul]

theorem vacuum_equiv (closed : IsAlgClosed ℂ) (D : A.LocalSpectrum) (S : D.ModularData)
    (maximal : F.fpdim A.X ^ 2 = ∑ i, F.fpdim (F.representative i) ^ 2)
    (M N : A.Local) : Function.Bijective (vacuumMap A M.obj N.obj) :=
  fully_faithful A M.obj N.obj ((D.lagrangian_iff closed S).mp maximal M)

theorem powers (M : A.Local) (n : ℕ) :
    ∃ (P : A.Local) (p : Fin n → (P.obj ⟶ M.obj)),
      ∀ X : A.Modules, Function.Bijective (fun f : X ⟶ P.obj => fun i => f ≫ p i) := by
  classical
  let T := fun _ : Fin n => M.obj.X
  let a := biproduct.lift (f := T) (fun i => A.X ◁ biproduct.π T i ≫ γ[A.X,M.obj.X])
  have ap (i) : a ≫ biproduct.π T i = A.X ◁ biproduct.π T i ≫ γ[A.X,M.obj.X] :=
    biproduct.lift_π _ _
  let N : A.Modules := {
    X := ⨁ T
    mod := {
      smul := a
      one_smul := by
        change η[A.X] ▷ (⨁ T) ≫ a = (λ_ _).hom
        apply biproduct.hom_ext
        intro i
        rw [Category.assoc,ap,← whisker_exchange_assoc,ModObj.one_smul_self,leftUnitor_naturality]
      mul_smul := by
        change μ[A.X] ▷ (⨁ T) ≫ a = (α_ _ _ _).hom ≫ A.X ◁ a ≫ a
        apply biproduct.hom_ext
        intro i
        rw [Category.assoc,ap,← whisker_exchange_assoc,Category.assoc,Category.assoc,ap,
          ← Category.assoc (A.X ◁ a),← whiskerLeft_comp,ap,whiskerLeft_comp,
          Category.assoc (A.X ◁ A.X ◁ biproduct.π T i),ModObj.mul_smul_self_flip,
          associator_inv_naturality_right_assoc,Iso.hom_inv_id_assoc] } }
  have h : A.localModules N := by
    change (β_ A.X (⨁ T)).hom ≫ (β_ (⨁ T) A.X).hom ≫ a = a
    apply biproduct.hom_ext
    intro i
    rw [Category.assoc,Category.assoc,ap,← braiding_naturality_left_assoc,
      ← braiding_naturality_right_assoc]
    exact congrArg (A.X ◁ biproduct.π T i ≫ ·) M.property
  refine ⟨⟨N,h⟩,fun i => Mod.Hom.mk' (biproduct.π T i) (ap i),fun X => ⟨?_,?_⟩⟩
  · intro f g eq
    exact Mod.Hom.ext (biproduct.hom_ext _ _ fun i => congrArg Mod.Hom.hom (congrFun eq i))
  · intro g
    let f := biproduct.lift (f := T) (fun i => (g i).hom)
    have fp (i) : f ≫ biproduct.π T i = (g i).hom := biproduct.lift_π _ _
    have lin : γ[A.X,X.X] ≫ f = A.X ◁ f ≫ a := by
      apply biproduct.hom_ext
      intro i
      rw [Category.assoc,fp,Category.assoc,ap,← Category.assoc,← whiskerLeft_comp,fp]
      exact (g i).isModHom.smul_hom
    exact ⟨Mod.Hom.mk' f lin,funext fun i => Mod.Hom.ext (fp i)⟩

def vacuum : A.Local ⥤ FGModuleCat.{v} ℂ where
  obj M := FGModuleCat.of ℂ (Mod.regular A.X ⟶ M.obj)
  map f := FGModuleCat.ofHom (vacuumMap A _ _ f.hom)
  map_id _ := FGModuleCat.hom_ext (LinearMap.ext fun x => Category.comp_id x)
  map_comp f g := FGModuleCat.hom_ext (LinearMap.ext fun x => (Category.assoc x f.hom g.hom).symm)

instance vacuumLinear : (vacuum A).Linear ℂ where
  map_smul := by
    intro M N f z
    apply FGModuleCat.hom_ext
    exact map_smul (vacuumMap A M.obj N.obj) z f.hom

theorem essential : (vacuum A).EssSurj where
  mem_essImage V := by
    let U := Mod.regular A.X
    let n := Module.finrank ℂ V
    obtain ⟨P,p,hp⟩ := powers A ⟨U,A.regular_local⟩ n
    let E : (U ⟶ P.obj) →ₗ[ℂ] (Fin n → (U ⟶ U)) := {
      toFun := fun f i => f ≫ p i
      map_add' := fun f g => funext fun i => add_comp _ _ _ f g (p i)
      map_smul' := fun z f => funext fun i => Linear.smul_comp _ _ _ z f (p i) }
    have := regular_simple A
    have one : Module.finrank ℂ (U ⟶ U) = 1 :=
      (finrank_eq_one_iff_of_ne_zero' (𝟙 U) (id_ne_zero U)).mpr
        (fun f => by obtain ⟨z,h⟩ := regular_scalar A f; exact ⟨z,h.symm⟩)
    have dim : Module.finrank ℂ (U ⟶ P.obj) = Module.finrank ℂ V := by
      rw [(LinearEquiv.ofBijective E (hp U)).finrank_eq,Module.finrank_pi_fintype]
      simp [one,n]
    exact ⟨P,⟨(LinearEquiv.ofFinrankEq _ _ dim).toFGModuleCatIso⟩⟩

theorem vacuum_isEquivalence (closed : IsAlgClosed ℂ) (D : A.LocalSpectrum) (S : D.ModularData)
    (maximal : F.fpdim A.X ^ 2 = ∑ i, F.fpdim (F.representative i) ^ 2) :
    (vacuum A).IsEquivalence where
  faithful := ⟨fun {M N f g} h => ObjectProperty.hom_ext A.localModules
    ((vacuum_equiv A closed D S maximal M N).1 (congrArg (fun k => k.hom.hom) h))⟩
  full := ⟨fun {M N} f => by
    obtain ⟨g,h⟩ := (vacuum_equiv A closed D S maximal M N).2 f.hom.hom
    exact ⟨ObjectProperty.homMk g,FGModuleCat.hom_ext h⟩⟩
  essSurj := essential A

theorem lagrangian_iff_equivalence (closed : IsAlgClosed ℂ) (D : A.LocalSpectrum)
    (S : D.ModularData) :
    F.fpdim A.X ^ 2 = ∑ i, F.fpdim (F.representative i) ^ 2 ↔ (vacuum A).IsEquivalence := by
  refine ⟨vacuum_isEquivalence A closed D S,fun h => (D.maximal_iff closed S).mpr ?_⟩
  intro j
  by_contra ne
  have vanish := D.schur D.vacuum j (Ne.symm ne)
  rw [D.unit] at vanish
  let z : D.obj j ⟶ D.obj j := ObjectProperty.homMk (0 : (D.obj j).obj ⟶ (D.obj j).obj)
  have eq : (vacuum A).map (𝟙 (D.obj j)) = (vacuum A).map z := by
    apply FGModuleCat.hom_ext
    apply LinearMap.ext
    intro f
    change (Mod.regular A.X ⟶ (D.obj j).obj) at f
    change f ≫ 𝟙 (D.obj j).obj = f ≫ (0 : (D.obj j).obj ⟶ (D.obj j).obj)
    rw [Category.comp_id,comp_zero]
    exact Mod.Hom.ext (vanish f)
  have hz := (vacuum A).map_injective eq
  exact D.nonzero j (congrArg (fun k => k.hom.hom) hz)

end
end ModuleStructure

end WeylLib.Topo
