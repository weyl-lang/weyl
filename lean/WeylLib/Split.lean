import WeylLib.Topo

namespace WeylLib.Topo

open CategoryTheory CategoryTheory.Limits MonoidalCategory MonObj

universe v u

namespace Split
variable {C : Type u} [Category.{v} C] [Preadditive C]
  (inverse : ∀ {X Y : C} (f : X ⟶ Y), ∃ g : Y ⟶ X, f ≫ g ≫ f = f)

include inverse in
theorem kernels [IsIdempotentComplete C] : HasKernels C where
  has_limit {X Y} f := by
    obtain ⟨g,h⟩ := inverse f
    let p := 𝟙 X - f ≫ g
    have annih : p ≫ f = 0 := by simp [p,Preadditive.sub_comp,h]
    have idem : p ≫ p = p := Idempotents.idem_of_id_sub_idem _ (by
      rw [← Category.assoc,Category.assoc f g f,h])
    obtain ⟨T,i,r,ir,ri⟩ := IsIdempotentComplete.idempotents_split _ p idem
    have : Mono i := by
      constructor
      intro W a b eq
      simpa only [Category.assoc,ir,Category.comp_id] using congrArg (· ≫ r) eq
    have e : i ≫ f = 0 := by
      calc
        _ = i ≫ (r ≫ i) ≫ f := by rw [← Category.assoc,← Category.assoc,ir,Category.id_comp]
        _ = 0 := by rw [ri,annih,comp_zero]
    refine ⟨⟨KernelFork.ofι i e,KernelFork.IsLimit.ofι' i e ?_⟩⟩
    intro W k hk
    refine ⟨k ≫ r,?_⟩
    rw [Category.assoc,ri,show p = 𝟙 X - f ≫ g from rfl,Preadditive.comp_sub,
      Category.comp_id,← Category.assoc,hk,zero_comp,sub_zero]

include inverse in
theorem cokernels [IsIdempotentComplete C] : HasCokernels C where
  has_colimit {X Y} f := by
    obtain ⟨g,h⟩ := inverse f
    let p := 𝟙 Y - g ≫ f
    have annih : f ≫ p = 0 := by simp [p,Preadditive.comp_sub,h]
    have idem : p ≫ p = p := Idempotents.idem_of_id_sub_idem _ (by
      rw [Category.assoc,h])
    obtain ⟨T,i,r,ir,ri⟩ := IsIdempotentComplete.idempotents_split _ p idem
    have : Epi r := by
      constructor
      intro W a b eq
      simpa only [← Category.assoc,ir,Category.id_comp] using congrArg (i ≫ ·) eq
    have e : f ≫ r = 0 := by
      calc
        _ = f ≫ (r ≫ i) ≫ r := by rw [Category.assoc r,ir,Category.comp_id]
        _ = 0 := by rw [ri,← Category.assoc,annih,zero_comp]
    refine ⟨⟨CokernelCofork.ofπ r e,CokernelCofork.IsColimit.ofπ' r e ?_⟩⟩
    intro W k hk
    refine ⟨i ≫ k,?_⟩
    rw [← Category.assoc,ri,show p = 𝟙 Y - g ≫ f from rfl,Preadditive.sub_comp,
      Category.id_comp,Category.assoc,hk,comp_zero,sub_zero]

include inverse in
theorem normalMono : IsNormalMonoCategory C where
  normalMonoOfMono {X Y} f _ := by
    obtain ⟨g,h⟩ := inverse f
    have e : f ≫ (𝟙 Y - g ≫ f) = 0 := by rw [Preadditive.comp_sub,Category.comp_id,h,sub_self]
    refine ⟨⟨Y,_,e,KernelFork.IsLimit.ofι' f e ?_⟩⟩
    intro W k hk
    rw [Preadditive.comp_sub,Category.comp_id,sub_eq_zero] at hk
    exact ⟨k ≫ g,(Category.assoc _ _ _).trans hk.symm⟩

include inverse in
theorem normalEpi : IsNormalEpiCategory C where
  normalEpiOfEpi {X Y} f _ := by
    obtain ⟨g,h⟩ := inverse f
    have e : (𝟙 X - f ≫ g) ≫ f = 0 := by
      rw [Preadditive.sub_comp,Category.id_comp,Category.assoc,h,sub_self]
    refine ⟨⟨X,_,e,CokernelCofork.IsColimit.ofπ' f e ?_⟩⟩
    intro W k hk
    rw [Preadditive.sub_comp,Category.id_comp,Category.assoc,sub_eq_zero] at hk
    exact ⟨g ≫ k,hk.symm⟩

@[instance_reducible] def abelian [HasFiniteBiproducts C]
    (split : ∀ {X : C} (p : X ⟶ X), p ≫ p = p →
      ∃ (T : C) (i : T ⟶ X) (r : X ⟶ T), i ≫ r = 𝟙 _ ∧ r ≫ i = p) : Abelian C := by
  letI : IsIdempotentComplete C := ⟨fun _ => split⟩
  exact { toIsNormalMonoCategory := normalMono inverse
          toIsNormalEpiCategory := normalEpi inverse
          has_kernels := kernels inverse
          has_cokernels := cokernels inverse }

noncomputable section
variable {X Y : C}

structure Parts (X : C) where
  I : Type
  [fin : Fintype I]
  obj : I → C
  simple : ∀ j, Simple (obj j)
  inc : ∀ j, obj j ⟶ X
  pr : ∀ j, X ⟶ obj j
  diag : ∀ j, inc j ≫ pr j = 𝟙 _
  off : ∀ j k, j ≠ k → inc j ≫ pr k = 0
  full : ∑ j, pr j ≫ inc j = 𝟙 X

attribute [instance] Parts.fin

def empty (h : 𝟙 X = 0) : Parts X where
  I := Empty
  obj := fun i => i.elim
  simple := fun i => i.elim
  inc := fun i => i.elim
  pr := fun i => i.elim
  diag := fun i => i.elim
  off := fun i => i.elim
  full := by simp [h]

def singleton (X : C) [Simple X] : Parts X where
  I := Unit
  obj _ := X
  simple _ := inferInstance
  inc _ := 𝟙 _
  pr _ := 𝟙 _
  diag _ := Category.id_comp _
  off _ _ h := (h (Subsingleton.elim _ _)).elim
  full := by simp

def join {Z : C} (a : Parts Y) (b : Parts Z)
    (i : Y ⟶ X) (p : X ⟶ Y) (j : Z ⟶ X) (q : X ⟶ Z)
    (ip : i ≫ p = 𝟙 _) (jq : j ≫ q = 𝟙 _)
    (iq : i ≫ q = 0) (jp : j ≫ p = 0) (sum : p ≫ i + q ≫ j = 𝟙 _) : Parts X where
  I := a.I ⊕ b.I
  obj := Sum.elim a.obj b.obj
  simple t := by cases t with
    | inl x => exact a.simple x
    | inr x => exact b.simple x
  inc := fun
    | .inl x => a.inc x ≫ i
    | .inr x => b.inc x ≫ j
  pr := fun
    | .inl x => p ≫ a.pr x
    | .inr x => q ≫ b.pr x
  diag := by
    rintro (x|x)
    · exact (Category.assoc _ _ _).trans (by erw [← Category.assoc i,ip,Category.id_comp,a.diag]; rfl)
    · exact (Category.assoc _ _ _).trans (by erw [← Category.assoc j,jq,Category.id_comp,b.diag]; rfl)
  off := by
    rintro (x|x) (y|y) ne
    · change (a.inc x ≫ i) ≫ p ≫ a.pr y = 0
      rw [Category.assoc, ← Category.assoc i,ip,Category.id_comp,a.off x y (by simpa using ne)]
    · change (a.inc x ≫ i) ≫ q ≫ b.pr y = 0
      rw [Category.assoc, ← Category.assoc i,iq,zero_comp,comp_zero]
    · change (b.inc x ≫ j) ≫ p ≫ a.pr y = 0
      rw [Category.assoc, ← Category.assoc j,jp,zero_comp,comp_zero]
    · change (b.inc x ≫ j) ≫ q ≫ b.pr y = 0
      rw [Category.assoc, ← Category.assoc j,jq,Category.id_comp,b.off x y (by simpa using ne)]
  full := by
    rw [Fintype.sum_sum_type]
    change (∑ x, (p ≫ a.pr x) ≫ a.inc x ≫ i) + (∑ y, (q ≫ b.pr y) ≫ b.inc y ≫ j) = _
    simp only [Category.assoc, ← Preadditive.comp_sum]
    simp only [← Category.assoc (a.pr _), ← Category.assoc (b.pr _), ← Preadditive.sum_comp,a.full,b.full,Category.id_comp,sum]

structure Dimension (C : Type u) [Category.{v} C] [Preadditive C] [Linear ℂ C] where
  inverse : ∀ {X Y : C} (f : X ⟶ Y), ∃ g : Y ⟶ X, f ≫ g ≫ f = f
  size : C → ℕ
  positive : ∀ X, 𝟙 X ≠ 0 → 0 < size X
  trace : ∀ X : C, (X ⟶ X) →ₗ[ℂ] ℂ
  cyclic : ∀ {X Y : C} (f : X ⟶ Y) (g : Y ⟶ X), trace X (f ≫ g) = trace Y (g ≫ f)
  trace_id : ∀ X, trace X (𝟙 X) = size X

structure Labels (C : Type u) [Category.{v} C] [Preadditive C] where
  n : ℕ
  obj : Fin n → C
  simple : ∀ i, Simple (obj i)
  distinct : ∀ i j, Nonempty (obj i ≅ obj j) → i = j
  cover : ∀ (X : C) [Simple X], ∃ i, Nonempty (obj i ≅ X)

namespace Dimension
variable [Linear ℂ C] (D : Dimension C)

variable [IsIdempotentComplete C]

theorem complement (f : Y ⟶ X) [Mono f] (ne : f ≠ 0) (bad : ¬ IsIso f) :
    ∃ (Z : C) (p : X ⟶ Y) (j : Z ⟶ X) (q : X ⟶ Z),
      f ≫ p = 𝟙 _ ∧ j ≫ q = 𝟙 _ ∧ f ≫ q = 0 ∧ j ≫ p = 0 ∧ p ≫ f + q ≫ j = 𝟙 _ ∧
      0 < D.size Y ∧ 0 < D.size Z ∧
      D.size X = D.size Y + D.size Z := by
  obtain ⟨p,h⟩ := D.inverse f
  have fp : f ≫ p = 𝟙 _ := (cancel_mono f).mp (by rw [Category.assoc,h,Category.id_comp])
  let e := 𝟙 X - p ≫ f
  have fe : f ≫ e = 0 := by simp [e,Preadditive.comp_sub,h]
  have ep : e ≫ p = 0 := by simp [e,Preadditive.sub_comp,fp]
  have ee : e ≫ e = e := Idempotents.idem_of_id_sub_idem _ (by
    rw [Category.assoc,← Category.assoc f,fp,Category.id_comp])
  obtain ⟨Z,j,q,jq,qj⟩ := IsIdempotentComplete.idempotents_split X e ee
  have sum : p ≫ f + q ≫ j = 𝟙 _ := by rw [qj,show e = _ from rfl,add_comm,sub_add_cancel]
  refine ⟨Z,p,j,q,fp,jq,?_,?_,sum,D.positive _ ?_,D.positive _ ?_,?_⟩
  · rw [← Category.comp_id q,← jq,← Category.assoc q,qj,← Category.assoc,fe,zero_comp]
  · rw [← Category.id_comp j,← jq,Category.assoc j,qj,Category.assoc,ep,comp_zero]
  · intro z
    exact ne (by rw [← Category.id_comp f,z,zero_comp])
  · intro z
    have jz : j = 0 := by rw [← Category.id_comp j,z,zero_comp]
    rw [jz,comp_zero,add_zero] at sum
    exact bad ⟨p,fp,sum⟩
  · have t := congrArg (D.trace X) sum
    rw [map_add,D.cyclic p,D.cyclic q,fp,jq,D.trace_id,D.trace_id,D.trace_id] at t
    exact_mod_cast t.symm

theorem simple_of_one (h : D.size X = 1) : Simple X where
  mono_isIso_iff_nonzero f _ := by
    constructor
    · intro iso hz
      have eq := (IsIso.inv_hom_id f).symm.trans ((congrArg (inv f ≫ ·) hz).trans comp_zero)
      have t := congrArg (D.trace _) eq
      rw [D.trace_id,map_zero,h,Nat.cast_one] at t
      exact one_ne_zero t
    · intro ne
      by_contra bad
      obtain ⟨Z,p,j,q,_,_,_,_,_,hy,hz,eq⟩ := D.complement f ne bad
      omega

include D in
theorem semisimple (X : C) : Nonempty (Parts X) := by
  by_cases z : 𝟙 X = 0
  · exact ⟨empty z⟩
  by_cases s : Simple X
  · exact ⟨singleton X⟩
  have proper : ∃ (Y : C) (f : Y ⟶ X), Mono f ∧ f ≠ 0 ∧ ¬ IsIso f := by
    by_contra! hn
    apply s
    constructor
    intro Y f m
    refine ⟨fun h e => z ?_,fun ne => hn Y f m ne⟩
    exact (IsIso.inv_hom_id f).symm.trans ((congrArg (inv f ≫ ·) e).trans comp_zero)
  obtain ⟨Y,f,m,ne,bad⟩ := proper
  obtain ⟨Z,p,j,q,fp,jq,fq,jp,sum,hy,hz,h⟩ := D.complement f ne bad
  exact ⟨join (semisimple Y).some (semisimple Z).some f p j q fp jq fq jp sum⟩
termination_by D.size X
decreasing_by all_goals omega

include D in
theorem labelsExist [HasKernels C] (R : C) (gen : ∀ (X : C) [Simple X], ∃ f : R ⟶ X, f ≠ 0) :
    Nonempty (Labels C) := by
  classical
  let a := (D.semisimple R).some
  let r : Setoid a.I := {
    r := fun i j => Nonempty (a.obj i ≅ a.obj j)
    iseqv := ⟨fun i => ⟨Iso.refl _⟩,fun ⟨e⟩ => ⟨e.symm⟩,fun ⟨e⟩ ⟨f⟩ => ⟨e ≪≫ f⟩⟩ }
  let := Fintype.ofSurjective (Quotient.mk r) Quotient.mk_surjective
  let e := (Fintype.equivFin (Quotient r)).symm
  refine ⟨⟨_,fun i => a.obj (e i).out,fun _ => a.simple _,?_,?_⟩⟩
  · intro i j h
    apply e.injective
    exact (Quotient.out_eq (e i)).symm.trans
      ((Quotient.sound (s := r) h).trans (Quotient.out_eq (e j)))
  · intro X sx
    obtain ⟨f,hf⟩ := gen X
    have nz : ∃ i, a.inc i ≫ f ≠ 0 := by
      by_contra! all
      apply hf
      rw [← Category.id_comp f,← a.full,Preadditive.sum_comp]
      simp [all]
    obtain ⟨i,hi⟩ := nz
    have := a.simple i
    have := isIso_of_hom_simple hi
    obtain ⟨j,hj⟩ := e.surjective (Quotient.mk r i)
    have eq : Nonempty (a.obj (e j).out ≅ a.obj i) :=
      Quotient.exact ((Quotient.out_eq (e j)).trans hj)
    exact ⟨j,⟨eq.some ≪≫ asIso (a.inc i ≫ f)⟩⟩

include D in
theorem decomposition [HasFiniteBiproducts C] (L : Labels C) (X : C) :
    ∃ (n : ℕ) (f : Fin n → Fin L.n), Nonempty (X ≅ ⨁ (fun i => L.obj (f i))) := by
  classical
  let a := (D.semisimple X).some
  let e := (Fintype.equivFin a.I).symm
  let F := fun i => a.obj (e i)
  let b : Bicone F := {
    pt := X
    ι := fun i => a.inc (e i)
    π := fun i => a.pr (e i)
    ι_π := by
      intro i j
      split
      · subst j; exact a.diag _
      · next h => exact a.off _ _ (fun eq => h (e.injective eq)) }
  have full : ∑ i, b.π i ≫ b.ι i = 𝟙 b.pt :=
    (Equiv.sum_comp e (fun i => a.pr i ≫ a.inc i)).trans a.full
  let iso := biproduct.uniqueUpToIso F (isBilimitOfTotal b full)
  choose f hf using fun i => @Labels.cover _ _ _ L (F i) (a.simple (e i))
  exact ⟨_,f,⟨iso ≪≫ biproduct.mapIso (fun i => (hf i).some.symm)⟩⟩

omit [IsIdempotentComplete C] in
theorem size_iso (e : X ≅ Y) : D.size X = D.size Y := by
  have t := D.cyclic e.hom e.inv
  rw [e.hom_inv_id,e.inv_hom_id,D.trace_id,D.trace_id] at t
  exact_mod_cast t

omit [IsIdempotentComplete C] in
theorem size_sum {n : ℕ} (f : Fin n → C) [HasBiproduct f] :
    D.size (⨁ f) = ∑ i, D.size (f i) := by
  have h := congrArg (D.trace (⨁ f)) (biproduct.total (f := f))
  rw [map_sum, D.trace_id] at h
  simp only [D.cyclic (biproduct.π f _) (biproduct.ι f _), biproduct.ι_π_self, D.trace_id] at h
  exact_mod_cast h.symm

end Dimension

@[instance_reducible] def fusion {A : Type u} [Category.{v} A] [Abelian A]
    [HasFiniteBiproducts A] [Linear ℂ A] [MonoidalCategory A] [MonoidalPreadditive A]
    [MonoidalLinear ℂ A] [RigidCategory A] [∀ X Y : A, FiniteDimensional ℂ (X ⟶ Y)]
    (D : Dimension A) (L : Labels A) (unit : D.size (𝟙_ A) = 1)
    (tensor : ∀ X Y, D.size (X ⊗ Y) = D.size X * D.size Y) : FusionCategory A where
  homFinite _ _ := inferInstance
  unitSimple := D.simple_of_one unit
  rank := L.n
  representative := L.obj
  simple := L.simple
  distinct := L.distinct
  decompose := D.decomposition L
  fpdim X := D.size X
  dim_iso e := by rw [D.size_iso e]
  dim_unit := by rw [unit,Nat.cast_one]
  dim_positive i := by
    have := L.simple i
    exact_mod_cast D.positive _ (id_ne_zero (L.obj i))
  dim_sum f := by rw [D.size_sum,Nat.cast_sum]
  dim_tensor X Y := by rw [tensor,Nat.cast_mul]

end

end Split

end WeylLib.Topo
