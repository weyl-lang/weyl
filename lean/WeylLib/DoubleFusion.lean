import WeylLib.DoubleAbelian

namespace WeylLib.Topo.DoubleRep

open CategoryTheory Limits MonoidalCategory
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
  {X Y : DoubleRep G} {U : Submodule ℂ X.carrier}

def isoOfBijective (f : X ⟶ Y) (h : Function.Bijective (lin f)) : X ≅ Y :=
  isoOfEquiv (LinearEquiv.ofBijective (lin f) h) f.property

def carrierIso (e : X ≅ Y) : X.carrier ≃ₗ[ℂ] Y.carrier :=
  LinearEquiv.ofLinearMap (lin e.hom) (lin e.inv)
    (LinearMap.ext fun x => congrArg (fun f => lin f x) e.inv_hom_id)
    (LinearMap.ext fun x => congrArg (fun f => lin f x) e.hom_inv_id)

theorem simple_of_surj (idne : 𝟙 X ≠ 0)
    (surj : ∀ {Y : DoubleRep G} (f : Y ⟶ X), f ≠ 0 → Function.Surjective (lin f)) :
    Simple X where
  mono_isIso_iff_nonzero f _ := by
    constructor
    · intro h e
      apply idne
      exact (IsIso.inv_hom_id f).symm.trans ((congrArg (inv f ≫ ·) e).trans comp_zero)
    · intro h
      exact (isoOfBijective f ⟨injective f,surj f h⟩).isIso_hom

theorem simpleSub (h : X.data.Simple U) : Simple (subrep h.1) := by
  apply simple_of_surj
  · intro e
    apply h.2.1
    apply bot_unique
    intro x hx
    exact congrArg (fun m : subrep h.1 ⟶ subrep h.1 => (lin m (⟨x,hx⟩ : U)).val) e
  · intro Y f ne
    let g := f ≫ incl h.1
    have le : LinearMap.range (lin g) ≤ U := by
      rintro _ ⟨x,rfl⟩
      exact (lin f x).property
    rcases h.2.2 _ (stableRange g) le with zero | full
    · exact (ne (hom_ext fun x => Subtype.ext (LinearMap.congr_fun
        (LinearMap.range_eq_bot.mp zero) x))).elim
    · intro y
      obtain ⟨x,hx⟩ := show y.val ∈ LinearMap.range (lin g) by rw [full]; exact y.property
      exact ⟨x,Subtype.ext hx⟩

theorem unitSimple : Simple (𝟙_ (DoubleRep G)) := by
  change Simple (unit G)
  apply simple_of_surj
  · intro h
    exact one_ne_zero (α := ℂ) (congrArg (fun m => lin m 1) h)
  · intro Y f ne
    obtain ⟨x,hx⟩ : ∃ x, lin f x ≠ 0 := by
      by_contra! h
      exact ne (hom_ext h)
    intro z
    refine ⟨((z : ℂ) / lin f x) • x,?_⟩
    rw [map_smul]
    exact div_mul_cancel₀ _ hx

abbrev reg (G : Type) [Group G] [Fintype G] [DecidableEq G] : DoubleRep G where
  carrier := DoubleModule.RegularSpace G
  data := DoubleModule.regular G
  full := rfl

theorem covers (G : Type) [Group G] [Fintype G] [DecidableEq G] :
    ∃ (I : Type) (_ : Fintype I) (P : I → DoubleRep G),
      (∀ i, Simple (P i)) ∧ ∀ (X : DoubleRep G) (U : Submodule ℂ X.carrier)
        (h : X.data.Simple U), ∃ i, Nonempty (P i ≅ subrep h.1) := by
  obtain ⟨I,fi,S,simple,cover⟩ := DoubleModule.finite_simples G
  refine ⟨I,fi,fun i => subrep (X := reg G) (simple i).1,
    fun i => simpleSub (X := reg G) (simple i),?_⟩
  intro X U h
  obtain ⟨i,f,ker,im⟩ := cover _ X.data U h
  let m : reg G ⟶ X := ⟨f.val,f.property.2⟩
  let k := cut h.1 (incl (X := reg G) (simple i).1 ≫ m) (fun x => by
    rw [← im]
    exact ⟨x.val,x.property,rfl⟩)
  refine ⟨i,⟨isoOfBijective k ⟨?_,?_⟩⟩⟩
  · apply LinearMap.ker_eq_bot.mp
    apply bot_unique
    intro x hx
    change lin k x = 0 at hx
    have e : x.val ∈ S i ⊓ LinearMap.ker f.val :=
      ⟨x.property,LinearMap.mem_ker.mpr (congrArg Subtype.val hx)⟩
    rw [ker] at e
    change x = 0
    exact Subtype.ext e
  · intro y
    have e : y.val ∈ (S i).map f.val := im.symm ▸ y.property
    obtain ⟨x,hx,r⟩ := e
    exact ⟨⟨x,hx⟩,Subtype.ext r⟩

theorem sumDim {n : ℕ} (F : Fin n → DoubleRep G) :
    Module.finrank ℂ (⨁ F).carrier = ∑ i, Module.finrank ℂ (F i).carrier := by
  let e := biproduct.uniqueUpToIso F (isBilimitOfTotal (cone F) (total F))
  rw [← (carrierIso e).finrank_eq]
  exact Module.finrank_pi_fintype ℂ (M := fun i => (F i).carrier)

theorem decomposition (X : DoubleRep G) :
    ∃ (n : ℕ) (S : Fin n → Submodule ℂ X.carrier) (h : ∀ i, X.data.Simple (S i)),
      Nonempty (X ≅ ⨁ (fun i => subrep (h i).1)) := by
  obtain ⟨I,fi,S,hs,span,dim⟩ := X.data.semisimple
  let e := (Fintype.equivFin I).symm
  let F := fun i => subrep (hs (e i)).1
  let m : ⨁ F ⟶ X := biproduct.desc (fun i => incl (hs (e i)).1)
  have onto : Function.Surjective (lin m) := by
    apply LinearMap.range_eq_top.mp
    apply top_unique
    rw [← X.full,← span]
    apply iSup_le
    intro i
    obtain ⟨j,rfl⟩ := e.surjective i
    intro x hx
    have t : biproduct.ι F j ≫ m = incl (hs (e j)).1 := biproduct.ι_desc _ _
    exact ⟨lin (biproduct.ι F j) ⟨x,hx⟩,congrArg (fun f : F j ⟶ X => lin f ⟨x,hx⟩) t⟩
  have d : Module.finrank ℂ (⨁ F).carrier = Module.finrank ℂ X.carrier := by
    rw [sumDim]
    rw [X.full,finrank_top] at dim
    exact (Equiv.sum_comp e (fun i => Module.finrank ℂ (S i))).trans dim
  have bij := (LinearMap.injective_iff_surjective_of_finrank_eq_finrank d).mpr onto
  exact ⟨_,S ∘ e,fun i => hs (e i),⟨(isoOfBijective m ⟨bij,onto⟩).symm⟩⟩

structure Labels (G : Type) [Group G] [Fintype G] [DecidableEq G] where
  n : ℕ
  obj : Fin n → DoubleRep G
  simple : ∀ i, Simple (obj i)
  unique : ∀ i j, Nonempty (obj i ≅ obj j) → i = j
  cover : ∀ (X : DoubleRep G) (U : Submodule ℂ X.carrier) (h : X.data.Simple U),
    ∃ i, Nonempty (obj i ≅ subrep h.1)

theorem labelsExist (G : Type) [Group G] [Fintype G] [DecidableEq G] :
    Nonempty (Labels G) := by
  classical
  obtain ⟨I,fi,P,simple,cover⟩ := covers G
  let r : Setoid I := {
    r := fun i j => Nonempty (P i ≅ P j)
    iseqv := ⟨fun i => ⟨Iso.refl _⟩,fun ⟨e⟩ => ⟨e.symm⟩,fun ⟨e⟩ ⟨f⟩ => ⟨e ≪≫ f⟩⟩ }
  let := Fintype.ofSurjective (Quotient.mk r) Quotient.mk_surjective
  let e := (Fintype.equivFin (Quotient r)).symm
  refine ⟨⟨_,fun i => P (e i).out,fun _ => simple _,?_,?_⟩⟩
  · intro i j h
    apply e.injective
    exact (Quotient.out_eq (e i)).symm.trans
      ((Quotient.sound (s := r) h).trans (Quotient.out_eq (e j)))
  · intro X U h
    obtain ⟨i,⟨a⟩⟩ := cover X U h
    obtain ⟨j,hj⟩ := e.surjective (Quotient.mk r i)
    have eq : Nonempty (P (e j).out ≅ P i) :=
      Quotient.exact ((Quotient.out_eq (e j)).trans hj)
    exact ⟨j,⟨eq.some ≪≫ a⟩⟩

theorem dim_pos (X : DoubleRep G) [Simple X] : 0 < Module.finrank ℂ X.carrier := by
  apply Module.finrank_pos_iff_exists_ne_zero.mpr
  by_contra! h
  exact (CategoryTheory.id_ne_zero X) (hom_ext h)

@[instance_reducible] def fusion (L : Labels G) : FusionCategory (DoubleRep G) where
  homFinite _ _ := inferInstance
  unitSimple := unitSimple
  rank := L.n
  representative := L.obj
  simple := L.simple
  distinct := L.unique
  decompose X := by
    obtain ⟨n,S,h,⟨a⟩⟩ := decomposition X
    choose f hf using fun i => L.cover X (S i) (h i)
    exact ⟨n,f,⟨a ≪≫ biproduct.mapIso (fun i => (hf i).some.symm)⟩⟩
  fpdim X := Module.finrank ℂ X.carrier
  dim_iso e := by rw [(carrierIso e).finrank_eq]
  dim_unit := by
    change (Module.finrank ℂ ℂ : ℝ) = 1
    simp
  dim_positive i := by
    have := L.simple i
    exact_mod_cast dim_pos (L.obj i)
  dim_sum f := by rw [sumDim,Nat.cast_sum]
  dim_tensor X Y := by
    change (Module.finrank ℂ (X.carrier ⊗[ℂ] Y.carrier) : ℝ) = _
    rw [Module.finrank_tensorProduct,Nat.cast_mul]

instance : FusionCategory (DoubleRep G) := fusion (labelsExist G).some

end
end WeylLib.Topo.DoubleRep
