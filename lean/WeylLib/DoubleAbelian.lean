import WeylLib.Split
import WeylLib.DoubleCategory

namespace WeylLib.Topo.DoubleRep

open CategoryTheory Limits
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
  {X Y Z : DoubleRep G} {U : Submodule ℂ X.carrier}

abbrev subrep (h : X.data.Stable U) : DoubleRep G :=
  ofSpace { X.data with
    space := U
    grade_mem := h.graded
    act_mem := h.acted
    total := fun x hx => X.data.total x (h.sub hx)
    orthogonal := fun a b x hx => X.data.orthogonal a b x (h.sub hx)
    identity := fun x hx => X.data.identity x (h.sub hx)
    product := fun a b x hx => X.data.product a b x (h.sub hx)
    covariance := fun a b x hx => X.data.covariance a b x (h.sub hx) }

def incl (h : X.data.Stable U) : subrep h ⟶ X :=
  ⟨U.subtype,fun _ _ => rfl,fun _ _ => rfl⟩

def cut (h : X.data.Stable U) (f : Y ⟶ X) (into : ∀ x, lin f x ∈ U) : Y ⟶ subrep h :=
  ⟨(lin f).codRestrict U into,fun a x => Subtype.ext (f.property.1 a x),
    fun t x => Subtype.ext (f.property.2 t x)⟩

theorem retract (h : X.data.Stable U) : ∃ r : X ⟶ subrep h, incl h ≫ r = 𝟙 _ := by
  obtain ⟨p,hp,fix,grade,act⟩ := X.data.equivariant_projection h
  let f : X ⟶ X := ⟨p,fun a x => grade a x (X.mem x), fun t x => act t x (X.mem x)⟩
  exact ⟨cut h f hp,hom_ext fun x => Subtype.ext (fix _ x.property)⟩

theorem stableKer (f : X ⟶ Y) : X.data.Stable (LinearMap.ker (lin f)) := by
  refine ⟨fun x _ => X.mem x,?_,?_⟩
  · intro a x hx
    exact LinearMap.mem_ker.mpr (by rw [lin,f.property.1,LinearMap.mem_ker.mp hx,map_zero])
  · intro t x hx
    exact LinearMap.mem_ker.mpr (by rw [lin,f.property.2,LinearMap.mem_ker.mp hx,map_zero])

theorem stableRange (f : X ⟶ Y) : Y.data.Stable (LinearMap.range (lin f)) := by
  refine ⟨fun y _ => Y.mem y,?_,?_⟩
  · rintro a _ ⟨x,rfl⟩
    exact ⟨_,f.property.1 a x⟩
  · rintro t _ ⟨x,rfl⟩
    exact ⟨_,f.property.2 t x⟩

theorem inverse (f : X ⟶ Y) : ∃ g : Y ⟶ X, f ≫ g ≫ f = f := by
  obtain ⟨T,ht,dis,span⟩ := X.data.invariant_complement (stableKer f)
  have full := span.trans X.full
  let k := cut (stableRange f) (incl ht ≫ f) (fun x => ⟨x.val,rfl⟩)
  have bij : Function.Bijective (lin k) := by
    constructor
    · apply (LinearMap.ker_eq_bot).mp
      apply bot_unique
      intro x hx
      change lin k x = 0 at hx
      have e : (x.val : X.carrier) ∈ LinearMap.ker (lin f) :=
        LinearMap.mem_ker.mpr (congrArg Subtype.val hx)
      change x = 0
      exact Subtype.ext (Submodule.disjoint_def.mp dis _ e x.property)
    · rintro ⟨_,x,rfl⟩
      obtain ⟨a,ha,b,hb,rfl⟩ := Submodule.mem_sup.mp
        (show x ∈ LinearMap.ker (lin f) ⊔ T by rw [full]; trivial)
      refine ⟨⟨b,hb⟩,Subtype.ext ?_⟩
      change lin f b = lin f (a+b)
      rw [map_add,LinearMap.mem_ker.mp ha,zero_add]
  let e : subrep ht ≅ subrep (stableRange f) :=
    isoOfEquiv (LinearEquiv.ofBijective (lin k) bij) k.property
  obtain ⟨r,hr⟩ := retract (stableRange f)
  refine ⟨r ≫ e.inv ≫ incl ht,?_⟩
  have factor : incl ht ≫ f = e.hom ≫ incl (stableRange f) := rfl
  let q := cut (stableRange f) f (fun x => ⟨x,rfl⟩)
  have fact : f = q ≫ incl (stableRange f) := rfl
  rw [Category.assoc,Category.assoc,factor,e.inv_hom_id_assoc]
  calc
    _ = q ≫ incl (stableRange f) ≫ r ≫ incl (stableRange f) := by
      rw [← Category.assoc q,← fact]
    _ = f := by rw [← Category.assoc (incl _),hr,Category.id_comp,← fact]

theorem splitEnd (p : X ⟶ X) (h : p ≫ p = p) :
    ∃ (T : DoubleRep G) (i : T ⟶ X) (r : X ⟶ T), i ≫ r = 𝟙 _ ∧ r ≫ i = p := by
  refine ⟨subrep (stableRange p),incl _,cut (stableRange p) p (fun x => ⟨x,rfl⟩),?_,rfl⟩
  apply hom_ext
  rintro ⟨_,x,rfl⟩
  exact Subtype.ext (congrArg (fun m => lin m x) h)

variable {I : Type} [Fintype I] [DecidableEq I] (F : I → DoubleRep G)

abbrev direct : DoubleRep G where
  carrier := ∀ i, (F i).carrier
  data := {
    space := ⊤
    grade := fun a => LinearMap.piMap fun i => (F i).data.grade a
    act := fun t => LinearMap.piMap fun i => (F i).data.act t
    grade_mem := by simp
    act_mem := by simp
    total := by
      intro x _
      funext i
      rw [Finset.sum_apply]
      exact (F i).data.total _ ((F i).mem _)
    orthogonal := by
      intro a b x _
      funext i
      rw [ite_apply]
      exact (F i).data.orthogonal a b _ ((F i).mem _)
    identity := fun x _ => funext fun i => (F i).data.identity (x i) ((F i).mem _)
    product := fun a b x _ => funext fun i => (F i).data.product a b (x i) ((F i).mem _)
    covariance := fun a t x _ => funext fun i => (F i).data.covariance a t (x i) ((F i).mem _) }
  full := rfl

def cone : Bicone F where
  pt := direct F
  π i := ⟨LinearMap.proj i,fun _ _ => rfl,fun _ _ => rfl⟩
  ι i := ⟨LinearMap.single ℂ (fun j => (F j).carrier) i, by
    constructor
    · intro a x
      exact funext fun j => (Pi.apply_single (fun k => (F k).data.grade a)
        (fun k => map_zero _) i x j).symm
    · intro t x
      exact funext fun j => (Pi.apply_single (fun k => (F k).data.act t)
        (fun k => map_zero _) i x j).symm⟩
  ι_π i j := by
    split
    · subst j
      exact hom_ext fun x => Pi.single_eq_same _ _
    · next h =>
      apply hom_ext
      intro x
      change (Pi.single i x : ∀ k, (F k).carrier) j = 0
      simp [Ne.symm h]

def linMap : (X ⟶ Y) →ₗ[ℂ] (X.carrier →ₗ[ℂ] Y.carrier) :=
  (maps X Y).subtype

theorem total : ∑ i, (cone F).π i ≫ (cone F).ι i = 𝟙 (cone F).pt := by
  apply hom_ext
  intro x
  change linMap (∑ i, (cone F).π i ≫ (cone F).ι i) x = x
  rw [map_sum,LinearMap.sum_apply]
  exact LinearMap.sum_single_apply (fun i => (F i).carrier) x

instance : HasFiniteBiproducts (DoubleRep G) where
  out _ := ⟨fun f => hasBiproduct_of_total (cone f) (total f)⟩

instance : Abelian (DoubleRep G) := Split.abelian inverse splitEnd

end
end WeylLib.Topo.DoubleRep
