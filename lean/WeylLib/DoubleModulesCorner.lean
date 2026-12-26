import WeylLib.DoubleModules

/-! Recovering a boundary module from a single sector.

For the electric boundary, sectors are translated by the ambient group action.
For the magnetic boundary the channel action translates fluxes projectively.
The same matrix-unit argument controls morphisms in both cases.
-/
namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]

inductive Endpoint where
  | electric
  | magnetic

/-- On the electric side the operators are a complete G-grading.
On the magnetic side they form a right G-representation. -/
def Endpoint.laws (k : Endpoint) {V : Type} [AddCommGroup V] [Module ℂ V]
    (u : G → Module.End ℂ V) : Prop :=
  match k with
  | electric => (∀ x, ∑ a, u a x = x) ∧
    ∀ a b x, u a (u b x) = if a = b then u b x else 0
  | magnetic => (∀ x, u 1 x = x) ∧ ∀ a b x, u b (u a x) = u (a*b) x

structure Sector (k : Endpoint) (G : Type) [Group G] [Fintype G] [DecidableEq G] where
  V : Type
  [add : AddCommGroup V]
  [module : Module ℂ V]
  [finite : FiniteDimensional ℂ V]
  op : G → Module.End ℂ V
  laws : k.laws op

attribute [instance] Sector.add Sector.module Sector.finite

abbrev VecG (G : Type) [Group G] [Fintype G] [DecidableEq G] := Sector .electric G
abbrev RepG (G : Type) [Group G] [Fintype G] [DecidableEq G] := Sector .magnetic G

variable {k : Endpoint}
namespace Sector

@[ext] structure Hom (X Y : Sector k G) where
  map : X.V →ₗ[ℂ] Y.V
  comm : ∀ a v, map (X.op a v) = Y.op a (map v)

instance : Category (Sector k G) where
  Hom := Hom
  id _ := ⟨LinearMap.id,by intros; rfl⟩
  comp f g := ⟨g.map.comp f.map,by intros; simp [f.comm,g.comm]⟩
  id_comp _ := by ext; rfl
  comp_id _ := by ext; rfl
  assoc _ _ _ := by ext; rfl
end Sector

/-- Natural compression of the underlying vector space of a module. -/
structure Corner (B : BoundaryData G) (k : Endpoint) where
  proj : ∀ M : B.Modules, Module.End ℂ M.X.carrier
  op : ∀ M : B.Modules, G → Module.End ℂ M.X.carrier
  idem : ∀ M v, proj M (proj M v) = proj M v
  comm : ∀ M a v, proj M (op M a v) = op M a (proj M v)
  laws : ∀ M, k.laws (op M)
  natural : ∀ {M N : B.Modules} (f : M ⟶ N) v,
    lin f.hom (proj M v) = proj N (lin f.hom v)
  op_nat : ∀ {M N : B.Modules} (f : M ⟶ N) a v,
    lin f.hom (op M a v) = op N a (lin f.hom v)

namespace Corner
variable {B : BoundaryData G} (P : Corner B k) (M : B.Modules)

def space : Submodule ℂ M.X.carrier where
  carrier := {v | P.proj M v = v}
  zero_mem' := map_zero _
  add_mem' := fun {_ _} h g => (map_add _ _ _).trans (congrArg₂ (· + ·) h g)
  smul_mem' := fun z _ h => (map_smul _ z _).trans (congrArg (z • ·) h)

theorem fixed (x : P.space M) : P.proj M x.val = x.val := x.property

def cut : M.X.carrier →ₗ[ℂ] P.space M :=
  (P.proj M).codRestrict _ (P.idem M)

def restrict (a : G) : Module.End ℂ (P.space M) :=
  (P.op M a).restrict (fun _ h => (P.comm M a _).trans (congrArg (P.op M a) h))

theorem restrict_laws : k.laws (P.restrict M) := by
  cases k
  · have h := P.laws M
    constructor
    · intro v
      apply Subtype.ext
      rw [Submodule.coe_sum]
      exact h.1 v.val
    · intro a b v
      apply Subtype.ext
      change P.op M a (P.op M b v.val) = _
      rw [h.2]
      split <;> rfl
  · exact ⟨fun v => Subtype.ext ((P.laws M).1 _),
      fun a b v => Subtype.ext ((P.laws M).2 _ _ _)⟩

def functor : B.Modules ⥤ Sector k G where
  obj X := { V := P.space X, op := P.restrict X, laws := P.restrict_laws X }
  map f :=
    ⟨(lin f.hom).restrict (fun _ h => (P.natural f _).symm.trans (congrArg (lin f.hom) h)),
      fun a x => Subtype.ext (P.op_nat f a x.val)⟩
  map_id _ := rfl
  map_comp _ _ := rfl

variable {M} {N : B.Modules}

def extendByZero (f : P.functor.obj M ⟶ P.functor.obj N) :
    M.X.carrier →ₗ[ℂ] N.X.carrier :=
  (P.space N).subtype.comp (f.map.comp (P.cut M))

theorem left (f : P.functor.obj M ⟶ P.functor.obj N) (v : M.X.carrier) :
    P.proj N (P.extendByZero f v) = P.extendByZero f v :=
  P.fixed N (f.map (P.cut M v))

theorem right (f : P.functor.obj M ⟶ P.functor.obj N) (v : M.X.carrier) :
    P.extendByZero f (P.proj M v) = P.extendByZero f v := by
  have eq : P.cut M (P.proj M v) = P.cut M v := Subtype.ext (P.idem M v)
  exact congrArg (fun x => (f.map x : P.space N).val) eq

theorem intertwines (f : P.functor.obj M ⟶ P.functor.obj N) (a : G) (v : M.X.carrier) :
    P.extendByZero f (P.op M a v) = P.op N a (P.extendByZero f v) := by
  have h : P.cut M (P.op M a v) = P.restrict M a (P.cut M v) := Subtype.ext (P.comm M a v)
  exact (congrArg (fun x => (f.map x : P.space N).val) h).trans
    (congrArg Subtype.val (f.comm a (P.cut M v)))

theorem map_eq (f : P.functor.obj M ⟶ P.functor.obj N) (g : M ⟶ N)
    (eq : ∀ v, lin g.hom (P.proj M v) = P.extendByZero f v) : P.functor.map g = f := by
  apply Sector.Hom.ext
  apply LinearMap.ext
  intro v
  change P.space M at v
  have h := eq v.val
  have cut : P.cut M v.val = v := Subtype.ext (P.fixed M v)
  rw [P.fixed M v] at h
  exact Subtype.ext (h.trans (congrArg (fun x => (f.map x : P.space N).val) cut))

theorem map_inj (f g : M ⟶ N) (eq : P.functor.map f = P.functor.map g)
    (v : M.X.carrier) : lin f.hom (P.proj M v) = lin g.hom (P.proj M v) :=
  congrArg (fun h : P.functor.obj M ⟶ P.functor.obj N =>
    (h.map (P.cut M v) : P.space N).val) eq

/-- Modules over a separable algebra split idempotents. Thus a fully faithful
restriction is essentially surjective as soon as each target is a retract. -/
theorem dense [P.functor.Full] [P.functor.Faithful] (X : Sector k G)
    (i : X ⟶ P.functor.obj M) (r : P.functor.obj M ⟶ X) (h : i ≫ r = 𝟙 X) :
    P.functor.essImage X := by
  let F := P.functor
  obtain ⟨p,hp⟩ := F.map_surjective (r ≫ i)
  have idem : p ≫ p = p := by
    apply F.map_injective
    rw [Functor.map_comp,hp,Category.assoc,← Category.assoc i,h,Category.id_comp]
  obtain ⟨Y,u,v,uv,vu⟩ := IsIdempotentComplete.idempotents_split M p idem
  refine ⟨Y,⟨⟨F.map u ≫ r, i ≫ F.map v,?_,?_⟩⟩⟩
  · rw [Category.assoc,← Category.assoc r,← hp,← F.map_comp,← F.map_comp,
      ← vu,← Category.assoc,← Category.assoc u,uv,Category.id_comp,uv,F.map_id]
  · rw [Category.assoc,← Category.assoc (F.map v),← F.map_comp,vu,hp,
      ← Category.assoc i,← Category.assoc i,h,Category.id_comp,h]

end Corner
end
end WeylLib.Topo.DoubleRep.BoundaryData
