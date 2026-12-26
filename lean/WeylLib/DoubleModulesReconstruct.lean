import WeylLib.DoubleModulesHecke

/-! Reconstruction of morphisms by translation from a single coset. -/
namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory MonoidalCategory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
open scoped TensorProduct MonObj
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B : BoundaryData G}

namespace Hecke
variable (M : B.Modules)

def coord (g : G) : M.X.carrier →ₗ[ℂ] (restrict M).X.V :=
  (B.electric.cut M).comp (M.X.data.act g)

theorem coordinate (g : G) (v : M.X.carrier) :
    (coord M g v : B.electric.space M).val = actOn M 1 1 (M.X.data.act g v) := rfl

theorem coord_mul (g : G) (h : B.H) (v : M.X.carrier) :
    coord M (g*h.val) v = (restrict M).act h (coord M g v) := by
  apply Subtype.ext
  change B.electric.proj M (M.X.data.act (g*h.val) v) =
      M.X.data.act h.val (B.electric.proj M (M.X.data.act g v))
  rw [← M.X.data.product g h.val v (M.X.mem _),invariant]

theorem coord_act (g t : G) (v : M.X.carrier) :
    coord M g (M.X.data.act t v) = coord M (t*g) v := by
  apply Subtype.ext
  rw [coordinate,coordinate,M.X.data.product _ _ _ (M.X.mem _)]

theorem coord_grade (g a : G) (v : M.X.carrier) :
    coord M g (M.X.data.grade a v) = (restrict M).X.op (source a g) (coord M g v) := by
  apply Subtype.ext
  change B.electric.proj M (M.X.data.act g (M.X.data.grade a v)) =
      M.X.data.grade _ (B.electric.proj M (M.X.data.act g v))
  rw [← M.X.data.covariance _ _ _ (M.X.mem _)]
  exact B.electric.comm M _ _

theorem coord_op (g : G) (x : B.H) (t : G) (v : M.X.carrier) :
    coord M g (actOn M x t v) = (restrict M).rho (B.basis x (t*g)) (coord M g v) := by
  apply Subtype.ext
  change B.electric.proj M (M.X.data.act g (actOn M x t v)) =
    operation M _ (B.electric.proj M (M.X.data.act g v))
  rw [actOn_covariant]
  exact commute M _ _

theorem coord_vanish (w : B.electric.space M) {t : G} (h : t ∉ B.H) :
    coord M t w.val = 0 := by
  apply Subtype.ext
  rw [coordinate,← show actOn M 1 1 w.val = w.val from w.property,actOn_covariant,one_mul]
  unfold actOn
  rw [operation_mul,← central (B.basis 1 t),vanish 1 h,map_zero]
  rfl

open scoped Classical

theorem reconstruct (v : M.X.carrier) :
    ∑ i : G ⧸ B.H, M.X.data.act i.out⁻¹ (coord M i.out v : B.electric.space M).val = v := by
  have u : ∑ i : G ⧸ B.H, B.basis 1 i.out⁻¹ = lin η[B.A.X] (1 : ℂ) := by
    apply Subtype.ext
    rw [Submodule.coe_sum,B.unit_eval]
    exact block_unit _ _ B.cocycle Quotient.out (transversal B.H) B.normalized
  simp only [coordinate,actOn_covariant,one_mul,M.X.data.product _ _ _ (M.X.mem _),
    mul_inv_cancel,M.X.data.identity _ (M.X.mem _)]
  unfold actOn
  rw [← LinearMap.sum_apply,← map_sum,u,operation_one]

theorem injective {v w : M.X.carrier} (h : ∀ g, coord M g v = coord M g w) : v = w := by
  rw [← reconstruct M v]
  simp only [h,reconstruct]

variable {M} {N : B.Modules} (f : restrict M ⟶ restrict N)

def extend : M.X.carrier →ₗ[ℂ] N.X.carrier :=
  ∑ i : G ⧸ B.H, (N.X.data.act i.out⁻¹).comp
    ((B.electric.space N).subtype.comp (f.map.comp (coord M i.out)))

theorem extend_out (i : G ⧸ B.H) (v : M.X.carrier) :
    coord N i.out (extend f v) = f.map (coord M i.out v) := by
  rw [extend,LinearMap.sum_apply,map_sum,Finset.sum_eq_single_of_mem i (Finset.mem_univ _)]
  · change coord N i.out (N.X.data.act i.out⁻¹
      (f.map (coord M i.out v) : B.electric.space N).val) = _
    rw [coord_act,inv_mul_cancel]
    apply Subtype.ext
    rw [coordinate,N.X.data.identity _ (N.X.mem _)]
    exact B.electric.fixed N _
  · intro j _ h
    change coord N i.out (N.X.data.act j.out⁻¹
      (f.map (coord M j.out v) : B.electric.space N).val) = _
    rw [coord_act]
    apply coord_vanish
    intro h'
    apply h
    rw [← Quotient.out_eq' j,← Quotient.out_eq' i]
    exact QuotientGroup.eq.mpr h'

theorem extend_apply (t : G) (v : M.X.carrier) :
    coord N t (extend f v) = f.map (coord M t v) := by
  obtain ⟨⟨i,h⟩,rfl⟩ := (transversal B.H).surjective t
  change coord N (i.out*h.val) _ = f.map (coord M (i.out*h.val) _)
  rw [coord_mul,coord_mul,f.act,extend_out]

theorem faithful : (functor B).Faithful where
  map_injective {M N} f g e := by
    apply Mod.Hom.ext
    apply hom_ext
    intro v
    apply injective N
    intro t
    have eq := congrArg (fun u : restrict M ⟶ restrict N => u.map (coord M t v)) e
    apply Subtype.ext
    rw [coordinate,coordinate,← f.hom.property.2,← g.hom.property.2,
      ← actOn_natural,← actOn_natural]
    exact congrArg Subtype.val eq

theorem full : (functor B).Full where
  map_surjective {M N} f := by
    change restrict M ⟶ restrict N at f
    let g : M.X ⟶ N.X := ⟨extend f,by
      intro a v
      apply injective N
      intro t
      rw [extend_apply,coord_grade,coord_grade,extend_apply,f.grade],by
      intro a v
      apply injective N
      intro t
      rw [extend_apply,coord_act,coord_act,extend_apply]⟩
    let l : M ⟶ N := moduleMap g (fun x a v => by
      change extend f _ = actOn N _ _ (extend f v)
      apply injective N
      intro t
      rw [extend_apply,coord_op,coord_op,extend_apply,f.rho])
    refine ⟨l,?_⟩
    apply Hom.ext
    apply LinearMap.ext
    intro v
    change B.electric.space M at v
    have one (X : B.Modules) (w : B.electric.space X) : coord X 1 w.val = w := by
      apply Subtype.ext
      rw [coordinate,X.X.data.identity _ (X.X.mem _)]
      exact w.property
    have e := extend_apply f 1 v.val
    rw [one M v] at e
    exact (one N ((functor B).map l |>.map v)).symm.trans e

end Hecke
end
end WeylLib.Topo.DoubleRep.BoundaryData
