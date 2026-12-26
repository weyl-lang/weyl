import WeylLib.DoubleModulesHeckeBalance
import WeylLib.DoubleModulesRank

/-! For a normal abelian subgroup whose commutator pairing is invariant,
each homogeneous stabilizer acts by commuting operators. Averaging a map
of one homogeneous component over left translations extends it to the corner.
Schur's lemma then forces each nonzero component to have dimension one. -/
namespace WeylLib.Topo.DoubleRep.BoundaryData.Hecke
open CategoryTheory WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
noncomputable section
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B : BoundaryData G}

structure Stabilizer (B : BoundaryData G) (g : G) where
  inv : B.H → B.H
  fix : ∀ b, (inv b).val * (g * b.val) = g
  ab : ∀ b c : B.H, b * c = c * b
  pair : ∀ b c, B.ω (inv b) (inv c) * B.ω c b = B.ω (inv c) (inv b) * B.ω b c

variable (Y : Hecke B) {g : G} (s : Stabilizer B g)

theorem left_prod (a b : B.H) (v : Y.X.V) :
    Y.left a (Y.left b v) = (B.ω a b : ℂ) • Y.left (a*b) v :=
  Y.multiply _ _ _

theorem left_one (v : Y.X.V) : Y.left 1 v = v := Y.fixed v

theorem left_inj (a : B.H) : Function.Injective (Y.left a) := by
  intro v w h
  have e := congrArg (Y.left a⁻¹) h
  rw [left_prod,left_prod,inv_mul_cancel,left_one,left_one] at e
  exact (smul_right_injective _ (Units.ne_zero _)) e

def translate (a : B.H) : Y.X.V ≃ₗ[ℂ] Y.X.V :=
  LinearEquiv.ofBijective (Y.left a) ⟨Y.left_inj a,by
    intro v
    exact ⟨(B.ω a a⁻¹ : ℂ)⁻¹ • Y.left a⁻¹ v,by
      rw [map_smul,left_prod,mul_inv_cancel,left_one,inv_smul_smul₀ (Units.ne_zero _)]⟩⟩

theorem cancel (a : B.H) (v : Y.X.V) : Y.left a ((Y.translate a).symm v) = v :=
  (Y.translate a).apply_symm_apply v

theorem left_grade (a : B.H) (k : G) (v : Y.X.V) :
    Y.X.op k (Y.left a v) = Y.left a (Y.X.op (a.val⁻¹*k) v) := by
  unfold left
  simpa [source] using Y.grade a 1 k v

theorem right_grade (a : B.H) (k : G) (v : Y.X.V) :
    Y.X.op k (Y.right a v) = Y.right a (Y.X.op (k*a.val⁻¹) v) := by
  have e : a.val⁻¹*k = source (k*a.val⁻¹) a.val := by simp [source,mul_assoc]
  unfold right
  rw [LinearMap.comp_apply,LinearMap.comp_apply,left_grade,e,Y.covariance]

def isotropy (b : B.H) := (Y.left (s.inv b)).comp (Y.right b)

theorem iso_grade (b : B.H) (v : Y.X.V) :
    Y.X.op g (Y.isotropy s b v) = Y.isotropy s b (Y.X.op g v) := by
  have e : (s.inv b).val⁻¹*g*b.val⁻¹ = g := by
    rw [mul_inv_eq_iff_eq_mul,inv_mul_eq_iff_eq_mul]
    exact (s.fix b).symm
  unfold isotropy
  rw [LinearMap.comp_apply,LinearMap.comp_apply,left_grade,right_grade,e]

theorem iso_comm (b c : B.H) (v : Y.X.V) :
    Y.isotropy s b (Y.isotropy s c v) = Y.isotropy s c (Y.isotropy s b v) := by
  unfold isotropy
  simp only [LinearMap.comp_apply,commute_left_right,left_prod,right_mul,map_smul,
    smul_smul,← Units.val_mul]
  rw [s.ab c b,s.ab (s.inv b) (s.inv c),mul_comm (B.ω c b),s.pair,mul_comm (B.ω b c)]

def average (f : Module.End ℂ Y.X.V) : Module.End ℂ Y.X.V :=
  ∑ a : B.H, (Y.left a).comp (f.comp (Y.translate a).symm.toLinearMap)

theorem avg_apply (f : Module.End ℂ Y.X.V) (v : Y.X.V) :
    Y.average f v = ∑ a, Y.left a (f ((Y.translate a).symm v)) := by
  simp [average,LinearMap.sum_apply]

theorem avg_left (f : Module.End ℂ Y.X.V) (a : B.H) (v : Y.X.V) :
    Y.average f (Y.left a v) = Y.left a (Y.average f v) := by
  rw [avg_apply,avg_apply,map_sum,← Equiv.sum_comp (Equiv.mulLeft a)]
  apply Finset.sum_congr rfl
  intro x _
  have e : (Y.translate (a*x)).symm (Y.left a v) =
      (B.ω a x : ℂ) • (Y.translate x).symm v := by
    apply Y.left_inj (a*x)
    rw [cancel,map_smul,← left_prod,cancel]
  change Y.left (a*x) (f ((Y.translate (a*x)).symm _)) = _
  rw [e,map_smul,map_smul,left_prod]

theorem avg_right (f : Module.End ℂ Y.X.V)
    (comm : ∀ b v, f (Y.isotropy s b v) = Y.isotropy s b (f v))
    (b : B.H) (v : Y.X.V) :
    Y.average f (Y.right b v) = Y.right b (Y.average f v) := by
  apply Y.left_inj (s.inv b)
  rw [← avg_left]
  change Y.average f (Y.isotropy s b v) = Y.isotropy s b (Y.average f v)
  rw [avg_apply,avg_apply,map_sum]
  apply Finset.sum_congr rfl
  intro x _
  let z := (B.ω (s.inv b) x : ℂ) / (B.ω x (s.inv b) : ℂ)
  have e (w) : Y.isotropy s b (Y.left x w) = z • Y.left x (Y.isotropy s b w) := by
    unfold isotropy z
    rw [LinearMap.comp_apply,commute_left_right,left_prod,LinearMap.comp_apply,left_prod,
      s.ab x (s.inv b),smul_smul,div_mul_cancel₀ _ (Units.ne_zero _)]
  have h : (Y.translate x).symm (Y.isotropy s b v) =
      z • Y.isotropy s b ((Y.translate x).symm v) := by
    apply Y.left_inj x
    rw [cancel,map_smul,← e,cancel]
  rw [h,map_smul,comm,map_smul,e]

theorem avg_grade (f : Module.End ℂ Y.X.V)
    (comm : ∀ k v, f (Y.X.op k v) = Y.X.op k (f v)) (k : G) (v : Y.X.V) :
    Y.average f (Y.X.op k v) = Y.X.op k (Y.average f v) := by
  rw [avg_apply,avg_apply,map_sum]
  apply Finset.sum_congr rfl
  intro x _
  have e : (Y.translate x).symm (Y.X.op k v) =
      Y.X.op (x.val⁻¹*k) ((Y.translate x).symm v) := by
    apply Y.left_inj x
    rw [cancel,← left_grade,cancel]
  rw [e,comm,left_grade]

theorem avg_fiber (f : Module.End ℂ Y.X.V)
    (supp : ∀ v, f (Y.X.op g v) = f v) (v : Y.X.V) :
    Y.average f (Y.X.op g v) = f v := by
  rw [avg_apply,Finset.sum_eq_single_of_mem 1 (Finset.mem_univ _)]
  · have e (w) : (Y.translate 1).symm w = w := by
      simpa only [left_one] using Y.cancel 1 w
    rw [e,supp,left_one]
  intro a _ h
  have ne : a.val * g ≠ g := fun e => h (Subtype.ext (mul_right_cancel (e.trans (one_mul _).symm)))
  have z : Y.X.op g ((Y.translate a).symm (Y.X.op g v)) = 0 := by
    apply Y.left_inj a
    have t := Y.left_grade a (a.val * g) ((Y.translate a).symm (Y.X.op g v))
    rw [inv_mul_cancel_left,cancel,Y.X.laws.2,ite_eq_right ne] at t
    rw [map_zero]
    exact t.symm
  rw [← supp,z,map_zero,map_zero]

def avgHom (f : Module.End ℂ Y.X.V)
    (grade : ∀ k v, f (Y.X.op k v) = Y.X.op k (f v))
    (comm : ∀ b v, f (Y.isotropy s b v) = Y.isotropy s b (f v)) : Y ⟶ Y where
  map := Y.average f
  grade := Y.avg_grade f grade
  act b v := by
    apply Y.left_inj b
    rw [← avg_left]
    exact Y.avg_right s f comm b v
  rho u v := by
    have e : (Y.average f).comp (Y.rho.flip v) = Y.rho.flip (Y.average f v) := by
      apply B.ext
      intro x t
      change Y.average f (Y.rho (B.basis x t) v) = Y.rho (B.basis x t) (Y.average f v)
      by_cases ht : t ∈ B.H
      · let h : B.H := ⟨t,ht⟩
        change Y.average f (Y.rho (B.basis x h.val) v) = Y.rho (B.basis x h.val) _
        rw [inside,inside,map_smul]
        exact congrArg ((phase B.ω x h : ℂ) • ·) (Y.avg_left f _ _)
      · rw [outside _ _ ht,outside _ _ ht,map_zero]
    exact LinearMap.congr_fun e u

theorem fiber_map (f : Module.End ℂ Y.X.V) (supp : ∀ v, f (Y.X.op g v) = f v)
    (image : ∀ v, Y.X.op g (f v) = f v) (k : G) (v : Y.X.V) :
    f (Y.X.op k v) = Y.X.op k (f v) := by
  by_cases h : k = g
  · rw [h,supp,image]
  rw [← supp,← image v,Y.X.laws.2,Y.X.laws.2,ite_eq_right (Ne.symm h),
    ite_eq_right h,map_zero]

variable (M : B.Modules) [Simple M]

theorem schur (f : restrict M ⟶ restrict M) : ∃ z : ℂ, ∀ v, f.map v = z • v := by
  obtain ⟨u,hu⟩ := (full (B := B)).map_surjective (X := M) (Y := M) f
  let : Limits.HasKernels B.Modules := Split.kernels B.A.toCondensableAlgebra.inner_inverse
  obtain ⟨z,hz⟩ := endomorphism_simple_eq_smul_id ℂ u
  refine ⟨z,fun v => ?_⟩
  rw [← hu,← hz]
  rfl

theorem iso_scalar (b : B.H) :
    ∃ z : ℂ, ∀ v, (restrict M).isotropy s b ((restrict M).X.op g v) =
      z • (restrict M).X.op g v := by
  let X := restrict M
  let f := (X.isotropy s b).comp (X.X.op g)
  have supp (v) : f (X.X.op g v) = f v := by
    simp only [f,LinearMap.comp_apply,X.X.laws.2,ite_true]
  have image (v) : X.X.op g (f v) = f v := by
    simp only [f,LinearMap.comp_apply,iso_grade,X.X.laws.2,ite_true]
  have comm (c v) : f (X.isotropy s c v) = X.isotropy s c (f v) := by
    unfold f
    rw [LinearMap.comp_apply,LinearMap.comp_apply,iso_grade,iso_comm]
  obtain ⟨z,hz⟩ := schur M (X.avgHom s f (X.fiber_map f supp image) comm)
  exact ⟨z, fun v => (X.avg_fiber f supp v).symm.trans (hz (X.X.op g v))⟩

theorem orbit_spans {v : (restrict M).X.V} (ne : v ≠ 0)
    (fix : (restrict M).X.op g v = v) (s : Stabilizer B g) :
    Submodule.span ℂ (Set.range (fun a => (restrict M).left a v)) = ⊤ := by
  let X := restrict M
  obtain ⟨d,hd⟩ := Module.Projective.exists_dual_eq_one ℂ ne
  let f := (d.comp (X.X.op g)).smulRight v
  have eval (w) : f w = d (X.X.op g w) • v := rfl
  have supp (w) : f (X.X.op g w) = f w := by
    rw [eval,eval,X.X.laws.2,ite_eq_left rfl]
  have image (w) : X.X.op g (f w) = f w := by
    rw [eval,map_smul,fix]
  have comm (b w) : f (X.isotropy s b w) = X.isotropy s b (f w) := by
    obtain ⟨z,hz⟩ := iso_scalar s M b
    have hv := hz v
    rw [fix] at hv
    rw [eval,iso_grade,hz,map_smul,eval,map_smul,hv,smul_comm,smul_assoc]
  obtain ⟨z,hz⟩ := schur M (X.avgHom s f (X.fiber_map f supp image) comm)
  have eq := (X.avg_fiber f supp v).symm.trans (hz (X.X.op g v))
  rw [eval,fix,hd,one_smul] at eq
  have one : z = 1 := smul_left_injective ℂ ne (eq.symm.trans (one_smul ℂ v).symm)
  apply top_unique
  intro w _
  have e : X.average f w = z • w := hz w
  rw [one,one_smul,avg_apply] at e
  rw [← e]
  apply Submodule.sum_mem
  intro a _
  rw [eval,map_smul]
  exact Submodule.smul_mem _ _ (Submodule.subset_span ⟨a,rfl⟩)

open scoped Classical in
theorem normal_bound (s : ∀ g, Stabilizer B g) :
    Module.finrank ℂ M.X.carrier ≤ Fintype.card G := by
  let Y := restrict M
  have bound : Module.finrank ℂ Y.X.V ≤ Fintype.card B.H := by
    by_cases nz : ∃ v : Y.X.V, v ≠ 0
    · obtain ⟨v,hv⟩ := nz
      obtain ⟨g,_,hg⟩ := Finset.exists_ne_zero_of_sum_ne_zero ((Y.X.laws.1 v).trans_ne hv)
      have fix : Y.X.op g (Y.X.op g v) = Y.X.op g v := by rw [Y.X.laws.2,ite_eq_left rfl]
      have span := orbit_spans M hg fix (s g)
      have h := finrank_range_le_card (R := ℂ) (fun a => Y.left a (Y.X.op g v))
      change Module.finrank ℂ (Submodule.span ℂ _) ≤ _ at h
      rw [span,finrank_top] at h
      exact h
    · push Not at nz
      have : Subsingleton Y.X.V := ⟨fun v w => (nz v).trans (nz w).symm⟩
      rw [Module.finrank_zero_of_subsingleton]
      exact Nat.zero_le _
  let p : M.X.carrier →ₗ[ℂ] ((G ⧸ B.H) → Y.X.V) := LinearMap.pi (fun i => coord M i.out)
  have inj : Function.Injective p := by
    intro v w h
    rw [← reconstruct M v,← reconstruct M w]
    apply Finset.sum_congr rfl
    intro i _
    have e : coord M i.out v = coord M i.out w := congrFun h i
    rw [e]
  apply (LinearMap.finrank_le_finrank_of_injective inj).trans
  rw [Module.finrank_pi_fintype,Finset.sum_const,Finset.card_univ,smul_eq_mul,
    ← Fintype.card_congr (Equiv.ofBijective _ (transversal B.H)),Fintype.card_prod]
  exact Nat.mul_le_mul_left _ bound

end
end WeylLib.Topo.DoubleRep.BoundaryData.Hecke
