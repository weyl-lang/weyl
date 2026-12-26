import WeylLib.DoubleCategory

/-! Joint eigenspaces for the grade projections and translations in an abelian double.
The input carries an explicit indexing of fluxes and characters. Fourier inversion on
each flux fiber is sufficient to decompose every representation. -/
namespace WeylLib.Topo.DoubleRep
open CategoryTheory MonoidalCategory DoubleModule
open WeylLib.Ribbon.Loop
open scoped TensorProduct
noncomputable section

variable {G I : Type} [Group G] [Fintype G] [DecidableEq G] [Fintype I]

structure Spectrum (G I : Type) [Group G] [Fintype G] [DecidableEq G] [Fintype I] where
  abelian : ∀ a t : G, source a t = a
  flux : I → G
  phase : I → G → ℂ
  trivial : ∀ i, phase i 1 = 1
  character : ∀ i t u, phase i (t*u) = phase i t * phase i u
  unit : I
  prod : I → I → I
  zero : flux unit = 1 ∧ ∀ t, phase unit t = 1
  degree : ∀ i j, flux (prod i j) = flux i * flux j
  tensor : ∀ i j t, phase (prod i j) t = phase i t * phase j t
  distinct : ∀ i j, flux i = flux j → (∀ t, phase i t = phase j t) → i = j
  complete : ∀ a t, (∑ i, if flux i = a then phase i t else 0) =
    if t = 1 then (Fintype.card G : ℂ) else 0

namespace Spectrum
variable (S : Spectrum G I) {X Y : DoubleRep G}

structure Eigen (X : DoubleRep G) (i : I) (x : X.carrier) : Prop where
  grade : X.data.grade (S.flux i) x = x
  act : ∀ t, X.data.act t x = S.phase i t • x

variable {S} {i j : I} {x : X.carrier} {y : Y.carrier}

lemma Eigen.deg (h : S.Eigen X i x) (a : G) :
    X.data.grade a x = if a = S.flux i then x else 0 := by
  have e := X.data.orthogonal a (S.flux i) x (X.mem x)
  rwa [h.grade] at e

lemma Eigen.map (h : S.Eigen X i x) (f : X ⟶ Y) : S.Eigen Y i (lin f x) :=
  ⟨by rw [lin,← f.property.1,h.grade],fun t => by rw [lin,← f.property.2,h.act,map_smul]⟩

lemma Eigen.unique (hx : S.Eigen X i x) (hy : S.Eigen X j x) (h : x ≠ 0) : i = j := by
  apply S.distinct
  · by_contra ne
    exact h (hx.grade.symm.trans ((hy.deg _).trans (ite_eq_right ne)))
  · intro t
    exact (smul_left_injective ℂ h) ((hx.act t).symm.trans (hy.act t))

variable (S)
def proj (X : DoubleRep G) (i : I) : Module.End ℂ X.carrier :=
  (Fintype.card G : ℂ)⁻¹ • ∑ t, S.phase i t⁻¹ • (X.data.act t).comp (X.data.grade (S.flux i))

lemma project (X : DoubleRep G) (i : I) (x : X.carrier) :
    S.Eigen X i (S.proj X i x) := by
  constructor
  · simp only [proj,LinearMap.smul_apply,LinearMap.sum_apply,LinearMap.comp_apply,map_smul,map_sum]
    congr 1
    apply Finset.sum_congr rfl
    intro t _
    have h := X.data.covariance (S.flux i) t (X.data.grade (S.flux i) x) (X.mem _)
    rw [S.abelian,X.data.orthogonal _ _ _ (X.mem x),ite_eq_left rfl] at h
    rw [h]
  · intro u
    simp only [proj,LinearMap.smul_apply,LinearMap.sum_apply,LinearMap.comp_apply,map_smul,map_sum,
      X.data.product _ _ _ (X.mem _)]
    rw [smul_comm (S.phase i u)]
    congr 1
    rw [Finset.smul_sum]
    apply Fintype.sum_equiv (Equiv.mulRight u)
    intro t
    change _ = S.phase i u • S.phase i (t*u)⁻¹ • _
    rw [smul_smul,← S.character,mul_inv_rev,← mul_assoc,mul_inv_cancel,one_mul]
    rfl

lemma total (X : DoubleRep G) (x : X.carrier) : ∑ i, S.proj X i x = x := by
  have e (i : I) (t : G) :
      S.phase i t⁻¹ • X.data.act t (X.data.grade (S.flux i) x) =
      ∑ a, (if S.flux i = a then S.phase i t⁻¹ else 0) • X.data.act t (X.data.grade a x) := by
    simp [ite_smul]
  simp only [proj,LinearMap.smul_apply,LinearMap.sum_apply,LinearMap.comp_apply,e]
  rw [← Finset.smul_sum,Finset.sum_comm]
  have swap (t : G) :
      (∑ i, ∑ a, (if S.flux i = a then S.phase i t⁻¹ else 0) •
        X.data.act t (X.data.grade a x)) =
      ∑ a, (if t = 1 then (Fintype.card G : ℂ) else 0) • X.data.act t (X.data.grade a x) := by
    rw [Finset.sum_comm]
    simp_rw [← Finset.sum_smul,S.complete,inv_eq_one]
  simp_rw [swap]
  simp [ite_smul,X.data.identity _ (X.mem _),← Finset.smul_sum,X.data.total x (X.mem x),
    inv_smul_smul₀ (show (Fintype.card G : ℂ) ≠ 0 by exact_mod_cast (Fintype.card_ne_zero (α := G)))]

lemma ext (X : DoubleRep G) {V : Type} [AddCommGroup V] [Module ℂ V]
    {f g : X.carrier →ₗ[ℂ] V} (h : ∀ i x, S.Eigen X i x → f x = g x) : f = g := by
  ext x
  rw [← S.total X x,map_sum,map_sum]
  exact Finset.sum_congr rfl fun _ _ => h _ _ (S.project _ _ _)

variable {S} [DecidableEq I]
lemma Eigen.proj (h : S.Eigen X i x) (j : I) : S.proj X j x = if j = i then x else 0 := by
  have zero (k : I) (ne : k ≠ i) : S.proj X k x = 0 := by
    by_contra e
    have h' : S.Eigen X i (S.proj X k x) := by
      by_cases d : S.flux k = S.flux i
      · have a : S.proj X k x = ((Fintype.card G : ℂ)⁻¹ *
            ∑ t, S.phase k t⁻¹ * S.phase i t) • x := by
          simp only [Spectrum.proj,LinearMap.smul_apply,LinearMap.sum_apply,
            LinearMap.comp_apply,d,h.grade,h.act,smul_smul,← Finset.sum_smul]
        rw [a]
        exact ⟨by rw [map_smul,h.grade],fun t => by rw [map_smul,h.act,smul_comm]⟩
      · exfalso
        exact e (by simp [Spectrum.proj,LinearMap.sum_apply,h.deg,d])
    exact ne ((S.project X k x).unique h' e)
  split
  · next he =>
      subst j
      have e := S.total X x
      rwa [Finset.sum_eq_single_of_mem i (Finset.mem_univ _) (fun k _ => zero k)] at e
  · next ne => exact zero j ne

end Spectrum
end
end WeylLib.Topo.DoubleRep
