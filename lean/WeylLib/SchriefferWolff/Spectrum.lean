import Mathlib.Analysis.InnerProductSpace.Spectrum
import Mathlib.Analysis.Normed.Ring.InfiniteSum
import Mathlib.RingTheory.PowerSeries.Basic

namespace WeylLib.SchriefferWolff
noncomputable section
open Module PowerSeries

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℂ V] [FiniteDimensional ℂ V]

theorem residual_bound (B : V →L[ℂ] V) (hb : B.toLinearMap.IsSymmetric)
    (z : ℂ) (v : V) (hv : v ≠ 0) (δ : ℝ) (hd : ‖B v - z • v‖ ≤ δ * ‖v‖) :
    ∃ w : ℂ, Module.End.HasEigenvalue B.toLinearMap w ∧ ‖w - z‖ ≤ δ := by
  let n := finrank ℂ V
  have hn : finrank ℂ V = n := rfl
  let b := hb.eigenvectorBasis hn
  let μ (i : Fin n) : ℂ := hb.eigenvalues hn i
  have normSq (x : V) : ∑ i, ‖b.repr x i‖ ^ 2 = ‖x‖ ^ 2 := by
    simp only [OrthonormalBasis.repr_apply_apply,b.sum_sq_norm_inner_right]
  have pos : 0 ≤ δ := nonneg_of_mul_nonneg_left ((norm_nonneg _).trans hd) (norm_pos_iff.mpr hv)
  by_contra! h
  have strict (i) : δ ^ 2 < ‖μ i - z‖ ^ 2 :=
    pow_lt_pow_left₀ (h _ (Module.End.hasEigenvalue_of_hasEigenvector (hb.hasEigenvector_eigenvectorBasis hn i))) pos (by decide)
  have some : ∃ i, b.repr v i ≠ 0 := by
    by_contra! H
    apply hv
    apply b.repr.injective
    ext i
    simp [H]
  obtain ⟨j,hj⟩ := some
  have expansion (i) : ‖b.repr (B v - z • v) i‖ ^ 2 =
      ‖μ i - z‖ ^ 2 * ‖b.repr v i‖ ^ 2 := by
    have e : b.repr (B v) i = μ i * b.repr v i := hb.eigenvectorBasis_apply_self_apply hn v i
    rw [map_sub,map_smul,PiLp.sub_apply,PiLp.smul_apply,e,smul_eq_mul,← sub_mul,norm_mul,mul_pow]
  apply (not_lt_of_ge (pow_le_pow_left₀ (norm_nonneg _) hd 2))
  rw [mul_pow,← normSq,← normSq,Finset.mul_sum]
  simp only [expansion]
  exact Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_right (strict i).le (sq_nonneg _))
    ⟨j,Finset.mem_univ _,mul_lt_mul_of_pos_right (strict j) (pow_pos (norm_pos_iff.mpr hj) 2)⟩

theorem eigenvalue_near (A B : V →L[ℂ] V) (hb : B.toLinearMap.IsSymmetric)
    (z : ℂ) (hz : Module.End.HasEigenvalue A.toLinearMap z) :
    ∃ w : ℂ, Module.End.HasEigenvalue B.toLinearMap w ∧ ‖w - z‖ ≤ ‖B - A‖ := by
  obtain ⟨v,hv⟩ := Module.End.HasEigenvalue.exists_hasEigenvector hz
  have eq := Module.End.HasEigenvector.apply_eq_smul hv
  have ne := hv.2
  apply residual_bound B hb z v ne
  rw [← eq]
  exact (B - A).le_opNorm v

def truncation (E : (V →L[ℂ] V)⟦X⟧) (x : ℂ) (n : ℕ) :=
  ∑ i ∈ Finset.range (n+1), x ^ i • coeff i E

theorem truncation_error (E : (V →L[ℂ] V)⟦X⟧) (x : ℂ) (n : ℕ)
    (converges : Summable (fun i => ‖x ^ i • coeff i E‖)) :
    ‖truncation E x n - ∑' i, x ^ i • coeff i E‖ ≤
      ∑' i, ‖x ^ (i + (n+1)) • coeff (i + (n+1)) E‖ := by
  let : CompleteSpace V := FiniteDimensional.completeSpace ℂ V
  have tail := converges.of_norm.sum_add_tsum_nat_add (n+1)
  unfold truncation
  rw [← tail,sub_add_cancel_left,norm_neg]
  exact norm_tsum_le_tsum_norm ((summable_nat_add_iff (n+1)).mpr converges)

theorem low_spectrum (H : V →L[ℂ] V) (E : (V →L[ℂ] V)⟦X⟧) (x : ℂ) (n : ℕ)
    (converges : Summable (fun i => ‖x ^ i • coeff i E‖))
    (U : V ≃ₗᵢ[ℂ] V)
    (intertwines : ∀ v, U (H v) = (∑' i, x ^ i • coeff i E) (U v))
    (hermitian : (truncation E x n).toLinearMap.IsSymmetric)
    (z : ℂ) (hz : Module.End.HasEigenvalue H.toLinearMap z) :
    ∃ w : ℂ, Module.End.HasEigenvalue (truncation E x n).toLinearMap w ∧
      ‖w - z‖ ≤ ∑' i, ‖x ^ (i + (n+1)) • coeff (i + (n+1)) E‖ := by
  let : CompleteSpace V := FiniteDimensional.completeSpace ℂ V
  let f := fun i => x ^ i • coeff i E
  let T := ∑' i, f i
  obtain ⟨v,hv⟩ := Module.End.HasEigenvalue.exists_hasEigenvector hz
  have eq := Module.End.HasEigenvector.apply_eq_smul hv
  have ne := hv.2
  have eig : Module.End.HasEigenvalue T.toLinearMap z := by
    refine Module.End.hasEigenvalue_of_hasEigenvector
      (x := U v) ⟨Module.End.mem_eigenspace_iff.mpr ?_,by simpa using ne⟩
    change T (U v) = z • U v
    change H v = z • v at eq
    exact (intertwines v).symm.trans (by rw [eq,map_smul])
  obtain ⟨w,hw,dist⟩ := eigenvalue_near T _ hermitian z eig
  refine ⟨w,hw,dist.trans ?_⟩
  exact truncation_error E x n converges

theorem reverse_low_spectrum (H : V →L[ℂ] V) (E : (V →L[ℂ] V)⟦X⟧) (x : ℂ) (n : ℕ)
    (converges : Summable (fun i => ‖x ^ i • coeff i E‖))
    (U : V ≃ₗᵢ[ℂ] V)
    (intertwines : ∀ v, U (H v) = (∑' i, x ^ i • coeff i E) (U v))
    (hermitian : H.toLinearMap.IsSymmetric)
    (z : ℂ) (hz : Module.End.HasEigenvalue (truncation E x n).toLinearMap z) :
    ∃ w : ℂ, Module.End.HasEigenvalue H.toLinearMap w ∧
      ‖w - z‖ ≤ ∑' i, ‖x ^ (i + (n+1)) • coeff (i + (n+1)) E‖ := by
  obtain ⟨v,hv⟩ := Module.End.HasEigenvalue.exists_hasEigenvector hz
  have eq : truncation E x n v = z • v := Module.End.HasEigenvector.apply_eq_smul hv
  apply residual_bound H hermitian z (U.symm v) (by simpa using hv.2)
  rw [← U.norm_map (H _ - _),map_sub,map_smul,intertwines,U.apply_symm_apply,← eq,
    norm_sub_rev,U.symm.norm_map]
  exact ((truncation E x n - ∑' i, x ^ i • coeff i E).le_opNorm v).trans
    (mul_le_mul_of_nonneg_right (truncation_error E x n converges) (norm_nonneg _))

end
end WeylLib.SchriefferWolff
