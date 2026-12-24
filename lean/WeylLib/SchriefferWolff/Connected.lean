import WeylLib.SchriefferWolff.Words
import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals

namespace WeylLib.SchriefferWolff.Flow
noncomputable section
open Finset
variable {I A : Type*} [Ring A] [Algebra ℝ A] [Fintype I]
variable {Q : A} {T : I → A} {μ : I → ℤ}
variable (ht : ∀ i, HasEnergyTransfer Q (μ i : ℝ) (T i))

def transfers (μ : I → ℤ) : ℕ → Finset ℤ
  | 0 => {0}
  | n+1 => univ.biUnion fun i => (transfers μ n).image (μ i + ·)

theorem covers (μ : I → ℤ) (w : List I) : (w.map μ).sum ∈ transfers μ w.length := by
  induction w with
  | nil => simp [transfers]
  | cons i l ih =>
    rw [List.length_cons,transfers,List.map_cons,List.sum_cons]
    exact mem_biUnion.mpr ⟨i,mem_univ _,mem_image_of_mem _ ih⟩

include ht in
theorem select (B : Submodule ℝ A) (stable : ∀ x ∈ B, comm ℝ Q x ∈ B)
    (n : ℕ) (c : List I → ℝ) (h : wordSum ℝ T n c ∈ B) (φ : ℤ → ℝ) :
    wordSum ℝ T n (fun w => φ (w.map μ).sum * c w) ∈ B := by
  have support : ∀ w : List I, w.length = n → c w ≠ 0 → (w.map μ).sum ∈ transfers μ n :=
    fun w l _ => l ▸ covers μ w
  generalize transfers μ n = s at support
  induction s using Finset.induction_on generalizing c φ with
  | empty =>
    have eq : wordSum ℝ T n (fun w => φ (w.map μ).sum * c w) = wordSum ℝ T n 0 := by
      apply wordSum_congr
      intro w l
      rw [show c w = 0 by by_contra hn; exact notMem_empty _ (support w l hn),mul_zero]; rfl
    rw [eq,map_zero]
    exact B.zero_mem
  | @insert p s _ ih =>
    let d := fun w : List I => (((w.map μ).sum : ℝ) - p) * c w
    have hd : wordSum ℝ T n d ∈ B := by
      have m := B.sub_mem (stable _ h) (B.smul_mem (p : ℝ) h)
      rw [comm_wordSum ht,← map_smul,← map_sub] at m
      convert m using 2
      funext l
      simp [d,sub_mul,List.map_map,Function.comp_def]
    have sub : ∀ w : List I, w.length = n → d w ≠ 0 → (w.map μ).sum ∈ s := by
      intro w l hne
      rcases mem_insert.mp (support w l (right_ne_zero_of_mul hne)) with e|e
      · subst p; simp [d] at hne
      · exact e
    have m := B.add_mem (ih d hd (fun x => (φ x - φ p) / ((x : ℝ) - p)) sub)
      (B.smul_mem (φ p) h)
    rw [← map_smul,← map_add] at m
    convert m using 2
    funext w
    simp only [Pi.add_apply,Pi.smul_apply,smul_eq_mul,d]
    by_cases e : (w.map μ).sum = p
    · simp [e]
    · rw [← mul_assoc,div_mul_cancel₀ _ (sub_ne_zero.mpr (by exact_mod_cast e))]
      ring

theorem diff_sum (L : A →ₗ[ℝ] ℝ) (T : I → A) (n : ℕ)
    (c : List I → ℝ → ℝ) (d : List I → ℝ) (t : ℝ)
    (h : ∀ w, HasDerivAt (c w) (d w) t) :
    HasDerivAt (fun x => L (wordSum ℝ T n (fun w => c w x))) (L (wordSum ℝ T n d)) t := by
  induction n generalizing c d L with
  | zero =>
    simp only [wordSum_zero,map_smul,smul_eq_mul]
    exact (h []).mul_const _
  | succ n ih =>
    simp only [wordSum_succ,map_sum]
    apply HasDerivAt.fun_sum
    intro i _
    exact ih (L.comp (LinearMap.mulLeft ℝ (T i))) (fun w => c (i::w)) (fun w => d (i::w))
      (fun w => h (i::w))

def space (T : I → A) := Submodule.span ℝ (Set.range (Bracket.eval T))

omit [Fintype I] in
include ht in
theorem stable : ∀ x ∈ space T, comm ℝ Q x ∈ space T := by
  intro x hx
  induction hx using Submodule.span_induction with
  | mem x hx =>
    obtain ⟨p,rfl⟩ := hx
    rw [show comm ℝ Q (p.eval T) = _ from Bracket.energy ht p]
    exact (space T).smul_mem _ (Submodule.subset_span (Set.mem_range_self _))
  | zero => simp
  | add _ _ _ _ a b => rw [map_add]; exact (space T).add_mem a b
  | smul _ _ _ a => rw [map_smul]; exact (space T).smul_mem _ a

omit [Fintype I] in
theorem closed_comm {x y : A} (hx : x ∈ space T) (hy : y ∈ space T) :
    comm ℝ x y ∈ space T := by
  rw [comm_apply]
  induction hx, hy using Submodule.span_induction₂ with
  | mem_mem x y ex ey =>
    obtain ⟨p,rfl⟩ := ex
    obtain ⟨q,rfl⟩ := ey
    exact Submodule.subset_span ⟨Bracket.commutator p q,rfl⟩
  | zero_left | zero_right => simp
  | add_left _ _ _ _ _ _ a b | add_right _ _ _ _ _ _ a b =>
    rw [add_mul,mul_add,add_sub_add_comm]
    exact (space T).add_mem a b
  | smul_left _ _ _ _ _ a | smul_right _ _ _ _ _ a =>
    rw [smul_mul_assoc,mul_smul_comm,← smul_sub]
    exact (space T).smul_mem _ a

def order (T : I → A) (μ : I → ℤ) (n : ℕ) (t : ℝ) :=
  wordSum ℝ T n fun w => coeff (w.map μ) t

include ht in
theorem in_space (n : ℕ) (t : ℝ) : order T μ n t ∈ space T := by
  induction n using Nat.strong_induction_on generalizing t with
  | ind n ih =>
    have forcing_mem (x : ℝ) :
        wordSum ℝ T n (fun w => source (w.map μ) coeff x) ∈ space T := by
      cases n with
      | zero => simp [wordSum_zero,source,forcing]
      | succ n =>
        rw [source_commutators]
        apply Submodule.sum_mem
        intro k _
        exact closed_comm
          (select ht _ (stable ht) _ _ (ih (k.val+1) (by omega) x) (fun z => z.sign))
          (ih (n-k.val) (by omega) x)
    let f (q : ℤ) (w : List I) (x : ℝ) :=
      (if (w.map μ).sum = q then 1 else 0 : ℝ) * coeff (w.map μ) x
    have each (q : ℤ) : wordSum ℝ T n (fun w => f q w t) ∈ space T := by
      apply (Subspace.forall_mem_dualAnnihilator_apply_eq_zero_iff _ _).mp
      intro L hL
      have kill := (Submodule.mem_dualAnnihilator L).mp hL
      let d (x : ℝ) (w : List I) :=
        (if (w.map μ).sum = q then 1 else 0 : ℝ) * source (w.map μ) coeff x
      have zero (x : ℝ) : L (wordSum ℝ T n (d x)) = 0 :=
        kill _ (select ht _ (stable ht) _ _ (forcing_mem x) (fun z => if z = q then 1 else 0))
      let g (x : ℝ) := L (wordSum ℝ T n fun w => f q w x)
      have deriv (x : ℝ) : HasDerivAt g (-|(q : ℝ)| * g x + 0) x := by
        have D := diff_sum L T n (f q)
          ((-|(q : ℝ)|) • (fun w => f q w x) + d x) x (by
            intro w
            by_cases e : (w.map μ).sum = q
            · simpa [f,d,e,charge] using (solves (w.map μ)).2 x
            · simp [f,d,e,hasDerivAt_const])
        rw [map_add,map_smul,map_add,map_smul,zero] at D
        exact D
      have initial_zero : g 0 = 0 := by
        apply kill
        refine select ht _ (stable ht) n (fun w => coeff (w.map μ) 0) ?_ (fun z => if z = q then 1 else 0)
        by_cases e : n = 1
        · subst n
          rw [wordSum_congr T (c' := fun _ => (1 : ℝ)) (by
            intro w hw; rw [(solves _).1]; simp [initial,hw]),wordSum_one_const]
          exact Submodule.sum_mem _ fun i _ => Submodule.subset_span ⟨Bracket.term i,rfl⟩
        · rw [wordSum_congr T (c' := (0 : List I → ℝ)) (by
            intro w hw; rw [(solves _).1]; simp [initial,hw,e]),map_zero]
          exact (space T).zero_mem
      exact congrFun (unique (g := fun _ => 0) deriv
        (h := fun _ => 0) (by intro x; simpa using hasDerivAt_const x (0 : ℝ)) initial_zero) t
    have all := Submodule.sum_mem (space T) (t := transfers μ n) (fun q _ => each q)
    rw [← map_sum] at all
    unfold order
    convert all using 1
    apply wordSum_congr
    intro w hw
    have mem := covers μ w
    rw [hw] at mem
    simp [Finset.sum_apply,f,mem]

include ht in
theorem connected [DecidableEq I] (adj : I → I → Prop)
    (locality : ∀ i j, ¬ adj i j → Commute (T i) (T j)) (n : ℕ) (t : ℝ)
    (φ : ℤ → ℝ) :
    wordSum ℝ T n (fun w => φ (w.map μ).sum * coeff (w.map μ) t) ∈
      Submodule.span ℝ {x | ∃ p : Bracket I, LinkedCluster.IsLinked adj p.support ∧ p.eval T = x} := by
  suffices h : space T ≤ Submodule.span ℝ
      {x | ∃ p : Bracket I, LinkedCluster.IsLinked adj p.support ∧ p.eval T = x} from
    h (select ht _ (stable ht) n _ (in_space ht n t) φ)
  apply Submodule.span_le.mpr
  rintro _ ⟨p,rfl⟩
  by_cases e : p.eval T = 0
  · rw [e]; exact Submodule.zero_mem _
  · exact Submodule.subset_span ⟨p,p.linked T adj locality e,rfl⟩

open Real Filter MeasureTheory
open scoped Topology

def Decays (q : ℤ) (f : ℝ → ℝ) : Prop :=
  ∃ c : ℝ, 0 ≤ c ∧ ∀ t, 0 ≤ t → |f t| ≤ c ∧
    (q ≠ 0 → |f t| ≤ c * exp (-(1/2) * t))

theorem damped {a C : ℝ} (ha : 1 ≤ a) (hC : 0 ≤ C) {g : ℝ → ℝ}
    (cont : Continuous g) (bound : ∀ t, 0 ≤ t → |g t| ≤ C * exp (-(1/2) * t))
    (b t : ℝ) (ht : 0 ≤ t) :
    |solve a b g t| ≤ (|b| + C / (a - 1/2)) * exp (-(1/2) * t) := by
  let r := a - 1/2
  have hr : 0 < r := by unfold r; linarith
  have hi : Continuous (fun x => exp (a*x) * g x) := by fun_prop
  have hc : Continuous (fun x => C * exp (r*x)) := by fun_prop
  have ev : (∫ x in (0 : ℝ)..t, C * exp (r*x)) = C / r * exp (r*t) - C / r * exp (r*0) := by
    refine intervalIntegral.integral_eq_sub_of_hasDerivAt
      (f := fun x => C / r * exp (r*x)) (fun x _ => ?_) (hc.intervalIntegrable _ _)
    convert (((hasDerivAt_id' x).const_mul r).exp.const_mul (C / r)) using 1
    field_simp
  have est : |∫ x in (0 : ℝ)..t, exp (a*x) * g x| ≤ C / r * exp (r*t) := by
    apply (intervalIntegral.abs_integral_le_integral_abs ht).trans
    apply (intervalIntegral.integral_mono_on ht (hi.abs.intervalIntegrable _ _)
      (hc.intervalIntegrable _ _) _).trans
    · rw [ev]; exact sub_le_self _ (by positivity)
    · intro x hx
      rw [abs_mul,abs_of_pos (exp_pos _)]
      apply (mul_le_mul_of_nonneg_left (bound x hx.1) (exp_pos _).le).trans
      rw [mul_left_comm,← exp_add]
      exact le_of_eq (by unfold r; ring_nf)
  rw [solve,abs_mul,abs_of_pos (exp_pos _),add_mul]
  apply (mul_le_mul_of_nonneg_left (abs_add_le _ _) (exp_pos _).le).trans
  rw [mul_add]
  apply add_le_add
  · rw [mul_comm]
    exact mul_le_mul_of_nonneg_left (exp_le_exp.mpr (by nlinarith)) (abs_nonneg _)
  · apply (mul_le_mul_of_nonneg_left est (exp_pos _).le).trans
    rw [mul_left_comm,← exp_add]
    exact le_of_eq (by unfold r; ring_nf)

theorem flow_limit {q : ℤ} {C : ℝ} (hC : 0 ≤ C) {g : ℝ → ℝ}
    (cont : Continuous g) (bound : ∀ t, 0 ≤ t → |g t| ≤ C * exp (-(1/2) * t))
    (b : ℝ) : Decays q (solve |(q : ℝ)| b g) ∧
    ∃ z, Tendsto (solve |(q : ℝ)| b g) atTop (𝓝 z) ∧ (q ≠ 0 → z = 0) := by
  by_cases e : q = 0
  · subst q
    have ig : IntegrableOn g (Set.Ioi 0) := by
      apply Integrable.mono' ((integrableOn_exp_mul_Ioi (a := -(1/2)) (by norm_num) 0).const_mul C)
        cont.aestronglyMeasurable
      filter_upwards [ae_restrict_mem measurableSet_Ioi] with x hx
      exact (Real.norm_eq_abs _).le.trans (bound x (le_of_lt hx))
    have zero : solve 0 b g = fun t => b + ∫ x in (0 : ℝ)..t, g x := by
      funext t; simp [solve]
    rw [Int.cast_zero,abs_zero,zero]
    refine ⟨⟨|b| + ∫ x in Set.Ioi 0, ‖g x‖,by positivity,?_⟩,
      b + ∫ x in Set.Ioi 0, g x, ?_, by simp⟩
    · intro t ht
      refine ⟨(abs_add_le _ _).trans (add_le_add le_rfl ?_), by simp⟩
      rw [intervalIntegral.integral_of_le ht,← Real.norm_eq_abs]
      exact (norm_integral_le_integral_norm _).trans
        (setIntegral_mono_set ig.norm (by filter_upwards; simp) (by filter_upwards with x hx; exact hx.1))
    · exact (intervalIntegral_tendsto_integral_Ioi 0 ig tendsto_id).const_add _
  · have ha : 1 ≤ |(q : ℝ)| := by exact_mod_cast Int.one_le_abs e
    let D := |b| + C / (|(q : ℝ)| - 1/2)
    have d : 0 ≤ D := by
      have : 0 < |(q : ℝ)| - 1/2 := by linarith
      unfold D; positivity
    have h := damped ha hC cont bound b
    refine ⟨⟨D,d,fun t ht => ⟨(h t ht).trans ?_,fun _ => h t ht⟩⟩,0,?_,fun _ => rfl⟩
    · exact mul_le_of_le_one_right d (exp_le_one_iff.mpr (by nlinarith))
    · have lim := (tendsto_exp_atBot.comp
        (tendsto_id.const_mul_atTop_of_neg (show -(1/2 : ℝ) < 0 by norm_num))).const_mul D
      rw [mul_zero] at lim
      exact squeeze_zero_norm' (by
        filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
        exact (Real.norm_eq_abs _).le.trans (h t ht)) lim

theorem pair_bound {a b : ℤ} {f g : ℝ → ℝ}
    (hf : Decays a f) (hg : Decays b g) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ t, 0 ≤ t →
      |((a.sign : ℝ) - b.sign) * f t * g t| ≤ C * exp (-(1/2) * t) := by
  obtain ⟨c,hc,p⟩ := hf
  obtain ⟨d,hd,q⟩ := hg
  refine ⟨|((a.sign : ℝ) - b.sign)| * c * d,by positivity,fun t ht => ?_⟩
  rw [abs_mul,abs_mul,mul_assoc,mul_assoc _ c,mul_assoc]
  by_cases i : a = 0
  · by_cases j : b = 0
    · simp [i,j]
    · rw [mul_assoc c]
      exact mul_le_mul_of_nonneg_left (mul_le_mul (p t ht).1 ((q t ht).2 j) (abs_nonneg _) hc)
        (abs_nonneg _)
  · rw [mul_right_comm c]
    exact mul_le_mul_of_nonneg_left (mul_le_mul ((p t ht).2 i) (q t ht).1 (abs_nonneg _)
      (by positivity)) (abs_nonneg _)

theorem convergence (w : List ℤ) : Decays w.sum (coeff w) ∧
    ∃ z, Tendsto (coeff w) atTop (𝓝 z) ∧ (w.sum ≠ 0 → z = 0) := by
  induction w using WellFounded.induction (measure (fun l : List ℤ => l.length)).wf with
  | h w ih =>
    have bounds (k : Fin (w.length-1)) :=
      pair_bound (ih (w.take (k.val+1)) (by change _ < w.length; simp only [List.length_take]; have := k.isLt; omega)).1
        (ih (w.drop (k.val+1)) (by change _ < w.length; simp only [List.length_drop]; have := k.isLt; omega)).1
    choose C pos est using bounds
    have cont (l : List ℤ) : Continuous (coeff l) :=
      continuous_iff_continuousAt.mpr fun x => ((solves l).2 x).continuousAt
    have eq : coeff w = solve |charge w| (initial w) (source w coeff) := by rw [coeff]; rfl
    rw [eq]
    apply flow_limit (C := ∑ k, C k) (sum_nonneg (fun k _ => pos k))
    · unfold source forcing
      apply continuous_finsetSum
      intro k _
      exact (continuous_const.mul (cont _)).mul (cont _)
    · intro t ht
      rw [source,forcing,Finset.sum_mul]
      exact (Finset.abs_sum_le_sum_abs _ _).trans (sum_le_sum fun k _ => est k t ht)

def limit (w : List ℤ) := (convergence w).2.choose

theorem tendsto_coeff (w : List ℤ) : Tendsto (coeff w) atTop (𝓝 (limit w)) :=
  (convergence w).2.choose_spec.1

theorem vanishes (w : List ℤ) (ne : w.sum ≠ 0) : limit w = 0 :=
  (convergence w).2.choose_spec.2 ne

theorem weak_limit (T : I → A) (μ : I → ℤ) (L : A →ₗ[ℝ] ℝ) (n : ℕ) :
    Tendsto (fun t => L (order T μ n t)) atTop
      (𝓝 (L (wordSum ℝ T n (fun w => limit (w.map μ))))) := by
  suffices h : ∀ (p : List I → List ℤ) (l : A →ₗ[ℝ] ℝ),
      Tendsto (fun t => l (wordSum ℝ T n (fun w => coeff (p w) t))) atTop
        (𝓝 (l (wordSum ℝ T n (fun w => limit (p w))))) from h (List.map μ) L
  induction n with
  | zero =>
    intro p l
    simp only [wordSum_zero,map_smul,smul_eq_mul]
    exact (tendsto_coeff _).mul_const _
  | succ n ih =>
    intro p l
    simp only [wordSum_succ,map_sum]
    apply tendsto_finsetSum
    intro i _
    exact ih (fun w => p (i::w)) (l.comp (LinearMap.mulLeft ℝ (T i)))

include ht in
theorem connected_limit [DecidableEq I] (adj : I → I → Prop)
    (locality : ∀ i j, ¬ adj i j → Commute (T i) (T j)) (n : ℕ) :
    wordSum ℝ T n (fun w => limit (w.map μ)) ∈
      Submodule.span ℝ {x | ∃ p : Bracket I, LinkedCluster.IsLinked adj p.support ∧ p.eval T = x} := by
  apply (Subspace.forall_mem_dualAnnihilator_apply_eq_zero_iff _ _).mp
  intro L hL
  have h (t : ℝ) : L (order T μ n t) = 0 := by
    apply (Submodule.mem_dualAnnihilator L).mp hL
    simpa [order] using connected ht adj locality n t (fun _ => 1)
  exact tendsto_nhds_unique (weak_limit T μ L n) (by simp_rw [h]; exact tendsto_const_nhds)

open PowerSeries

def endpoint (Q : A) (T : I → A) (μ : I → ℤ) :=
  effectiveSeries Q T (fun w => limit (w.map μ))

include ht in
theorem block_endpoint (n : ℕ) : PowerSeries.coeff n (endpoint Q T μ) ∈ blockDiagonal ℝ Q := by
  rw [endpoint,effectiveSeries,coeff_mk]
  split
  · exact self_mem_blockDiagonal Q
  · apply wordSum_mem_blockDiagonal ht
    intro w ne
    apply vanishes
    intro h
    apply ne
    simpa [List.map_map,Function.comp_def] using congrArg (fun z : ℤ => (z : ℝ)) h

include ht in
theorem endpoint_similarity [StarRing A] {c d : List I → ℝ}
    (h : IsWordCoeff (fun i => (μ i : ℝ)) c d) (split : IsSplit ℝ Q)
    {U : A⟦X⟧} (u : U * adjoint U = 1) (v : adjoint U * U = 1)
    (flow : U * (C Q + C (∑ i, T i) * X) = endpoint Q T μ * U) :
    let B := wordSeries ℝ T c * adjoint U
    (∀ n, PowerSeries.coeff n B ∈ blockDiagonal ℝ Q) ∧ B * U = wordSeries ℝ T c ∧
      ∃ D, B * D = 1 ∧ D * B = 1 ∧ B * endpoint Q T μ * D = effectiveSeries Q T d :=
  h.unitary_similarity split ht u v constantCoeff_effectiveSeries (block_endpoint ht) flow

end
end WeylLib.SchriefferWolff.Flow
