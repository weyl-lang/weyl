import WeylLib.SchriefferWolff.Connected
import Mathlib.Analysis.Calculus.Deriv.Star

namespace WeylLib.SchriefferWolff.Flow
noncomputable section
open Filter MeasureTheory Finset
open scoped Topology PowerSeries
variable {A I : Type*} [NormedRing A] [NormedAlgebra ℝ A] [Fintype I]

def signed (w : List ℤ) (t : ℝ) := (w.sum.sign : ℝ) * coeff w t

def generator (T : I → A) (μ : I → ℤ) (t : ℝ) : A⟦X⟧ :=
  wordSeries ℝ T (fun w => signed (w.map μ) t)

def trajectory (Q : A) (T : I → A) (μ : I → ℤ) (t : ℝ) : A⟦X⟧ :=
  effectiveSeries Q T (fun w => coeff (w.map μ) t)

open PowerSeries
local notation "πₙ" => PowerSeries.coeff

def Derivative (f g : ℝ → A⟦X⟧) :=
  ∀ n t, HasDerivAt (fun x => πₙ n (f x)) (πₙ n (g t)) t

theorem Derivative.product {f g u v : ℝ → A⟦X⟧} (hf : Derivative f u) (hg : Derivative g v) :
    Derivative (fun t => f t * g t) (fun t => u t * g t + f t * v t) := by
  intro n t
  simp only [map_add,coeff_mul,← sum_add_distrib]
  apply HasDerivAt.fun_sum
  intro k _
  exact (hf k.1 t).mul (hg k.2 t)

theorem Derivative.sub {f g u v : ℝ → A⟦X⟧} (hf : Derivative f u) (hg : Derivative g v) :
    Derivative (fun t => f t - g t) (fun t => u t - v t) := by
  intro n t
  simp only [map_sub]
  exact (hf n t).sub (hg n t)

theorem diff_words (T : I → A) (n : ℕ) (c : List I → ℝ → ℝ)
    (d : List I → ℝ) (t : ℝ) (h : ∀ w, HasDerivAt (c w) (d w) t) :
    HasDerivAt (fun x => wordSum ℝ T n (fun w => c w x)) (wordSum ℝ T n d) t := by
  induction n generalizing c d with
  | zero =>
    simp only [wordSum_zero]
    exact (h []).smul_const _
  | succ n ih =>
    simp only [wordSum_succ]
    apply HasDerivAt.fun_sum
    intro i _
    exact (ih (fun w => c (i::w)) (fun w => d (i::w)) (fun w => h (i::w))).const_mul _

@[simp] theorem gen_zero (T : I → A) (μ : I → ℤ) (t : ℝ) :
    πₙ 0 (generator T μ t) = 0 := by
  simp [generator,wordSeries,wordSum_zero,signed]

theorem ode {Q : A} {T : I → A} {μ : I → ℤ}
    (ht : ∀ i, HasEnergyTransfer Q (μ i : ℝ) (T i)) :
    Derivative (trajectory Q T μ) (fun x =>
      generator T μ x * trajectory Q T μ x - trajectory Q T μ x * generator T μ x) := by
  intro n t
  cases n with
  | zero => simp [trajectory,effectiveSeries,generator,wordSeries,signed,wordSum_zero,hasDerivAt_const]
  | succ n =>
    let f := fun w : List I => coeff (w.map μ) t
    let g := fun w : List I => signed (w.map μ) t
    have top (w : List I) : (List.map (fun i => (μ i : ℝ)) w).sum * g w = |charge (w.map μ)| * f w := by
      simp only [g,signed,charge,f,← mul_assoc]
      have h : (List.map (fun i => (μ i : ℝ)) w).sum = ((w.map μ).sum : ℝ) := by
        simp [List.map_map,Function.comp_def]
      rw [h]
      rcases lt_trichotomy (w.map μ).sum 0 with l|l|l
      · rw [Int.sign_eq_neg_one_of_neg l,abs_of_neg (show ((w.map μ).sum : ℝ) < 0 by exact_mod_cast l)]; simp
      · simp [l]
      · rw [Int.sign_eq_one_of_pos l,abs_of_pos (show ((w.map μ).sum : ℝ) > 0 by exact_mod_cast l)]; simp
    let d := fun w : List I => -|charge (w.map μ)| * f w + source (w.map μ) Flow.coeff t
    have hd := diff_words T (n+1) (fun w => Flow.coeff (w.map μ)) d t (fun w => (solves _).2 t)
    simp only [trajectory,effectiveSeries,coeff_mk,Nat.succ_ne_zero,↓reduceIte]
    convert hd using 1
    have dd : d = -(fun w => (List.map (fun i => (μ i : ℝ)) w).sum * g w) +
        (fun w => source (w.map μ) Flow.coeff t) := by funext w; simp [d,top]
    rw [dd,map_add,map_neg,← comm_wordSum ht,source_commutators]
    let E := trajectory Q T μ t
    let G := generator T μ t
    erw [map_sub,coeff_mul,coeff_mul,
      Nat.sum_antidiagonal_eq_sum_range_succ (fun i j => πₙ i G * πₙ j E),
      Nat.sum_antidiagonal_eq_sum_range_succ (fun i j => πₙ i E * πₙ j G),
      sum_range_succ' (fun i => πₙ i G * πₙ (n+1-i) E),sum_range_succ' (fun i => πₙ i E * πₙ (n+1-i) G)]
    simp only [G,E,Nat.sub_zero,Nat.add_sub_add_right,gen_zero,zero_mul,add_zero]
    conv_lhs => lhs; rw [sum_range_succ]
    conv_lhs => rhs; rw [sum_range_succ]
    have ne (k : Fin n) : n - k.val ≠ 0 := by omega
    simp only [trajectory,effectiveSeries,Nat.sub_self,generator,wordSeries,coeff_mk,Nat.succ_ne_zero,↓reduceIte,
      ← Fin.sum_univ_eq_sum_range,ne,comm_apply,sum_sub_distrib]
    have rev (u v : ℕ → A) :
        ∑ i : Fin n, u (i.val+1) * v (n-i.val) = ∑ i : Fin n, u (n-i.val) * v (i.val+1) := by
      rw [← Equiv.sum_comp (Fin.revPerm (n := n)) (fun i => u (i.val+1) * v (n-i.val))]
      apply sum_congr rfl
      intro k _
      change u (k.rev.val+1) * v (n-k.rev.val) = _
      rw [Fin.val_rev,show n - (n - (k.val+1)) = k.val+1 by omega,
        show n - (k.val+1) + 1 = n - k.val by omega]
    erw [rev (fun k => wordSum ℝ T k f) (fun k => wordSum ℝ T k g)]
    simp only [wordSum_zero,signed,List.map_nil,List.sum_nil,Int.sign_zero,Int.cast_zero,
      zero_mul,zero_smul,mul_zero,add_zero]
    unfold f g signed
    abel

theorem regular (T : I → A) (μ : I → ℤ) (n : ℕ) :
    Continuous (fun t => πₙ n (generator T μ t)) ∧
    IntegrableOn (fun t => πₙ n (generator T μ t)) (Set.Ioi 0) := by
  suffices h : ∀ p : List I → List ℤ,
      Continuous (fun t => wordSum ℝ T n fun w => signed (p w) t) ∧
      IntegrableOn (fun t => wordSum ℝ T n fun w => signed (p w) t) (Set.Ioi 0) by
    simpa only [generator,wordSeries,coeff_mk] using h (List.map μ)
  induction n with
  | zero =>
    intro p
    simp only [wordSum_zero]
    have c : Continuous (coeff (p [])) :=
      continuous_iff_continuousAt.mpr fun t => ((solves _).2 t).continuousAt
    have d : Continuous (signed (p [])) := continuous_const.mul c
    refine ⟨d.smul continuous_const,Integrable.smul_const ?_ _⟩
    obtain ⟨C,_,h⟩ := (convergence (p [])).1
    apply Integrable.mono' ((integrableOn_exp_mul_Ioi (a := -(1/2)) (by norm_num) 0).const_mul
      (|((p []).sum.sign : ℝ)| * C)) d.aestronglyMeasurable
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with x hx
    rw [Real.norm_eq_abs,signed,abs_mul,mul_assoc]
    by_cases e : (p []).sum = 0
    · simp [e]
    exact mul_le_mul_of_nonneg_left ((h x (le_of_lt hx)).2 e) (abs_nonneg _)
  | succ n ih =>
    intro p
    simp only [wordSum_succ]
    exact ⟨continuous_finsetSum _ fun i _ => continuous_const.mul (ih (fun w => p (i::w))).1,
      integrable_finsetSum _ fun i _ => (ih (fun w => p (i::w))).2.const_mul _⟩

variable [CompleteSpace A]

def evolve (G : ℝ → A⟦X⟧) : ℕ → ℝ → A
  | 0 => fun _ => 1
  | n+1 => fun t => ∫ x in (0 : ℝ)..t, ∑ k : Fin (n+1), πₙ (k.val+1) (G x) * evolve G (n-k.val) x
termination_by n => n
decreasing_by omega

def unitaryPath (G : ℝ → A⟦X⟧) (t : ℝ) : A⟦X⟧ := PowerSeries.mk fun n => evolve G n t

def rhs (G : ℝ → A⟦X⟧) (n : ℕ) (x : ℝ) :=
  ∑ k : Fin (n+1), πₙ (k.val+1) (G x) * evolve G (n-k.val) x

omit [CompleteSpace A] in
theorem evolve_step (G : ℝ → A⟦X⟧) (n : ℕ) :
    evolve G (n+1) = fun t => ∫ x in (0 : ℝ)..t, rhs G n x := by rw [evolve]; rfl

theorem evolution (G : ℝ → A⟦X⟧)
    (reg : ∀ n, Continuous (fun t => πₙ n (G t)) ∧
      IntegrableOn (fun t => πₙ n (G t)) (Set.Ioi 0)) (n : ℕ) :
    Continuous (evolve G n) ∧ (∃ C, ∀ t, 0 ≤ t → ‖evolve G n t‖ ≤ C) ∧
    (∃ u, Tendsto (evolve G n) atTop (𝓝 u)) ∧
    (∀ t, HasDerivAt (evolve G n) (if n = 0 then 0 else rhs G (n-1) t) t) := by
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    cases n with
    | zero =>
      rw [evolve]
      exact ⟨continuous_const,⟨_,fun _ _ => le_rfl⟩,⟨_,tendsto_const_nhds⟩,fun t => hasDerivAt_const t _⟩
    | succ n =>
      have c : Continuous (rhs G n) :=
        continuous_finsetSum _ fun k _ => (reg _).1.mul (ih (n-k.val) (by omega)).1
      have d (t) := intervalIntegral.integral_hasDerivAt_right (c.intervalIntegrable 0 t)
        c.aestronglyMeasurable.stronglyMeasurableAtFilter (c.continuousAt (x := t))
      have ig : IntegrableOn (rhs G n) (Set.Ioi 0) := by
        apply integrable_finsetSum
        intro k _
        obtain ⟨b,hb⟩ := (ih (n-k.val) (by omega)).2.1
        apply (reg _).2.mul_bdd (c := b) (ih (n-k.val) (by omega)).1.aestronglyMeasurable
        filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
        exact hb t (le_of_lt ht)
      rw [evolve_step]
      refine ⟨continuous_iff_continuousAt.mpr fun t => (d t).continuousAt,
        ⟨∫ x in Set.Ioi 0, ‖rhs G n x‖,?_⟩,
        ⟨_,intervalIntegral_tendsto_integral_Ioi 0 ig tendsto_id⟩,?_⟩
      · intro t ht
        dsimp only
        rw [intervalIntegral.integral_of_le ht]
        exact (norm_integral_le_integral_norm _).trans
          (setIntegral_mono_set ig.norm (by filter_upwards; simp) (by filter_upwards with x hx; exact hx.1))
      · simpa using d

omit [NormedAlgebra ℝ A] [CompleteSpace A] in
theorem mul_step {G : A⟦X⟧} (z : πₙ 0 G = 0) (Y : A⟦X⟧) (n : ℕ) :
    πₙ (n+1) (G * Y) = ∑ k : Fin (n+1), πₙ (k.val+1) G * πₙ (n-k.val) Y := by
  rw [coeff_mul,Nat.sum_antidiagonal_eq_sum_range_succ (fun i j => πₙ i G * πₙ j Y),
    sum_range_succ',z,zero_mul,add_zero]
  simp only [Nat.add_sub_add_right,← Fin.sum_univ_eq_sum_range]

theorem path_ode (T : I → A) (μ : I → ℤ) :
    Derivative (unitaryPath (generator T μ))
      (fun t => generator T μ t * unitaryPath (generator T μ) t) := by
  intro n t
  have h := (evolution _ (regular T μ) n).2.2.2 t
  cases n with
  | zero =>
    rw [coeff_mul]
    simp only [Nat.antidiagonal_zero,sum_singleton,gen_zero,zero_mul,unitaryPath,coeff_mk]
    exact h
  | succ n =>
    rw [mul_step (gen_zero _ _ _)]
    simp only [unitaryPath,coeff_mk]
    exact h

omit [CompleteSpace A] in
theorem path_start (G : ℝ → A⟦X⟧) : unitaryPath G 0 = 1 := by
  ext n
  cases n <;> simp [unitaryPath,evolve]

omit [CompleteSpace A] in
theorem start (Q : A) (T : I → A) (μ : I → ℤ) :
    trajectory Q T μ 0 = C Q + C (∑ i, T i) * X := by
  ext n
  cases n with
  | zero => simp [trajectory,effectiveSeries]
  | succ n =>
    rw [map_add,coeff_succ_mul_X]
    simp only [trajectory,effectiveSeries,coeff_mk,Nat.succ_ne_zero,↓reduceIte,
      coeff_C,zero_add]
    cases n with
    | zero =>
      rw [wordSum_congr T (c' := fun _ => (1 : ℝ)) (by
        intro w hw; rw [(solves _).1]; simp [initial,hw]),wordSum_one_const,ite_eq_left rfl]
    | succ n =>
      rw [wordSum_congr T (c' := (0 : List I → ℝ)) (by
        intro w hw; rw [(solves _).1]; simp [initial,hw]),map_zero,ite_eq_right (Nat.succ_ne_zero _)]

omit [CompleteSpace A] in
theorem null_solution (G f : ℝ → A⟦X⟧) (zero : ∀ t, πₙ 0 (G t) = 0)
    (initial : f 0 = 0) (d : Derivative f (fun t => G t * f t)) (t : ℝ) : f t = 0 := by
  suffices h : ∀ n x, πₙ n (f x) = 0 by ext n; rw [h,map_zero]
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    have h (x : ℝ) : πₙ n (G x * f x) = 0 := by
      cases n with
      | zero => rw [coeff_mul,Nat.antidiagonal_zero,sum_singleton]; simp only [zero,zero_mul]
      | succ n =>
        rw [mul_step (zero _)]
        exact sum_eq_zero fun k _ => by rw [ih (n-k.val) (by omega),mul_zero]
    intro x
    have e := is_const_of_deriv_eq_zero (fun y => (d n y).differentiableAt)
      (fun y => (d n y).deriv.trans (h y)) x 0
    simpa [initial] using e

theorem path_intertwines {Q : A} {T : I → A} {μ : I → ℤ}
    (ht : ∀ i, HasEnergyTransfer Q (μ i : ℝ) (T i)) (t : ℝ) :
    unitaryPath (generator T μ) t * (C Q + C (∑ i, T i) * X) =
      trajectory Q T μ t * unitaryPath (generator T μ) t := by
  let H := C Q + C (∑ i, T i) * X
  have fixed : Derivative (fun _ => H) (fun _ => 0) := by
    intro n x; rw [map_zero]; exact hasDerivAt_const x _
  have d := ((path_ode T μ).product fixed).sub ((ode ht).product (path_ode T μ))
  apply sub_eq_zero.mp
  refine null_solution (generator T μ)
    (fun x => unitaryPath (generator T μ) x * H -
      trajectory Q T μ x * unitaryPath (generator T μ) x) (gen_zero _ _) ?_ ?_ t
  · simp [path_start,start,H]
  · convert d using 1
    funext x
    simp only [mul_zero,add_zero,sub_mul,mul_sub,mul_assoc,sub_add_cancel]

def Converges (f : ℝ → A⟦X⟧) (a : A⟦X⟧) :=
  ∀ n, Tendsto (fun t => πₙ n (f t)) atTop (𝓝 (πₙ n a))

omit [NormedAlgebra ℝ A] [CompleteSpace A] in
theorem Converges.mul {f g : ℝ → A⟦X⟧} {a b : A⟦X⟧} (hf : Converges f a) (hg : Converges g b) :
    Converges (fun t => f t * g t) (a * b) := by
  intro n
  simp only [coeff_mul]
  exact tendsto_finsetSum _ fun k _ => (hf k.1).mul (hg k.2)

omit [CompleteSpace A] in
theorem trajectory_limit (Q : A) (T : I → A) (μ : I → ℤ) :
    Converges (trajectory Q T μ) (endpoint Q T μ) := by
  have h (n : ℕ) (p : List I → List ℤ) :
      Tendsto (fun t => wordSum ℝ T n (fun w => Flow.coeff (p w) t)) atTop
        (𝓝 (wordSum ℝ T n (fun w => limit (p w)))) := by
    induction n generalizing p with
    | zero =>
      simp only [wordSum_zero]
      exact (tendsto_coeff _).smul tendsto_const_nhds
    | succ n ih =>
      simp only [wordSum_succ]
      exact tendsto_finsetSum _ fun i _ => tendsto_const_nhds.mul (ih (fun w => p (i::w)))
  intro n
  simp only [trajectory,endpoint,effectiveSeries,coeff_mk]
  split
  · exact tendsto_const_nhds
  · exact h n (List.map μ)

def pathLimit (T : I → A) (μ : I → ℤ) : A⟦X⟧ :=
  PowerSeries.mk fun n => (evolution _ (regular T μ) n).2.2.1.choose

theorem path_limit (T : I → A) (μ : I → ℤ) :
    Converges (unitaryPath (generator T μ)) (pathLimit T μ) := by
  intro n
  simp only [unitaryPath,pathLimit,coeff_mk]
  exact (evolution _ (regular T μ) n).2.2.1.choose_spec

theorem path_unit (T : I → A) (μ : I → ℤ) : constantCoeff (pathLimit T μ) = 1 := by
  rw [← coeff_zero_eq_constantCoeff_apply]
  apply tendsto_nhds_unique (path_limit T μ 0)
  simp [unitaryPath,evolve]

theorem limit_intertwines {Q : A} {T : I → A} {μ : I → ℤ}
    (ht : ∀ i, HasEnergyTransfer Q (μ i : ℝ) (T i)) :
    pathLimit T μ * (C Q + C (∑ i, T i) * X) = endpoint Q T μ * pathLimit T μ := by
  ext n
  let H := C Q + C (∑ i, T i) * X
  have c : Converges (fun _ => H) H := fun _ => tendsto_const_nhds
  have l := ((path_limit T μ).mul c) n
  unfold H at l
  simp_rw [path_intertwines ht] at l
  exact tendsto_nhds_unique l (((trajectory_limit Q T μ).mul (path_limit T μ)) n)

theorem similarity {Q : A} {T : I → A} {μ : I → ℤ}
    (ht : ∀ i, HasEnergyTransfer Q (μ i : ℝ) (T i)) (split : IsSplit ℝ Q)
    {c d : List I → ℝ} (h : IsWordCoeff (fun i => (μ i : ℝ)) c d) :
    ∃ V : A⟦X⟧, pathLimit T μ * V = 1 ∧ V * pathLimit T μ = 1 ∧
      let B := wordSeries ℝ T c * V
      (∀ n, πₙ n B ∈ blockDiagonal ℝ Q) ∧
      ∃ D, B * D = 1 ∧ D * B = 1 ∧ B * endpoint Q T μ * D = effectiveSeries Q T d := by
  obtain ⟨V,vu,uv⟩ := exists_inverse_of_constantCoeff_eq_one (path_unit T μ)
  obtain ⟨B,hb,blocks,eq,left⟩ := exists_blockDiagonal_intertwiner split (path_unit T μ)
    h.constantCoeff_wordSeries constantCoeff_effectiveSeries constantCoeff_effectiveSeries
    (block_endpoint ht) (h.coeff_effectiveSeries_mem_blockDiagonal ht) (limit_intertwines ht)
    (h.intertwines ht)
  obtain ⟨D,db,bd⟩ := exists_inverse_of_constantCoeff_eq_one hb
  refine ⟨V,uv,vu,?_⟩
  dsimp only
  rw [left,mul_assoc,uv,mul_one]
  exact ⟨blocks,D,bd,db,by erw [eq,mul_assoc,bd,mul_one]⟩

def reflect (w : List ℤ) := w.reverse.map Neg.neg

@[simp] theorem reflect_sum (w : List ℤ) : (reflect w).sum = -w.sum := by
  simp [reflect]
  induction w <;> simp_all [add_comm]

theorem symmetry (w : List ℤ) : Flow.coeff (reflect w) = Flow.coeff w := by
  let F := fun w => Flow.coeff (reflect w)
  have h : Solution F := by
    intro l
    refine ⟨((solves (reflect l)).1).trans (by simp [initial,reflect]),?_⟩
    intro t
    have e : source (reflect l) Flow.coeff t = source l F t := by
      rw [source,source,show (reflect l).length = l.length by simp [reflect],forcing,forcing]
      conv_rhs => rw [← Equiv.sum_comp (Fin.revPerm (n := l.length-1))]
      apply sum_congr rfl
      intro k _
      have idx : (Fin.revPerm k).val + 1 = l.length - (k.val+1) := by
        change k.rev.val + 1 = _
        rw [Fin.val_rev]; have := k.isLt; omega
      have a : (reflect l).take (k.val+1) = reflect (l.drop (l.length-(k.val+1))) := by
        simp [reflect,List.take_reverse]
      have b : (reflect l).drop (k.val+1) = reflect (l.take (l.length-(k.val+1))) := by
        simp [reflect,List.drop_reverse]
      dsimp only
      rw [a,b,idx,reflect_sum,reflect_sum]
      simp only [F,Int.sign_neg,Int.cast_neg]
      ring
    have d := (solves (reflect l)).2 t
    rw [e,charge,reflect_sum,Int.cast_neg,abs_neg] at d
    exact d
  exact congrFun (well_posed.unique h solves) w

variable [StarRing A] [StarModule ℝ A]

omit [CompleteSpace A] in
theorem reverse_words (T : I → A) (r : I ≃ I) (hs : ∀ i, star (T (r i)) = T i)
    (n : ℕ) (c : List I → ℝ) :
    star (wordSum ℝ T n c) = wordSum ℝ T n (fun w => c (w.reverse.map r)) := by
  classical
  induction n generalizing c with
  | zero => simp [wordSum_zero,star_smul]
  | succ n ih =>
    let δ := fun i : I => fun w : List I => if w = [i] then (1 : ℝ) else 0
    have sel (i : I) : wordSum ℝ T 1 (δ i) = T i := by
      rw [wordSum_succ]
      simp [wordSum_zero,δ,ite_smul]
    rw [wordSum_succ,star_sum,← Equiv.sum_comp r]
    have term (i : I) :
        star (T (r i) * wordSum ℝ T n (fun l => c (r i :: l))) =
          wordSum ℝ T (n+1) (fun l => c (r i :: (l.take n).reverse.map r) * δ i (l.drop n)) := by
      rw [star_mul,hs,ih,← sel i,wordSum_mul T _ _ rfl]
    simp only [term,← map_sum]
    apply wordSum_congr
    intro l hl
    obtain ⟨i,e⟩ := List.length_eq_one_iff.mp (show (l.drop n).length = 1 by simp [hl])
    have q := List.take_append_drop n l
    rw [e] at q
    conv_rhs => rw [← q]
    simp [Finset.sum_apply,e,δ]

omit [CompleteSpace A] in
theorem anti (T : I → A) (μ : I → ℤ) (r : I ≃ I) (hs : ∀ i, star (T (r i)) = T i)
    (hm : ∀ i, μ (r i) = - μ i) (t : ℝ) :
    adjoint (generator T μ t) = -generator T μ t := by
  ext n
  rw [coeff_adjoint,map_neg,generator,wordSeries,coeff_mk,reverse_words T r hs,← map_neg]
  apply wordSum_congr
  intro w _
  have e : (w.reverse.map r).map μ = reflect (w.map μ) := by
    simp [reflect,List.map_reverse,List.map_map,Function.comp_def,hm]
  simp only [Pi.neg_apply,e,signed,symmetry,reflect_sum,Int.sign_neg,Int.cast_neg,neg_mul]

variable [ContinuousStar A]

theorem path_unitary (T : I → A) (μ : I → ℤ) (r : I ≃ I) (hs : ∀ i, star (T (r i)) = T i)
    (hm : ∀ i, μ (r i) = - μ i) :
    pathLimit T μ * adjoint (pathLimit T μ) = 1 ∧ adjoint (pathLimit T μ) * pathLimit T μ = 1 := by
  let G := generator T μ
  let U := unitaryPath G
  have d : Derivative (fun t => adjoint (U t)) (fun t => adjoint (G t * U t)) := by
    intro n t
    simp only [coeff_adjoint]
    exact ((path_ode T μ) n t).star
  have h (t : ℝ) : adjoint (U t) * U t = 1 := by
    ext n
    have zero (x : ℝ) : HasDerivAt (fun y => πₙ n (adjoint (U y) * U y)) 0 x := by
      have p := (d.product (path_ode T μ)) n x
      unfold U G at p
      dsimp only at p
      rw [adjoint_mul,anti T μ r hs hm,mul_neg,neg_mul,mul_assoc,neg_add_cancel,map_zero] at p
      exact p
    have c := is_const_of_deriv_eq_zero (fun x => (zero x).differentiableAt)
      (fun x => (zero x).deriv) t 0
    simpa [U,path_start,adjoint_one] using c
  have l : Converges (fun t => adjoint (U t)) (adjoint (pathLimit T μ)) := by
    intro n
    simp only [coeff_adjoint]
    exact (path_limit T μ n).star
  have left : adjoint (pathLimit T μ) * pathLimit T μ = 1 := by
    ext n
    apply tendsto_nhds_unique ((l.mul (path_limit T μ)) n)
    change Tendsto (fun t => πₙ n (adjoint (U t) * U t)) _ _
    simp_rw [h]
    exact tendsto_const_nhds
  obtain ⟨V,_,right⟩ := exists_inverse_of_constantCoeff_eq_one (path_unit T μ)
  exact ⟨by rw [left_inv_eq_right_inv left right,right],left⟩

theorem knetter_uhrig {Q : A} {T : I → A} {μ : I → ℤ}
    (ht : ∀ i, HasEnergyTransfer Q (μ i : ℝ) (T i)) (split : IsSplit ℝ Q)
    (r : I ≃ I) (hs : ∀ i, star (T (r i)) = T i) (hm : ∀ i, μ (r i) = - μ i)
    {c d : List I → ℝ} (h : IsWordCoeff (fun i => (μ i : ℝ)) c d) :
    let B := wordSeries ℝ T c * adjoint (pathLimit T μ)
    (∀ n, πₙ n B ∈ blockDiagonal ℝ Q) ∧ B * pathLimit T μ = wordSeries ℝ T c ∧
      ∃ D, B * D = 1 ∧ D * B = 1 ∧ B * endpoint Q T μ * D = effectiveSeries Q T d := by
  obtain ⟨u,v⟩ := path_unitary T μ r hs hm
  exact endpoint_similarity ht h split u v (limit_intertwines ht)

end
end WeylLib.SchriefferWolff.Flow
