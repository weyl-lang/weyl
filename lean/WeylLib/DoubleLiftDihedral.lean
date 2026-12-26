import WeylLib.DoubleLift
import Mathlib.GroupTheory.SpecificGroups.Dihedral
import Mathlib.Analysis.SpecialFunctions.Complex.CircleAddChar

/-!
# Partial Fourier duality of dihedral doubles

Mathlib labels reflections s r^i whereas the input chart labels them r^a s.
Thus i is the rotation coordinate of the key, and a = -i on reflections.
Both even and odd cyclic orders are allowed.
-/

namespace WeylLib.Topo.DoubleRep.Dihedral

open CategoryTheory WeylLib.Ribbon.Loop DihedralGroup ZMod AddChar
noncomputable section
variable {n : ℕ} [NeZero n]

/-- Projection onto the reflection complement. -/
def proj : DihedralGroup n →* DihedralGroup n where
  toFun x := match x with
    | r _ => r 0
    | sr _ => sr 0
  map_one' := rfl
  map_mul' := by rintro (i|i) (j|j) <;> simp [-r_zero]

/-- Rotation coordinate in the form s^k r^i. -/
def index : DihedralGroup n → ZMod n
  | r i | sr i => i

/-- Rotation coordinate in the form r^i s^k. -/
def left : DihedralGroup n → ZMod n
  | r i => i
  | sr i => -i

/-- The tensorator translates the second factor by this rotation. -/
def key (x : DihedralGroup n) := r (index x)

/-- The phase in the pullback action. -/
def phase (x t : DihedralGroup n) := stdAddChar (index x * left t)

/-- Coefficient of a right translation in the new degree projector. -/
def P (a b u : DihedralGroup n) : ℂ :=
  if proj a = proj b ∧ proj u = 1 then stdAddChar (-left b * index u) / n else 0

omit [NeZero n] in
@[simp] lemma proj_r (i : ZMod n) : proj (r i) = r 0 := rfl
omit [NeZero n] in
@[simp] lemma proj_sr (i : ZMod n) : proj (sr i) = sr 0 := rfl

lemma sumD (f : DihedralGroup n → ℂ) :
    ∑ x, f x = (∑ i, f (r i)) + (∑ i, f (sr i)) := by
  rw [← Equiv.sum_comp equivSum.symm, Fintype.sum_sum_type]
  rfl

private lemma sumChar (a : ZMod n) : ∑ i, stdAddChar (a*i) = if a = 0 then (n : ℂ) else 0 := by
  split_ifs with h
  · simp [h,ZMod.card]
  · exact sum_eq_zero_of_ne_one (isPrimitive_stdAddChar n h)

private lemma affineSum (f : ZMod n → ZMod n)
    (e : ∀ i, f i = (f 1 - f 0) * i + f 0) :
    (∑ i, stdAddChar (f i)) =
      if f 1 = f 0 then (n : ℂ) * stdAddChar (f 0) else 0 := by
  calc
    _ = ∑ i, stdAddChar ((f 1 - f 0) * i) * stdAddChar (f 0) := by
      apply Finset.sum_congr rfl
      intro i _
      rw [← map_add_eq_mul, ← e]
    _ = _ := by rw [← Finset.sum_mul,sumChar]; simp only [sub_eq_zero]; split <;> simp

lemma total (a u : DihedralGroup n) :
    ∑ b, P a b u = if u = 1 then 1 else 0 := by
  cases a <;> cases u <;>
    simp [P,sumD,one_def,-r_zero,left,index,← Finset.sum_div]
  all_goals rw [affineSum _ (by intro; ring)]
  all_goals simp [ite_div]

lemma twiceAct (a t u : DihedralGroup n) :
    ∑ c, P a c u * phase c t =
    if u = proj a * t * (proj a)⁻¹ * (proj t)⁻¹ then 1 else 0 := by
  cases a <;> cases t <;> cases u <;>
    simp [P,sumD,one_def,-r_zero,left,index,phase,div_mul_eq_mul_div,← Finset.sum_div,← map_add_eq_mul]
  all_goals rw [affineSum _ (by intro; ring)]
  all_goals simp [ite_div,add_eq_zero_iff_eq_neg, neg_eq_iff_eq_neg]

lemma vacuum (b : DihedralGroup n) :
    ∑ u, P 1 b u = if b = 1 then 1 else 0 := by
  cases b <;> simp [P,sumD,one_def,-r_zero,left,index,← Finset.sum_div]
  rw [affineSum _ (by intro; ring)]
  simp [ite_div]

lemma twiceGrade (a b : DihedralGroup n) :
    ∑ u, P a b u * phase a u = if b = source a (proj a) then 1 else 0 := by
  cases a <;> cases b <;>
    simp [P,sumD,one_def,-r_zero,left,index,phase,source,div_mul_eq_mul_div,← Finset.sum_div,← map_add_eq_mul]
  all_goals rw [affineSum _ (by intro; ring)]
  all_goals simp [ite_div,add_eq_zero_iff_eq_neg]

lemma crossing (a b u : DihedralGroup n) :
    ∑ c, P b c u * phase a c = if u = key a then 1 else 0 := by
  cases a <;> cases b <;> cases u <;>
    simp [P,sumD,one_def,-r_zero,left,index,phase,key,div_mul_eq_mul_div,← Finset.sum_div,← map_add_eq_mul]
  all_goals rw [affineSum _ (by intro; ring)]
  all_goals simp [ite_div,add_eq_zero_iff_eq_neg]

lemma orthogonal (a b c u : DihedralGroup n) :
    ∑ t, P a b t * P (source a t) c (t⁻¹ * u) =
    if c = b then P a b u else 0 := by
  cases a <;> cases b <;> cases c <;> cases u <;>
    simp [P,sumD,one_def,-r_zero,left,index,source,div_mul_div_comm,← Finset.sum_div,← map_add_eq_mul]
  all_goals rw [affineSum _ (by intro; ring)]
  all_goals simp [ite_div]
  all_goals split <;> split <;> rename_i h k <;> solve
    | rfl
    | rw [k]; field_simp
    | exfalso; apply k; linear_combination h
    | exfalso; apply k; linear_combination -h
    | exfalso; apply h; rw [k]; ring

lemma tensorGrade (a b h u v : DihedralGroup n) :
    ∑ c, P a c u * P b (c⁻¹*h) v =
    if v = key a * u * (key (source a u))⁻¹ then P (a * source b (key a)) h u else 0 := by
  cases a <;> cases b <;> cases h <;> cases u <;> cases v <;>
    simp [P,sumD,one_def,-r_zero,left,index,source,key,div_mul_div_comm,← Finset.sum_div,← map_add_eq_mul]
  all_goals rw [affineSum _ (by intro; ring)]
  all_goals simp [ite_div]
  all_goals split <;> split <;> rename_i h k <;> solve
    | rfl
    | rw [k]; try simp only [mul_neg,neg_neg]
      field_simp
    | exfalso; apply k; linear_combination h
    | exfalso; apply h; rw [k]; ring

lemma covariance (a b t u : DihedralGroup n) :
    phase a t * P (source a (proj t)) (source b t) u =
    P a b (proj t * u * (proj t)⁻¹) * phase (source a (proj t * u * (proj t)⁻¹)) t := by
  cases a <;> cases b <;> cases t <;> cases u <;>
    simp [phase,P,one_def,-r_zero,left,index,source,div_mul_eq_mul_div,mul_div_assoc',← map_add_eq_mul]
  all_goals congr 2; ring

/-- The partial electric-magnetic exchange on every dihedral group,
including the nonabelian groups with odd and even rotation orders. -/
def fourier (n : ℕ) [NeZero n] : FourierLift (DihedralGroup n) where
  key := key
  proj := proj
  phase := phase
  P := P
  split := by rintro (i|i) <;> simp [key,index,-r_zero]
  stable := by rintro (i|i) (j|j) <;> simp [source,-r_zero]
  idem := by rintro (i|i) <;> simp [-r_zero]
  unitKey := rfl
  unitPhase := by intro t; simp [phase,one_def,-r_zero,index]
  neutral := by rintro a (i|i) <;> simp [phase,left,-r_zero]
  sector := by
    intro a b u h
    unfold P at h
    split at h
    · exact ⟨by tauto, by symm; tauto⟩
    · contradiction
  constant := by intro a c eq b u; simp only [P,eq]
  total := total
  orthogonal := orthogonal
  product := by
    rintro (i|i) (j|j) (k|k) <;>
      simp only [phase,left,index,source,proj_r,proj_sr,r_mul_r,r_mul_sr,sr_mul_r,sr_mul_sr,
        inv_r,inv_sr,← map_add_eq_mul] <;> congr 1 <;> ring
  covariance := covariance
  vacuum := vacuum
  twiceGrade := twiceGrade
  twiceAct := twiceAct
  pentagon := by
    rintro (i|i) (j|j) <;> simp [key,source,index,-r_zero] <;> ring
  tensorAct := by
    rintro (i|i) (j|j) t <;>
      simp only [phase,index,key,source,r_mul_r,r_mul_sr,sr_mul_r,sr_mul_sr,
        inv_r,← map_add_eq_mul] <;> congr 1 <;> ring
  keyAct := by
    rintro (i|i) (j|j) <;> simp [key,source,index,-r_zero]
  tensorGrade := tensorGrade
  crossing := crossing

/-- The partial Fourier transform gives a braided autoequivalence. -/
theorem braided (n : ℕ) [NeZero n] :
    (fourier n).functor.IsEquivalence ∧ Nonempty (fourier n).functor.Braided :=
  ⟨inferInstance, ⟨inferInstance⟩⟩

end
end WeylLib.Topo.DoubleRep.Dihedral
