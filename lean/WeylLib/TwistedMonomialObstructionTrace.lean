import WeylLib.TwistedBoundaryBasic
import WeylLib.BoundaryObstruction

/-!
# The regular trace in a twisted double

For a homogeneous pair of inverse degrees, interchanging the two right
multiplications changes their trace by the associator at (g,g⁻¹,g).
This is precisely the factor in the projective action of g followed by
g⁻¹. Braided commutativity thus removes a rotation on the first argument
of the trace pairing. A nonzero channel generates the regular module,
so rotation must be the identity on any condensable algebra.
-/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory BraidedCategory Graded Twist Topo
noncomputable section
variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {ω : Twist G}
  (A : CondensableAlgebra (TwistedDouble ω))

namespace RegularTrace
private abbrev basis := A.X.1.I
private abbrev flux := A.X.1.deg
private abbrev product := (MonObj.mul (X := A.X)).f.mat
local notation "J" => basis A
local notation "d" => flux A
local notation "m" => product A

private def tr (i : J) := ∑ z, m (z,i) z
private def pair (i j : J) := ∑ k, m (i,j) k * tr A k

private theorem degree (i j k : J) (h : m (i,j) k ≠ 0) :
    d i * d j = d k := (MonObj.mul (X := A.X)).f.preserves (i,j) k h

private theorem opposite (i j : J) (h : pair A i j ≠ 0) : d j = (d i)⁻¹ := by
  obtain ⟨k,_,hk⟩ := Finset.exists_ne_zero_of_sum_ne_zero h
  obtain ⟨a,b⟩ := mul_ne_zero_iff.mp hk
  obtain ⟨z,_,hz⟩ := Finset.exists_ne_zero_of_sum_ne_zero b
  have one : d k = 1 := mul_left_cancel ((degree A z k z hz).trans (mul_one _).symm)
  exact eq_inv_of_mul_eq_one_right ((degree A i j k a).trans one)

private theorem assoc (z i j : J) :
    ∑ k, m (z,i) k * m (k,j) z =
    (ω.phase (d z) (d i) (d j) : ℂ) * ∑ k, m (i,j) k * m (z,k) z := by
  have h := congrArg (fun f : (A.X ⊗ A.X) ⊗ A.X ⟶ A.X => f.f.mat ((z,i),j) z)
    (MonObj.mul_assoc A.X)
  erw [Center.comp_f,Center.comp_f,Center.associator_hom_f,assoc_before] at h
  change (∑ p : J × J, (m (z,i) p.1 * (if j = p.2 then (1:ℂ) else 0)) * m p z) =
    (ω.phase (d z) (d i) (d j) : ℂ) *
      ∑ p : J × J, ((if z = p.1 then (1:ℂ) else 0) * m (i,j) p.2) * m p z at h
  simpa [Fintype.sum_prod_type,ite_mul,mul_ite] using h

private theorem expand (i j : J) : pair A i j =
    ∑ z, ∑ k, (↑((ω.phase (d z) (d i) (d j))⁻¹) : ℂ) * (m (z,i) k * m (k,j) z) := by
  simp only [pair,tr,Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro z _
  rw [← Finset.mul_sum,assoc,← mul_assoc,← Units.val_mul,inv_mul_cancel,Units.val_one,one_mul]

omit [Fintype G] [DecidableEq G] in
private theorem factor (a g : G) :
    (ω.phase a g g⁻¹)⁻¹ =
      ω.theta g g g⁻¹ * (ω.phase (a*g) g⁻¹ g)⁻¹ := by
  have h := ω.cocycle a g g⁻¹ g
  rw [mul_inv_cancel,inv_mul_cancel,ω.normalized,ω.last_one,mul_one,mul_one] at h
  have e : ω.theta g g g⁻¹ = ω.phase g g⁻¹ g := by simp [theta,conjugate]
  rw [e,← h,mul_inv_rev]
  simp [mul_comm,mul_left_comm]

private theorem swap (i j : J) (e : d j = (d i)⁻¹) :
    pair A i j = (ω.theta (d i) (d i) (d j) : ℂ) * pair A j i := by
  rw [expand,expand]
  conv_rhs => rw [Finset.sum_comm,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro z _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k _
  by_cases h : m (z,i) k = 0
  · simp [h]
  rw [← degree A z i k h,e,factor,Units.val_mul,mul_assoc,mul_comm (m (z,i) k)]

private theorem commute_pair (i j : J) :
    pair A i j = ∑ k, act A.X (d j) i k * pair A j k := by
  have c (z : J) : m (i,j) z = ∑ k, act A.X (d j) i k * m (j,k) z := by
    have h := congrArg (fun f : A.X ⊗ A.X ⟶ A.X => f.f.mat (i,j) z)
      (IsCommMonObj.mul_comm A.X)
    change (∑ p : J × J, (A.X.2.β A.X.1).hom.mat (i,j) p * m p z) = m (i,j) z at h
    rw [← h,Fintype.sum_prod_type]
    simp [braid_entry,ite_mul]
  simp only [pair,c,Finset.mul_sum,Finset.sum_mul,mul_assoc]
  rw [Finset.sum_comm]

private theorem invariant (i j : J) :
    ∑ k, (turn A.X).mat i k * pair A k j = pair A i j := by
  by_cases e : d j = (d i)⁻¹
  · have h (k : J) : pair A k j = ∑ l, act A.X (d j) k l * pair A j l :=
      commute_pair A k j
    rw [swap A i j e]
    simp only [h,Finset.mul_sum,← mul_assoc]
    rw [Finset.sum_comm]
    simp only [← Finset.sum_mul]
    change (∑ l, (act A.X (d i) * act A.X (d j)) i l * pair A j l) = _
    simp [projective,e,act_one,Matrix.one_apply,ite_mul,mul_ite]
  · rw [not_ne_iff.mp (mt (opposite A i j) e)]
    apply Finset.sum_eq_zero
    intro k _
    by_contra h
    obtain ⟨a,b⟩ := mul_ne_zero_iff.mp h
    have shift : d i = d k := (turn A.X).preserves i k a
    exact e (by rw [shift,opposite A k j b])

private theorem unit (z : J) : ∑ i, (MonObj.one (X := A.X)).f.mat () i * m (z,i) z = 1 := by
  have h := congrArg (fun f : A.X ⊗ 𝟙_ (TwistedDouble ω) ⟶ A.X => f.f.mat (z,()) z)
    (MonObj.mul_one A.X)
  change (∑ p : J × J, ((if z = p.1 then (1:ℂ) else 0) *
    (MonObj.one (X := A.X)).f.mat () p.2) * m p z) =
    if z = z then (↑(1:ℂˣ) : ℂ) else 0 at h
  simpa [Fintype.sum_prod_type,ite_mul] using h

private theorem nonzero (h : ∀ i, tr A i = 0) : False := by
  have e : (Fintype.card J : ℂ) = 0 := by
    calc
      _ = ∑ _ : J, (1 : ℂ) := by simp
      _ = ∑ z, ∑ i, (MonObj.one (X := A.X)).f.mat () i * m (z,i) z :=
        Finset.sum_congr rfl fun z _ => (unit A z).symm
      _ = 0 := by
        rw [Finset.sum_comm]
        simp only [← Finset.mul_sum,show ∀ i, ∑ z, m (z,i) z = 0 from h,mul_zero,
          Finset.sum_const_zero]
  have ne : 𝟙 A.X ≠ 0 := fun q => A.unit_ne_zero (by
    rw [← Category.comp_id (MonObj.one (X := A.X)),q,Limits.comp_zero])
  exact (Nat.cast_ne_zero.mpr (positive ne).ne') e

theorem trivial : rotation A.X = 𝟙 A.X := by
  by_contra h
  let f := rotation A.X - 𝟙 A.X
  obtain ⟨s,hs⟩ := A.generates (show f ≠ 0 from sub_ne_zero.mpr h)
  let g := f ▷ A.X ≫ MonObj.mul (X := A.X)
  have hg : ∀ p : J × J, ∑ z, g.f.mat p z * tr A z = 0 := by
    rintro ⟨i,j⟩
    change (∑ z, (∑ p : J × J, (f.f.mat i p.1 * (if j = p.2 then (1:ℂ) else 0)) *
      m p z) * tr A z) = 0
    simp only [Fintype.sum_prod_type,mul_ite,mul_one,mul_zero,ite_mul,zero_mul,
      Finset.sum_ite_eq,Finset.mem_univ,ite_true,Finset.sum_mul,mul_assoc]
    rw [Finset.sum_comm]
    simp only [← Finset.mul_sum]
    change (∑ k, ((turn A.X).mat i k - (if i = k then (1:ℂ) else 0)) * pair A k j) = 0
    simp [sub_mul,Finset.sum_sub_distrib,invariant,ite_mul]
  have split : (s ≫ (β_ A.X A.X).hom) ≫ g = 𝟙 _ := by
    dsimp only [g]
    rw [Category.assoc,← braiding_naturality_right_assoc,IsCommMonObj.mul_comm,hs]
  apply nonzero A
  intro i
  let u := s ≫ (β_ A.X A.X).hom
  calc
    _ = ∑ z, (𝟙 A.X : A.X ⟶ A.X).f.mat i z * tr A z := by
      change _ = ∑ z, (if i = z then (1:ℂ) else 0) * tr A z
      simp [ite_mul]
    _ = ∑ z, (∑ p : J × J, u.f.mat i p * g.f.mat p z) * tr A z := by rw [← split]; rfl
    _ = 0 := by
      simp only [Finset.sum_mul,mul_assoc]
      rw [Finset.sum_comm]
      simp only [← Finset.mul_sum,hg,mul_zero,Finset.sum_const_zero]

end RegularTrace
end
end WeylLib.Cohomology.TwistedDouble
