import WeylLib.ChiralDimension
import WeylLib.ChiralDecompose
import WeylLib.ChiralRigid
import WeylLib.Topo

namespace WeylLib.Chiral.Symbols
open CategoryTheory CategoryTheory.Limits Module
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] (D : Symbols L)

def fpdim (X : Family L) : ℝ := ∑ i, (D.dim i).re * finrank ℂ (X i)

omit [DecidableEq L] in
theorem dim_iso {X Y : Family L} (e : X ≅ Y) : D.fpdim X = D.fpdim Y := by
  exact Finset.sum_congr rfl fun i _ => congrArg (fun n : ℕ => (D.dim i).re * n)
    (atGrade e i).finrank_eq

theorem dim_point (a : L) : D.fpdim (point a) = (D.dim a).re := by
  simp [fpdim,point,mul_ite]

theorem dim_sum {n : ℕ} (f : Fin n → Family L) : D.fpdim (⨁ f) = ∑ j, D.fpdim (f j) := by
  simp only [fpdim,sum_rank,Nat.cast_sum,Finset.mul_sum]
  rw [Finset.sum_comm]

omit [DecidableEq L] in
theorem pair_rank (X Y : Family L) (c : L) :
    finrank ℂ (D.pair X Y c) =
      ∑ i, ∑ j, if D.N i j c then finrank ℂ (X i) * finrank ℂ (Y j) else 0 := by
  change finrank ℂ (∀ p, D.Wire X Y c p) = _
  rw [finrank_pi_fintype]
  let m (p : L × L) := finrank ℂ (X p.1) * finrank ℂ (Y p.2)
  let s := Finset.univ.filter fun p : L × L => D.N p.1 p.2 c = true
  have eq : ∑ p : D.Routes c, m p.val = ∑ p ∈ s, m p :=
    (Finset.sum_subtype s (by simp [s]) m).symm
  simp only [Wire,finrank_tensorProduct]
  rw [eq,Finset.sum_filter,Fintype.sum_prod_type]

variable [Zero L] {D}

omit [DecidableEq L] in
theorem Positive.product (h : D.Positive) (a b : L) :
    (D.dim a).re * (D.dim b).re = ∑ c, if D.N a b c then (D.dim c).re else 0 := by
  apply Complex.ofReal_injective
  rw [Complex.ofReal_mul,(h.real _).2,(h.real _).2,h.mul,Complex.ofReal_sum]
  apply Finset.sum_congr rfl
  intro c _
  split
  · exact (h.real _).2.symm
  · simp

omit [DecidableEq L] in
theorem Positive.tensor (h : D.Positive) (X Y : Family L) :
    D.fpdim (D.pair X Y) = D.fpdim X * D.fpdim Y := by
  rw [fpdim,fpdim,fpdim,Finset.sum_mul]
  simp only [pair_rank,Nat.cast_sum,Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  rw [mul_mul_mul_comm (D.dim i).re _ (D.dim j).re _,h.product,Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro c _
  split <;> simp

@[instance_reducible] def fusion (h : D.Duality) (p : D.Positive) : WeylLib.Topo.FusionCategory (Family L) := by
  letI := D.monoidal h.toFusion
  letI := D.tensorAdditive h.toFusion
  letI := D.tensorLinear h.toFusion
  letI := h.rigid
  refine {
    homFinite := homFinite
    unitSimple := simple_one L
    rank := Fintype.card L
    representative := fun i => point ((Fintype.equivFin L).symm i)
    simple := fun i => (point_simple _).simple
    distinct := fun _ _ e => (Fintype.equivFin L).symm.injective (point_distinct _ _ e)
    decompose := ?_
    fpdim := D.fpdim
    dim_iso := D.dim_iso
    dim_unit := ?_
    dim_positive := ?_
    dim_sum := D.dim_sum
    dim_tensor := p.tensor }
  · intro X
    obtain ⟨n,f,hf⟩ := decomposition X
    exact ⟨n,fun i => Fintype.equivFin L (f i),by simpa using hf⟩
  · change D.fpdim (one L) = _
    simp only [fpdim,rank_one_grade]
    simp [mul_ite,p.unit]
  · intro i
    rw [dim_point]
    exact (p.real _).1

variable {B : Crossing L ℂ} (h : D.Coherent B)
  (s : D.BraidLaw B) (q : (D.paired B).BraidLaw (D.opposite B))

include s h in
theorem Coherent.duality : D.Duality where
  toFusion := s.toFusion
  dual := h.ribbon.dual
  snake i := ⟨(h.ribbon.snake i).1,(h.ribbon.snake i).2.1⟩

include q h in
theorem Coherent.pairedDuality : (D.paired B).Duality where
  toFusion := q.toFusion
  dual := by
    rintro ⟨a,b⟩ ⟨c,d⟩
    change (D.N a c 0 && D.N b d 0) = true ↔ _
    rw [Bool.and_eq_true,h.ribbon.dual,h.ribbon.dual,Prod.mk.injEq]
  snake := by
    rintro ⟨a,b⟩
    obtain ⟨fa,ga,_⟩ := h.ribbon.snake a
    obtain ⟨fb,gb,_⟩ := h.ribbon.snake b
    constructor
    · change (D.F a a a a 0 0 * D.G b b b b 0 0) * (D.cap a * D.cap b) = 1
      rw [mul_mul_mul_comm,fa,gb,one_mul]
    · change (D.G a a a a 0 0 * D.F b b b b 0 0) * (D.cap a * D.cap b) = 1
      rw [mul_mul_mul_comm,ga,fb,one_mul]

end
end WeylLib.Chiral.Symbols
