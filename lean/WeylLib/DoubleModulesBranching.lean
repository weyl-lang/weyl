import WeylLib.DoubleModulesGram
import WeylLib.DoubleModulesRows
import WeylLib.DoubleAlgebra
import WeylLib.DoubleTrace

namespace WeylLib.Topo.DoubleRep
open CategoryTheory MonoidalCategory BranchingRows TraceTable
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
  {r s k : ℕ} {D : TraceTable G (Fin r)}

/-- The output is a complete labelling of the actual simple internal modules
and a simultaneous identification of all bulk-to-boundary multiplicities. -/
structure BoundaryData.Branching (B : BoundaryData G) (R : D.Realization)
    (a : Fin r → Fin s → ℕ) where
  labels : Split.Labels B.Modules
  index : Fin s ≃ Fin labels.n
  count : ∀ i j, Module.finrank ℂ
    (simpleObject (R.labels i) ⟶ (labels.obj (index j)).X) = a i j

namespace TraceTable.Realization

def scalar {n : ℕ} (u v : Fin n → ℕ) := (List.ofFn (fun j => u j * v j)).sum

theorem scalar_eq {n : ℕ} (u v : Fin n → ℕ) : scalar u v = dot u v := by
  rw [scalar,dot,Fin.sum_ofFn]

/-- The Gram calculation is common to all ways of recovering the columns.
The recovery argument can also use the underlying simple modules. -/
theorem viaRows (R : D.Realization) (B : BoundaryData G) (v : Fin r → ℕ)
    (hv : ∀ i, B.A.multiplicity (R.labels i) = v i)
    (a : Fin r → Fin s → ℕ)
    (gram : ∀ i j, scalar (a i) (a j) = scalar v (fun t => D.N t j i))
    (recover : ∀ (L : Split.Labels B.Modules) (b : Fin r → Fin L.n → ℕ),
      (∀ i j, b i j = B.A.toCondensableAlgebra.branch (R.labels i) (L.obj j)) →
      (∀ i j, dot (b i) (b j) = dot (a i) (a j)) → (∀ l, ∃ i, b i l ≠ 0) →
      ∃ e : Fin s ≃ Fin L.n, ∀ i j, b i (e j) = a i j) :
    Nonempty (B.Branching R a) := by
  let A := B.A.toCondensableAlgebra
  obtain ⟨L⟩ := ModuleStructure.labels A
  let b (i : Fin r) (j : Fin L.n) := A.branch (R.labels i) (L.obj j)
  have det (j) : ∃ i, b i j ≠ 0 := by
    have := L.simple j
    obtain ⟨i,h⟩ := A.detected (L.obj j)
    obtain ⟨t,rfl⟩ := R.labels.surjective i
    exact ⟨t,h⟩
  have pair (i j) : dot (b i) (b j) = dot (a i) (a j) := by
    rw [← scalar_eq (a i),gram,scalar_eq]
    have e := A.gram L (R.labels i) (R.labels j)
    unfold dot b
    rw [e]
    change Module.finrank ℂ
      (simpleObject (R.labels i) ⟶ B.A.X ⊗ simpleObject (R.labels j)) = _
    rw [B.A.tensor_count,← Equiv.sum_comp R.labels]
    exact Finset.sum_congr rfl (fun t _ => congrArg₂ (· * ·) (hv t) (R.fusion_eq t j i))
  obtain ⟨e,he⟩ := recover L b (by intros; rfl) pair det
  exact ⟨⟨L,e,he⟩⟩

theorem branching (R : D.Realization) (B : BoundaryData G) (v : Fin r → ℕ)
    (hv : ∀ i, B.A.multiplicity (R.labels i) = v i)
    (a : Fin r → Fin s → ℕ) (f : Fin k → Fin r) (c : Fin s → Fin k) (d : Fin r → Fin k → ℕ)
    (gram : ∀ i j, scalar (a i) (a j) = scalar v (fun t => D.N t j i))
    (unit : ∀ t j, a (f t) j = if t = c j then 1 else 0)
    (profile : ∀ i j, a i j = d i (c j))
    (small : ∀ t, scalar (a (f t)) (a (f t)) < 4) :
    Nonempty (B.Branching R a) := by
  apply R.viaRows B v hv a gram
  intro L b _ pair det
  exact BranchingRows.unique a b pair f c d unit profile
    (fun t => by rw [← scalar_eq]; exact small t) det

end TraceTable.Realization
end
end WeylLib.Topo.DoubleRep
