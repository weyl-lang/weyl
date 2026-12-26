import WeylLib.ChiralCondensation
import WeylLib.FreeHom
import WeylLib.ChiralMonodromy

namespace WeylLib.Chiral.Symbols.Diag
open CategoryTheory MonoidalCategory Module WeylLib.Topo
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] [Zero L] {D : Symbols L}
  {B : Crossing L ℂ} (h : D.Coherent B) (s : D.BraidLaw B)
  (q : (D.paired B).BraidLaw (D.opposite B)) (p : D.Positive)
  {σ : L → L → L → ℂ} (hs : D.Section σ)

def sector (x : L) :
    letI := fusion (h.pairedDuality q) (p.paired B)
    letI := q.braided
    (lagrangian h s q p hs).toCondensableAlgebra.Modules :=
  asModule s q (LeftModule.free h.recouple (point x))

def restrict_sector (x : L) :
    letI := fusion (h.pairedDuality q) (p.paired B)
    letI := q.braided
    (boundary h s q p hs).functor.obj (sector h s q p hs x) ≅ point x := by
  letI := fusion (h.pairedDuality q) (p.paired B)
  letI := q.braided
  exact CategoryTheory.Pi.isoMk (LeftModule.recover h.recouple (point x))

theorem branching (a b x : L) :
    letI := fusion (h.pairedDuality q) (p.paired B)
    letI := q.braided
    let A := (lagrangian h s q p hs).toCondensableAlgebra
    finrank ℂ (A.freeObj (point (a,b)) ⟶ sector h s q p hs x) =
      if D.N a b x then 1 else 0 := by
  let := fusion (h.pairedDuality q) (p.paired B)
  let := q.braided
  let A := (lagrangian h s q p hs).toCondensableAlgebra
  let M := sector h s q p hs x
  refine (A.freeHomLinear (point (a,b)) M).finrank_eq.trans ?_
  refine (from_point_rank (a,b) M.X).trans ?_
  rw [h.ribbon.rotate]
  exact LeftModule.branching h.recouple a b x

theorem multiplicity (i : L × L) :
    letI := fusion (h.pairedDuality q) (p.paired B)
    letI := q.braided
    finrank ℂ (point i ⟶ (lagrangian h s q p hs).X) =
      if i.1 = i.2 then 1 else 0 :=
  (from_point_rank i (carrier L)).trans (rank i)

/-- Hom dimensions for the internal free module and the tensor product
of boundary simples, in the same ordering as the input. -/
def Verified (k : L × L → ℕ) (branch rules : L → L → L → ℕ) :=
  letI := fusion (h.pairedDuality q) (p.paired B)
  letI := q.braided
  letI := fusion (h.duality s) p
  let A := (lagrangian h s q p hs).toCondensableAlgebra
  let E := boundary h s q p hs
  let M := sector h s q p hs
  (∀ i, finrank ℂ (point i ⟶ A.X) = k i) ∧
  (∀ x, Nonempty (E.functor.obj (M x) ≅ point x)) ∧
  (∀ a b x, finrank ℂ (A.freeObj (point (a,b)) ⟶ M x) = branch a b x) ∧
  (∀ a b x : L, finrank ℂ (point x ⟶ point a ⊗ point b) = rules a b x) ∧
  (letI := A.moduleMonoidal; Nonempty (Strong E))

theorem verified (k : L × L → ℕ) (branch rules : L → L → L → ℕ)
    (mult : ∀ i, k i = if i.1 = i.2 then 1 else 0)
    (hb : ∀ a b x, branch a b x = if D.N a b x then 1 else 0)
    (hf : ∀ a b x, rules a b x = if D.N a b x then 1 else 0) :
    Verified h s q p hs k branch rules := by
  refine ⟨fun i => (multiplicity h s q p hs i).trans (mult i).symm,
    fun x => ⟨restrict_sector h s q p hs x⟩,
    fun a b x => (branching h s q p hs a b x).trans (hb a b x).symm,?_,
    ⟨monoidal h s q p hs⟩⟩
  exact fun a b x => (from_point_rank x (D.pair (point a) (point b))).trans
    ((rank_path D a b x).trans (hf a b x).symm)

end
end WeylLib.Chiral.Symbols.Diag
