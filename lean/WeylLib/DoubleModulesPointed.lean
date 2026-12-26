import WeylLib.DoubleModulesBranching
import WeylLib.DoubleModulesStabilizer
import WeylLib.DoubleModulesScaled

/-!
# Pointed module categories with higher restriction multiplicities

Recover the actual simple modules when every proposed column has weight
`|G|` and is isolated by some row. The character of a bulk simple may
restrict to *several* copies of that column. The rank bound for nonzero
modules makes this enough to identify the columns.
-/
namespace WeylLib.Topo.DoubleRep.TraceTable.Realization
open CategoryTheory BranchingRows
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
  {r s : ℕ} {D : TraceTable G (Fin r)}

theorem columnWeight (R : D.Realization) (B : BoundaryData G) (M : B.Modules)
    (b : Fin r → ℕ) (obs : ∀ i, b i = B.A.toCondensableAlgebra.branch (R.labels i) M) :
    Module.finrank ℂ M.X.carrier = ∑ i, D.d i * b i := by
  have eq := B.A.toCondensableAlgebra.restriction inferInstance M
  rw [← Equiv.sum_comp R.labels] at eq
  have value : (Module.finrank ℂ M.X.carrier : ℝ) =
      ∑ i, (D.d i : ℝ) * (b i : ℝ) := by
    refine eq.trans (Finset.sum_congr rfl fun i _ => ?_)
    rw [obs, mul_comm]
    exact congrArg (· * _) (R.dim_eq i)
  have weight : Module.finrank ℂ M.X.carrier = ∑ i, D.d i * b i := by
    exact_mod_cast value
  exact weight

theorem pointedBranching (R : D.Realization) (B : BoundaryData G) (v : Fin r → ℕ)
    (hv : ∀ i, B.A.multiplicity (R.labels i) = v i)
    (a : Fin r → Fin s → ℕ) (f : Fin s → Fin r) (p : Fin s → ℕ)
    (gram : ∀ i j, scalar (a i) (a j) = scalar v (fun t => D.N t j i))
    (size : ℕ) (hs : Fintype.card G = size)
    (dims : ∀ j, scalar D.d (fun i => a i j) = size)
    (pos : ∀ j, 0 < p j)
    (anchor : ∀ j k, a (f j) k = if j = k then p j else 0) :
    Nonempty (B.Branching R a) := by
  apply R.viaRows B v hv a gram
  intro L b obs pair det
  apply scaled a b pair D.d size (hs ▸ Fintype.card_pos) _ _ f p pos anchor det
  · intro j
    exact (scalar_eq D.d (fun i => a i j)).symm.trans (dims j)
  · intro l
    have := L.simple l
    have weight := R.columnWeight B (L.obj l) (fun i => b i l) (fun i => obs i l)
    change Module.finrank ℂ (L.obj l).X.carrier = mix b D.d l at weight
    rw [← hs, ← weight]
    exact BoundaryData.Hecke.rank (L.obj l)


open BoundaryData.Hecke

def stabilizers (B : BoundaryData G) (q : ℕ) (f : G → G → ℕ)
    (u : ℂˣ) (period : ∀ i, u ^ (i % q) = u ^ i)
    (exp : ∀ a b : B.H, B.ω a b = u ^ f a.val b.val)
    (normal : ∀ g b : G, b ∈ B.H → g*b⁻¹*g⁻¹ ∈ B.H)
    (abelian : ∀ b c : G, b ∈ B.H → c ∈ B.H → b*c = c*b)
    (inv : ∀ g b c : G, b ∈ B.H → c ∈ B.H →
      (f (g*b⁻¹*g⁻¹) (g*c⁻¹*g⁻¹) + f c b) % q =
      (f (g*c⁻¹*g⁻¹) (g*b⁻¹*g⁻¹) + f b c) % q)
    (g : G) : Stabilizer B g where
  inv b := ⟨_, normal g b.val b.property⟩
  fix b := by simp [mul_assoc]
  ab b c := Subtype.ext (abelian _ _ b.property c.property)
  pair b c := by
    simp only [exp,← pow_add]
    rw [← period, inv g b.val c.val b.property c.property,period]

theorem normalBranching {k : ℕ} (R : D.Realization) (B : BoundaryData G) (v : Fin r → ℕ)
    (hv : ∀ i, B.A.multiplicity (R.labels i) = v i)
    (a : Fin r → Fin s → ℕ) (f : Fin k → Fin r) (c : Fin s → Fin k) (d : Fin r → Fin k → ℕ)
    (gram : ∀ i j, scalar (a i) (a j) = scalar v (fun t => D.N t j i))
    (unit : ∀ t j, a (f t) j = if t = c j then 1 else 0)
    (profile : ∀ i j, a i j = d i (c j))
    (size : ℕ) (hs : Fintype.card G = size)
    (dims : ∀ t, scalar D.d (fun i => d i t) = size)
    (st : ∀ g, Stabilizer B g) :
    Nonempty (B.Branching R a) := by
  apply R.viaRows B v hv a gram
  intro L b obs pair det
  apply uniqueWeighted a b pair f c d unit profile det D.d size (hs ▸ Fintype.card_pos)
  · intro t
    exact (scalar_eq D.d (fun i => d i t)).symm.trans (dims t)
  · intro l
    have := L.simple l
    have weight := R.columnWeight B (L.obj l) (fun i => b i l) (fun i => obs i l)
    change Module.finrank ℂ (L.obj l).X.carrier = mix b D.d l at weight
    rw [← hs,← weight]
    exact normal_bound (L.obj l) st

open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair

theorem grade_occurs (R : D.Realization) (B : BoundaryData G) (M : B.Modules)
    (i : Fin r) (a : G) (trace : D.χ i a 1 ≠ 0)
    (occurs : B.A.toCondensableAlgebra.branch (R.labels i) M ≠ 0) :
    ∃ v, M.X.data.grade a v ≠ 0 := by
  let X := simpleObject (R.labels i)
  have : Simple X := modular.simple _
  have nz : Nontrivial (X ⟶ M.X) := Module.nontrivial_of_finrank_pos (Nat.pos_of_ne_zero occurs)
  obtain ⟨f,hf⟩ := exists_ne (0 : X ⟶ M.X)
  obtain ⟨u,hu⟩ := FusionCategory.inner_inverse f
  obtain ⟨z,hz⟩ := endomorphism_simple_eq_smul_id ℂ (f ≫ u)
  rw [← Category.assoc,← hz,Linear.smul_comp,Category.id_comp] at hu
  have one : z = 1 := smul_left_injective ℂ hf (hu.trans (one_smul ℂ f).symm)
  rw [one,one_smul] at hz
  by_contra! h
  have zero : X.data.grade a = 0 := by
    ext x
    have e := congrArg (fun k : X ⟶ X => lin k (X.data.grade a x)) hz
    change X.data.grade a x = lin u (lin f (X.data.grade a x)) at e
    rw [f.property.1,h,map_zero] at e
    exact e
  apply trace
  rw [← R.character_eq]
  change LinearMap.trace ℂ X.carrier ((X.data.act 1).comp (X.data.grade a)) = 0
  rw [zero,LinearMap.comp_zero,map_zero]

theorem orbitBranching (R : D.Realization) (B : BoundaryData G) (v : Fin r → ℕ)
    (hv : ∀ i, B.A.multiplicity (R.labels i) = v i)
    (a : Fin r → Fin s → ℕ) (f : Fin s → Fin r) (p q : Fin s → ℕ) (o : Fin r)
    (n : Fin s → ℕ) (g : Fin s → G) (move : ∀ j, G → Fin (n j) → G)
    (gram : ∀ i j, scalar (a i) (a j) = scalar v (fun t => D.N t j i))
    (size : ℕ) (hs : Fintype.card G = size)
    (dims : ∀ j, scalar D.d (fun i => a i j) = n j * size)
    (nz : ∀ j, 0 < n j)
    (one : scalar (a o) (a o) = 1)
    (pos : ∀ j, 0 < p j)
    (anchor : ∀ j k, a (f j) k = (if j = k then p j else 0) + q j * a o k)
    (trace : ∀ j, n j ≠ 1 → D.χ (f j) (g j) 1 ≠ 0)
    (mem : ∀ j, n j ≠ 1 → ∀ t k, move j t k ∈ B.H)
    (apart : ∀ j, n j ≠ 1 → ∀ t i k,
      source (g j) t * move j t i * (move j t k)⁻¹ * (source (g j) t)⁻¹ ∈ B.H → i = k) :
    Nonempty (B.Branching R a) := by
  apply R.viaRows B v hv a gram
  intro L b obs pair det
  apply residual a b pair D.d (fun j => n j * size)
    (fun j => Nat.mul_pos (nz j) (hs ▸ Fintype.card_pos))
    (fun j => (scalar_eq D.d (fun i => a i j)).symm.trans (dims j)) f p q o
    ((scalar_eq _ _).symm.trans one) _ pos anchor det
  intro j l h
  have := L.simple l
  have weight := R.columnWeight B (L.obj l) (fun i => b i l) (fun i => obs i l)
  change Module.finrank ℂ (L.obj l).X.carrier = mix b D.d l at weight
  rw [← hs,← weight]
  by_cases e : n j = 1
  · rw [e,one_mul]
    exact rank (L.obj l)
  rw [obs] at h
  obtain ⟨x,hx⟩ := R.grade_occurs B (L.obj l) (f j) (g j) (trace j e) h
  exact orbit_rank (L.obj l) (g j) x hx (move j) (mem j e) (apart j e)

end
end WeylLib.Topo.DoubleRep.TraceTable.Realization
