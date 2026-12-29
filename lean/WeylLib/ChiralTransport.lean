import WeylLib.ChiralLift
import WeylLib.ChiralLagrangian

/-! Transport the diagonal monoid along a regrading whose tensorator
restricts to the trivial cochain on the diagonal. -/
namespace WeylLib.Chiral.Symbols.Relabel
open CategoryTheory MonoidalCategory Diag
noncomputable section
variable {L : Type} [Zero L] [Fintype L] [DecidableEq L]
    {D : Symbols L} {B : Crossing L ℂ} (T : (D.paired B).Relabel)

structure PreservesDiagonal : Prop where
  support : ∀ i, (T.e i).1 = (T.e i).2 ↔ i.1 = i.2
  trivial : ∀ a b c, T.J (a,a) (b,b) (c,c) = 1

def change : carrier L ⟶ T.functor.obj (carrier L) :=
  fun i => FGModuleCat.ofHom ((pick i).smulRight (basis (T.e i)))

omit [Fintype L] in
theorem change_basis (a : L) :
    app T.change (a,a) (basis (a,a)) = basis (T.e (a,a)) := by
  change pick (a,a) (basis (a,a)) • basis (T.e (a,a)) = _
  rw [pick_basis,one_smul]

variable {T} (h : T.PreservesDiagonal)

def PreservesDiagonal.iso : carrier L ≅ T.functor.obj (carrier L) := by
  apply isoOfSurjective T.change
  · intro i
    change Module.finrank ℂ (carrier L i) = Module.finrank ℂ (carrier L (T.e i))
    simp only [Diag.rank,h.support]
  · rintro ⟨a,b⟩ y
    by_cases ha : a = b
    · subst b
      exact ⟨pick (T.e (a,a)) y • basis (a,a),by
        rw [map_smul,change_basis]
        exact generate _ y⟩
    · have ne := mt (h.support (a,b)).mp ha
      exact ⟨0,(map_zero _).trans (absent ne y).symm⟩

variable (s : D.BraidLaw B) (q : (D.paired B).BraidLaw (D.opposite B))

private theorem product_basis (a b c : L × L)
    (ha : a.1 = a.2) (hb : b.1 = b.2) (hc : c.1 = c.2)
    (hn : (D.paired B).N a b c = true) :
    app (product s) c ((D.paired B).node (carrier L) (carrier L) a b c
      (basis a) (basis b)) = basis c := by
  rcases a with ⟨a,i⟩
  rcases b with ⟨b,j⟩
  rcases c with ⟨c,k⟩
  simp only at ha hb hc
  subst i j k
  exact product_diagonal s a b c (Bool.and_eq_true_iff.mp hn).1

include h in
theorem PreservesDiagonal.multiply :
    product s ≫ T.change =
      (D.paired B).tensor T.change T.change ≫ T.tensorator (carrier L) (carrier L) ≫
        T.functor.map (product s) := by
  apply product_ext
  rintro a b ⟨i,j⟩ hn
  by_cases eq : i = j
  · subst j
    rw [app_comp,app_comp,app_comp,tensor_node,change_basis,change_basis,T.tensorator_node,
      h.trivial,one_smul,T.app_map,product_diagonal s a b i (Bool.and_eq_true_iff.mp hn).1,
      change_basis]
    exact (product_basis s _ _ _ ((h.support _).mpr rfl) ((h.support _).mpr rfl)
      ((h.support _).mpr rfl) ((T.perm _ _ _).trans hn)).symm
  · have ne := mt (h.support (i,j)).mp eq
    exact (absent ne _).trans (absent ne _).symm

omit [Fintype L] in
theorem preserves_unit (T : (D.paired B).Relabel) :
    Diag.unitMap L ≫ T.change = T.unitMap ≫ T.functor.map (Diag.unitMap L) := by
  apply Symbols.ext
  intro i x
  by_cases hi : i = 0
  · subst i
    rw [app_comp,app_comp,T.app_map]
    change app T.change (0,0) (value 0 x • basis (0,0)) =
      value (T.e 0) (value 0 x • (fun _ => 1 : one (L × L) (T.e 0))) • basis (T.e 0)
    rw [map_smul,T.change_basis]
    have one : value (T.e 0) (fun _ => 1 : one (L × L) (T.e 0)) = 1 := by
      rw [T.vac]
      simp [value]
    rw [map_smul,one,smul_eq_mul,mul_one]
    rfl
  · simp [other_zero i hi x]

variable (coh : D.Coherent B) (pos : D.Positive) {σ : L → L → L → ℂ} (hs : D.Section σ)

/-- The target is the same actual algebra whose module category is certified. -/
def PreservesDiagonal.transport :
    letI := fusion (coh.pairedDuality q) (pos.paired B)
    letI := q.braided
    letI := T.braided q
    let A := lagrangian coh s q pos hs
    T.functor.mapMon.obj (Mon.mk A.X) ≅ Mon.mk A.X := by
  letI := fusion (coh.pairedDuality q) (pos.paired B)
  letI := q.braided
  letI := T.braided q
  let A := lagrangian coh s q pos hs
  exact (Mon.mkIso (M := Mon.mk A.X) (N := T.functor.mapMon.obj (Mon.mk A.X))
    h.iso (preserves_unit T) (h.multiply s)).symm

end
end WeylLib.Chiral.Symbols.Relabel
