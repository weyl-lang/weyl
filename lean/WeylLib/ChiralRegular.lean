import WeylLib.ChiralPair
import WeylLib.ChiralDiagonal

/-!
The diagonal left regular representation. Its action is evaluation on paired
splitting lines. Off-diagonal multiplicity spaces are zero, including when
the two input fusions have different output channels.
-/
namespace WeylLib.Chiral.Symbols.Diag
open CategoryTheory
noncomputable section
variable {L : Type} [DecidableEq L]

abbrev carrier (L : Type) [DecidableEq L] : Family (L × L) :=
  fun p => FGModuleCat.of ℂ ({_u : Unit // p.1 = p.2} → ℂ)

def basis (p : L × L) : carrier L p := fun _ => 1

def pick (p : L × L) : carrier L p →ₗ[ℂ] ℂ :=
  if h : p.1 = p.2 then LinearMap.proj (⟨(),h⟩ : {_u : Unit // p.1 = p.2}) else 0

theorem rank (p : L × L) :
    Module.finrank ℂ (carrier L p) = if p.1 = p.2 then 1 else 0 := by
  change Module.finrank ℂ ({_u : Unit // p.1 = p.2} → ℂ) = _
  by_cases hp : p.1 = p.2 <;> simp [hp]

@[simp] theorem pick_basis (a : L) : pick (a,a) (basis (a,a)) = 1 := by simp [pick,basis]

theorem absent {i j : L} (ne : i ≠ j) (x : carrier L (i,j)) : x = 0 := by
  funext u
  exact (ne u.property).elim

theorem generate (p : L × L) (x : carrier L p) : pick p x • basis p = x := by
  funext u
  rcases u with ⟨⟨⟩,h⟩
  change pick p x * 1 = _
  simp [pick,h]

variable (D : Symbols L)

def regularMap (a i j k l : L) : carrier L (i,j) →ₗ[ℂ] carrier L (k,l) :=
  if D.N a i k = true ∧ D.N a j l = true then
    (pick (i,j)).smulRight (basis (k,l)) else 0

theorem regular_channel (a i k : L) (hn : D.N a i k = true) (x : carrier L (i,i)) :
    regularMap D a i i k k x = pick (i,i) x • basis (k,k) := by simp [regularMap,hn]

variable [Fintype L] [Zero L] {D} {B : Crossing L ℂ} (h : D.BraidLaw B)
include h

theorem regular_product (a b i j k l m n : L) (x : carrier L (i,j)) :
    regularMap D a k l m n (regularMap D b i j k l x) =
      ∑ e, D.coeff a b i j k l m n e • regularMap D e i j m n x := by
  by_cases hi : i = j
  · subst j
    by_cases hm : m = n
    · subst n
      have eq (e : L) : D.coeff a b i i k l m m e • regularMap D e i i m m x =
          (D.G a b i m e k * D.F a b i m e l) • (pick (i,i) x • basis (m,m)) := by
        cases hn : D.N e i m
        · have zero : D.F a b i m e l = 0 := by
            by_contra ne
            exact Bool.false_ne_true (hn.symm.trans (h.forward _ _ _ _ _ _ ne).2.1)
          simp [coeff,zero]
        · rw [regular_channel _ _ _ _ hn]; rfl
      simp_rw [eq,← Finset.sum_smul,h.inverses.gf]
      by_cases hk : k = l
      · subst l
        cases hb : D.N b i k <;> cases ha : D.N a k m <;>
          simp [regularMap,rightPath,ha,hb]
        erw [pick_basis]
        simp
      · rw [absent hk (regularMap D b i i k l x)]
        simp [rightPath,hk]
    · exact (absent hm _).trans (absent hm _).symm
  · simp [absent hi x]

def regular : D.LeftModule where
  V i j := carrier L (i,j)
  act := regularMap D
  support a i j k l absent := by
    rcases absent with ha|ha <;> simp [regularMap,ha]
  unit i j x := by
    simp [regularMap,(h.vacuum i i).mpr rfl,(h.vacuum j j).mpr rfl]
    exact generate _ _
  product := regular_product h

end
end WeylLib.Chiral.Symbols.Diag
