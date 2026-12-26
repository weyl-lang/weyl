import WeylLib.TwistedMonomialFusion
import WeylLib.TwistedMonomialCheck

namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Twist Topo
open WeylLib.Topo.DoubleRep.Scalar RibbonCheck
noncomputable section
variable {G I : Type} [Group G] [Fintype G]

theorem EntrySystem.minimal {P : Type} (E : EntrySystem G P)
    {m : ℕ} (index : P ≃ Fin m) (good : P → Prop)
    (iff : ∀ p, good p ↔ E.Live p ∧ ∀ x, index p ≤ index (E.move p x)) :
    E.Representatives (fun i : {p // good p} => i.val) where
  valid i := ((iff _).mp i.property).1
  distinct i j x e := by
    have h := ((iff _).mp i.property).2 x
    have k := ((iff _).mp j.property).2 x⁻¹
    rw [e] at h
    rw [← e,E.mul,mul_inv_cancel,E.one,e] at k
    exact Subtype.ext (index.injective (le_antisymm h k))
  cover p live := by
    obtain ⟨x,_,hx⟩ := Finset.exists_min_image Finset.univ (fun x => index (E.move p x))
      Finset.univ_nonempty
    refine ⟨⟨E.move p x,(iff _).mpr ⟨E.move_live live x,fun y => ?_⟩⟩,x⁻¹,?_⟩
    · rw [E.mul]; exact hx _ (Finset.mem_univ _)
    · rw [E.mul,mul_inv_cancel,E.one]

namespace MonomialData
variable (D : MonomialData G I) (n : ℕ) (a b c : I)

abbrev Triple := (Fin (D.dim a) × Fin (D.dim b)) × Fin (D.dim c)
def index : D.Triple a b c ≃ Fin ((D.dim a * D.dim b) * D.dim c) :=
  (finProdFinEquiv.prodCongr (Equiv.refl _)).trans finProdFinEquiv

def moved (p : D.Triple a b c) (x : G) : D.Triple a b c :=
  ((D.step a p.1.1 x,D.step b p.1.2 x),D.step c p.2 x)

abbrev fixed (p : D.Triple a b c) (x : G) : Prop :=
  let g := D.flux a p.1.1
  let h := D.flux b p.1.2
  (D.χ c p.2 x + D.phase g x (conjugate h x)) % n =
    (D.phase g h x + D.phase x (conjugate g x) (conjugate h x) +
      D.χ a p.1.1 x + D.χ b p.1.2 x) % n

abbrev good (p : D.Triple a b c) : Prop :=
  D.flux a p.1.1 * D.flux b p.1.2 = D.flux c p.2 ∧
  (∀ x, D.moved a b c p x = p → D.fixed n a b c p x) ∧
  ∀ x, D.index a b c p ≤ D.index a b c (D.moved a b c p x)

variable [DecidableEq G]
def rank : ℕ := Fintype.card {p // D.good n a b c p}

namespace Valid
variable {D n} {z : ℂˣ} {phi : Value} (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n)

omit [Fintype G] [DecidableEq G] in
include ζ in
theorem power_iff (hn : 0 < n) (a b : ℕ) :
    a % n = b % n ↔ z^a = z^b := by
  refine ⟨PointedData.Valid.same ζ,fun he => ?_⟩
  apply ζ.pow_inj (Nat.mod_lt _ hn) (Nat.mod_lt _ hn)
  rw [← Units.val_pow_eq_pow_val,← Units.val_pow_eq_pow_val,
    PointedData.Valid.same ζ (show (a%n)%n = a%n from Nat.mod_mod _ _),
    PointedData.Valid.same ζ (show (b%n)%n = b%n from Nat.mod_mod _ _),he]

omit [Fintype G] [DecidableEq G] in
theorem fixed_iff (p : D.Triple a b c) (x : G) :
    D.fixed n a b c p x ↔
    ((h.action ζ a).entries (h.action ζ b) (h.action ζ c)).ratio p x = 1 := by
  have hn : 0 < n := Nat.zero_lt_of_lt (h.bounds c p.2 x).2
  unfold fixed
  dsimp only [Monomial.entries,Monomial.weight,action,gamma,twist]
  rw [power_iff ζ hn,div_eq_one]
  simp only [pow_add]
  rw [← div_eq_mul_inv,div_mul_eq_mul_div,div_mul_eq_mul_div,div_eq_mul_inv,eq_mul_inv_iff_mul_eq]
  simp only [mul_assoc]

theorem fusion :
    Module.finrank ℂ (h.X ζ a ⊗ h.X ζ b ⟶ h.X ζ c) = D.rank n a b c := by
  let E := (h.action ζ a).entries (h.action ζ b) (h.action ζ c)
  let inst : Fintype {p // D.good n a b c p} := inferInstance
  refine Monomial.fusion (h.action ζ a) (h.action ζ b) (h.action ζ c) (E.minimal (D.index a b c) (D.good n a b c) ?_)
  intro (p : D.Triple a b c)
  constructor
  · rintro ⟨hg,hf,hm⟩
    exact ⟨⟨hg, fun x e => (fixed_iff a b c h ζ p x).mp (hf x e)⟩,hm⟩
  · rintro ⟨⟨hg,hf⟩,hm⟩
    exact ⟨hg, fun x e => (fixed_iff a b c h ζ p x).mpr (hf x e),hm⟩

end Valid
end MonomialData
end
end WeylLib.Cohomology.TwistedDouble
