import WeylLib.TwistedDoubleStabilizerCheck
import WeylLib.TwistedMatrix

/-! Matrix certificates for the stabilizer and its gauge action. -/
namespace WeylLib.Cohomology.TwistedDouble.MatrixData
open CategoryTheory MonoidalCategory Graded Twist Topo PointedData RibbonCheck
open WeylLib.Topo.DoubleRep.Scalar
noncomputable section

variable {G J : Type} [Group G] [Fintype G] [DecidableEq G]
  {m n : ℕ} {enum : Fin m ≃ G} {z : ℂˣ} {phi : Value}

/-- Data used to check a permutation of simples. No fusion ranks are needed
to identify the labels, spins and Hopf links or to test an intertwiner. -/
structure Spectrum (D : MatrixData G J) {ω : Twist G} (u : ℂ)
    (X : J → TwistedDouble ω) : Prop where
  simple : ∀ i, Simple (X i)
  complete : ∀ Y : TwistedDouble ω, Simple Y → ∃ i, Nonempty (Y ≅ X i)
  distinct : ∀ i j, (X i ≅ X j) → i = j
  dimension : ∀ i, FusionCategory.fpdim (X i) = D.dim i
  spin : ∀ i, rotation (X i) = eval u (D.T i) • 𝟙 _
  link : ∀ i j, trace (X i ⊗ X j) ((β_ (X j) (X i)).inv ≫ (β_ (X i) (X j)).inv) =
    eval u (D.S i j)

theorem Valid.spectrum [Fintype J] {D : MatrixData G J}
    (h : D.Valid enum n phi) (ζ : IsPrimitiveRoot (z : ℂ) n)
    (root : eval (z : ℂ) phi + (z : ℂ) ^ phi.length = 0) (pos : 0 < phi.length)
    (size : ∑ i, (D.dim i) ^ 2 = Fintype.card G ^ 2) :
    D.Spectrum z (h.X ζ root pos) where
  simple := h.simple ζ root pos
  complete := complete_of_dimension _ (h.simple ζ root pos) (h.distinct_obj ζ root pos) (by
    change ∑ i, (Fintype.card (Fin (D.dim i))) ^ 2 = _
    simpa using size)
  distinct := h.distinct_obj ζ root pos
  dimension i := congrArg Nat.cast (Fintype.card_fin (D.dim i))
  spin := h.spin_eq ζ root pos
  link := h.link_eq ζ root pos

def diagonal (D : MatrixData G J) : MonomialData.Diagonal G J where
  dim := D.dim
  flux := D.flux
  coeff i h k := D.act i h k k

theorem excluded {r : ℕ} {D : MatrixData G (Fin r)} (hD : D.Valid enum n phi)
    (ζ : IsPrimitiveRoot (z : ℂ) n)
    (root : eval (z : ℂ) phi + (z : ℂ) ^ phi.length = 0) (pos : 0 < phi.length)
    (complete : ∀ Y, Simple Y → ∃ i, Nonempty (Y ≅ hD.X ζ root pos i)) (p : Fin r → Fin r)
    (charges : ∀ i, (∀ k, D.flux i k = 1) → ∀ k, D.flux (p i) k = 1)
    (gens : List G) (word : G → List ℕ) (spells : ∀ g, MonomialData.spell gens (word g) = g)
    (reason : List G → MonomialData.Refusal G (Fin r))
    (bad : MonomialData.Tuples gens.length fun l =>
      (reason l).Holds D.diagonal p phi fun g => MonomialData.spell l (word g))
    (F : TwistedDouble (hD.twist ζ) ⥤ TwistedDouble (hD.twist ζ)) [F.IsEquivalence] [F.Braided]
    [F.Additive] [Functor.Linear ℂ F] : ¬ Symmetry.Acts (hD.X ζ root pos) F p :=
  MonomialData.Diagonal.excluded root pos D.diagonal (hD.X ζ root pos) (fun _ _ => Iff.rfl) (by
    intro i c h
    rw [(D.diagonal.trace_eval root pos i c h).2]
    apply Finset.sum_congr rfl
    intro k _
    change (if D.flux i k = c then eval (z : ℂ) (D.act i h k k) else 0) =
      if D.flux i k = c then TwistedDouble.act (hD.X ζ root pos i) h k k else 0
    erw [MatrixRep.act_eq]
    rfl) complete p charges gens word spells reason bad F

/-- Scale a vector entry by a root of unity. -/
def turn (phi : Value) (e : ℕ) (a : Value) := MatrixObjectData.timesRoot phi e a

variable (root : eval (z : ℂ) phi + (z : ℂ) ^ phi.length = 0) (pos : 0 < phi.length)

include root pos in
theorem turn_eval (e : ℕ) {a : Value} (ha : a.length = phi.length) :
    (turn phi e a).length = phi.length ∧
    eval (z : ℂ) (turn phi e a) = ((z ^ e : ℂˣ) : ℂ) * eval (z : ℂ) a := by
  unfold turn
  rw [Units.val_pow_eq_pow_val, ← power_eval]
  exact MatrixObjectData.timesRoot_eval _ root pos _ _ ha

structure GaugeLift (D : MatrixData G J) (n : ℕ) where
  e : G ≃* G
  eta : G → G → ℕ
  image : J → J
  mat : ∀ i, Fin (D.dim i) → Fin (D.dim (image i)) → Value

namespace GaugeLift
variable {D : MatrixData G J} (L : D.GaugeLift n)

abbrev Valid : Prop :=
  (∀ g, L.eta 1 g % n = 0) ∧
  (∀ g, L.eta g 1 % n = 0) ∧
  (∀ a b c, (L.eta a b + L.eta (a * b) c + D.phase a b c) % n =
    (D.phase (L.e a) (L.e b) (L.e c) + L.eta b c + L.eta a (b * c)) % n)

abbrev Acts (phi : Value) (i : J) : Prop :=
  (∀ a b, (L.mat i a b).length = phi.length) ∧
  (∀ a b, L.mat i a b ≠ MatrixObjectData.zeroVal phi →
    L.e (D.flux i a) = D.flux (L.image i) b) ∧
  (∀ g a b, turn phi (L.eta g (L.e.symm (D.flux (L.image i) b)))
    (dot phi (L.mat i a) (fun k => D.act (L.image i) (L.e g) k b)) =
    turn phi (L.eta (D.flux i a) g)
      (dot phi (D.act i g a) (fun k => L.mat i k b))) ∧
  ∃ a b, L.mat i a b = one phi

variable (hD : D.Valid enum n phi) (ζ : IsPrimitiveRoot (z : ℂ) n) (hL : L.Valid)

def gaugeAuto : GaugeAuto (hD.twist ζ) where
  e := L.e
  η a b := z ^ L.eta a b
  left g := by simpa using PointedData.Valid.same ζ ((hL.1 g).trans (Nat.zero_mod _).symm)
  right g := by simpa using PointedData.Valid.same ζ ((hL.2.1 g).trans (Nat.zero_mod _).symm)
  coboundary a b c := by
    simp only [MatrixData.Valid.twist, ← pow_add]
    exact PointedData.Valid.same ζ (hL.2.2 a b c)

theorem onSimples (i : J) (h : L.Acts phi i) :
    Nonempty ((L.gaugeAuto hD ζ hL).centerFunctor.obj (hD.X ζ root pos i) ≅
      hD.X ζ root pos (L.image i)) := by
  let A := L.gaugeAuto hD ζ hL
  let X := hD.X ζ root pos i
  let Y := hD.X ζ root pos (L.image i)
  let f : (A.centerObj X).1 ⟶ Y.1 := {
    mat := Matrix.of fun a b => eval (z : ℂ) (L.mat i a b)
    preserves := fun a b ne => h.2.1 a b fun u => ne (by
      change eval (z : ℂ) (L.mat i a b) = 0
      rw [u, MatrixObjectData.zeroVal_eval]) }
  have comm : ∀ g, f.mat * TwistedDouble.act Y g = TwistedDouble.act (A.centerObj X) g * f.mat := by
    intro t
    obtain ⟨g,rfl⟩ := L.e.surjective t
    ext (a : Fin (D.dim i)) (b : Fin (D.dim (L.image i)))
    let c := L.e.symm (D.flux (L.image i) b)
    have left := dot_eval (z : ℂ) root pos (L.mat i a) (fun k => D.act (L.image i) (L.e g) k b)
      (fun k => (hD.objects _).lengths _ _ _)
    have right := dot_eval (z : ℂ) root pos (D.act i g a) (fun k => L.mat i k b)
      (fun k => h.1 k b)
    have eq := congrArg (eval (z : ℂ)) (h.2.2.1 g a b)
    rw [(turn_eval root pos _ left.1).2, (turn_eval root pos _ right.1).2, left.2, right.2] at eq
    erw [Matrix.mul_apply, Matrix.mul_apply]
    apply mul_left_cancel₀ (Units.ne_zero (z ^ L.eta g c))
    refine Eq.trans ?_ (eq.trans ?_)
    · congr 1
    · rw [Finset.mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro k _
      erw [GaugeAuto.act_centerObj]
      change _ = _ * (((z ^ L.eta (D.flux i a) (L.e.symm (L.e g)) : ℂˣ) : ℂ) *
        TwistedDouble.act X (L.e.symm (L.e g)) a k *
        ((z ^ L.eta (L.e.symm (L.e g)) (D.flux i k) : ℂˣ) : ℂ)⁻¹ *
        eval (z : ℂ) (L.mat i k b))
      rw [L.e.symm_apply_apply]
      by_cases hzero : eval (z : ℂ) (L.mat i k b) = 0
      · simp [hzero]
      have hk : D.flux i k = c := (L.e.symm_apply_eq.mpr (h.2.1 k b fun u =>
        hzero (by rw [u, MatrixObjectData.zeroVal_eval])).symm).symm
      erw [MatrixRep.act_eq, hk]
      change _ = _ * (_ * eval (z : ℂ) (D.act i g a k) * _ * _)
      field_simp
  let u : A.centerFunctor.obj X ⟶ Y := ⟨f, (commute _ _ _).mpr comm⟩
  have nz : u ≠ 0 := by
    obtain ⟨a,b,eq⟩ := h.2.2.2
    intro hu
    have q : eval (z : ℂ) (L.mat i a b) = 0 := congrArg (fun v => v.f.mat a b) hu
    rw [eq,one_eval] at q
    exact one_ne_zero q
  have : Simple X := hD.simple ζ root pos _
  have : Simple Y := hD.simple ζ root pos _
  have := simple_obj A.centerFunctor X
  have := isIso_of_hom_simple nz
  exact ⟨asIso u⟩

end GaugeLift
end
end WeylLib.Cohomology.TwistedDouble.MatrixData
