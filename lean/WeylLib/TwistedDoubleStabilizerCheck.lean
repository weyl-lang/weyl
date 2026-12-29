import WeylLib.TwistedDoubleStabilizer
import WeylLib.TwistedMonomialCheck

/-!
# Finite refutation of a permutation that fixes S, T and the pure charges

The stabilizer theorem reduces such a permutation to gauge automorphisms
`(e, η)`. Traces over a flux block change by `η c h / η h c`, which does not
depend on the simple object, so comparing two objects eliminates `η`. The
automorphism `e` is determined by the images of a generating tuple, and the
certificate gives one contradiction for every tuple of images.
-/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Twist Topo
noncomputable section
variable {G : Type} [Group G] {ω : Twist G} [DecidableEq G]

/-- Trace of the half-braiding with `h` over the vectors of flux `c`. -/
def blockTrace (X : TwistedDouble ω) (c h : G) : ℂ :=
  ∑ i, if X.1.deg i = c then act X h i i else 0

theorem blockTrace_iso {X Y : TwistedDouble ω} (e : X ≅ Y) (c h : G) :
    blockTrace X c h = blockTrace Y c h := by
  have inv : e.inv.f.mat * e.hom.f.mat = 1 := congrArg (fun f => f.f.mat) e.inv_hom_id
  have com := (commute _ _ _).mp e.hom.comm h
  have move (i : X.1.I) : act X h i i = ∑ j, (e.hom.f.mat * act Y h) i j * e.inv.f.mat j i := by
    have hom : e.hom.f.mat * e.inv.f.mat = 1 := congrArg (fun f => f.f.mat) e.hom_inv_id
    change _ = (e.hom.f.mat * act Y h * e.inv.f.mat) i i
    rw [com, Matrix.mul_assoc, hom, Matrix.mul_one]
  calc
    _ = ∑ i, ∑ j, ∑ k, if X.1.deg i = c then
        e.hom.f.mat i k * act Y h k j * e.inv.f.mat j i else 0 := by
      refine Finset.sum_congr rfl fun i _ => ?_
      by_cases d : X.1.deg i = c
      · simp only [ite_eq_left d]
        rw [move]
        simp only [Matrix.mul_apply, Finset.sum_mul]
      · simp only [ite_eq_right d, Finset.sum_const_zero]
    _ = ∑ k, ∑ j, ∑ i, if Y.1.deg k = c then
        e.inv.f.mat j i * e.hom.f.mat i k * act Y h k j else 0 := by
      rw [Finset.sum_comm]
      simp only [Finset.sum_comm (s := (Finset.univ : Finset X.1.I))]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ =>
        Finset.sum_congr rfl fun i _ => ?_
      by_cases z : e.hom.f.mat i k = 0
      · simp [z]
      · rw [e.hom.f.preserves i k z]
        congr 1
        ring
    _ = _ := by
      refine Finset.sum_congr rfl fun k _ => ?_
      by_cases d : Y.1.deg k = c
      · simp only [ite_eq_left d, ← Finset.sum_mul]
        have q (j : Y.1.I) : ∑ i, e.inv.f.mat j i * e.hom.f.mat i k =
            if j = k then 1 else 0 := (congrFun₂ inv j k).trans Matrix.one_apply
        simp [q]
      · simp only [ite_eq_right d, Finset.sum_const_zero]

theorem blockTrace_gauge (A : GaugeAuto ω) (X : TwistedDouble ω) (c h : G) :
    blockTrace (A.centerObj X) (A.e c) (A.e h) =
      (A.η c h : ℂ) * (A.η h c : ℂ)⁻¹ * blockTrace X c h := by
  unfold blockTrace
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  have q := GaugeAuto.act_centerObj A X (A.e h) i i
  rw [A.e.symm_apply_apply] at q
  change (if A.e (X.1.deg i) = A.e c then act (A.centerObj X) (A.e h) i i else 0) = _
  rw [q]
  by_cases d : X.1.deg i = c
  · rw [ite_eq_left (congrArg A.e d), ite_eq_left d, d]
    ring
  · rw [ite_eq_right (fun w => d (A.e.injective w)), ite_eq_right d, mul_zero]

omit [DecidableEq G] in
theorem flux_image {X Y : TwistedDouble ω} (A : GaugeAuto ω) (e : A.centerObj X ≅ Y) (k : X.1.I) :
    ∃ l, Y.1.deg l = A.e (X.1.deg k) := by
  have q : (∑ l, e.hom.f.mat k l * e.inv.f.mat l k) = 1 :=
    (congrArg (fun f => f.f.mat k k) e.hom_inv_id).trans (by classical exact Matrix.one_apply_eq k)
  obtain ⟨l,_,hl⟩ := Finset.exists_ne_zero_of_sum_ne_zero (ne_of_eq_of_ne q one_ne_zero)
  exact ⟨l, (e.hom.f.preserves k l (left_ne_zero_of_mul hl)).symm⟩

namespace MonomialData
variable {J : Type} (D : MonomialData G J)

/-- Product of the letters of a word in the given tuple. -/
def spell (l : List G) (w : List ℕ) : G := (w.map fun i => l.getD i 1).prod

omit [DecidableEq G] in
theorem spell_map (e : G →* G) (l : List G) (w : List ℕ) :
    e (spell l w) = spell (l.map e) w := by
  unfold spell
  rw [map_list_prod, List.map_map]
  congr 1
  refine List.map_congr_left fun i _ => ?_
  change e (l.getD i 1) = (l.map e).getD i 1
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map]
  cases l[i]? with
  | none => exact map_one e
  | some _ => rfl

/-- Quantification over tuples, one entry at a time. -/
def Tuples : ℕ → (List G → Prop) → Prop
  | 0, P => P []
  | m+1, P => ∀ g, Tuples m fun l => P (g :: l)

instance decideTuples [Fintype G] : ∀ (m : ℕ) (P : List G → Prop) [DecidablePred P], Decidable (Tuples m P)
  | 0, P, _ => inferInstanceAs (Decidable (P []))
  | m+1, P, _ =>
    have (g : G) : Decidable (Tuples m fun l => P (g :: l)) := decideTuples m _
    inferInstanceAs (Decidable (∀ g, Tuples m fun l => P (g :: l)))

omit [Group G] [DecidableEq G] in
theorem Tuples.apply : ∀ {m : ℕ} {P : List G → Prop}, Tuples m P → ∀ l, l.length = m → P l
  | 0, _, h, [], _ => h
  | _+1, _, h, g :: l, e => (h g).apply l (Nat.succ.inj e)

open WeylLib.Topo.DoubleRep.Scalar RibbonCheck PointedData

/-- Diagonal entries suffice, even when the action mixes a whole flux block. -/
structure Diagonal (G J : Type) where
  dim : J → ℕ
  flux : ∀ i, Fin (dim i) → G
  coeff : ∀ i, G → Fin (dim i) → Value

variable (B : Diagonal G J)

def Diagonal.traceVal (phi : Value) (i : J) (c h : G) : Value :=
  dot phi (fun k : Fin (B.dim i) => if B.flux i k = c then B.coeff i h k else [])
    (fun _ => one phi)

inductive Refusal (G J : Type) where
  | product (x y : G)
  | collision (x y : G)
  | flux (i : J) (c : G)
  | phase (i j : J) (c h : G) (inverse : Value)

/-- Multiplying by a supplied inverse certifies inequality even if the
polynomial used for reduction has not been shown minimal. -/
def Refusal.Holds (p : J → J) (phi : Value) (f : G → G) : Refusal G J → Prop
  | product x y => f (x*y) ≠ f x * f y
  | collision x y => x ≠ y ∧ f x = f y
  | flux i c => (∃ k, B.flux i k = c) ∧ ∀ l, B.flux (p i) l ≠ f c
  | phase i j c h u =>
    let t := B.traceVal phi
    mul phi u (mul phi (t i c h) (t (p j) (f c) (f h))) =
      RibbonCheck.add (mul phi u (mul phi (t j c h) (t (p i) (f c) (f h)))) (one phi)

instance (p : J → J) (phi : Value) (f : G → G) : DecidablePred (Refusal.Holds B p phi f)
  | .product _ _ => inferInstanceAs (Decidable (_ ≠ _))
  | .collision _ _ => inferInstanceAs (Decidable (_ ∧ _))
  | .flux _ _ => inferInstanceAs (Decidable (_ ∧ _))
  | .phase _ _ _ _ _ => inferInstanceAs (Decidable (_ = _))

variable {phi : Value} {z : ℂ}
  (root : eval z phi + z ^ phi.length = 0) (pos : 0 < phi.length)

include root pos in
omit [Group G] in
theorem Diagonal.trace_eval (i : J) (c h : G) :
    (B.traceVal phi i c h).length = phi.length ∧
    eval z (B.traceVal phi i c h) =
      ∑ k, if B.flux i k = c then eval z (B.coeff i h k) else 0 := by
  unfold traceVal
  have t := dot_eval z root pos
    (fun k : Fin (B.dim i) => if B.flux i k = c then B.coeff i h k else [])
    (fun _ => one phi) (fun _ => by simp [one]; omega)
  exact ⟨t.1, t.2.trans (Finset.sum_congr rfl fun k _ => by
    split <;> simp [one_eval, eval])⟩

include root pos in
theorem Refusal.not_gauge (X : J → TwistedDouble ω)
    (support : ∀ i c, (∃ k, B.flux i k = c) ↔ ∃ k, (X i).1.deg k = c)
    (trace : ∀ i c h, eval z (B.traceVal phi i c h) = blockTrace (X i) c h)
    {p : J → J} (A : GaugeAuto ω)
    (iso : ∀ i, Nonempty (A.centerObj (X i) ≅ X (p i))) (r : Refusal G J) :
    ¬ r.Holds B p phi A.e := by
  cases r with
  | product x y => exact fun h => h (map_mul A.e x y)
  | collision x y => exact fun h => h.1 (A.e.injective h.2)
  | flux i c =>
    rintro ⟨some,none⟩
    obtain ⟨k,rfl⟩ := (support i c).mp some
    obtain ⟨l,hl⟩ := (support (p i) _).mpr (flux_image A (iso i).some k)
    exact none l hl
  | phase i j c h u =>
    intro bad
    unfold Holds at bad
    dsimp only at bad
    have a := (blockTrace_iso (iso i).some (A.e c) (A.e h)).symm.trans
      (blockTrace_gauge A (X i) c h)
    have b := (blockTrace_iso (iso j).some (A.e c) (A.e h)).symm.trans
      (blockTrace_gauge A (X j) c h)
    have term (i j : J) := WeylLib.Topo.DoubleRep.Scalar.product z root pos
      (B.traceVal phi i c h) _ (B.trace_eval root pos (p j) (A.e c) (A.e h)).1
    have outer (i j : J) := WeylLib.Topo.DoubleRep.Scalar.product z root pos u _ (term i j).1
    have e := congrArg (eval z) bad
    rw [sum z ((outer j i).1.trans (by simp [one]; omega)), one_eval,
      (outer i j).2, (outer j i).2, (term i j).2, (term j i).2,
      trace, trace, trace, trace, a, b] at e
    have impossible : (0 : ℂ) = 1 := by linear_combination e
    exact zero_ne_one impossible

variable [Fintype G]

include root pos in
theorem Diagonal.excluded {r : ℕ} (T : Diagonal G (Fin r)) (X : Fin r → TwistedDouble ω)
    (support : ∀ i c, (∃ k, T.flux i k = c) ↔ ∃ k, (X i).1.deg k = c)
    (trace : ∀ i c h, eval z (T.traceVal phi i c h) = blockTrace (X i) c h)
    (complete : ∀ Y, Simple Y → ∃ i, Nonempty (Y ≅ X i)) (p : Fin r → Fin r)
    (charges : ∀ i, (∀ k, T.flux i k = 1) → ∀ k, T.flux (p i) k = 1)
    (gens : List G) (word : G → List ℕ) (spells : ∀ g, spell gens (word g) = g)
    (reason : List G → Refusal G (Fin r))
    (bad : Tuples gens.length fun l => (reason l).Holds T p phi fun g => spell l (word g))
    (F : TwistedDouble ω ⥤ TwistedDouble ω) [F.IsEquivalence] [F.Braided]
    [F.Additive] [Functor.Linear ℂ F] : ¬ Symmetry.Acts X F p := by
  intro a
  have pure (i) : (∀ k, T.flux i k = 1) ↔ Stabilizer.Charge (X i) := by
    constructor
    · intro e k
      obtain ⟨l,hl⟩ := (support i _).mpr ⟨k,rfl⟩
      exact hl.symm.trans (e l)
    · intro e k
      obtain ⟨l,hl⟩ := (support i _).mp ⟨k,rfl⟩
      exact hl.symm.trans (e l)
  obtain ⟨A,e,_⟩ := Stabilizer.gauge_of_labels F X complete p a
    (fun i hi => (pure _).mp (charges i ((pure i).mpr hi)))
  have b := bad.apply (gens.map A.e) (List.length_map _)
  have f : (fun g => spell (gens.map A.e) (word g)) = A.e := by
    funext g
    exact (spell_map A.e.toMonoidHom gens (word g)).symm.trans (congrArg A.e (spells g))
  rw [f] at b
  exact Refusal.not_gauge T root pos X support trace A (fun i => ⟨e.app _ ≪≫ (a i).some⟩) _ b

def diagonal : Diagonal G J where
  dim := D.dim
  flux := D.flux
  coeff i h k := if D.step i k h = k then power (D.χ i k h) else []

theorem excluded {r n : ℕ} {D : MonomialData G (Fin r)} (hD : D.Valid n phi)
    {u : ℂˣ} (ζ : IsPrimitiveRoot (u : ℂ) n)
    (rel : eval (u : ℂ) phi + (u : ℂ) ^ phi.length = 0) (hp : 0 < phi.length)
    (complete : ∀ Y, Simple Y → ∃ i, Nonempty (Y ≅ hD.X ζ i)) (p : Fin r → Fin r)
    (charges : ∀ i, (∀ k, D.flux i k = 1) → ∀ k, D.flux (p i) k = 1)
    (gens : List G) (word : G → List ℕ) (spells : ∀ g, MonomialData.spell gens (word g) = g)
    (reason : List G → MonomialData.Refusal G (Fin r))
    (bad : MonomialData.Tuples gens.length fun l =>
      (reason l).Holds D.diagonal p phi fun g => MonomialData.spell l (word g))
    (F : TwistedDouble (hD.twist ζ) ⥤ TwistedDouble (hD.twist ζ)) [F.IsEquivalence] [F.Braided]
    [F.Additive] [Functor.Linear ℂ F] : ¬ Symmetry.Acts (hD.X ζ) F p :=
  Diagonal.excluded rel hp D.diagonal (hD.X ζ) (fun _ _ => Iff.rfl) (by
    intro i c h
    rw [(D.diagonal.trace_eval rel hp i c h).2]
    apply Finset.sum_congr rfl
    intro (k : Fin (D.dim i)) _
    change (if D.flux i k = c then eval (u : ℂ) (if D.step i k h = k then
      power (D.χ i k h) else []) else 0) = if D.flux i k = c then act (hD.X ζ i) h k k else 0
    erw [Monomial.act_eq]
    change _ = if D.flux i k = c then (if D.step i k h = k then
      ((u ^ D.χ i k h : ℂˣ) : ℂ) else 0) else 0
    split_ifs <;> simp [power_eval, eval, Units.val_pow_eq_pow_val]) complete p charges gens word spells reason bad F

end MonomialData
end
end WeylLib.Cohomology.TwistedDouble
