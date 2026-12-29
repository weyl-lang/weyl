import WeylLib.DoubleLiftPartialTable
import WeylLib.DoubleLiftRelabel
import WeylLib.DoubleTraceCertificate

/-!
# Simple labels under partial Fourier exchange

Compute the character on the underlying vector space and use orthogonality
to identify the image on the labels of a certified trace table.
-/

namespace WeylLib.Topo.DoubleRep
open WeylLib.Ribbon.Loop
noncomputable section
variable {G : Type} [Group G] [Fintype G] [DecidableEq G]

open CategoryTheory MonoidalCategory ModularCategory DoubleModule

theorem FourierLift.character_transform (L : FourierLift G) (X : DoubleRep G) (b t : G) :
    character (L.functor.obj X) b t =
      ∑ a, ∑ u, L.P a b u * L.phase (source a u) t * character X a (u * L.proj t) := by
  have ops : (L.act X t).comp (L.grade X b) =
      ∑ a, ∑ u, (L.P a b u * L.phase (source a u) t) •
        (X.data.act (u * L.proj t)).comp (X.data.grade a) := by
    apply LinearMap.ext
    intro x
    have moved (a u : G) :
        X.data.grade (source a u) (X.data.act u (X.data.grade a x)) =
          X.data.act u (X.data.grade a x) := by
      rw [X.data.covariance a u _ (X.mem _), X.data.orthogonal a a x (X.mem _), ite_eq_left rfl]
    simp only [LinearMap.comp_apply,grade,LinearMap.sum_apply,LinearMap.smul_apply,map_sum,
      map_smul,L.act_apply (moved _ _),smul_smul,X.data.product _ _ _ (X.mem _)]
  change LinearMap.trace ℂ X.carrier ((L.act X t).comp (L.grade X b)) = _
  rw [ops]
  simp only [character,map_sum,map_smul,smul_eq_mul]

namespace TraceTable
variable {I : Type} [DecidableEq I] {D : TraceTable G I}

theorem Realization.image_of_character (R : D.Realization) (F : DoubleRep G ⥤ DoubleRep G)
    [F.IsEquivalence] (i j : I)
    (h : ∀ b t, character (F.obj (simpleObject (R.labels i))) b t = D.χ j b t) :
    Nonempty (F.obj (simpleObject (R.labels i)) ≅ simpleObject (R.labels j)) := by
  let X := simpleObject (R.labels i)
  have : Simple X := modular.simple _
  have : Simple (F.obj X) := simple_obj F X
  obtain ⟨k,⟨e⟩⟩ := (labelsExist G).some.cover (F.obj X)
  obtain ⟨l,rfl⟩ := R.labels.surjective k
  have eq (a t : G) : D.χ l a t = D.χ j a t := by
    exact (R.character_eq l a t).symm.trans ((character_iso e a t).trans (h a t))
  have same : l = j := by
    by_contra ne
    have ortho := R.orthogonal l j
    simp only [eq,R.orthogonal,ite_eq_right ne] at ortho
    exact (Nat.cast_ne_zero.mpr (Fintype.card_ne_zero (α := G))) ortho
  subst l
  exact ⟨e.symm⟩

theorem Realization.fourier_image (R : D.Realization) (L : FourierLift G) (i j : I)
    (h : ∀ b t, (∑ a, ∑ u, L.P a b u * L.phase (source a u) t *
      D.χ i a (u * L.proj t)) = D.χ j b t) :
    Nonempty (L.functor.obj (simpleObject (R.labels i)) ≅ simpleObject (R.labels j)) := by
  apply R.image_of_character L.functor
  intro b t
  rw [L.character_transform]
  simp only [R.character_eq,h]

theorem Realization.relabel_image (R : D.Realization) (e : G ≃* G) (i j : I)
    (h : ∀ b t, D.χ i (e.symm b) (e.symm t) = D.χ j b t) :
    Nonempty ((Relabel.functor e).obj (simpleObject (R.labels i)) ≅
      simpleObject (R.labels j)) := by
  apply R.image_of_character
  intro b t
  exact (R.character_eq i (e.symm b) (e.symm t)).trans (h b t)

end TraceTable

namespace PairingTable
open RibbonCheck BoundaryData
variable {m r : ℕ} (T : PairingTable G)

/-- Coefficients of the character transform, as monomials in the generator. -/
def weight (a b u t : G) : Value :=
  if T.proj a = T.proj b ∧ T.proj u = 1 then
    monomial T.n (T.e (T.left b) u⁻¹ + T.e (T.key (source a u)) (T.left t)) (1 / (T.size : ℚ))
  else []

/-- The transform of a character table row, on every pair. -/
def exchange (v : TraceInput G r) (l : Fin m ≃ G) (phi : Value) (i : Fin r) (b t : G) : Value :=
  let f := TraceInput.pairIndex l
  Scalar.dot phi (fun k => T.weight (f k).1 b (f k).2 t)
    (fun k => v.χ i (f k).1 ((f k).2 * T.proj t))

variable {T}

theorem Valid.weight_eval (h : T.Valid) (a b u t : G) :
    Scalar.eval (root T.n : ℂ) (T.weight a b u t) =
      h.pairing.P a b u * h.pairing.phase (source a u) t := by
  unfold weight Pairing.P Pairing.phase
  change _ = (if T.proj a = T.proj b ∧ T.proj u = 1 then _ else 0) * _
  split
  · rw [monomial_eval h.pos,h.size_eq,pow_add]
    push_cast
    change _ = ((root T.n ^ T.e (T.left b) u⁻¹ : ℂˣ) : ℂ) / T.size *
      ((root T.n ^ T.e (T.key (source a u)) (T.left t) : ℂˣ) : ℂ)
    push_cast
    ring
  · simp [Scalar.eval]

/-- The finite character transform identifies the image of every simple object. -/
theorem Valid.action_on_simples (h : T.Valid) {v : TraceInput G r} {l : Fin m ≃ G} {phi : Value}
    (rel : Scalar.eval (root T.n : ℂ) phi + (root T.n : ℂ) ^ phi.length = 0)
    (pos : 0 < phi.length) (valid : v.Valid l phi)
    (π : Fin r → Fin r) (ok : ∀ i b t, T.exchange v l phi i b t = v.χ (π i) b t)
    (R : (v.table (root T.n : ℂ)).Realization) (i : Fin r) :
    Nonempty (h.pairing.lift.functor.obj (TraceTable.simpleObject (R.labels i)) ≅
      TraceTable.simpleObject (R.labels (π i))) := by
  apply R.fourier_image
  intro b t
  change _ = Scalar.eval (root T.n : ℂ) (v.χ (π i) b t)
  rw [← ok]
  unfold exchange
  dsimp only
  rw [(Scalar.dot_eval _ rel pos _ _ (fun k => (valid.trace_eval rel pos _ _ _).1)).2]
  simp only [h.weight_eval]
  rw [← Fintype.sum_prod_type']
  apply Fintype.sum_equiv (TraceInput.pairIndex l).symm
  intro k
  simp only [Equiv.apply_symm_apply]
  rfl

end PairingTable
end
end WeylLib.Topo.DoubleRep
