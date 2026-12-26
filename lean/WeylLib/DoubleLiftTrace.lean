import WeylLib.DoubleLiftDihedral
import WeylLib.DoubleLiftRelabel
import WeylLib.DoubleTraceCertificate

/-!
# Simple labels under partial Fourier exchange

Transport the braided functor through a finite group presentation. Compute
the character on the underlying vector space and use orthogonality to
identify the image on the labels of a certified trace table.
-/

namespace WeylLib.Topo.DoubleRep
open WeylLib.Ribbon.Loop
noncomputable section
variable {G H : Type} [Group G] [Fintype G] [DecidableEq G]
  [Group H] [Fintype H] [DecidableEq H]

omit [Fintype G] [Fintype H] [DecidableEq G] [DecidableEq H] in
private lemma source_map (e : G ≃* H) (a t : G) : e (source a t) = source (e a) (e t) := by
  simp [source]

omit [DecidableEq G] [DecidableEq H] in
private lemma sum_iso (e : G ≃* H) (f : H → ℂ) : (∑ a, f (e a)) = ∑ a, f a :=
  e.toEquiv.sum_comp f

/-- Change the presentation of the group by an explicit multiplication table isomorphism. -/
def FourierLift.pull (L : FourierLift H) (e : G ≃* H) : FourierLift G where
  key a := e.symm (L.key (e a))
  proj := e.symm.toMonoidHom.comp (L.proj.comp e.toMonoidHom)
  phase a t := L.phase (e a) (e t)
  P a b u := L.P (e a) (e b) (e u)
  split := by intro a; apply e.injective; simp [L.split]
  stable := by intros; simp [source_map,L.stable]
  idem := by intros; simp [L.idem]
  unitKey := by simp [L.unitKey]
  unitPhase := by simp [L.unitPhase]
  neutral := by simp [L.neutral]
  sector := by
    intro a b u h
    obtain ⟨hu,hb⟩ := L.sector _ _ _ h
    simp [hu,hb]
  constant := by
    intro a c h b u
    apply L.constant
    simpa using congrArg e h
  total := by
    intro a u
    rw [sum_iso e (fun b => L.P (e a) b (e u)),L.total]
    simp
  orthogonal := by
    intro a b c u
    simp only [source_map,map_mul,map_inv]
    rw [sum_iso e (fun t => L.P (e a) (e b) t * L.P (source (e a) t) (e c) (t⁻¹ * e u)),L.orthogonal]
    simp
  product := by intros; simp [source_map,L.product]
  covariance := by intros; simp [source_map,L.covariance]
  vacuum := by
    intro b
    rw [sum_iso e (L.P (e 1) (e b)),map_one,L.vacuum]
    simp
  twiceGrade := by
    intro a b
    rw [sum_iso e (fun u => L.P (e a) (e b) u * L.phase (e a) u),L.twiceGrade]
    simp only [← e.injective.eq_iff]
    simp [source_map]
  twiceAct := by
    intro a t u
    rw [sum_iso e (fun c => L.P (e a) c (e u) * L.phase c (e t)),L.twiceAct]
    simp only [← e.injective.eq_iff]
    simp
  pentagon := by intros; simp [source_map,L.pentagon]
  tensorAct := by intros; simp [source_map,L.tensorAct]
  keyAct := by intros; apply e.injective; simp [source_map,L.keyAct]
  tensorGrade := by
    intro a b h u v
    simp only [map_mul,map_inv]
    rw [sum_iso e (fun c => L.P (e a) c (e u) * L.P (e b) (c⁻¹*e h) (e v)),L.tensorGrade]
    simp only [← e.injective.eq_iff]
    simp [source_map]
  crossing := by
    intro a b u
    rw [sum_iso e (fun c => L.P (e b) c (e u) * L.phase (e a) c),L.crossing]
    simp [MulEquiv.eq_symm_apply]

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

namespace Dihedral
open RibbonCheck
variable {q m r : ℕ} [NeZero q] (e : G ≃* DihedralGroup q)

/-- Coefficients of the character transform, written in powers of the
input generator z, where z^step is the standard q-th root. -/
def weight (step : ℕ) (a b u t : DihedralGroup q) : Value :=
  if proj a = proj b ∧ proj u = 1 then
    let s := -left b * index u + index (source a u) * left t
    List.replicate (step * s.val) 0 ++ [1 / (q : ℚ)]
  else []

theorem weight_eval {z : ℂ} {step : ℕ}
    (root : z ^ step = Complex.exp (2 * Real.pi * Complex.I / q))
    (a b u t : DihedralGroup q) :
    Scalar.eval z (weight step a b u t) = P a b u * phase (source a u) t := by
  unfold weight P phase
  split
  · rw [div_mul_eq_mul_div, ← AddChar.map_add_eq_mul, ZMod.stdAddChar_apply, ZMod.toCircle_apply]
    simp only [Scalar.append,Scalar.zero,List.length_replicate,Scalar.eval,pow_mul,root,
      Rat.cast_div,Rat.cast_one,Rat.cast_natCast,mul_zero,add_zero,zero_add]
    rw [← Complex.exp_nat_mul, ← mul_div_assoc, mul_one]
    congr 2
    ring
  · simp [Scalar.eval]

def exchange (v : TraceInput G r) (l : Fin m ≃ G) (phi : Value)
    (step : ℕ) (i : Fin r) (b t : G) : Value :=
  let f := TraceInput.pairIndex l
  Scalar.dot phi
    (fun k => weight step (e (f k).1) (e b) (e (f k).2) (e t))
    (fun k => v.χ i (f k).1 ((f k).2 * e.symm (proj (e t))))

theorem action_on_simples {v : TraceInput G r} {l : Fin m ≃ G} {phi : Value}
    {z : ℂ} {step : ℕ} (root : Scalar.eval z phi + z ^ phi.length = 0) (pos : 0 < phi.length)
    (h : v.Valid l phi) (hz : z ^ step = Complex.exp (2 * Real.pi * Complex.I / q))
    (π : Fin r → Fin r) (ok : ∀ i b t, exchange e v l phi step i b t = v.χ (π i) b t)
    (R : (v.table z).Realization) (i : Fin r) :
    Nonempty (((fourier q).pull e).functor.obj (TraceTable.simpleObject (R.labels i)) ≅
      TraceTable.simpleObject (R.labels (π i))) := by
  apply R.fourier_image
  intro b t
  change _ = Scalar.eval z (v.χ (π i) b t)
  rw [← ok]
  unfold exchange
  dsimp only
  rw [(Scalar.dot_eval z root pos _ _ (fun k => (h.trace_eval root pos _ _ _).1)).2]
  simp only [weight_eval hz]
  rw [← Fintype.sum_prod_type']
  apply Fintype.sum_equiv (TraceInput.pairIndex l).symm
  intro k
  simp only [Equiv.apply_symm_apply]
  simp only [FourierLift.pull,source_map,fourier,TraceInput.table,MonoidHom.comp_apply,
    MulEquiv.coe_toMonoidHom]

end Dihedral
end
end WeylLib.Topo.DoubleRep
