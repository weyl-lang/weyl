import WeylLib.DoubleLiftChannels

/-! Transport of the full induced algebra under a group automorphism.
The basis is chosen compatibly across the two presentations. In particular
the correction phases retain their cocycle dependence. -/
namespace WeylLib.Topo.DoubleRep.BoundaryData.Channels
open CategoryTheory MonoidalCategory MonObj
open WeylLib.Ribbon.Loop
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B C : BoundaryData G} {n : ℕ}
  (P : B.Channels n) (Q : C.Channels n) (e : G ≃* G)

structure Matched : Prop where
  deg : ∀ i, Q.deg i = e (P.deg i)
  move : ∀ i t, Q.move i t = P.move i (e.symm t)
  factor : ∀ i t, Q.factor i t = P.factor i (e.symm t)
  same : ∀ i j, Q.g i = Q.g j ↔ P.g i = P.g j
  mul : ∀ i j, P.g i = P.g j → Q.mul i j = P.mul i j
  cocycle : ∀ i j, C.ω (Q.elt i) (Q.elt j) = B.ω (P.elt i) (P.elt j)

/-- Compute the phase as a pair of exponents before entering ℂ. The
denominator includes the transported subgroup element. -/
def exponents (P : B.Channels n) (u : G → G → ℕ) (i : Fin n) (t : G) :=
  let x := P.x i
  let y := (P.correction (P.elt i) (P.g i * t)).val
  (u x y, u y (source x y))

def phaseValue (z : ℂˣ) (w : ℕ × ℕ) : ℂ := ((z ^ w.1 / z ^ w.2 : ℂˣ) : ℂ)

omit [DecidableEq G] in
lemma factor_eq (P : B.Channels n) (z : ℂˣ) (u : G → G → ℕ)
    (hu : ∀ x y, B.ω x y = z ^ u x.val y.val) (i : Fin n) (t : G) :
    P.factor i t = phaseValue z (P.exponents u i t) := by
  rw [factor,phase,hu,hu]
  rfl

omit [DecidableEq G] in
theorem matched_of_exponents (z : ℂˣ) (u v : G → G → ℕ)
    (hu : ∀ x y, B.ω x y = z ^ u x.val y.val)
    (hv : ∀ x y, C.ω x y = z ^ v x.val y.val)
    (deg : ∀ i, Q.deg i = e (P.deg i))
    (move : ∀ i t, Q.move i t = P.move i (e.symm t))
    (factor : ∀ i t, Q.exponents v i t = P.exponents u i (e.symm t))
    (same : ∀ i j, Q.g i = Q.g j ↔ P.g i = P.g j)
    (mul : ∀ i j, P.g i = P.g j → Q.mul i j = P.mul i j)
    (cocycle : ∀ i j, v (Q.x i) (Q.x j) = u (P.x i) (P.x j)) :
    P.Matched Q e := by
  refine ⟨deg,move,?_,same,mul,?_⟩
  · intro i t
    rw [Q.factor_eq z v hv,P.factor_eq z u hu,factor]
  · intro i j
    rw [hv,hu]
    exact congrArg (fun m : ℕ => z ^ m) (cocycle i j)

def reindex : C.V ≃ₗ[ℂ] B.V := Q.basis.equiv P.basis (Equiv.refl _)

lemma reindex_apply (i : Fin n) : P.reindex Q (Q.vec i) = P.vec i := by
  rw [reindex,← Q.basis_eq,Module.Basis.equiv_apply]
  simp

variable {P Q e} (h : P.Matched Q e)

def Matched.iso (h : P.Matched Q e) :
    C.A.X ≅ (Relabel.functor e).obj B.A.X :=
  isoOfEquiv (P.reindex Q) (by
    apply maps_of_comp
    · intro a
      apply Q.ext
      intro i
      change P.reindex Q (C.A.X.data.grade a (Q.vec i)) =
        B.A.X.data.grade (e.symm a) (P.reindex Q (Q.vec i))
      simp only [P.reindex_apply,Q.grade,P.grade,h.deg,MulEquiv.eq_symm_apply]
      split <;> simp [P.reindex_apply]
    · intro t
      apply Q.ext
      intro i
      change P.reindex Q (C.A.X.data.act t (Q.vec i)) =
        B.A.X.data.act (e.symm t) (P.reindex Q (Q.vec i))
      rw [P.reindex_apply,Q.act,P.act,h.move,h.factor,map_smul,P.reindex_apply])

def Matched.transport (h : P.Matched Q e) :
    Mon.mk C.A.X ≅ (Relabel.functor e).mapMon.obj (Mon.mk B.A.X) := by
  apply algebraIso h.iso
  apply eq_of_lin
  apply Q.tensor_ext
  intro i j
  change P.reindex Q (lin μ[C.A.X] (Q.vec i ⊗ₜ[ℂ] Q.vec j)) =
    lin μ[B.A.X] (TensorProduct.map (P.reindex Q).toLinearMap (P.reindex Q).toLinearMap
      (Q.vec i ⊗ₜ[ℂ] Q.vec j))
  simp only [TensorProduct.map_tmul,LinearEquiv.coe_coe,P.reindex_apply,Q.product,
    h.same,h.cocycle]
  erw [P.product]
  split
  next eq => rw [map_smul,P.reindex_apply,h.mul i j eq]
  next => rw [map_zero]

end
end WeylLib.Topo.DoubleRep.BoundaryData.Channels
