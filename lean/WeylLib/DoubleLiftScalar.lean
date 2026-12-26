import WeylLib.DoubleLiftMatrix
import WeylLib.DoubleLiftRelabelBoundary

/-!
# Cyclotomic certificates of algebra transport

The forward and inverse matrices are supplied in the trace table's
coefficient field. Reinterpret every contraction in ℂ to construct the
algebra isomorphism in the original category.
-/
namespace WeylLib.Topo.DoubleRep.BoundaryData.Channels
open CategoryTheory Dihedral RibbonCheck
open WeylLib.Ribbon.Loop
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B C : BoundaryData G}
  {n q m : ℕ} [NeZero q] (P : B.Channels n) (Q : C.Channels n)
  (e : G ≃* DihedralGroup q) (l : Fin m ≃ G) (phi : Value) (step : ℕ)
  (M V : Fin n → Fin n → Value)

def contract {J : Type} (d : Fin m ≃ J) (A D : Fin n → J → Value) : Value :=
  let f := finProdFinEquiv.symm.trans ((Equiv.refl (Fin n)).prodCongr d)
  Scalar.dot phi (fun k => A (f k).1 (f k).2) (fun k => D (f k).1 (f k).2)

def scalarPhase (x t : DihedralGroup q) : Value :=
  List.replicate (step * (index x * left t).val) 0 ++ [1]

def project (i j : Fin n) (b : G) : Value :=
  contract phi l
    (fun a t => if P.move a t = j then weight step (e (P.deg a)) (e b) (e t) 1 else [])
    (fun a _ => M a i)

def translate (i j : Fin n) (t : G) : Value :=
  Scalar.dot phi
    (fun a => if P.move a (e.symm (proj (e t))) = j then
      scalarPhase step (e (P.deg a)) (e t) else [])
    (fun a => M a i)

def multiply (i j k : Fin n) : Value :=
  contract phi (Equiv.refl (Fin n))
    (fun a b => if P.hit ((fourier q).pull e) k a b then M a i else [])
    (fun _ b => M b j)

structure Verified : Prop where
  lengths : ∀ i j, (M i j).length = phi.length
  inverse : ∀ i j, Scalar.dot phi (V j) (fun a => M a i) =
    TraceInput.natVal phi (if i = j then 1 else 0)
  grade : ∀ i j b, P.project e l phi step M i j b =
    if Q.deg i = b then M j i else TraceInput.blank phi
  action : ∀ i j t, P.translate e phi step M i j t = M j (Q.move i t)
  product : ∀ i j k, P.multiply e phi M i j k =
    if Q.g i = Q.g j then M k (Q.mul i j) else TraceInput.blank phi

variable {P Q e l phi step M V} {z : ℂ}
  (root : Scalar.eval z phi + z ^ phi.length = 0) (pos : 0 < phi.length)
  (hz : z ^ step = Complex.exp (2 * Real.pi * Complex.I / q))

include root pos in
lemma eval_contract {J : Type} [Fintype J] (d : Fin m ≃ J) (A D : Fin n → J → Value)
    (h : ∀ i j, (D i j).length = phi.length) :
    Scalar.eval z (contract phi d A D) = ∑ a, ∑ b, Scalar.eval z (A a b) * Scalar.eval z (D a b) := by
  unfold contract
  dsimp only
  rw [(Scalar.dot_eval z root pos _ _ (fun _ => h _ _)).2, ← Fintype.sum_prod_type']
  exact (finProdFinEquiv.symm.trans ((Equiv.refl (Fin n)).prodCongr d)).sum_comp
    (fun p => Scalar.eval z (A p.1 p.2) * Scalar.eval z (D p.1 p.2))

include hz in
lemma eval_phase (a t : DihedralGroup q) :
    Scalar.eval z (scalarPhase step a t) = Dihedral.phase a t := by
  unfold scalarPhase Dihedral.phase
  simp only [Scalar.append,Scalar.zero,List.length_replicate,Scalar.eval,pow_mul,hz,
    Rat.cast_one,mul_zero,add_zero,zero_add,_root_.mul_one]
  rw [ZMod.stdAddChar_apply,ZMod.toCircle_apply,← Complex.exp_nat_mul]
  congr 1
  ring

variable (h : P.Verified Q e l phi step M V)
include root pos h

lemma Verified.isInverse (i j : Fin n) :
    ∑ a, Scalar.eval z (M a i) * Scalar.eval z (V j a) = if i = j then 1 else 0 := by
  have eq := (Scalar.dot_eval z root pos (V j) (fun a => M a i) (fun a => h.lengths a i)).2
  rw [h.inverse,TraceInput.evalNat] at eq
  simpa [mul_comm] using eq.symm

include hz in
lemma Verified.preservesGrade (i j : Fin n) (b : G) :
    (if Q.deg i = b then Scalar.eval z (M j i) else 0) =
      ∑ a, ∑ t, if P.move a t = j then
        Scalar.eval z (M a i) * ((fourier q).pull e).P (P.deg a) b t else 0 := by
  have eq := congrArg (Scalar.eval z) (h.grade i j b)
  unfold project at eq
  rw [eval_contract root pos _ _ _ (fun _ _ => h.lengths _ _)] at eq
  have one (a : DihedralGroup q) : Dihedral.phase a 1 = 1 := by
    have h := (fourier q).neutral a 1
    rw [map_one] at h
    exact h
  simpa only [apply_ite,TraceInput.blank,Scalar.zero,Scalar.eval,weight_eval hz,one,
    one_mul,ite_mul,zero_mul,mul_comm,FourierLift.pull,fourier] using eq.symm

include hz in
lemma Verified.preservesAction (i j : Fin n) (t : G) :
    Scalar.eval z (M j (Q.move i t)) =
      ∑ a, if P.move a (((fourier q).pull e).proj t) = j then
        Scalar.eval z (M a i) * ((fourier q).pull e).phase (P.deg a) t else 0 := by
  have eq := congrArg (Scalar.eval z) (h.action i j t)
  unfold translate at eq
  rw [(Scalar.dot_eval z root pos _ _ (fun a => h.lengths a i)).2] at eq
  simp only [apply_ite,Scalar.eval,eval_phase hz,zero_mul,mul_comm,
    FourierLift.pull,fourier,MonoidHom.comp_apply,MulEquiv.coe_toMonoidHom] at eq ⊢
  exact eq.symm

lemma Verified.preservesProduct (i j k : Fin n) :
    (if Q.g i = Q.g j then Scalar.eval z (M k (Q.mul i j)) else 0) =
      ∑ a, ∑ b, if P.hit ((fourier q).pull e) k a b then
        Scalar.eval z (M a i) * Scalar.eval z (M b j) else 0 := by
  have eq := congrArg (Scalar.eval z) (h.product i j k)
  unfold multiply at eq
  rw [eval_contract root pos _ _ _ (fun _ b => h.lengths b j)] at eq
  simpa only [apply_ite,TraceInput.blank,Scalar.zero,Scalar.eval,ite_mul,zero_mul] using eq.symm

include hz in
theorem Verified.transport (trivial : ∀ x y, B.ω x y = 1) (target : ∀ x y, C.ω x y = 1) :
    Nonempty (Mon.mk C.A.X ≅ ((fourier q).pull e).functor.mapMon.obj (Mon.mk B.A.X)) := by
  have t : P.Intertwines Q ((fourier q).pull e)
      (fun a i => Scalar.eval z (M a i)) (fun j a => Scalar.eval z (V j a)) :=
    ⟨trivial,target,h.isInverse root pos,h.preservesGrade root pos hz,
      h.preservesAction root pos hz,h.preservesProduct root pos⟩
  exact ⟨t.transport⟩

end
end WeylLib.Topo.DoubleRep.BoundaryData.Channels
