import WeylLib.DoubleLiftMatrix
import WeylLib.DoubleLiftRelabelBoundary
import WeylLib.DoubleLiftTrace

/-!
# Cyclotomic certificates of algebra transport

Reinterpret every contraction of the supplied matrices in ℂ to construct the
algebra isomorphism in the original category. An isomorphism of two boundary
algebras can need more roots of unity than the characters do, so the matrices
and both cocycles use a root of order n*s, where the pairing has order n.
-/
namespace WeylLib.Topo.DoubleRep.BoundaryData
open CategoryTheory RibbonCheck
open WeylLib.Ribbon.Loop
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B C : BoundaryData G}

/-- A value of a cocycle over a root of order n*d, as a power of a root of
order n*s. -/
lemma level (n d s : ℕ) (hn : n ≠ 0) (hd : d ≠ 0) (hs : s ≠ 0) {f : ℕ} (h : f * s % d = 0) :
    root (n*d) ^ f = root (n*s) ^ (f * s / d) := by
  have e := Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero h)
  rw [← root_mul (n*d) s (mul_ne_zero hn hd) hs,← root_mul (n*s) d (mul_ne_zero hn hs) hd,
    ← pow_mul,← pow_mul,e,Nat.mul_right_comm n d s,Nat.mul_comm s f]

lemma coarse (n s k : ℕ) (hn : n ≠ 0) (hs : s ≠ 0) :
    (root (n*s) : ℂ) ^ (s * k) = ((root n ^ k : ℂˣ) : ℂ) := by
  rw [← Units.val_pow_eq_pow_val,pow_mul,root_mul n s hn hs]

namespace Channels
variable {n m : ℕ} (P : B.Channels n) (Q : C.Channels n)
  (T : PairingTable G) (s : ℕ) (l : Fin m ≃ G) (phi : Value)
  (f c : G → G → ℕ) (M V : Fin n → Fin n → Value)

/-- Sum over channels and a second finite index. -/
def contract {J : Type} (d : Fin m ≃ J) (A D : Fin n → J → Value) : Value :=
  let f := finProdFinEquiv.symm.trans ((Equiv.refl (Fin n)).prodCongr d)
  Scalar.dot phi (fun k => A (f k).1 (f k).2) (fun k => D (f k).1 (f k).2)

/-- Exponent of the phase of a channel under translation. -/
def turn (n' : ℕ) (i : Fin n) (t : G) : ℕ :=
  let w := P.exponents f i t
  w.1 + (n' - 1) * w.2

def project (i j : Fin n) (b : G) : Value :=
  contract phi l
    (fun a t => if P.move a t = j ∧ T.proj (P.deg a) = T.proj b ∧ T.proj t = 1 then
      monomial (T.n*s) (s * T.e (T.left b) t⁻¹ + P.turn f (T.n*s) a t) (1 / (T.size : ℚ)) else [])
    (fun a _ => M a i)

def translate (i j : Fin n) (t : G) : Value :=
  Scalar.dot phi
    (fun a => if P.move a (T.proj t) = j then
      monomial (T.n*s) (s * T.e (T.key (P.deg a)) (T.left t) +
        P.turn f (T.n*s) a (T.proj t)) 1 else [])
    (fun a => M a i)

def multiply (i j k : Fin n) : Value :=
  contract phi (Equiv.refl (Fin n))
    (fun a b => if P.hit T.key k a b then
      let t := T.key (P.deg a)
      RibbonCheck.mul phi
        (monomial (T.n*s) (P.turn f (T.n*s) b t + f (P.x a) (P.x (P.move b t))) 1) (M a i) else [])
    (fun _ b => M b j)

/-- The finite equations of an algebra isomorphism onto the transformed boundary. -/
structure Verified : Prop where
  lengths : ∀ i j, (M i j).length = phi.length
  inverse : ∀ i j, Scalar.dot phi (V j) (fun a => M a i) =
    TraceInput.natVal phi (if i = j then 1 else 0)
  grade : ∀ i j b, P.project T s l phi f M i j b =
    if Q.deg i = b then M j i else TraceInput.blank phi
  action : ∀ i j t, P.translate T s phi f M i j t =
    RibbonCheck.mul phi (monomial (T.n*s) (Q.turn c (T.n*s) i t) 1) (M j (Q.move i t))
  product : ∀ i j k, P.multiply T s phi f M i j k =
    if Q.g i = Q.g j then
      RibbonCheck.mul phi (monomial (T.n*s) (c (Q.x i) (Q.x j)) 1) (M k (Q.mul i j))
    else TraceInput.blank phi

variable {P Q T s l phi f c M V} {z : ℂ}
  (rel : Scalar.eval z phi + z ^ phi.length = 0) (pos : 0 < phi.length)

include rel pos in
lemma eval_contract {J : Type} [Fintype J] (d : Fin m ≃ J) (A D : Fin n → J → Value)
    (h : ∀ i j, (D i j).length = phi.length) :
    Scalar.eval z (contract phi d A D) = ∑ a, ∑ b, Scalar.eval z (A a b) * Scalar.eval z (D a b) := by
  unfold contract
  dsimp only
  rw [(Scalar.dot_eval z rel pos _ _ (fun _ => h _ _)).2, ← Fintype.sum_prod_type']
  exact (finProdFinEquiv.symm.trans ((Equiv.refl (Fin n)).prodCongr d)).sum_comp
    (fun p => Scalar.eval z (A p.1 p.2) * Scalar.eval z (D p.1 p.2))

omit [DecidableEq G] in
lemma turn_eq {k : ℕ} (hk : k ≠ 0) (hf : ∀ x y : B.H, B.ω x y = root k ^ f x y)
    (i : Fin n) (t : G) : P.factor i t = (root k : ℂ) ^ P.turn f k i t := by
  rw [P.factor_eq (root k) f hf,phaseValue,turn,← Units.val_pow_eq_pow_val]
  congr 1
  have one : root k ^ ((k - 1) * (P.exponents f i t).2) * root k ^ (P.exponents f i t).2 = 1 := by
    rw [← pow_add,← Nat.succ_mul,Nat.succ_eq_add_one,Nat.sub_add_cancel (Nat.pos_of_ne_zero hk),
      ← power_root hk,Nat.mul_mod_right,pow_zero]
  rw [pow_add,div_eq_mul_inv,eq_inv_of_mul_eq_one_left one]

variable (t : T.Valid) (hs : s ≠ 0) (hf : ∀ x y : B.H, B.ω x y = root (T.n*s) ^ f x y)
  (hc : ∀ x y : C.H, C.ω x y = root (T.n*s) ^ c x y)
  (root_rel : Scalar.eval (root (T.n*s) : ℂ) phi + (root (T.n*s) : ℂ) ^ phi.length = 0)
  (h : P.Verified Q T s l phi f c M V)

local notation "ev" => Scalar.eval (root (T.n*s) : ℂ)

include pos root_rel h

lemma Verified.isInverse (i j : Fin n) :
    ∑ a, ev (M a i) * ev (V j a) = if i = j then 1 else 0 := by
  have eq := (Scalar.dot_eval _ root_rel pos (V j) (fun a => M a i) (fun a => h.lengths a i)).2
  rw [h.inverse,TraceInput.evalNat] at eq
  simpa [mul_comm] using eq.symm

include hs hf in
lemma Verified.preservesGrade (i j : Fin n) (b : G) :
    (if Q.deg i = b then ev (M j i) else 0) =
      ∑ a, ∑ u, if P.move a u = j then
        ev (M a i) * (t.pairing.P (P.deg a) b u * P.factor a u) else 0 := by
  have eq := congrArg ev (h.grade i j b)
  unfold project at eq
  rw [eval_contract root_rel pos _ _ _ (fun _ _ => h.lengths _ _)] at eq
  rw [show (if Q.deg i = b then ev (M j i) else 0) =
    ev (if Q.deg i = b then M j i else TraceInput.blank phi) by
      split <;> simp [TraceInput.blank,Scalar.zero,Scalar.eval],← eq]
  apply Finset.sum_congr rfl
  intro a _
  apply Finset.sum_congr rfl
  intro u _
  by_cases hm : P.move a u = j
  · by_cases hp : T.proj (P.deg a) = T.proj b ∧ T.proj u = 1
    · rw [ite_eq_left ⟨hm,hp⟩,ite_eq_left hm,monomial_eval (mul_ne_zero t.pos hs),turn_eq (mul_ne_zero t.pos hs) hf,
        t.pairing.P_of hp.1 hp.2,t.size_eq,pow_add,
        coarse _ _ _ t.pos hs]
      change _ = ev (M a i) * (((root T.n ^ T.e (T.left b) u⁻¹ : ℂˣ) : ℂ) / T.size * _)
      push_cast
      ring
    · rw [ite_eq_right fun e => hp e.2,ite_eq_left hm,Pairing.P]
      change _ = ev (M a i) * ((if T.proj (P.deg a) = T.proj b ∧ T.proj u = 1 then _ else 0) * _)
      rw [ite_eq_right hp]
      simp [Scalar.eval]
  · rw [ite_eq_right fun e => hm e.1,ite_eq_right hm]
    simp [Scalar.eval]

include hs hf hc in
lemma Verified.preservesAction (i j : Fin n) (u : G) :
    Q.factor i u * ev (M j (Q.move i u)) =
      ∑ a, if P.move a (t.pairing.proj u) = j then
        ev (M a i) * (t.pairing.phase (P.deg a) u * P.factor a (t.pairing.proj u)) else 0 := by
  have eq := congrArg ev (h.action i j u)
  unfold translate at eq
  rw [(Scalar.dot_eval _ root_rel pos _ _ (fun a => h.lengths a i)).2,
    (Scalar.product _ root_rel pos _ _ (h.lengths _ _)).2,monomial_eval (mul_ne_zero t.pos hs)] at eq
  rw [turn_eq (mul_ne_zero t.pos hs) hc]
  simp only [Rat.cast_one,one_mul] at eq
  rw [← eq]
  apply Finset.sum_congr rfl
  intro a _
  change ev (if P.move a (T.proj u) = j then _ else _) * _ =
    if P.move a (T.proj u) = j then _ else _
  split
  · rw [monomial_eval (mul_ne_zero t.pos hs),turn_eq (mul_ne_zero t.pos hs) hf,pow_add,coarse _ _ _ t.pos hs]
    change _ = ev (M a i) *
      (((root T.n ^ T.e (T.key (P.deg a)) (T.left u) : ℂˣ) : ℂ) * _ ^ P.turn f (T.n*s) a (T.proj u))
    push_cast
    ring
  · simp [Scalar.eval]

include hs hf hc in
lemma Verified.preservesProduct (i j k : Fin n) :
    (if Q.g i = Q.g j then (C.ω (Q.elt i) (Q.elt j) : ℂ) * ev (M k (Q.mul i j)) else 0) =
      ∑ a, ∑ b, if P.hit t.pairing.key k a b then
        ev (M a i) * ev (M b j) * P.scale t.pairing.key a b else 0 := by
  have eq := congrArg ev (h.product i j k)
  unfold multiply at eq
  rw [eval_contract root_rel pos _ _ _ (fun _ b => h.lengths b j)] at eq
  rw [show (if Q.g i = Q.g j then (C.ω (Q.elt i) (Q.elt j) : ℂ) * ev (M k (Q.mul i j)) else 0) =
    ev (if Q.g i = Q.g j then
      RibbonCheck.mul phi (monomial (T.n*s) (c (Q.x i) (Q.x j)) 1) (M k (Q.mul i j))
    else TraceInput.blank phi) by
      split
      · rw [(Scalar.product _ root_rel pos _ _ (h.lengths _ _)).2,monomial_eval (mul_ne_zero t.pos hs),hc]
        push_cast
        simp [elt]
      · simp [TraceInput.blank,Scalar.zero,Scalar.eval],← eq]
  apply Finset.sum_congr rfl
  intro a _
  apply Finset.sum_congr rfl
  intro b _
  change ev (if P.hit T.key k a b then _ else _) * _ = if P.hit T.key k a b then _ else _
  split
  · rw [(Scalar.product _ root_rel pos _ _ (h.lengths _ _)).2,monomial_eval (mul_ne_zero t.pos hs),scale]
    change _ = _ * (P.factor b (T.key (P.deg a)) *
      (B.ω (P.elt a) (P.elt (P.move b (T.key (P.deg a)))) : ℂ))
    rw [turn_eq (mul_ne_zero t.pos hs) hf,hf,pow_add]
    push_cast
    simp only [elt]
    ring
  · simp [Scalar.eval]

include hs hf hc in
/-- The algebra of the target boundary is the transform of the source algebra. -/
theorem Verified.transport :
    Nonempty (Mon.mk C.A.X ≅ t.pairing.lift.functor.mapMon.obj (Mon.mk B.A.X)) := by
  have w : P.Intertwines Q t.pairing.lift (fun a i => ev (M a i)) (fun j a => ev (V j a)) :=
    ⟨h.isInverse pos root_rel,h.preservesGrade pos t hs hf root_rel,
      h.preservesAction pos t hs hf hc root_rel,h.preservesProduct pos t hs hf hc root_rel⟩
  exact ⟨w.transport⟩

end Channels
end
end WeylLib.Topo.DoubleRep.BoundaryData
