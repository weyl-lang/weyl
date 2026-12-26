import WeylLib.TwistedLiftTransport
import Mathlib.Data.ZMod.Basic

/-! Check each scalar of an algebra isomorphism against the supplied phases. -/
namespace WeylLib.Cohomology.TwistedDouble.PointedData
open CategoryTheory MonoidalCategory Graded Topo RibbonCheck
noncomputable section
variable {G A I H K : Type} [Group G] [Group A] [Group H] [Group K]
  [Fintype G] [DecidableEq G] [Fintype A] [DecidableEq A]
  {n d : ℕ} {z y : ℂˣ} {phi : Value} {D : PointedData G I}
  (T : D.Index A) (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n)
  (R : D.Realization z (h.X ζ)) {B : SubgroupData I H} {C : SubgroupData I K}
  (b : B.Valid D n) (c : C.Valid D n)

/- The charge realization already proves associativity and commutativity.
Reuse it when equipping the label set with its fusion group. -/
structure Joint (I : Type) where
  id : I
  deriving DecidableEq

def jointEquiv : I ≃ Joint I := ⟨Joint.mk,Joint.id,fun _ => rfl,fun _ => rfl⟩

instance [Fintype I] : Fintype (Joint I) := Fintype.ofEquiv I jointEquiv

include h ζ in
theorem Valid.product_assoc (a b c : I) :
    D.product (D.product a b) c = D.product a (D.product b c) :=
  h.distinct_obj ζ _ _ ((h.fusion ζ _ _).some.symm ≪≫
    ((h.fusion ζ a b).some.symm ⊗ᵢ Iso.refl _) ≪≫ α_ _ _ _ ≪≫
    (Iso.refl _ ⊗ᵢ (h.fusion ζ b c).some) ≪≫ (h.fusion ζ _ _).some)

include h ζ in
theorem Valid.product_comm (a b : I) : D.product a b = D.product b a :=
  h.distinct_obj ζ _ _ ((h.fusion ζ a b).some.symm ≪≫ β_ _ _ ≪≫ (h.fusion ζ b a).some)

def Valid.labelGroup (h : D.Valid n phi) (ζ : IsPrimitiveRoot (z:ℂ) n)
    (one : I) (inv : I → I) (left : ∀ i, D.product one i = i)
    (cancel : ∀ i, D.product (inv i) i = one) : Group (Joint I) :=
  @Group.ofLeftAxioms _ ⟨fun a b => ⟨D.product a.id b.id⟩⟩
    ⟨fun i => ⟨inv i.id⟩⟩ ⟨⟨one⟩⟩
    (fun a b c => congrArg Joint.mk (h.product_assoc ζ a.id b.id c.id))
    (fun i => congrArg Joint.mk (left i.id)) (fun i => congrArg Joint.mk (cancel i.id))

namespace Tensorator

/-- The two associators differ by the coboundary of the tensorator. -/
def At (D : PointedData G I) (p : I → I) (j : I → I → ℕ) (n d : ℕ)
    (x : I) : Prop := ∀ a b,
  (j a b + j (D.product a b) x + d*D.phase (D.flux a) (D.flux b) (D.flux x)) % (n*d) =
  (d*D.phase (D.flux (p a)) (D.flux (p b)) (D.flux (p x)) +
    (j b x + j a (D.product b x))) % (n*d)

variable {p : I → I} {j : I → I → ℕ}

include h ζ in
private theorem step (hp : ∀ a b, p (D.product a b) = D.product (p a) (p b))
    {x y : I} (hx : At D p j n d x) (hy : At D p j n d y) : At D p j n d (D.product x y) := by
  intro a b
  have coc (r s t v : I) := (Nat.ModEq.mul_left' d
    (show _ ≡ _ [MOD n] from h.cocycle (D.flux r) (D.flux s) (D.flux t) (D.flux v)))
  have l := coc a b x y
  have r := coc (p a) (p b) (p x) (p y)
  rw [Nat.mul_comm d n,← ZMod.natCast_eq_natCast_iff] at l r
  have e := (ZMod.natCast_eq_natCast_iff' _ _ _).mpr (hx a b)
  have f := (ZMod.natCast_eq_natCast_iff' _ _ _).mpr (hy a (D.product b x))
  have g := (ZMod.natCast_eq_natCast_iff' _ _ _).mpr (hy b x)
  have k := (ZMod.natCast_eq_natCast_iff' _ _ _).mpr (hy (D.product a b) x)
  rw [← ZMod.natCast_eq_natCast_iff']
  simp only [h.flux_product,← hp,h.product_assoc ζ,Nat.mul_add,Nat.cast_add] at l r e f g k ⊢
  linear_combination (norm := abel) e + f + g - k - l + r

include h ζ in
/-- Proving the last leg on generators suffices. The words witnessing that
these elements generate are checked against the very same product table. -/
theorem generated {m : ℕ} (unit : I) (p : I → I) (j : I → I → ℕ) (d : ℕ)
    (g : Fin (m+1) → I) (word : I → List (Fin (m+1)))
    (cover : ∀ x, (word x).foldl (fun a i => D.product a (g i)) (g 0) = x)
    (inj : Function.Injective p)
    (hp : ∀ a b, p (D.product a b) = D.product (p a) (p b))
    (left : ∀ i, j unit i = 0)
    (right : ∀ i, j i unit = 0)
    (check : ∀ i, At D p j n d (g i))
    (square : ∀ a b, (j a b + d*D.χ a (D.flux b)) % (n*d) =
      (d*D.χ (p a) (D.flux (p b)) + j b a) % (n*d)) : D.Tensorator p j n d unit := by
  refine ⟨inj,hp,left,right,?_,square⟩
  have allWords (w : List (Fin (m+1))) (x : I) (hx : At D p j n d x) :
      At D p j n d (w.foldl (fun a i => D.product a (g i)) x) := by
    induction w generalizing x with
    | nil => exact hx
    | cons i w ih => exact ih _ (step h ζ hp hx (check i))
  intro a b c
  have hc := allWords (word c) (g 0) (check 0)
  rw [cover] at hc
  exact hc a b

end Tensorator

def Index.sector (T : D.Index A) (b : B.Valid D n) :
    Plane.Sector (T.plane h ζ R) (b.support h ζ) where
  label := MonoidHom.mk' (fun i => T.id.symm (B.label i)) (by
    intro i j
    apply T.id.injective
    simp only [← T.product,Equiv.apply_symm_apply,b.product])
  actual i := by
    change h.charge ζ (T.id (T.id.symm (B.label i))) = h.charge ζ (B.label i)
    rw [Equiv.apply_symm_apply]

variable [Finite I] [Fintype H] [DecidableEq H] [Fintype K] [DecidableEq K]
  {p : I → I} {j : I → I → ℕ} (w : D.Tensorator p j n d (T.id 1))
  (u : IsPrimitiveRoot (y:ℂ) (n*d)) (ext : y ^ d = z)

theorem Tensorator.transport (e : H ≃* K) (s : H → ℕ)
    (img : ∀ i, p (B.label i) = C.label (e i))
    (unit : s 1 = 0)
    (mult : ∀ i k, (j (B.label i) (B.label k) + d*B.m i k + s (i*k)) % (n*d) =
      (s i + s k + d*C.m (e i) (e k)) % (n*d)) :
    letI := (w.lift T h ζ R u ext).centralBraided
    Nonempty ((w.lift T h ζ R u ext).central.mapMon.obj (Mon.mk (b.support h ζ).bulk) ≅
      Mon.mk (c.support h ζ).bulk) := by
  refine (T.sector h ζ R b).transport (w.lift T h ζ R u ext) e (fun i => y ^ s i) ?_ ?_ ?_
  · intro i
    change h.charge ζ (T.id (w.perm T (T.id.symm (B.label i)))) = h.charge ζ (C.label (e i))
    rw [w.perm_eq,Equiv.apply_symm_apply,img]
  · rw [unit,pow_zero]
  · intro i k
    change y ^ j (T.id (T.id.symm (B.label i))) (T.id (T.id.symm (B.label k))) *
      z ^ B.m i k * y ^ s (i*k) = y ^ s i * y ^ s k * z ^ C.m (e i) (e k)
    simp only [Equiv.apply_symm_apply,← ext,← pow_mul,← pow_add]
    exact Valid.same u (mult _ _)

end
end WeylLib.Cohomology.TwistedDouble.PointedData
