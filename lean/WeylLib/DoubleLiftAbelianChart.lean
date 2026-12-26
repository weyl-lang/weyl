import WeylLib.DoubleLiftAbelianCoherence
import WeylLib.DoubleAlgebraCertificate
import WeylLib.DoubleLiftTrace

/-! Finite phase data for the joint eigenspaces. Character values, dimensions and
the lifted permutation all refer to the same trace-table realization. -/
namespace WeylLib.Topo.DoubleRep
open CategoryTheory RibbonCheck BoundaryData TraceTable
open WeylLib.Ribbon.Loop
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {n r m : ℕ}

/-- Evaluate an exact exponent at the primitive root of the indicated order. -/
def ray (n k : ℕ) : ℂ := ↑(root n ^ k)

lemma ray_ne (n k : ℕ) : ray n k ≠ 0 := Units.ne_zero _

lemma ray_zero (n : ℕ) : ray n 0 = 1 := by simp [ray]

lemma ray_mul (n k l : ℕ) : ray n k * ray n l = ray n (k+l) := by
  simp only [ray,pow_add,Units.val_mul]

lemma ray_eq (hn : n ≠ 0) {k l : ℕ} (h : k % n = l % n) : ray n k = ray n l := by
  unfold ray
  rw [← power_root hn k,h,power_root hn l]

lemma ray_scale (hn : n ≠ 0) {d : ℕ} (hd : d ≠ 0) (k : ℕ) :
    ray n k = ray (n*d) (d*k) := by
  unfold ray
  rw [pow_mul,root_mul n d hn hd]

structure AbelianChart (G : Type) [Group G] [DecidableEq G] (r n : ℕ) where
  pos : n ≠ 0
  comm : ∀ a b : G, a*b = b*a
  flux : Fin r → G
  log : Fin r → G → ℕ
  prod : Fin r → Fin r → Fin r
  unit : Fin r
  bounded : ∀ i t, log i t < n
  trivial : ∀ i, log i 1 = 0
  character : ∀ i t u, log i (t*u) = (log i t + log i u) % n
  vacuum : flux unit = 1 ∧ ∀ t, log unit t = 0
  degree : ∀ i j, flux (prod i j) = flux i * flux j
  tensor : ∀ i j t, log (prod i j) t = (log i t + log j t) % n
  separate : ∀ i j, flux i = flux j → (∀ t, log i t = log j t) → i = j

namespace AbelianChart

variable (C : AbelianChart G r n) (v : TraceInput G r) (phi : Value)

def reduced (phi : Value) (k : ℕ) : Value :=
  mul phi (List.replicate k 0 ++ [1]) (BoundaryData.one phi)

structure Valid (m : ℕ) : Prop where
  dims : ∀ i, v.d i = 1
  lengths : ∀ i a t, (v.χ i a t).length = phi.length
  entries : ∀ i a t, v.χ i a t =
    if a = C.flux i then reduced phi (C.log i t) else TraceInput.blank phi
  complete : ∀ a t, Scalar.dot phi (fun _ => [1]) (fun i => v.χ i a t) =
    TraceInput.natVal phi (if t = 1 then m else 0)

variable {C v phi} (rel : Scalar.eval (root n : ℂ) phi + (root n : ℂ) ^ phi.length = 0)
  (pos : 0 < phi.length) (h : C.Valid v phi m)

include rel pos h in
lemma agrees (i : Fin r) (a t : G) :
    (v.table (root n)).χ i a t = if a = C.flux i then ray n (C.log i t) else 0 := by
  change Scalar.eval _ _ = _
  rw [h.entries]
  split
  · unfold reduced
    rw [(Scalar.product _ rel pos _ _ (by simp [BoundaryData.one]; omega)).2,one_eval]
    simp [Scalar.append,Scalar.zero,Scalar.eval,ray]
  · exact Scalar.zero _ _

def spectrum (rel : Scalar.eval (root n : ℂ) phi + (root n : ℂ) ^ phi.length = 0)
    (pos : 0 < phi.length) (h : C.Valid v phi m) (e : Fin m ≃ G) : Spectrum G (Fin r) where
  abelian a t := by simp [source,C.comm (t⁻¹) a,mul_assoc]
  flux := C.flux
  phase i t := ray n (C.log i t)
  trivial i := by rw [C.trivial,ray_zero]
  character i t u := by
    rw [ray_mul,C.character]
    exact ray_eq C.pos (Nat.mod_mod _ _)
  unit := C.unit
  prod := C.prod
  zero := ⟨C.vacuum.1,fun t => by rw [C.vacuum.2,ray_zero]⟩
  degree := C.degree
  tensor i j t := by
    rw [ray_mul,C.tensor]
    exact ray_eq C.pos (Nat.mod_mod _ _)
  distinct i j eq he := C.separate i j eq (fun t => by
    apply (Complex.isPrimitiveRoot_exp n C.pos).pow_inj (C.bounded i t) (C.bounded j t)
    have u := he t
    simp only [ray,Units.val_pow_eq_pow_val] at u
    exact u)
  complete a t := by
    have eq := congrArg (Scalar.eval (root n : ℂ)) (h.complete a t)
    rw [(Scalar.dot_eval _ rel pos _ _ (fun i => h.lengths i a t)).2,TraceInput.evalNat] at eq
    have card := Fintype.card_congr e
    rw [Fintype.card_fin] at card
    rw [← card]
    simp only [show Scalar.eval (root n : ℂ) [1] = 1 by simp [Scalar.eval],one_mul,
      Nat.cast_ite,Nat.cast_zero] at eq
    refine Eq.trans (Finset.sum_congr rfl fun i _ => ?_) eq
    simp only [eq_comm (a := C.flux i)]
    exact (agrees rel pos h i a t).symm

private lemma trace_line {V : Type} [AddCommGroup V] [Module ℂ V] [FiniteDimensional ℂ V]
    (d : Module.finrank ℂ V = 1) (f : Module.End ℂ V) :
    f = LinearMap.trace ℂ V f • LinearMap.id := by
  obtain ⟨c,hc,_⟩ := f.existsUnique_eq_smul_id_of_finrank_eq_one d
  rw [hc,map_smul,LinearMap.trace_id,d]
  simp

variable (e : Fin m ≃ G)
local notation "S" => spectrum rel pos h e

lemma line (R : (v.table (root n)).Realization) (i : Fin r)
    (x : (simpleObject (R.labels i)).carrier) : (S).Eigen (simpleObject (R.labels i)) i x := by
  let X := simpleObject (R.labels i)
  have d : Module.finrank ℂ X.carrier = 1 := by
    have h' := R.dim_eq i
    change (Module.finrank ℂ X.carrier : ℝ) = (v.d i : ℝ) at h'
    exact_mod_cast h'.trans (congrArg Nat.cast (h.dims i))
  have act (t : G) : X.data.act t (X.data.grade (C.flux i) x) = ray n (C.log i t) • x := by
    have eq := trace_line d ((X.data.act t).comp (X.data.grade (C.flux i)))
    have tr := (R.character_eq i (C.flux i) t).trans (agrees rel pos h _ _ _)
    rw [ite_eq_left rfl] at tr
    unfold DoubleRep.character at tr
    erw [tr] at eq
    exact LinearMap.congr_fun eq x
  have a := act 1
  rw [X.data.identity _ (X.mem _),C.trivial,ray_zero,one_smul] at a
  refine ⟨a,fun t => ?_⟩
  have b := act t
  rw [a] at b
  exact b

theorem onSimples (L : (S).Lift) (R : (v.table (root n)).Realization) (i : Fin r) :
    Nonempty (L.functor.obj (simpleObject (R.labels i)) ≅ simpleObject (R.labels (L.p i))) := by
  let X := simpleObject (R.labels i)
  let Y := simpleObject (R.labels (L.p i))
  have d : Module.finrank ℂ X.carrier = Module.finrank ℂ Y.carrier := by
    have h' := (R.dim_eq i).trans ((show ((v.d i : ℝ)) = v.d (L.p i) by rw [h.dims,h.dims]).trans
      (R.dim_eq _).symm)
    exact_mod_cast (show (Module.finrank ℂ X.carrier : ℝ) =
      (Module.finrank ℂ Y.carrier : ℝ) from h')
  let f := (LinearEquiv.ofFinrankEq X.carrier Y.carrier d)
  refine ⟨isoOfEquiv f ?_⟩
  exact (S).maps_of_eigen L.p (X := X) (Z := Y) f.toLinearMap
    fun j x hx => by
      by_cases z : x = 0
      · subst x; constructor <;> simp
      · rw [hx.unique (line rel pos h e R i x) z]
        exact line rel pos h e R (L.p i) _

def lift (p : Fin r → Fin r) (J : Fin r → Fin r → ℕ)
    (inj : Function.Injective p) (vac : p C.unit = C.unit)
    (mul : ∀ i j, p (C.prod i j) = C.prod (p i) (p j))
    (left : ∀ i, J C.unit i = 0) (right : ∀ i, J i C.unit = 0)
    (pentagon : ∀ i j k, (J i j + J (C.prod i j) k) % n =
      (J j k + J i (C.prod j k)) % n)
    (square : ∀ i j, (J i j + C.log i (C.flux j)) % n =
      (C.log (p i) (C.flux (p j)) + J j i) % n) : (S).Lift where
  p := Equiv.ofBijective p (Finite.injective_iff_bijective.mp inj)
  vacuum := vac
  mul := mul
  J i j := ray n (J i j)
  ne _ _ := ray_ne _ _
  left i := by change ray n (J C.unit i) = 1; rw [left,ray_zero]
  right i := by change ray n (J i C.unit) = 1; rw [right,ray_zero]
  pentagon i j k := by
    rw [ray_mul,ray_mul]
    exact ray_eq C.pos (pentagon i j k)
  square i j := by
    change ray n (J i j) * ray n (C.log i (C.flux j)) =
      ray n (C.log (p i) (C.flux (p j))) * ray n (J j i)
    rw [ray_mul,ray_mul]
    exact ray_eq C.pos (square i j)

end AbelianChart
end
end WeylLib.Topo.DoubleRep
