import WeylLib.Twisted
import Mathlib.LinearAlgebra.Matrix.PosDef

namespace WeylLib.Ribbon.Loop.BoundaryLattice

open WeylLib.Gauge

variable {G I J E P : Type*} [Group G]

structure Geometry (I J E P : Type*) where
  next : Equiv.Perm I
  src : E → I ⊕ J
  dst : E → I ⊕ J
  lattice : Lattice (I ⊕ J) (I ⊕ E) P
  outgoing : ∀ v e, e ∈ lattice.out v ↔ Sum.elim Sum.inl src e = v
  incoming : ∀ v e, e ∈ lattice.into v ↔ Sum.elim (Sum.inl ∘ next) dst e = v
  closed : ∀ v p, lattice.ClosedAt v p

variable (L : Geometry I J E P) (H : Subgroup G) (ω : H → H → ℂˣ)

abbrev Config (I E : Type*) := (I → H) × (E → G)
abbrev Change (I J : Type*) := (I → H) × (J → G)

def atVertex (a : Change H I J) : I ⊕ J → G := Sum.elim (fun i => (a.1 i).val) a.2

def shift (a : Change H I J) (p : Config H I E) : Config H I E :=
  (fun i => a.1 i * p.1 i * (a.1 (L.next i))⁻¹,
   fun e => atVertex H a (L.src e) * p.2 e * (atVertex H a (L.dst e))⁻¹)

theorem shift_mul (a b : Change H I J) (p : Config H I E) :
    shift L H a (shift L H b p) = shift L H (a*b) p := by
  have prod (v : I ⊕ J) : atVertex H (a*b) v = atVertex H a v * atVertex H b v := by
    cases v <;> rfl
  simp [shift,prod,mul_assoc]

theorem shift_one (p : Config H I E) : shift L H 1 p = p := by
  have id (v : I ⊕ J) : atVertex H (1 : Change H I J) v = 1 := by cases v <;> rfl
  simp [shift,id]

noncomputable def edge (a b x : H) := ω a x / ω (a*x*b⁻¹) b

private theorem edge_add {A : Type*} [AddCommGroup A] (f : H → H → A)
    (c : ∀ a b d, f a b + f (a*b) d = f b d + f a (b*d)) (a b k l x : H) :
    f a (k*x*l⁻¹) - f (a*(k*x*l⁻¹)*b⁻¹) b + (f k x - f (k*x*l⁻¹) l) =
      f a k - f b l + (f (a*k) x - f (a*k*x*(b*l)⁻¹) (b*l)) := by
  have h := c a (k*x*l⁻¹) l
  have j := c (a*(k*x*l⁻¹)*b⁻¹) b l
  rw [inv_mul_cancel_right] at h j
  rw [show a*k*x*(b*l)⁻¹ = a*(k*x*l⁻¹)*b⁻¹ by simp [mul_assoc]]
  linear_combination (norm := abel) -(c a k x) + h - j

variable (c : ∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d))

include c in
theorem edge_mul (a b k l x : H) :
    edge H ω a b (k*x*l⁻¹) * edge H ω k l x =
      ω a k / ω b l * edge H ω (a*k) (b*l) x :=
  edge_add H (A := Additive ℂˣ) (fun a b => Additive.ofMul (ω a b))
    (fun a b d => congrArg Additive.ofMul (c a b d)) a b k l x

variable [Fintype I]

noncomputable def weight (a : Change H I J) (p : Config H I E) : ℂˣ :=
  ∏ i, edge H ω (a.1 i) (a.1 (L.next i)) (p.1 i)

include c in
theorem weight_mul (a b : Change H I J) (p : Config H I E) :
    weight L H ω a (shift L H b p) * weight L H ω b p = weight L H ω (a*b) p := by
  simp only [weight,shift,← Finset.prod_mul_distrib,edge_mul H ω c]
  rw [Finset.prod_mul_distrib,Finset.prod_div_distrib,
    Equiv.prod_comp L.next (fun i => ω (a.1 i) (b.1 i)),div_self',one_mul]
  rfl

variable [DecidableEq I] [DecidableEq E] [DecidableEq G] [Fintype E] [Fintype H] [Fintype G]

noncomputable def action (a : Change H I J) : Matrix (Config H I E) (Config H I E) ℂ :=
  fun q p => if q = shift L H a p then (weight L H ω a p : ℂ) else 0

include c in
theorem action_mul (a b : Change H I J) :
    action L H ω a * action L H ω b = action L H ω (a*b) := by
  ext q p
  simp only [Matrix.mul_apply,action,mul_ite,mul_zero,Finset.sum_ite_eq',Finset.mem_univ,
    ite_true,shift_mul,ite_mul,zero_mul,← Units.val_mul,weight_mul L H ω c]

variable (u : ∀ a b, ‖(ω a b : ℂ)‖ = 1)

include c u in
omit [Fintype H] [Fintype G] [DecidableEq I] [DecidableEq E] in
theorem action_star (a : Change H I J) :
    star (action L H ω a) = action L H ω a⁻¹ := by
  ext q p
  have e : p = shift L H a q ↔ q = shift L H a⁻¹ p := by
    constructor <;> rintro rfl <;> simp [shift_mul,shift_one]
  rw [Matrix.star_eq_conjTranspose,Matrix.conjTranspose_apply]
  simp only [action,e]
  split
  · next h =>
    subst q
    have id := weight_mul L H ω c 1 1 p
    rw [shift_one,one_mul] at id
    have w := weight_mul L H ω c a a⁻¹ p
    rw [mul_inv_cancel,show weight L H ω 1 p = 1 from mul_right_cancel (id.trans (one_mul _).symm)] at w
    apply mul_left_cancel₀ (Units.ne_zero (weight L H ω a (shift L H a⁻¹ p)))
    rw [← Units.val_mul (weight L H ω a _) (weight L H ω a⁻¹ p),w,RCLike.star_def,RCLike.mul_conj]
    simp [weight,edge,Units.val_div_eq_div_val,norm_prod,u]
  · simp

section Local

def localGroup (v : I ⊕ J) : Subgroup (Change H I J) where
  carrier := {a | ∀ w, w ≠ v → atVertex H a w = 1}
  one_mem' := by intro w _; cases w <;> rfl
  mul_mem' := by
    intro a b ha hb w ne
    have e : atVertex H (a*b) w = atVertex H a w * atVertex H b w := by cases w <;> rfl
    rw [e,ha w ne,hb w ne,one_mul]
  inv_mem' := by
    intro a ha w ne
    have e : atVertex H a⁻¹ w = (atVertex H a w)⁻¹ := by cases w <;> rfl
    rw [e,ha w ne,inv_one]

omit [Fintype I] [DecidableEq I] [DecidableEq E] [DecidableEq G] [Fintype E] [Fintype H]
  [Fintype G] in
theorem disjoint {v w : I ⊕ J} (ne : v ≠ w) (a : localGroup H v) (b : localGroup H w) :
    Commute a.val b.val := by
  have comm (i : I ⊕ J) : Commute (atVertex H a.val i) (atVertex H b.val i) := by
    by_cases e : i = v
    · rw [b.property i (e ▸ ne : i ≠ w)]
      exact Commute.one_right _
    · rw [a.property i e]
      exact Commute.one_left _
  apply Prod.ext
  · funext i
    exact Subtype.ext (comm (.inl i)).eq
  · funext j
    exact (comm (.inr j)).eq

def labels (p : Config H I E) : I ⊕ E → G := Sum.elim (fun i => (p.1 i).val) p.2

omit [Fintype I] [DecidableEq G] [Fintype E] [Fintype H] [Fintype G] in
theorem local_shift {v : I ⊕ J} (a : localGroup H v) (p : Config H I E) :
    labels H (shift L H a.val p) = gauge L.lattice v (atVertex H a.val v)⁻¹ (labels H p) := by
  classical
  have ev (w : I ⊕ J) : atVertex H a.val w = if w = v then atVertex H a.val v else 1 := by
    split
    · next e => rw [e]
    · next e => exact a.property w e
  funext e
  have t : labels H (shift L H a.val p) e =
      atVertex H a.val (Sum.elim Sum.inl L.src e) * labels H p e *
        (atVertex H a.val (Sum.elim (Sum.inl ∘ L.next) L.dst e))⁻¹ := by
    cases e <;> rfl
  rw [t,ev,ev (Sum.elim (Sum.inl ∘ L.next) L.dst e)]
  simp only [Gauge.gauge,L.outgoing,L.incoming,inv_inv]
  split_ifs <;> simp

noncomputable def face (f : P) : Matrix (Config H I E) (Config H I E) ℂ :=
  Matrix.diagonal (fun p => if holonomy (labels H p) (L.lattice.bdy f) = 1 then 1 else 0)

theorem face_action (f : P) {v : I ⊕ J} (a : localGroup H v) :
    Commute (face L H f) (action L H ω a.val) := by
  ext q p
  simp only [face,Matrix.diagonal_mul,Matrix.mul_diagonal,action]
  by_cases h : q = shift L H a.val p
  · subst q
    simp [local_shift,holonomy_gauge_eq_one_iff L.lattice (L.closed v f),mul_comm]
  · simp [h]

variable [Fintype J] [DecidableEq J]

open scoped Classical in
noncomputable def vertex (v : I ⊕ J) : Matrix (Config H I E) (Config H I E) ℂ :=
  (Fintype.card (localGroup H v) : ℂ)⁻¹ •
    ∑ a : localGroup H v, action L H ω a.val

include c u in
theorem vertex_laws (v : I ⊕ J) :
    vertex L H ω v * vertex L H ω v = vertex L H ω v ∧
      star (vertex L H ω v) = vertex L H ω v := by
  classical
  exact mean_projector (fun a : localGroup H v => action L H ω a.val)
    (fun a b => action_mul L H ω c a.val b.val) (fun a => action_star L H ω c u a.val)

private theorem commute_mean {K X : Type*} [Fintype K] [Fintype X]
    (A : Matrix X X ℂ) (B : K → Matrix X X ℂ) (h : ∀ k, Commute A (B k)) :
    Commute A ((Fintype.card K : ℂ)⁻¹ • ∑ k, B k) := by
  unfold Commute SemiconjBy
  rw [mul_smul_comm,smul_mul_assoc,Finset.mul_sum,Finset.sum_mul]
  exact congrArg ((Fintype.card K : ℂ)⁻¹ • ·) (Finset.sum_congr rfl (fun k _ => (h k).eq))

include c in
theorem vertex_commute (v w : I ⊕ J) : Commute (vertex L H ω v) (vertex L H ω w) := by
  by_cases h : v = w
  · rw [h]
  classical
  refine commute_mean _ (fun b : localGroup H w => action L H ω b.val) (fun b => ?_)
  apply Commute.symm
  refine commute_mean _ (fun a : localGroup H v => action L H ω a.val) (fun a => ?_)
  unfold Commute SemiconjBy
  rw [action_mul L H ω c,action_mul L H ω c,(disjoint H h a b).eq]

theorem face_vertex (f : P) (v : I ⊕ J) :
    Commute (face L H f) (vertex L H ω v) := by
  classical
  exact commute_mean _ (fun a : localGroup H v => action L H ω a.val) (face_action L H ω f)

end Local

variable [Fintype J] [DecidableEq J]

noncomputable def term : (I ⊕ J) ⊕ P → Matrix (Config H I E) (Config H I E) ℂ :=
  Sum.elim (vertex L H ω) (face L H)

include c u in
theorem term_laws (i : (I ⊕ J) ⊕ P) :
    term L H ω i * term L H ω i = term L H ω i ∧ star (term L H ω i) = term L H ω i := by
  cases i with
  | inl v => exact vertex_laws L H ω c u v
  | inr f =>
    change face L H f * face L H f = face L H f ∧ star (face L H f) = face L H f
    constructor
    · rw [face,Matrix.diagonal_mul_diagonal]
      congr 1
      funext p
      split <;> simp
    · ext p q
      by_cases h : p = q
      · subst p
        simp [face]
      · simp [face,
          Matrix.diagonal_apply_ne _ h,Matrix.diagonal_apply_ne _ (Ne.symm h)]

include c in
theorem term_commute (i j : (I ⊕ J) ⊕ P) :
    Commute (term L H ω i) (term L H ω j) := by
  cases i <;> cases j
  · exact vertex_commute L H ω c _ _
  · exact (face_vertex L H ω _ _).symm
  · exact face_vertex L H ω _ _
  · simp only [Commute,SemiconjBy,term,Sum.elim_inr,face,Matrix.diagonal_mul_diagonal]
    congr 1
    funext p
    exact mul_comm _ _

variable [Fintype P]

noncomputable def hamiltonian := -∑ i, term L H ω i

include c u in
theorem hamiltonian_star : star (hamiltonian L H ω) = hamiltonian L H ω := by
  simp only [hamiltonian,star_neg,star_sum,(term_laws L H ω c u _).2]

include c in
theorem hamiltonian_commute (i : (I ⊕ J) ⊕ P) :
    Commute (hamiltonian L H ω) (term L H ω i) := by
  unfold Commute SemiconjBy hamiltonian
  rw [neg_mul,mul_neg,Finset.sum_mul,Finset.mul_sum]
  exact congrArg Neg.neg (Finset.sum_congr rfl (fun j _ => (term_commute L H ω c j i).eq))
def Flat (p : Config H I E) : Prop :=
  ∀ f, holonomy (labels H p) (L.lattice.bdy f) = 1

open scoped Classical in
noncomputable def flatProj : Matrix (Config H I E) (Config H I E) ℂ :=
  Matrix.diagonal (fun p => if Flat L H p then 1 else 0)

omit [Fintype I] [DecidableEq G] [Fintype E] [Fintype H] [Fintype G] [Fintype P] [Fintype J] [DecidableEq J] in
theorem flat_shift {v : I ⊕ J} (a : localGroup H v) (p : Config H I E) :
    Flat L H (shift L H a.val p) ↔ Flat L H p := by
  unfold Flat
  exact forall_congr' (fun f => by
    rw [local_shift,holonomy_gauge_eq_one_iff L.lattice (L.closed v f)])

omit [Fintype P] in
theorem flat_vertex (v : I ⊕ J) : Commute (flatProj L H) (vertex L H ω v) := by
  classical
  refine commute_mean _ (fun a : localGroup H v => action L H ω a.val) (fun a => ?_)
  ext q p
  simp only [flatProj,Matrix.diagonal_mul,Matrix.mul_diagonal,action]
  by_cases h : q = shift L H a.val p
  · subst q
    simp [flat_shift,mul_comm]
  · simp [h]

noncomputable def orbitSum := ∑ a : Change H I J, action L H ω a

include c in
omit [Fintype P] in
theorem vertex_orbit (v : I ⊕ J) : vertex L H ω v * orbitSum L H ω = orbitSum L H ω := by
  classical
  have fix (a : Change H I J) : action L H ω a * orbitSum L H ω = orbitSum L H ω := by
    unfold orbitSum
    rw [Finset.mul_sum]
    simp only [action_mul L H ω c]
    exact Equiv.sum_comp (Equiv.mulLeft a) (action L H ω)
  unfold vertex
  rw [smul_mul_assoc,Finset.sum_mul]
  simp only [fix,Finset.sum_const,Finset.card_univ]
  rw [← Nat.cast_smul_eq_nsmul ℂ,smul_smul,inv_mul_cancel₀
    (Nat.cast_ne_zero.mpr Fintype.card_ne_zero : (Fintype.card (localGroup H v) : ℂ) ≠ 0),one_smul]

noncomputable def groundFamily := flatProj L H * orbitSum L H ω

include c in
omit [Fintype P] in
theorem term_ground (i : (I ⊕ J) ⊕ P) :
    term L H ω i * groundFamily L H ω = groundFamily L H ω := by
  unfold groundFamily
  cases i with
  | inl v =>
    rw [term,Sum.elim_inl,← mul_assoc,← (flat_vertex L H ω v).eq,mul_assoc,vertex_orbit L H ω c]
  | inr f =>
    rw [term,Sum.elim_inr,← mul_assoc]
    suffices face L H f * flatProj L H = flatProj L H by rw [this]
    rw [face,flatProj,Matrix.diagonal_mul_diagonal]
    congr 1
    funext p
    by_cases h : Flat L H p
    · simp [h,h f]
    · simp [h]

include c in
omit [Fintype H] [Fintype G] [Fintype P] [Fintype J] [DecidableEq J] [DecidableEq I]
  [DecidableEq E] [DecidableEq G] [Fintype E] in
theorem weight_stabilizer (a : Change H I J) (h : shift L H a 1 = 1) :
    weight L H ω a 1 = 1 := by
  apply Finset.prod_eq_one
  intro i _
  have s := congrFun (congrArg Prod.fst h) i
  change a.1 i * 1 * (a.1 (L.next i))⁻¹ = 1 at s
  have eq : a.1 i = a.1 (L.next i) := by simpa [mul_inv_eq_one] using s
  have unit := c (a.1 i) 1 (a.1 i)
  rw [mul_one,one_mul] at unit
  change ω (a.1 i) 1 / ω (a.1 i * 1 * (a.1 (L.next i))⁻¹) (a.1 (L.next i)) = 1
  rw [s,← eq,mul_right_cancel unit,div_self']

include c in
omit [Fintype P] in
theorem ground_entry : groundFamily L H ω 1 1 ≠ 0 := by
  have flat : Flat L H 1 := by
    intro f
    have id (s : (I ⊕ E) × Bool) : stepVal (labels H 1) s = 1 := by
      have e : labels H (1 : Config H I E) s.1 = 1 := by cases s.1 <;> rfl
      simp [stepVal,e]
    simp [holonomy,show stepVal (labels H (1 : Config H I E)) = fun _ => 1 from funext id]
  have each (a : Change H I J) : action L H ω a 1 1 =
      if shift L H a 1 = 1 then 1 else 0 := by
    by_cases h : shift L H a 1 = 1
    · simp [action,h,weight_stabilizer L H ω c a h]
    · simp [action,h,Ne.symm h]
  rw [groundFamily,flatProj,Matrix.diagonal_mul,ite_eq_left flat,one_mul,orbitSum,Matrix.sum_apply]
  simp only [each,← Finset.sum_filter,Finset.sum_const,nsmul_eq_mul,mul_one]
  exact Nat.cast_ne_zero.mpr (Finset.card_ne_zero.mpr
    ⟨1,Finset.mem_filter.mpr ⟨Finset.mem_univ _,shift_one L H _⟩⟩)

noncomputable def groundState := (groundFamily L H ω).col 1

include c in
theorem ground_energy :
    groundState L H ω ≠ 0 ∧
    (hamiltonian L H ω).mulVec (groundState L H ω) =
      -(Fintype.card ((I ⊕ J) ⊕ P) : ℂ) • groundState L H ω := by
  constructor
  · exact fun e => ground_entry L H ω c (congrFun e 1)
  · have h : hamiltonian L H ω * groundFamily L H ω =
        -(Fintype.card ((I ⊕ J) ⊕ P) : ℂ) • groundFamily L H ω := by
      simp only [hamiltonian,neg_mul,Finset.sum_mul,term_ground L H ω c,Finset.sum_const,
        Finset.card_univ,neg_smul,Nat.cast_smul_eq_nsmul]
    exact congrArg (fun M => Matrix.col M 1) h

open scoped ComplexOrder in
include c u in
theorem energy_bound :
    (hamiltonian L H ω + (Fintype.card ((I ⊕ J) ⊕ P) : ℂ) • 1).PosSemidef := by
  have h (i : (I ⊕ J) ⊕ P) : (1 - term L H ω i).PosSemidef := by
    obtain ⟨prod,adj⟩ := term_laws L H ω c u i
    have e : star (1 - term L H ω i) * (1 - term L H ω i) = 1 - term L H ω i := by
      rw [star_sub,star_one,adj,sub_mul,one_mul,mul_sub,mul_one,prod,sub_self,sub_zero]
    rw [← e]
    exact Matrix.posSemidef_conjTranspose_mul_self _
  have total := Matrix.posSemidef_sum Finset.univ (fun i _ => h i)
  rw [Finset.sum_sub_distrib,Finset.sum_const,Finset.card_univ] at total
  rwa [hamiltonian,Nat.cast_smul_eq_nsmul,add_comm,← sub_eq_add_neg]

end WeylLib.Ribbon.Loop.BoundaryLattice
