import Std

namespace ModularCheck

structure ExchangeData (α : Type) where
  n : Nat
  t : Nat → α
  s : Nat → Nat → α

namespace ExchangeData
variable {α : Type}

/- A negative search result has to exclude *every* modular permutation.
The search assigns images in order, pruning only by conditions of a symmetry.
The theorem below states the result for arbitrary maps on the index set.
There is no assumption that the listed boundaries exhaust all algebras. -/

def Preserves (d : ExchangeData α) (f : Nat → Nat) : Prop :=
  f 0 = 0 ∧ (∀ i, i < d.n → f i < d.n) ∧
  (∀ i j, i < d.n → j < d.n → f i = f j → i = j) ∧
  (∀ i, i < d.n → d.t (f i) = d.t i) ∧
  (∀ i j, i < d.n → j < d.n → d.s (f i) (f j) = d.s i j)

def Fixed (d : ExchangeData α) (vs : List (Array Nat)) : Prop :=
  ∀ f, d.Preserves f → ∀ i, i < d.n → ∀ v ∈ vs, v[i]! = v[f i]!

variable [DecidableEq α]

def compatible (d : ExchangeData α) (prior : List (Nat × Nat)) (i j : Nat) : Bool :=
  (i != 0 || j == 0) && d.t i == d.t j && d.s i i == d.s j j &&
    prior.all fun (x,y) => j != y && d.s i x == d.s j y

def visit (d : ExchangeData α) (vs : List (Array Nat)) :
    Nat → Nat → List (Nat × Nat) → Bool
  | 0, _, prior => prior.all fun (x,y) => vs.all fun v => v[x]! == v[y]!
  | left+1, i, prior => (List.range d.n).all fun j =>
      !d.compatible prior i j || d.visit vs left (i+1) ((i,j)::prior)

def noExchange (d : ExchangeData α) (vs : List (Array Nat)) : Bool :=
  !vs.isEmpty && vs.all (fun v => v.size == d.n) && d.visit vs d.n 0 []

private theorem visit_sound (d : ExchangeData α) (vs : List (Array Nat)) (f : Nat → Nat)
    (hf : d.Preserves f) (left i : Nat) (prior : List (Nat × Nat))
    (size : i + left = d.n)
    (assigned : ∀ x, x < i → (x, f x) ∈ prior)
    (correct : ∀ x y, (x,y) ∈ prior → x < i ∧ y = f x)
    (ok : d.visit vs left i prior = true) :
    ∀ x, x < d.n → ∀ v ∈ vs, v[x]! = v[f x]! := by
  induction left generalizing i prior with
  | zero =>
    intro x hx v hv
    rw [visit, List.all_eq_true] at ok
    have h := ok _ (assigned x (by omega))
    exact eq_of_beq (List.all_eq_true.mp h v hv)
  | succ left ih =>
    obtain ⟨hv,hr,hinj,ht,hs⟩ := hf
    have hi : i < d.n := by omega
    have cmp : d.compatible prior i (f i) = true := by
      have vac : (i != 0 || f i == 0) = true := by
        by_cases h : i = 0 <;> simp [h,hv]
      simp only [compatible, vac, ht i hi, hs i i hi hi, beq_self_eq_true, Bool.true_and,
        List.all_eq_true]
      rintro ⟨x,y⟩ h
      obtain ⟨hx,rfl⟩ := correct x y h
      have hx' : x < d.n := Nat.lt_trans hx hi
      have ne : f i ≠ f x := fun eq => (Nat.ne_of_lt hx) (hinj i x hi hx' eq).symm
      simp [ne,hs i x hi hx']
    rw [visit, List.all_eq_true] at ok
    have step := ok (f i) (List.mem_range.mpr (hr i hi))
    simp only [cmp, Bool.not_true, Bool.false_or] at step
    apply ih (i+1) ((i,f i)::prior) (by omega) _ _ step
    · intro x hx
      by_cases e : x = i
      · simp [e]
      · exact List.mem_cons_of_mem _ (assigned x (by omega))
    · intro x y h
      rcases List.mem_cons.mp h with e | h
      · obtain ⟨rfl,rfl⟩ := Prod.mk.inj e
        exact ⟨Nat.lt_succ_self _,rfl⟩
      · obtain ⟨hx,e⟩ := correct x y h
        exact ⟨Nat.lt_succ_of_lt hx,e⟩

theorem fixed_of_noExchange {d : ExchangeData α} {vs : List (Array Nat)}
    (ok : d.noExchange vs = true) : d.Fixed vs := by
  intro f hf
  exact d.visit_sound vs f hf d.n 0 [] (Nat.zero_add _) (by simp) (by simp)
    (Bool.and_eq_true_iff.mp ok).2

end ExchangeData
end ModularCheck
