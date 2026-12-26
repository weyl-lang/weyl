/- Inject the entire family of physical modes into the computational basis.
   Modes occurring in a finite word can be numbered first to keep the masks
   small. Numbering has no effect on which indices are equal. -/
namespace WeylCore.Modes

abbrev Site := List Nat × List Index

private def join (a b : Nat) := (a + b) * (a + b) + a

private theorem ordered {a b c d : Nat} (h : a + b < c + d) : join a b < join c d := by
  have le := Nat.mul_le_mul h h
  simp only [Nat.succ_mul, Nat.mul_succ] at le
  unfold join
  omega

private theorem join_inj {a b c d} (h : join a b = join c d) : a = c ∧ b = d := by
  rcases Nat.lt_trichotomy (a + b) (c + d) with lt | eq | gt
  · exact absurd h (Nat.ne_of_lt (ordered lt))
  · unfold join at h
    rw [eq] at h
    omega
  · exact absurd h.symm (Nat.ne_of_lt (ordered gt))

private def signed : Int → Nat
  | .ofNat n => 2 * n
  | .negSucc n => 2 * n + 1

private theorem signed_inj {a b} (h : signed a = signed b) : a = b := by
  cases a <;> cases b <;> simp only [signed] at h <;> first | omega | congr 1 <;> omega

private def encode {α : Type} (f : α → Nat) : List α → Nat
  | [] => 0
  | a :: t => join (f a) (encode f t) + 1

private theorem encode_inj {α : Type} {f : α → Nat} (hf : ∀ {a b}, f a = f b → a = b)
    {x y : List α} (h : encode f x = encode f y) : x = y := by
  induction x generalizing y with
  | nil => cases y <;> simp_all [encode]
  | cons a t ih =>
    cases y with
    | nil => simp [encode] at h
    | cons b u =>
      have eq := join_inj (Nat.succ.inj h)
      rw [hf eq.1, ih eq.2]

private def code : Index → Nat
  | .literal n => join 0 (signed n)
  | .symbol s => join 1 (encode id s)
  | .shift s n => join 2 (join (encode id s) (signed n))

private theorem symbol_inj {a b : List Nat} (h : encode id a = encode id b) : a = b :=
  encode_inj (fun eq => eq) h

private theorem code_inj {a b} (h : code a = code b) : a = b := by
  cases a <;> cases b <;> simp only [code] at h <;> obtain ⟨p,q⟩ := join_inj h <;> try contradiction
  · exact congrArg Index.literal (signed_inj q)
  · exact congrArg Index.symbol (symbol_inj q)
  · obtain ⟨s,t⟩ := join_inj q
    rw [symbol_inj s, signed_inj t]

def mode : List Site → Site → Nat
  | [], key => join (encode id key.1) (encode code key.2)
  | x :: xs, key => if x = key then 0 else mode xs key + 1

theorem mode_inj (xs : List Site) {a b : Site} (h : mode xs a = mode xs b) : a = b := by
  induction xs with
  | nil =>
    obtain ⟨s,t⟩ := join_inj h
    exact Prod.ext (symbol_inj s) (encode_inj code_inj t)
  | cons x xs ih =>
    simp only [mode] at h
    split at h <;> split at h
    · subst a b; rfl
    · contradiction
    · contradiction
    · exact ih (Nat.succ.inj h)

end WeylCore.Modes
