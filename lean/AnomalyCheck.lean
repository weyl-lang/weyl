/- Loaded after TwistCheck.lean. Work in the normalized bar complex, using
integer phases modulo the specified denominators. -/
namespace ModularCheck

abbrev Chain := List (List Nat × Int)

/-- Evaluate a boundary coefficient by applying the bar differential to
the corresponding basis cochain. Degenerate faces vanish. -/
private def boundaryCoeff (t : Twist) (chain : Chain) (word : List Nat) : Int :=
  let i := word.foldl (fun i x => i*t.n+x) 0
  let f := { t with values := (Array.replicate t.values.size 0).set! i 1 }
  chain.foldl (fun s a => s + a.2 * f.delta a.1) 0

/-- A closed integral chain detecting a nonzero phase rules out every
normalized coboundary, including those with larger denominators. -/
def Twist.detects (t : Twist) (d : Nat) (chain : Chain) : Bool :=
  (chain.all fun a => a.1.length == d && a.1.all fun x => 0 < x && x < t.n) &&
  (words t.n (d-1) fun xs => xs.contains 0 || boundaryCoeff t chain xs == 0) &&
  (chain.foldl (fun s a => s + a.2 * t.atWord a.1) 0) % t.den != 0

/-- Check coordinates relative to the supplied generators. Completeness of
the basis is not needed for a pullback or its triviality. -/
def Twist.represents (t : Twist) (d : Nat) (coords : List Nat)
    (gens : List Twist) (chain : Chain) : Bool :=
  d > 0 && t.closed d && coords.length == gens.length &&
  (gens.all fun g => g.n == t.n && g.prod == t.prod && g.den > 0 &&
    t.den % g.den == 0 && g.closed d) &&
  (words t.n d fun xs =>
    ((coords.zip gens).foldl (fun (s : Int) a =>
      s + a.1 * a.2.atWord xs * (t.den / a.2.den)) 0) % t.den == t.atWord xs) &&
  (coords.all (· == 0) || t.detects d chain)

/-- Check φ as a group homomorphism, recompute φ*ω on every word, and
check φ*ω = η + δp modulo one. -/
def Twist.pullback (ir uv pulled p : Twist) (d : Nat) (φ : Array Nat) : Bool :=
  φ.size == uv.n && φ[0]! == 0 && (φ.all (· < ir.n)) &&
  ((List.range uv.n).all fun x => (List.range uv.n).all fun y =>
    φ[uv.mul x y]! == ir.mul φ[x]! φ[y]!) &&
  pulled.den == ir.den && pulled.equivalent uv p d && pulled.normal d &&
  words uv.n d fun xs => pulled.atWord xs == ir.atWord (xs.map fun x => φ[x]!)

theorem Twist.pullback_sound {ir uv pulled p : Twist} {d : Nat} {φ : Array Nat}
    (h : ir.pullback uv pulled p d φ = true) :
    (∀ x < uv.n, ∀ y < uv.n, φ[uv.mul x y]! = ir.mul φ[x]! φ[y]!) ∧
    (∀ xs : List Nat, xs.length = d → (∀ x ∈ xs, x < uv.n) →
      pulled.atWord xs = ir.atWord (xs.map fun x => φ[x]!)) := by
  simp only [pullback, Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq] at h
  refine ⟨h.1.1.1.1.2, ?_⟩
  intro xs len small
  exact beq_iff_eq.mp (words_sound h.2 xs len small)

end ModularCheck
