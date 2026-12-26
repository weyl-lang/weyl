import WeylLib.TwistedMonomialOrbits

/-! Fusion multiplicities via equivariant matrix entries on the tensor product. -/
namespace WeylLib.Cohomology.TwistedDouble.Monomial
open CategoryTheory MonoidalCategory Graded Twist Topo
noncomputable section
variable {G : Type} [Group G] {ω : Twist G} (A B C : Monomial ω)

abbrev Pair := A.V.I × B.V.I
abbrev Triple := A.Pair B × C.V.I

def pairMove (p : A.Pair B) (x : G) : A.Pair B := (A.move p.1 x,B.move p.2 x)

def weight (p : A.Pair B) (x : G) : ℂˣ :=
  gamma ω (A.V.deg p.1) (B.V.deg p.2) x * (A.c p.1 x * B.c p.2 x)

theorem tensor_entry (p q : A.Pair B) (x : G) :
    act (A.obj ⊗ B.obj) x p q = if A.pairMove B p x = q then (A.weight B p x : ℂ) else 0 := by
  rcases p with ⟨i,j⟩
  rcases q with ⟨k,l⟩
  erw [act_tensor,A.act_eq,B.act_eq]
  simp only [pairMove,Prod.mk.injEq,weight,Units.val_mul]
  split_ifs <;> first | rfl | simp_all

theorem pair_mul (p : A.Pair B) (x y : G) :
    A.pairMove B (A.pairMove B p x) y = A.pairMove B p (x*y) := by
  simp only [pairMove,A.mul,B.mul]

theorem tensor_on {p q : A.Pair B} {x : G} (h : A.pairMove B p x = q) :
    act (A.obj ⊗ B.obj) x p q = (A.weight B p x : ℂ) :=
  (tensor_entry A B p q x).trans (ite_eq_left h)

theorem weight_projective (p : A.Pair B) (x y : G) :
    A.weight B p x * A.weight B (A.pairMove B p x) y =
      ω.theta ((A.V ⊗ B.V).deg p) x y * A.weight B p (x*y) := by
  apply Units.ext
  have e := TwistedDouble.projective (A.obj ⊗ B.obj) x y p (A.pairMove B p (x*y))
  change (∑ q : A.Pair B, act (A.obj ⊗ B.obj) x p q *
    act (A.obj ⊗ B.obj) y q (A.pairMove B p (x*y))) = _ at e
  erw [Fintype.sum_eq_single (A.pairMove B p x)] at e
  · have t := congrArg₂ (· * ·) (A.tensor_on B (p:=p) (x:=x) rfl)
      (A.tensor_on B (A.pair_mul B p x y))
    exact t.symm.trans (e.trans (congrArg (fun a => (ω.theta ((A.V ⊗ B.V).deg p) x y : ℂ) * a) (A.tensor_on B (p:=p) (x:=x*y) rfl)))
  · intro q ne
    exact (congrArg (fun z : ℂ => z * _) ((A.tensor_entry B p q x).trans (ite_eq_right (Ne.symm ne)))).trans (zero_mul _)

def entries : EntrySystem G (A.Triple B C) where
  move p x := (A.pairMove B p.1 x,C.move p.2 x)
  ok p := (A.V ⊗ B.V).deg p.1 = C.V.deg p.2
  ratio p x := C.c p.2 x / A.weight B p.1 x
  one p := by simp [pairMove,A.one,B.one,C.one]
  mul p x y := by simp only [pair_mul,C.mul]
  shift p x h := by
    have ne : act (A.obj ⊗ B.obj) x p.1 (A.pairMove B p.1 x) ≠ 0 := by
      erw [tensor_entry,ite_eq_left rfl]
      exact Units.ne_zero _
    exact (shifted _ _ _ _ ne).trans ((congrArg (fun g => conjugate g x) h).trans
      (C.shift p.2 x).symm)
  cocycle p x y h := by
    change (A.V ⊗ B.V).deg p.1 = C.V.deg p.2 at h
    rw [div_mul_div_comm,C.projective,weight_projective,h]
    simp [div_eq_mul_inv,mul_assoc,mul_comm,mul_left_comm]

private theorem ratio_eq (a b : ℂˣ) (u v : ℂ) :
    (u * (a:ℂ) = (b:ℂ) * v) ↔ v = (↑(a / b):ℂ) * u := by
  rw [Units.val_div_eq_div_val,div_mul_eq_mul_div,eq_div_iff b.ne_zero,
    mul_comm u,mul_comm (b:ℂ),eq_comm]

theorem commute_entry (f : (A.obj ⊗ B.obj).1 ⟶ C.obj.1) (p : A.Pair B) (j : C.V.I) (x : G) :
    ((f.mat * act C.obj x) p (C.move j x) =
      (act (A.obj ⊗ B.obj) x * f.mat) p (C.move j x)) ↔
      f.mat (A.pairMove B p x) (C.move j x) =
        (↑(C.c j x / A.weight B p x) : ℂ) * f.mat p j := by
  change ((∑ k : C.V.I, f.mat p k * act C.obj x k (C.move j x)) =
    ∑ q : A.Pair B, act (A.obj ⊗ B.obj) x p q * f.mat q (C.move j x)) ↔ _
  erw [Fintype.sum_eq_single j,Fintype.sum_eq_single (A.pairMove B p x)]
  · erw [C.act_eq,tensor_entry,ite_eq_left rfl,ite_eq_left rfl]
    exact ratio_eq _ _ _ _
  · intro q ne
    exact (congrArg (fun z : ℂ => z * _) ((A.tensor_entry B p q x).trans (ite_eq_right (Ne.symm ne)))).trans (zero_mul _)
  · intro k ne
    erw [C.act_eq,ite_eq_right (show C.move k x ≠ C.move j x from fun e =>
      ne ((C.permute x).injective e)),mul_zero]

def coords : (A.obj ⊗ B.obj ⟶ C.obj) →ₗ[ℂ] (A.Triple B C → ℂ) where
  toFun f p := f.f.mat p.1 p.2
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

theorem fusion {J : Type} [Fintype J] {r : J → A.Triple B C}
    (h : (A.entries B C).Representatives r) :
    Module.finrank ℂ (A.obj ⊗ B.obj ⟶ C.obj) = Fintype.card J := by
  apply h.rank (A.coords B C)
  · intro f g e
    exact Center.ext _ _ (Map.ext fun i j => congrFun e (i,j))
  · intro f
    refine ⟨fun p => f.f.preserves p.1 p.2,fun p x => ?_⟩
    exact (commute_entry A B C f.f p.1 p.2 x).mp
      (congrFun₂ ((commute _ _ _).mp f.comm x) _ _)
  · intro v hv
    let f : (A.obj ⊗ B.obj).1 ⟶ C.obj.1 := {
      mat i j := v (i,j)
      preserves i j := hv.1 (i,j) }
    refine ⟨⟨f,(commute _ _ _).mpr ?_⟩,rfl⟩
    intro x
    ext p j
    obtain ⟨i,rfl⟩ := (C.permute x).surjective j
    exact (commute_entry A B C f p i x).mpr (hv.2 (p,i) x)

end
end WeylLib.Cohomology.TwistedDouble.Monomial
