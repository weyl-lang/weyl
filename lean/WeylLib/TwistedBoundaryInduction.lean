import WeylLib.TwistedMonomial

/-!
Induction from finite graded spaces. Each vector has a copy on each
boundary site, and transport uses the transgression of the original twist.
-/
namespace WeylLib.Cohomology.TwistedDouble.Induction
open CategoryTheory MonoidalCategory Graded Twist Topo
noncomputable section
variable {G : Type} [Group G] {ω : Twist G} [Fintype G] [DecidableEq G]
variable (V : Graded ω)

def space : Graded ω where
  I := V.I × G
  deg i := conjugate (V.deg i.1) i.2

def basis : Monomial ω where
  V := space V
  move i x := (i.1,i.2*x)
  c i x := ω.theta (V.deg i.1) i.2 x
  one i := by simp; rfl
  mul i x y := by simp [mul_assoc]; rfl
  shift i x := (twice (V.deg i.1) i.2 x).symm
  projective i x y := ω.theta_cocycle (V.deg i.1) i.2 x y

def obj : TwistedDouble ω := (basis V).obj

theorem act_eq (x : G) (i j : V.I) (s t : G) :
    act (obj V) x (i,s) (j,t) = if (i,s*x) = (j,t) then ↑(ω.theta (V.deg i) s x) else 0 :=
  (basis V).act_eq x (i,s) (j,t)

theorem regularObject (ω : Twist G) :
    obj (family ω (id : G → G)) = ω.regularObject := rfl

variable {V} {X : TwistedDouble ω}

/-- The fibre at the identity of a central map into an induced object. -/
def restrict (f : X ⟶ obj V) : X.1 ⟶ V where
  mat i j := f.f.mat i (j,1)
  preserves i j h := by
    have e : X.1.deg i = conjugate (V.deg j) 1 := f.f.preserves i _ h
    simpa [conjugate] using e

def liftMap (f : X.1 ⟶ V) : X.1 ⟶ (obj V).1 where
  mat i j := (undo X j.2 * f.mat) i j.1
  preserves i j h := by
    obtain ⟨k, _, ne⟩ := Finset.exists_ne_zero_of_sum_ne_zero
      (show ∑ k, undo X j.2 i k * f.mat k j.1 ≠ 0 from h)
    rw [undo_shift X _ _ _ (left_ne_zero_of_mul ne), f.preserves _ _ (right_ne_zero_of_mul ne)]
    rfl

omit [Fintype G] [DecidableEq G] in
theorem transport (f : X.1 ⟶ V) (x s : G) (i : X.1.I) (j : V.I) :
    (act X x * (undo X (s*x) * f.mat)) i j =
      (undo X s * f.mat) i j * (ω.theta (V.deg j) s x : ℂ) := by
  have h : act X s * (act X x * (undo X (s*x) * f.mat)) =
      Matrix.of fun k l => f.mat k l * (ω.theta (V.deg l) s x : ℂ) := by
    rw [← Matrix.mul_assoc]
    ext k l
    calc
      _ = (ω.theta (X.1.deg k) s x : ℂ) *
          (act X (s*x) * (undo X (s*x) * f.mat)) k l := by
        rw [Matrix.mul_apply,Matrix.mul_apply, Finset.mul_sum]
        simp only [projective, mul_assoc]
      _ = _ := by
        rw [← Matrix.mul_assoc, act_undo, Matrix.one_mul, Matrix.of_apply]
        by_cases e : f.mat k l = 0
        · simp [e]
        rw [f.preserves _ _ e, mul_comm]
  have q := congrArg (undo X s * ·) h
  rw [← Matrix.mul_assoc, mul_eq_one_comm.mp (act_undo X s), Matrix.one_mul] at q
  rw [q,Matrix.mul_apply,Matrix.mul_apply, Finset.sum_mul]
  simp only [Matrix.of_apply, mul_assoc]

theorem push (f : X.1 ⟶ (obj V).1) (x s : G) (i : X.1.I) (j : V.I) :
    (f.mat * act (obj V) x) i (j,s*x) = f.mat i (j,s) * (ω.theta (V.deg j) s x : ℂ) := by
  change (∑ k : V.I × G, f.mat i k * act (obj V) x k (j,s*x)) = _
  rw [Fintype.sum_eq_single (j,s)]
  · simp [act_eq]
  · rintro ⟨k,t⟩ ne
    have nz : (k,t*x) ≠ (j,s*x) := by simpa using ne
    rw [act_eq, ite_eq_right nz,mul_zero]

def lift (f : X.1 ⟶ V) : X ⟶ obj V where
  f := liftMap f
  comm := (commute _ _ _).mpr (by
    intro x
    ext i ⟨j,t⟩
    obtain ⟨s,rfl⟩ := (Equiv.mulRight x).surjective t
    rw [show (Equiv.mulRight x) s = s*x from rfl, push]
    exact (transport f x s i j).symm)

theorem restrict_lift (f : X.1 ⟶ V) : restrict (lift f) = f := by
  have one : undo X 1 = 1 := by simpa [act_one] using act_undo X 1
  apply Map.ext
  intro i j
  change (undo X 1 * f.mat) i j = f.mat i j
  rw [one, Matrix.one_mul]

theorem lift_restrict (f : X ⟶ obj V) : lift (restrict f) = f := by
  apply Center.ext
  apply Map.ext
  rintro i ⟨j,s⟩
  have q (k : X.1.I) : (act X s * f.f.mat) k (j,s) = (restrict f).mat k j := by
    rw [← (commute _ _ _).mp f.comm s]
    simpa [theta_start,restrict] using push (X:=X) (V:=V) f.f s 1 k j
  change (undo X s * (restrict f).mat) i j = _
  calc
    _ = (undo X s * (act X s * f.f.mat)) i (j,s) := by
      erw [Matrix.mul_apply,Matrix.mul_apply]
      exact Finset.sum_congr rfl (fun k _ => congrArg (_ * ·) (q k).symm)
    _ = _ := by rw [← Matrix.mul_assoc, mul_eq_one_comm.mp (act_undo X s), Matrix.one_mul]

def homEquiv (X : TwistedDouble ω) (V : Graded ω) : (X ⟶ obj V) ≃ₗ[ℂ] (X.1 ⟶ V) where
  toFun := restrict
  invFun := lift
  left_inv := lift_restrict
  right_inv := restrict_lift
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

theorem ext {f g : X ⟶ obj V} (h : ∀ i j, f.f.mat i (j,1) = g.f.mat i (j,1)) : f = g :=
  (homEquiv X V).injective (Map.ext h)

end
end WeylLib.Cohomology.TwistedDouble.Induction
