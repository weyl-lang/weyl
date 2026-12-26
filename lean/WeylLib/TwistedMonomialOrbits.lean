import WeylLib.TwistedMonomial

/-! Hom coordinates on a monomial action. A matrix entry can be nonzero
precisely on a degree-preserving orbit with trivial stabilizer character.
Choosing one position on each such orbit gives free coordinates. -/
namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory
noncomputable section
variable {G P : Type} [Group G]

structure EntrySystem (G P : Type) [Group G] where
  ok : P → Prop
  move : P → G → P
  ratio : P → G → ℂˣ
  one : ∀ p, move p 1 = p
  mul : ∀ p x y, move (move p x) y = move p (x*y)
  shift : ∀ p x, ok p → ok (move p x)
  cocycle : ∀ p x y, ok p → ratio p x * ratio (move p x) y = ratio p (x*y)

namespace EntrySystem
variable (E : EntrySystem G P)

def Live (p : P) : Prop :=
  E.ok p ∧ ∀ x, E.move p x = p → E.ratio p x = 1

def Compatible (f : P → ℂ) : Prop :=
  (∀ p, f p ≠ 0 → E.ok p) ∧ ∀ p x, f (E.move p x) = (E.ratio p x : ℂ) * f p

theorem live {f : P → ℂ} (hf : E.Compatible f) {p : P} (h : f p ≠ 0) : E.Live p := by
  refine ⟨hf.1 _ h,fun x hx => Units.ext (mul_right_cancel₀ h ?_)⟩
  rw [← hf.2,hx,Units.val_one,one_mul]

theorem move_live {p : P} (h : E.Live p) (x : G) : E.Live (E.move p x) := by
  refine ⟨E.shift _ _ h.1,fun y hy => mul_left_cancel (a := E.ratio p x) ?_⟩
  have e : E.move p (x*y*x⁻¹) = p := by rw [← E.mul,← E.mul,hy,E.mul,mul_inv_cancel,E.one]
  rw [E.cocycle _ _ _ h.1,mul_one]
  have t := E.cocycle p (x*y*x⁻¹) x h.1
  rw [e,h.2 _ e,one_mul,inv_mul_cancel_right] at t
  exact t.symm

variable {E} {J : Type} {r : J → P}

structure Representatives (E : EntrySystem G P) (r : J → P) : Prop where
  valid : ∀ j, E.Live (r j)
  distinct : ∀ i j x, E.move (r i) x = r j → i=j
  cover : ∀ p, E.Live p → ∃ i x, E.move (r i) x = p

namespace Representatives
variable (R : E.Representatives r)
include R

theorem coefficient {i j : J} {x y : G} (e : E.move (r i) x = E.move (r j) y)
    (v : J → ℂ) : (E.ratio (r i) x : ℂ) * v i = (E.ratio (r j) y : ℂ) * v j := by
  have h : E.move (r i) (x*y⁻¹) = r j := by rw [← E.mul,e,E.mul,mul_inv_cancel,E.one]
  obtain rfl := R.distinct _ _ _ h
  have t := E.cocycle (r i) (x*y⁻¹) y (R.valid i).1
  rw [h,(R.valid i).2 _ h,one_mul,inv_mul_cancel_right] at t
  rw [t]

theorem extend (v : J → ℂ) :
    ∃ f, E.Compatible f ∧ ∀ j, f (r j) = v j := by
  classical
  let f (p : P) : ℂ := if h : E.Live p then
    let i := (R.cover p h).choose
    (E.ratio (r i) (R.cover p h).choose_spec.choose : ℂ) * v i
    else 0
  have eval (j : J) (x : G) : f (E.move (r j) x) = (E.ratio (r j) x : ℂ) * v j := by
    let h := E.move_live (R.valid j) x
    unfold f
    rw [dite_eq_left h]
    exact R.coefficient (R.cover _ h).choose_spec.choose_spec v
  refine ⟨f,⟨?_,?_⟩,?_⟩
  · intro p ne
    by_cases h : E.Live p
    · exact h.1
    · exact (ne (dite_eq_right h)).elim
  · intro p y
    by_cases h : E.Live p
    · obtain ⟨j,x,rfl⟩ := R.cover _ h
      rw [E.mul,eval,eval,← E.cocycle _ _ _ (R.valid j).1,Units.val_mul,mul_comm _ (E.ratio _ _ : ℂ),mul_assoc]
    · have ne : ¬ E.Live (E.move p y) := fun hl => h (by
        simpa only [E.mul,mul_inv_cancel,E.one] using E.move_live hl y⁻¹)
      simp only [f,dite_eq_right ne,dite_eq_right h,mul_zero]
  · intro j
    simpa only [E.one,(R.valid j).2 1 (E.one _),Units.val_one,one_mul] using eval j 1

theorem rank [Fintype J] {M : Type} [AddCommGroup M] [Module ℂ M]
    (coords : M →ₗ[ℂ] (P → ℂ)) (inj : Function.Injective coords)
    (compatible : ∀ m, E.Compatible (coords m))
    (build : ∀ f, E.Compatible f → ∃ m, coords m = f) :
    Module.finrank ℂ M = Fintype.card J := by
  let ev : M →ₗ[ℂ] (J → ℂ) := {
    toFun m j := coords m (r j)
    map_add' a b := by funext j; simp
    map_smul' a b := by funext j; simp }
  have hinj : Function.Injective ev := by
    apply (injective_iff_map_eq_zero _).mpr
    intro m h
    apply inj
    rw [map_zero]
    funext p
    by_contra ne
    obtain ⟨j,x,rfl⟩ := R.cover _ (E.live (compatible m) ne)
    exact ne ((compatible m).2 _ x |>.trans (by rw [show coords m (r j) = 0 from congrFun h j,mul_zero]; rfl))
  have surj : Function.Surjective ev := by
    intro v
    obtain ⟨f,hf,hv⟩ := R.extend v
    obtain ⟨m,hm⟩ := build f hf
    exact ⟨m,funext fun j => (congrFun hm _).trans (hv j)⟩
  exact (LinearEquiv.ofBijective ev ⟨hinj,surj⟩).finrank_eq.trans (Module.finrank_pi _)

end Representatives
end EntrySystem
end
end WeylLib.Cohomology.TwistedDouble
