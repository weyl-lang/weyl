import WeylLib.DoubleLiftAbelianChart
import WeylLib.DoubleLiftAbelianTransport

/-! Reflection of the subgroup characters and scalar basis changes.
The orders of the two subgroup cocycles may differ. All comparisons take
place in a common group of roots of unity, with an explicit embedding of
each of the three coefficient groups. -/
namespace WeylLib.Topo.DoubleRep.AbelianChart
open CategoryTheory BoundaryData RibbonCheck
open WeylLib.Ribbon.Loop
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {n r m : ℕ}
  {C : AbelianChart G r n} {v : TraceInput G r} {phi : Value}
  (rel : Scalar.eval (root n : ℂ) phi + (root n : ℂ) ^ phi.length = 0)
  (pos : 0 < phi.length) (h : C.Valid v phi m) (e : Fin m ≃ G)
local notation "S" => spectrum rel pos h e

def waves (B : BoundaryData G) (d : ℕ) (hd : d ≠ 0)
    (f : G → G → ℕ) (omega : ∀ x y, (B.ω x y : ℂ) = ray (n*d) (f x y))
    (label : Fin m → Fin r) (prod : Fin m → Fin m → Fin m)
    (inj : Function.Injective label) (member : ∀ a, C.flux (label a) ∈ B.H)
    (restrict : ∀ a t, t ∈ B.H →
      (d*C.log (label a) t + f t (C.flux (label a))) % (n*d) =
      f (C.flux (label a)) t % (n*d))
    (product : ∀ a b, label (prod a b) = C.prod (label a) (label b)) : (S).Waves B m where
  card := (Fintype.card_fin _).symm.trans (Fintype.card_congr e)
  label := label
  injective := inj
  x a := ⟨_,member a⟩
  flux _ := rfl
  restrict a t := by
    let x : B.H := ⟨_,member a⟩
    have comm : Commute x t := Subtype.ext (C.comm _ _)
    change ray n (C.log (label a) t) = (phase B.ω x t : ℂ)
    rw [phase_commute B.ω comm,Units.val_div_eq_div_val,eq_div_iff (Units.ne_zero _),
      omega,omega,ray_scale C.pos hd,ray_mul]
    exact ray_eq (mul_ne_zero C.pos hd) (restrict a t t.property)
  mul := prod
  product := product

variable {B D : BoundaryData G}

def change (L : (S).Lift) (W : (S).Waves B m) (V : (S).Waves D m)
    (N j d b : ℕ) (positive : N ≠ 0) (nj : n*j = N) (nd : d ≠ 0) (nb : b ≠ 0)
    (J : Fin r → Fin r → ℕ) (tensor : ∀ i k, L.J i k = ray n (J i k))
    (f g : Fin m → Fin m → ℕ)
    (aω : ∀ x y, (B.ω (W.x x) (W.x y) : ℂ) = ray (n*d) (f x y))
    (bω : ∀ x y, (D.ω (V.x x) (V.x y) : ℂ) = ray (n*b) (g x y))
    (u w : ℕ) (nu : (n*d)*u = N) (nw : (n*b)*w = N)
    (coeff : Fin m → ℕ)
    (image : ∀ x, V.label x = L.p (W.label x))
    (check : ∀ x y,
      (j*J (W.label x) (W.label y) + u*f x y + coeff (W.mul x y)) % N =
      (coeff x + coeff y + w*g x y) % N) : L.Match W V where
  image := image
  scale x := ray N (coeff x)
  ne x := ray_ne _ _
  preserves x y := by
    have scale {k l : ℕ} (hk : k ≠ 0) (eq : k*l = N) (a : ℕ) :
        ray k a = ray N (l*a) := by
      have hl : l ≠ 0 := fun h => positive (eq.symm.trans (by rw [h,mul_zero]))
      rw [ray_scale hk hl,eq]
    rw [tensor,aω,bω,scale C.pos nj,scale (mul_ne_zero C.pos nd) nu,scale (mul_ne_zero C.pos nb) nw,
      ray_mul,ray_mul,ray_mul,ray_mul]
    exact ray_eq positive (check x y)

end
end WeylLib.Topo.DoubleRep.AbelianChart
