import WeylLib.DoubleLiftChannels

/-!
# Boundary transport by Fourier duality

An invertible matrix on channels must commute with the Fourier
projectors and translated action. Multiplication changes by the
tensorator. The result is an isomorphism of monoids in DoubleRep. Both
boundaries may carry a nontrivial cocycle.
-/
namespace WeylLib.Topo.DoubleRep.BoundaryData.Channels
open CategoryTheory MonoidalCategory MonObj
open WeylLib.Ribbon.Loop
open scoped TensorProduct
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G] {B C : BoundaryData G} {n : ℕ}
  (P : B.Channels n) (Q : C.Channels n) (L : FourierLift G)
  (M V : Fin n → Fin n → ℂ)

def forward : C.V →ₗ[ℂ] B.V :=
  Q.basis.constr ℂ (fun i => ∑ a, M a i • P.vec a)

lemma forward_vec (i : Fin n) :
    P.forward Q M (Q.vec i) = ∑ a, M a i • P.vec a := by
  rw [forward,← Q.basis_eq,Module.Basis.constr_basis]

def coord (i : Fin n) := P.basis.coord i

lemma coordinate (i j : Fin n) : P.coord i (P.vec j) = if j = i then 1 else 0 := by
  rw [coord,← P.basis_eq,Module.Basis.coord_apply,Module.Basis.repr_self,Finsupp.single_apply]

lemma forward_coord (i j : Fin n) : P.coord j (P.forward Q M (Q.vec i)) = M j i := by
  simp [forward_vec,map_sum,map_smul,coordinate, mul_ite]

lemma linear_ext {x y : B.V} (h : ∀ i, P.coord i x = P.coord i y) : x = y :=
  P.basis.ext_elem h

/-- The product of channels j and k, the second translated by the key of the
first, is a multiple of channel i. -/
def hit (key : G → G) (i j k : Fin n) : Prop :=
  let u := P.move k (key (P.deg j))
  P.g j = P.g u ∧ P.mul j u = i

instance (key : G → G) (i j k : Fin n) : Decidable (P.hit key i j k) := by
  unfold hit; infer_instance

/-- Coefficient of that product. -/
def scale (key : G → G) (j k : Fin n) : ℂ :=
  let t := key (P.deg j)
  P.factor k t * (B.ω (P.elt j) (P.elt (P.move k t)) : ℂ)

structure Intertwines : Prop where
  inverse : ∀ i j, (∑ a, M a i * V j a) = if i = j then 1 else 0
  grade : ∀ i j b, (if Q.deg i = b then M j i else 0) =
    ∑ a, ∑ t, if P.move a t = j then M a i * (L.P (P.deg a) b t * P.factor a t) else 0
  equivariant : ∀ i j t, Q.factor i t * M j (Q.move i t) =
    ∑ a, if P.move a (L.proj t) = j then
      M a i * (L.phase (P.deg a) t * P.factor a (L.proj t)) else 0
  product : ∀ i j k,
    (if Q.g i = Q.g j then (C.ω (Q.elt i) (Q.elt j) : ℂ) * M k (Q.mul i j) else 0) =
      ∑ a, ∑ b, if P.hit L.key k a b then M a i * M b j * P.scale L.key a b else 0

variable {P Q L M V}

namespace Intertwines
variable (h : P.Intertwines Q L M V)

include h in
lemma inverse_comp : (Q.forward P V).comp (P.forward Q M) = LinearMap.id := by
  apply Q.ext
  intro i
  apply Q.linear_ext
  intro j
  simp only [LinearMap.comp_apply,LinearMap.id_apply,P.forward_vec,map_sum,map_smul,
    Q.forward_coord,smul_eq_mul,h.inverse,Q.coordinate]

def changeBasis (h : P.Intertwines Q L M V) : C.V ≃ₗ[ℂ] B.V :=
  LinearEquiv.ofBijective (P.forward Q M) (by
    have inj : Function.Injective (P.forward Q M) :=
      Function.LeftInverse.injective (g := Q.forward P V) (fun x => LinearMap.congr_fun h.inverse_comp x)
    exact ⟨inj,(LinearMap.injective_iff_surjective_of_finrank_eq_finrank
      ((dimension C).trans (dimension B).symm)).mp inj⟩)

def graded (_P : B.Channels n) (L : FourierLift G) (b : G) : Module.End ℂ B.V :=
  L.grade B.A.X b

def acted (_P : B.Channels n) (L : FourierLift G) (t : G) : Module.End ℂ B.V :=
  L.act B.A.X t

lemma graded_vec (b : G) (a : Fin n) :
    graded P L b (P.vec a) =
      ∑ t, (L.P (P.deg a) b t * P.factor a t) • P.vec (P.move a t) := by
  unfold graded
  erw [L.grade_apply (P.homogeneous a)]
  apply Finset.sum_congr rfl
  intro t _
  erw [P.act]
  exact smul_smul _ _ _

lemma acted_vec (t : G) (a : Fin n) :
    acted P L t (P.vec a) =
      (L.phase (P.deg a) t * P.factor a (L.proj t)) • P.vec (P.move a (L.proj t)) := by
  unfold acted
  erw [L.act_apply (P.homogeneous a),P.act]
  exact smul_smul _ _ _

include h in
lemma preserves_grade (b : G) :
    (P.forward Q M).comp (C.A.X.data.grade b) = (L.grade B.A.X b).comp (P.forward Q M) := by
  apply Q.ext
  intro i
  apply P.linear_ext
  intro j
  change P.coord j (P.forward Q M (C.A.X.data.grade b (Q.vec i))) =
    P.coord j (graded P L b (P.forward Q M (Q.vec i)))
  erw [Q.grade]
  simp only [apply_ite,map_zero,P.forward_coord,h.grade]
  rw [P.forward_vec]
  simp only [map_sum,map_smul,graded_vec,P.coordinate,smul_eq_mul,mul_ite,mul_zero,_root_.mul_one,
    Finset.mul_sum]

include h in
lemma preserves_act (t : G) :
    (P.forward Q M).comp (C.A.X.data.act t) = (L.act B.A.X t).comp (P.forward Q M) := by
  apply Q.ext
  intro i
  apply P.linear_ext
  intro j
  change P.coord j (P.forward Q M (C.A.X.data.act t (Q.vec i))) =
    P.coord j (acted P L t (P.forward Q M (Q.vec i)))
  erw [Q.act]
  simp only [map_smul,smul_eq_mul,P.forward_coord,h.equivariant]
  rw [P.forward_vec]
  simp only [map_sum,map_smul,acted_vec,P.coordinate,smul_eq_mul,mul_ite,mul_zero,_root_.mul_one]

def iso (h : P.Intertwines Q L M V) : C.A.X ≅ L.functor.obj B.A.X :=
  isoOfEquiv h.changeBasis (maps_of_comp (X := C.A.X) (Y := L.functor.obj B.A.X) (P.forward Q M) h.preserves_grade h.preserves_act)

def twisted (B : BoundaryData G) (L : FourierLift G) : B.V ⊗[ℂ] B.V →ₗ[ℂ] B.V :=
  (lin μ[B.A.X]).comp (FourierLift.join B.A.X B.A.X L.key)

private lemma smul_product {X : DoubleRep G} [MonObj X] (x y : X.carrier) (r : ℂ) :
    lin μ[X] (x ⊗ₜ[ℂ] (r • y)) = r • lin μ[X] (x ⊗ₜ[ℂ] y) := by
  rw [TensorProduct.tmul_smul,map_smul]

lemma coeff (a b k : Fin n) :
    P.coord k (twisted B L (P.vec a ⊗ₜ[ℂ] P.vec b)) =
      if P.hit L.key k a b then P.scale L.key a b else 0 := by
  change P.coord k (lin μ[B.A.X] (FourierLift.join B.A.X B.A.X L.key (P.vec a ⊗ₜ[ℂ] P.vec b))) = _
  erw [FourierLift.join_apply _ (P.homogeneous _),P.act]
  erw [smul_product,P.product]
  refine (map_smul (P.coord k) _ _).trans ?_
  simp only [hit,scale,apply_ite (P.coord k),map_smul,map_zero,P.coordinate,smul_eq_mul]
  split_ifs <;> simp_all

def transport (h : P.Intertwines Q L M V) :
    Mon.mk C.A.X ≅ L.functor.mapMon.obj (Mon.mk B.A.X) := by
  apply algebraIso h.iso
  apply eq_of_lin
  apply Q.tensor_ext
  intro i j
  change P.forward Q M (lin μ[C.A.X] (Q.vec i ⊗ₜ[ℂ] Q.vec j)) =
    twisted B L
      (TensorProduct.map (P.forward Q M) (P.forward Q M) (Q.vec i ⊗ₜ[ℂ] Q.vec j))
  apply P.linear_ext
  intro k
  rw [Q.product,TensorProduct.map_tmul]
  simp only [apply_ite,map_smul,map_zero,smul_eq_mul,P.forward_coord,h.product]
  rw [P.forward_vec,P.forward_vec,TensorProduct.sum_tmul]
  simp only [TensorProduct.tmul_sum,
    TensorProduct.smul_tmul,TensorProduct.tmul_smul,map_sum,map_smul,coeff,smul_eq_mul,
    mul_ite,mul_zero,_root_.mul_one]
  apply Finset.sum_congr rfl
  intro a _
  apply Finset.sum_congr rfl
  intro b _
  split_ifs <;> ring

end Intertwines
end
end WeylLib.Topo.DoubleRep.BoundaryData.Channels
