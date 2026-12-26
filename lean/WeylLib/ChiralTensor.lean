import WeylLib.ChiralSimple
import Mathlib.CategoryTheory.Monoidal.Transport
import Mathlib.CategoryTheory.Monoidal.Braided.Basic

/-!
Tensor products in the split category, allowing arbitrary complex
multiplicity spaces rather than only direct sums in a chosen basis.
-/
namespace WeylLib.Chiral.Symbols
open CategoryTheory
open scoped TensorProduct
noncomputable section
variable {L : Type} [Fintype L] [DecidableEq L] (D : Symbols L)

abbrev Routes (c : L) := {p : L × L // D.N p.1 p.2 c = true}
abbrev Wire (X Y : Family L) (c : L) (p : D.Routes c) :=
  X p.val.1 ⊗[ℂ] Y p.val.2

def pair (X Y : Family L) : Family L :=
  fun c => FGModuleCat.of ℂ (∀ p, D.Wire X Y c p)

variable (X Y Z : Family L) (a b c : L)

/-- Include a trivalent tensor in its output multiplicity space. -/
def node : X a →ₗ[ℂ] Y b →ₗ[ℂ] D.pair X Y c :=
  if h : D.N a b c = true then
    LinearMap.mk₂ ℂ (fun x y =>
      Pi.single (M := D.Wire X Y c) ⟨(a,b),h⟩ (x ⊗ₜ[ℂ] y))
      (by intros; rw [TensorProduct.add_tmul,Pi.single_add]; rfl)
      (by intros; rw [← TensorProduct.smul_tmul',Pi.single_smul]; rfl)
      (by intros; rw [TensorProduct.tmul_add,Pi.single_add]; rfl)
      (by intros; rw [TensorProduct.tmul_smul,Pi.single_smul]; rfl)
  else 0

theorem node_true (h : D.N a b c = true) (x : X a) (y : Y b) :
    D.node X Y a b c x y =
      Pi.single (M := D.Wire X Y c) ⟨(a,b),h⟩ (x ⊗ₜ[ℂ] y) := by
  unfold node
  erw [dite_eq_left h]
  rfl

theorem node_false (h : D.N a b c = false) (x : X a) (y : Y b) :
    D.node X Y a b c x y = 0 := by
  unfold node
  erw [dite_eq_right (Bool.eq_false_iff.mp h)]
  rfl

variable {X Y Z}
variable {V : Type} [AddCommGroup V] [Module ℂ V]

def combine (μ : ∀ a b, X a →ₗ[ℂ] Y b →ₗ[ℂ] V) : D.pair X Y c →ₗ[ℂ] V :=
  ∑ p : D.Routes c, (TensorProduct.lift (μ p.val.1 p.val.2)).comp
    (LinearMap.proj (φ := D.Wire X Y c) p)

theorem combine_node (μ : ∀ a b, X a →ₗ[ℂ] Y b →ₗ[ℂ] V)
    (h : D.N a b c = true) (x : X a) (y : Y b) :
    D.combine c μ (D.node X Y a b c x y) = μ a b x y := by
  rw [node_true _ _ _ _ _ _ h]
  change (∑ p : D.Routes c, (TensorProduct.lift (μ p.val.1 p.val.2)).comp
    (LinearMap.proj (φ := D.Wire X Y c) p)) _ = _
  rw [LinearMap.sum_apply, Finset.sum_eq_single_of_mem (⟨(a,b),h⟩ : D.Routes c)
    (Finset.mem_univ _) (by
      intro q _ hq
      rw [LinearMap.comp_apply,LinearMap.proj_apply,Pi.single_eq_of_ne hq,map_zero])]
  rw [LinearMap.comp_apply,LinearMap.proj_apply,Pi.single_eq_same]
  rfl

theorem induction (u : D.pair X Y c) {P : D.pair X Y c → Prop}
    (zero : P 0) (add : ∀ x y, P x → P y → P (x+y))
    (pure : ∀ a b, D.N a b c = true → ∀ x y, P (D.node X Y a b c x y)) : P u := by
  have split : ∑ p : D.Routes c, Pi.single p (u p) = u := Finset.univ_sum_single _
  rw [← split]
  apply Finset.sum_induction _ _ add zero
  rintro ⟨⟨a,b⟩,h⟩ _
  let p : D.Routes c := ⟨(a,b),h⟩
  change P (Pi.single (M := D.Wire X Y c) p (u p))
  induction (u p) using TensorProduct.inductionOn with
  | add x y hx hy => rw [Pi.single_add]; exact add _ _ hx hy
  | tmul x y => rw [← node_true _ _ _ _ _ _ h]; exact pure a b h x y

def app (f : X ⟶ Y) (a : L) := (f a).hom.hom

omit [Fintype L] [DecidableEq L] in
theorem app_id (x : X a) : app (𝟙 X) a x = x := rfl

omit [Fintype L] [DecidableEq L] in
theorem app_comp (f : X ⟶ Y) (g : Y ⟶ Z) (x : X a) :
    app (f ≫ g) a x = app g a (app f a x) := rfl

omit [Fintype L] [DecidableEq L] in
theorem ext {f g : X ⟶ Y} (h : ∀ i x, app f i x = app g i x) : f = g := by
  funext i
  apply FGModuleCat.hom_ext
  exact LinearMap.ext (h i)

variable {D}
theorem pair_ext {f g : D.pair X Y ⟶ Z}
    (h : ∀ a b c, D.N a b c = true → ∀ x y,
      app f c (D.node X Y a b c x y) = app g c (D.node X Y a b c x y)) :
    f = g := by
  apply ext
  intro c u
  induction u using D.induction c with
  | zero => simp
  | add x y hx hy => simp [hx,hy]
  | pure a b he x y => exact h a b c he x y

variable (D) {X' Y' : Family L}

def liftPair (μ : ∀ a b c, X a →ₗ[ℂ] Y b →ₗ[ℂ] Z c) : D.pair X Y ⟶ Z :=
  fun c => FGModuleCat.ofHom (D.combine c fun a b => μ a b c)

theorem liftPair_node (μ : ∀ a b c, X a →ₗ[ℂ] Y b →ₗ[ℂ] Z c)
    (h : D.N a b c = true) (x : X a) (y : Y b) :
    app (D.liftPair μ) c (D.node X Y a b c x y) = μ a b c x y :=
  D.combine_node a b c (fun i j => μ i j c) h x y

def tensorMaps (f : X ⟶ X') (g : Y ⟶ Y') (a b c : L) :
    X a →ₗ[ℂ] Y b →ₗ[ℂ] D.pair X' Y' c :=
  LinearMap.mk₂ ℂ (fun x y => D.node X' Y' a b c (app f a x) (app g b y))
    (by intros; simp) (by intros; simp) (by intros; simp) (by intros; simp)

def tensor (f : X ⟶ X') (g : Y ⟶ Y') : D.pair X Y ⟶ D.pair X' Y' :=
  D.liftPair (D.tensorMaps f g)

theorem tensor_node (f : X ⟶ X') (g : Y ⟶ Y') (x : X a) (y : Y b) :
    app (D.tensor f g) c (D.node X Y a b c x y) =
      D.node X' Y' a b c (app f a x) (app g b y) := by
  cases he : D.N a b c
  · simp [node_false _ _ _ _ _ _ he]
  · exact D.liftPair_node a b c (D.tensorMaps f g) he x y

end
end WeylLib.Chiral.Symbols
