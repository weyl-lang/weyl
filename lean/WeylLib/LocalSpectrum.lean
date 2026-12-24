import WeylLib.Topo

namespace WeylLib.Topo

open CategoryTheory CategoryTheory.Limits MonoidalCategory MonObj

universe v u

namespace CondensableAlgebra
noncomputable section
variable {C : Type u} [F : FusionCategory.{v} C] [BraidedCategory C] (A : CondensableAlgebra C)

def branch (i : Fin F.rank) (M : A.Modules) :=
  Module.finrank ℂ (F.representative i ⟶ M.X)

def weight (M : A.Modules) : ℝ := F.fpdim M.X / F.fpdim A.X

variable (closed : IsAlgClosed ℂ)

include closed in
theorem restriction (M : A.Modules) :
    F.fpdim M.X = ∑ i, (A.branch i M : ℝ) * F.fpdim (F.representative i) :=
  FusionCategory.dim_by_channels closed M.X

attribute [local instance] FusionCategory.homFinite

theorem positive : 0 < F.fpdim A.X := by
  obtain ⟨n,f,⟨e⟩⟩ := F.decompose A.X
  rw [F.dim_iso e,F.dim_sum]
  have h : Nonempty (Fin n) := by
    by_contra! z
    have t := A.connected
    rw [(Linear.homCongr ℂ (Iso.refl _) e).finrank_eq,(FusionCategory.toSum _ _).finrank_eq,
      Module.finrank_pi_fintype] at t
    simp at t
  exact Finset.sum_pos (fun i _ => F.dim_positive (f i)) Finset.univ_nonempty

structure FreeResolution (M : A.Modules) (X : C) where
  n : ℕ
  inc : Fin n → (M ⟶ A.freeObj X)
  proj : Fin n → (A.freeObj X ⟶ M)
  orthogonal : ∀ i j, (inc i).hom ≫ (proj j).hom = if i = j then 𝟙 M.X else 0

structure Branching where
  rank : ℕ
  obj : Fin rank → A.Modules
  pieces : ∀ i j, A.FreeResolution (obj j) (F.representative i)
  schur : ∀ j k (f : obj j ⟶ obj k), j ≠ k → f.hom = 0
  scalar : ∀ j (f : obj j ⟶ obj j), ∃ z : ℂ, f.hom = z • 𝟙 (obj j).X
  nonzero : ∀ j, 𝟙 (obj j).X ≠ 0
  complete : ∀ i, ∑ j, ∑ a, ((pieces i j).proj a).hom ≫ ((pieces i j).inc a).hom =
    𝟙 (A.freeObj (F.representative i)).X

namespace Branching
variable {A} (D : A.Branching)
open Preadditive

theorem count (i : Fin F.rank) (j : Fin D.rank) :
    A.branch i (D.obj j) = (D.pieces i j).n := by
  let X := F.representative i
  let M := D.obj j
  let P := D.pieces i j
  let v := fun a => A.freeHom X M (P.proj a)
  let E : (X ⟶ M.X) →ₗ[ℂ] ((A.freeObj X).X ⟶ M.X) := {
    toFun f := A.X ◁ f ≫ γ[A.X,M.X]
    map_add' := by intro f g; simp [MonoidalPreadditive.whiskerLeft_add,add_comp]
    map_smul' := by intro z f; simp }
  have ev (a) : E (v a) = (P.proj a).hom :=
    congrArg Mod.Hom.hom ((A.freeHom X M).symm_apply_apply (P.proj a))
  have independent : LinearIndependent ℂ v := by
    rw [Fintype.linearIndependent_iff]
    intro z hz a
    have t := congrArg (fun f => (P.inc a).hom ≫ E f) hz
    simp only [map_sum,map_smul,ev,comp_sum,Linear.comp_smul,P.orthogonal,
      smul_ite,smul_zero,Finset.sum_ite_eq,Finset.mem_univ,ite_true,map_zero,comp_zero] at t
    exact (smul_eq_zero.mp t).resolve_right (D.nonzero j)
  have span : ⊤ ≤ Submodule.span ℂ (Set.range v) := by
    intro f _
    let g := A.extend X M f
    let u : X ⟶ (A.freeObj X).X := (λ_ X).inv ≫ η[A.X] ▷ X
    have eq : f = u ≫ 𝟙 (A.freeObj X).X ≫ g.hom := by
      rw [Category.id_comp]
      exact ((A.freeHom X M).apply_symm_apply f).symm.trans (Category.assoc _ _ _).symm
    rw [eq,← D.complete i,sum_comp,comp_sum]
    apply Submodule.sum_mem
    intro k _
    rw [sum_comp,comp_sum]
    apply Submodule.sum_mem
    intro a _
    rw [Category.assoc _ _ g.hom]
    by_cases h : k = j
    · subst k
      obtain ⟨z,hz⟩ := D.scalar j ((P.inc a) ≫ g)
      change (P.inc a).hom ≫ g.hom = z • 𝟙 M.X at hz
      change u ≫ (P.proj a).hom ≫ (P.inc a).hom ≫ g.hom ∈ Submodule.span ℂ (Set.range v)
      rw [hz,Linear.comp_smul,Category.comp_id,Linear.comp_smul]
      exact Submodule.smul_mem _ z (Submodule.subset_span ⟨a,(Category.assoc _ _ _).symm⟩)
    · have z := D.schur k j ((D.pieces i k).inc a ≫ g) h
      change ((D.pieces i k).inc a).hom ≫ g.hom = 0 at z
      rw [z,comp_zero,comp_zero]
      exact Submodule.zero_mem _
  exact (Module.finrank_eq_card_basis (Module.Basis.mk independent span)).trans (Fintype.card_fin _)

theorem induction (i : Fin F.rank) :
    F.fpdim A.X * F.fpdim (F.representative i) =
      ∑ j, (A.branch i (D.obj j) : ℝ) * F.fpdim (D.obj j).X := by
  classical
  let I := Σ j, Fin (D.pieces i j).n
  let Z := (A.freeObj (F.representative i)).X
  let T (p : I) := (D.obj p.1).X
  let u (p : I) : T p ⟶ Z := ((D.pieces i p.1).inc p.2).hom
  let v (p : I) : Z ⟶ T p := ((D.pieces i p.1).proj p.2).hom
  have diag (p : I) : u p ≫ v p = 𝟙 _ :=
    ((D.pieces i p.1).orthogonal _ _).trans (ite_eq_left rfl)
  have off (p q : I) (hne : p ≠ q) : u p ≫ v q = 0 := by
    obtain ⟨j,a⟩ := p
    obtain ⟨k,b⟩ := q
    by_cases h : j = k
    · subst k
      exact ((D.pieces i j).orthogonal a b).trans
        (ite_eq_right (fun e => hne (congrArg (Sigma.mk j) e)))
    · exact D.schur j k ((D.pieces i j).inc a ≫ (D.pieces i k).proj b) h
  let e := (Fintype.equivFin I).symm
  let b : Bicone (T ∘ e) := {
    pt := Z
    ι := fun j => u (e j)
    π := fun j => v (e j)
    ι_π := by
      intro j k
      split
      · subst k; exact diag _
      · next ne => exact off _ _ (fun h => ne (e.injective h)) }
  have total : ∑ j, b.π j ≫ b.ι j = 𝟙 b.pt := by
    refine (Equiv.sum_comp e (fun p => v p ≫ u p)).trans ?_
    rw [Fintype.sum_sigma]
    exact D.complete i
  let iso := biproduct.uniqueUpToIso _ (isBilimitOfTotal b total)
  rw [← F.dim_tensor]
  change F.fpdim Z = _
  rw [F.dim_iso iso,F.dim_sum]
  refine (Equiv.sum_comp e (fun p => F.fpdim (T p))).trans ?_
  rw [Fintype.sum_sigma]
  simp [T,D.count]

include closed in
theorem module_dimension :
    (∑ j, A.weight (D.obj j) ^ 2) * F.fpdim A.X =
      ∑ i, F.fpdim (F.representative i) ^ 2 := by
  have ne := A.positive.ne'
  have sum : ∑ j, F.fpdim (D.obj j).X ^ 2 =
      F.fpdim A.X * ∑ i, F.fpdim (F.representative i) ^ 2 := by
    calc
      _ = ∑ j, ∑ i, F.fpdim (F.representative i) *
          ((A.branch i (D.obj j) : ℝ) * F.fpdim (D.obj j).X) := by
        apply Finset.sum_congr rfl
        intro j _
        rw [sq]
        conv => lhs; lhs; rw [A.restriction closed]
        rw [Finset.sum_mul]
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = _ := by
        rw [Finset.sum_comm,Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro i _
        rw [← Finset.mul_sum,← D.induction i]
        ring
  simp only [weight,div_pow,← Finset.sum_div,sum]
  field_simp

end Branching

def SplitsOver (M : A.Modules) {n : ℕ} (T : Fin n → A.Modules) : Prop :=
  ∃ (m : ℕ) (f : Fin m → Fin n) (u : ∀ k, T (f k) ⟶ M) (v : ∀ k, M ⟶ T (f k)),
    (∑ k, (v k).hom ≫ (u k).hom) = 𝟙 M.X ∧
    (∀ k, (u k).hom ≫ (v k).hom = 𝟙 (T (f k)).X) ∧
    ∀ k l, k ≠ l → (u k).hom ≫ (v l).hom = 0

structure LocalSpectrum where
  rank : ℕ
  obj : Fin rank → A.Local
  scalar : IsAlgClosed ℂ → ∀ j (f : (obj j).obj ⟶ (obj j).obj), ∃ z : ℂ, f.hom = z • 𝟙 _
  vacuum : Fin rank
  unit : (obj vacuum).obj = Mod.regular A.X
  positive : ∀ j, 0 < A.weight (obj j).obj
  nonzero : ∀ j, 𝟙 (obj j).obj.X ≠ 0
  schur : ∀ j k, j ≠ k → ∀ f : (obj j).obj ⟶ (obj k).obj, f.hom = 0
  complete : ∀ M : A.Local, A.SplitsOver M.obj (fun j => (obj j).obj)

namespace LocalSpectrum
variable {A} (D : A.LocalSpectrum)

theorem isolated (j : Fin D.rank) (ne : j ≠ D.vacuum) :
    Module.finrank ℂ (𝟙_ C ⟶ (D.obj j).obj.X) = 0 := by
  apply finrank_zero_iff_forall_zero.mpr
  intro f
  let M := (D.obj j).obj
  let u : Mod.regular A.X ⟶ A.freeObj (𝟙_ C) := Mod.Hom.mk' (ρ_ A.X).inv (by
    change μ[A.X] ≫ (ρ_ A.X).inv =
      A.X ◁ (ρ_ A.X).inv ≫ (α_ A.X A.X _).inv ≫ μ[A.X] ▷ _
    rw [rightUnitor_inv_naturality]
    monoidal)
  have h : ∀ g : Mod.regular A.X ⟶ M, g.hom = 0 := by
    have t := D.schur D.vacuum j (Ne.symm ne)
    rw [D.unit] at t
    exact t
  have z := h (u ≫ A.extend _ M f)
  change (ρ_ A.X).inv ≫ (A.extend _ M f).hom = 0 at z
  have y := (A.freeHom _ M).apply_symm_apply f
  change (λ_ _).inv ≫ η[A.X] ▷ _ ≫ (A.extend _ M f).hom = f at y
  rw [← y,← Iso.hom_inv_id_assoc (ρ_ A.X) (A.extend _ M f).hom,z]
  simp

def dimension := ∑ j, A.weight (D.obj j).obj ^ 2

theorem vacuum_weight : A.weight (D.obj D.vacuum).obj = 1 := by
  rw [D.unit]
  exact div_self A.positive.ne'

theorem trivial_iff : D.dimension = 1 ↔ ∀ j, j = D.vacuum := by
  classical
  unfold dimension
  rw [← Finset.sum_erase_add _ _ (Finset.mem_univ D.vacuum),D.vacuum_weight,one_pow,
    add_eq_right,Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)]
  constructor
  · intro h j
    by_contra ne
    exact (pow_pos (D.positive j) 2).ne' (h j (Finset.mem_erase.mpr ⟨ne,Finset.mem_univ _⟩))
  · exact fun j k hk => False.elim ((Finset.mem_erase.mp hk).1 (j k))

def matrix : Matrix (Fin F.rank) (Fin D.rank) ℂ :=
  fun i j => (A.branch i (D.obj j).obj : ℂ)

section
variable (G : Type) [Group G] [Fintype G]

abbrev Torus := Matrix (Fin F.rank) (Fin D.rank) ℂ

def rotate (s : Matrix (Fin F.rank) (Fin F.rank) ℂ)
    (r : Matrix (Fin D.rank) (Fin D.rank) ℂ) (x : D.Torus) : D.Torus := s * x * r

def shear (phase : Fin F.rank → Fin D.rank → ℂ) (x : D.Torus) : D.Torus :=
  fun i j => phase i j * x i j

structure LinkTrace (s : Matrix (Fin F.rank) (Fin F.rank) ℂ)
    (r : Matrix (Fin D.rank) (Fin D.rank) ℂ) (v : Fin F.rank) where
  phase : Fin F.rank → Fin D.rank → ℂ
  norm : ∀ i j, ‖phase i j‖ = 1
  weight : Fin F.rank × Fin D.rank → ℝ
  positive : ∀ p, 0 < weight p
  row : ∀ p : Fin F.rank × Fin D.rank, s v p.1 * r p.2 D.vacuum = weight p
  square : ∀ x, D.rotate s r (D.rotate s r x) v D.vacuum = x v D.vacuum
  modular : ∀ x, D.shear phase (D.rotate s r (D.shear phase
    (D.rotate s r (D.shear phase x)))) = D.rotate s r x
  cut : ∀ i j, ∃ (n : ℕ) (e : Module.End ℂ (Fin n → ℂ)), IsIdempotentElem e ∧
    D.rotate s r D.matrix i j = LinearMap.trace ℂ _ e

namespace LinkTrace

variable {D} {s : Matrix (Fin F.rank) (Fin F.rank) ℂ}
  {r : Matrix (Fin D.rank) (Fin D.rank) ℂ} {v : Fin F.rank} (h : D.LinkTrace s r v)
include h

theorem vacuum (x : D.Torus) :
    (D.rotate s r x v D.vacuum).re = ∑ p, h.weight p * (x p.1 p.2).re := by
  simp only [rotate,Matrix.mul_apply,Finset.sum_mul,Complex.re_sum,Fintype.sum_prod_type]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  rw [mul_right_comm,h.row (i,j),Complex.re_ofReal_mul]

theorem integral (i j) : ∃ n : ℕ, D.rotate s r D.matrix i j = n := by
  obtain ⟨n,e,p,t⟩ := h.cut i j
  exact ⟨_,t.trans ((LinearMap.isProj_range_iff_isIdempotentElem e).mpr p).trace⟩

theorem fixed (unit : F.representative v ≅ 𝟙_ C)
    (twist : D.shear h.phase D.matrix = D.matrix)
    (inj : Function.Injective (D.rotate s r)) : D.rotate s r D.matrix = D.matrix := by
  have conn : D.matrix v D.vacuum = 1 := by
    unfold matrix branch
    rw [D.unit,(Linear.homCongr ℂ unit (Iso.refl _)).finrank_eq]
    exact_mod_cast A.connected
  have phase : h.phase v D.vacuum = 1 := by
    have t := congrFun (congrFun twist v) D.vacuum
    simpa [shear,conn] using t
  let y := D.rotate s r D.matrix
  have lower : 1 ≤ (y v D.vacuum).re := by
    obtain ⟨n,hn⟩ := h.integral v D.vacuum
    have pos : 0 < (y v D.vacuum).re := by
      rw [show y = D.rotate s r D.matrix from rfl,h.vacuum]
      apply Finset.sum_pos'
      · intro p _
        exact mul_nonneg (h.positive p).le (by simp [matrix])
      · refine ⟨(v,D.vacuum),Finset.mem_univ _,?_⟩
        simpa [conn] using h.positive (v,D.vacuum)
    change y v D.vacuum = _ at hn
    rw [hn,Complex.natCast_re] at pos ⊢
    exact_mod_cast (show 1 ≤ n by exact_mod_cast pos)
  have rel : D.shear h.phase (D.rotate s r (D.shear h.phase y)) = y := by
    simpa only [twist] using h.modular D.matrix
  have upper : (D.rotate s r (D.shear h.phase y) v D.vacuum).re = (y v D.vacuum).re := by
    simpa only [shear,phase,_root_.one_mul] using
      congrArg Complex.re (congrFun (congrFun rel v) D.vacuum)
  have mass : (D.rotate s r y v D.vacuum).re = 1 := by
    rw [show y = D.rotate s r D.matrix from rfl,h.square,conn,Complex.one_re]
  have bound (p : Fin F.rank × Fin D.rank) :
      (D.shear h.phase y p.1 p.2).re ≤ (y p.1 p.2).re := by
    obtain ⟨n,e⟩ := h.integral p.1 p.2
    change y p.1 p.2 = _ at e
    rw [shear,e,Complex.mul_re,Complex.natCast_re,Complex.natCast_im,mul_zero,sub_zero]
    exact mul_le_of_le_one_left (Nat.cast_nonneg _) ((Complex.re_le_norm _).trans (h.norm _ _).le)
  have total : ∑ p, h.weight p * ((y p.1 p.2).re - (D.shear h.phase y p.1 p.2).re) = 0 := by
    simp only [mul_sub,Finset.sum_sub_distrib,← h.vacuum,upper,mass]
    exact le_antisymm (sub_nonpos.mpr lower) (by
      rw [← mass,← upper,h.vacuum,h.vacuum,← Finset.sum_sub_distrib]
      exact Finset.sum_nonneg fun p _ => sub_nonneg.mpr
        (mul_le_mul_of_nonneg_left (bound p) (h.positive p).le))
  have fixed : D.shear h.phase y = y := by
    ext i j : 1
    have eq := (Finset.sum_eq_zero_iff_of_nonneg (fun p _ =>
      mul_nonneg (h.positive p).le (sub_nonneg.mpr (bound p)))).mp total (i,j) (Finset.mem_univ _)
    have re := sub_eq_zero.mp ((mul_eq_zero.mp eq).resolve_left (h.positive _).ne')
    obtain ⟨n,e⟩ := h.integral i j
    change y i j = _ at e
    have norm : ‖D.shear h.phase y i j‖ = ‖y i j‖ := by rw [shear,norm_mul,h.norm,_root_.one_mul]
    change (y i j).re = (D.shear h.phase y i j).re at re
    apply Complex.ext re.symm
    have sq := congrArg (fun z : ℝ => z ^ 2) norm
    simp only [Complex.sq_norm,Complex.normSq_apply,← re,e,Complex.natCast_im] at sq ⊢
    nlinarith
  rw [fixed] at rel
  have cancel : Function.Injective (D.shear h.phase) := by
    intro x z e
    ext i j : 1
    exact mul_left_cancel₀ (show h.phase i j ≠ 0 by
      intro zero
      simpa [zero] using h.norm i j) (congrFun (congrFun e i) j)
  exact inj (cancel (rel.trans fixed.symm))

theorem intertwines (unit : F.representative v ≅ 𝟙_ C)
    (twist : D.shear h.phase D.matrix = D.matrix)
    (u : Matrix (Fin F.rank) (Fin F.rank) ℂ) (l : Matrix (Fin D.rank) (Fin D.rank) ℂ)
    (left : u * s = 1) (right : r * l = 1) : s * D.matrix = D.matrix * l := by
  have inv : Function.LeftInverse (D.rotate u l) (D.rotate s r) := by
    intro x
    rw [rotate,rotate,← Matrix.mul_assoc,← Matrix.mul_assoc,left,Matrix.one_mul,
      Matrix.mul_assoc,right,Matrix.mul_one]
  have e := congrArg (· * l) (h.fixed unit twist inv.injective)
  rwa [rotate,Matrix.mul_assoc _ r l,right,Matrix.mul_one] at e

end LinkTrace

structure OrbitTrace where
  orbit : Fin D.rank × G ↪ Fin F.rank
  branch : ∀ i j, D.matrix i j = ∑ g : G, if i = orbit (j,g) then 1 else 0
  unit : F.representative (orbit (D.vacuum,1)) ≅ 𝟙_ C
  link : Fin F.rank → Fin F.rank → ℂ
  symmetric : ∀ i k, link i k = link k i
  vacuum : ∀ i, link (orbit (D.vacuum,1)) i = F.fpdim (F.representative i)
  charge : Fin F.rank → G →* ℂ
  shift : ∀ i j g, link i (orbit (j,g)) = charge i g * link i (orbit (j,1))
  neutral : ∀ i, (∀ g, charge i g = 1) ↔ i ∈ Set.range orbit
  total : ℝ
  total_sq : total ^ 2 = ∑ i, F.fpdim (F.representative i) ^ 2
  pos : 0 < total
  orthogonal : ∀ i k, ∑ l, star (link l i) * link l k =
    if i = k then (total : ℂ) ^ 2 else 0

variable {D G} (t : D.OrbitTrace G)

def OrbitTrace.bulk (t : D.OrbitTrace G) : Matrix (Fin F.rank) (Fin F.rank) ℂ :=
  fun i k => t.link i k / t.total

def OrbitTrace.reduced (t : D.OrbitTrace G) : Matrix (Fin D.rank) (Fin D.rank) ℂ :=
  fun i k => Fintype.card G * t.bulk (t.orbit (i,1)) (t.orbit (k,1))

theorem OrbitTrace.column (i j) : (t.bulk * D.matrix) i j =
    (∑ g, t.charge i g) * t.bulk i (t.orbit (j,1)) := by
  rw [Matrix.mul_apply]
  simp only [t.branch,Finset.mul_sum,mul_ite,_root_.mul_one,mul_zero]
  rw [Finset.sum_comm,Finset.sum_mul]
  simp only [Finset.sum_ite_eq',Finset.mem_univ,ite_true,bulk]
  exact Finset.sum_congr rfl fun g _ => by rw [t.shift,mul_div_assoc]

theorem OrbitTrace.row (k j g) :
    D.matrix (t.orbit (k,g)) j = if k = j then 1 else 0 := by
  rw [t.branch,Finset.sum_eq_single_of_mem g (Finset.mem_univ _)]
  · split_ifs with a b c
    · rfl
    · exact (b (congrArg Prod.fst (t.orbit.injective a))).elim
    · exact (a (by rw [c])).elim
    · rfl
  · intro h _ ne
    exact ite_eq_right (fun e => ne (congrArg Prod.snd (t.orbit.injective e)).symm)

theorem OrbitTrace.intertwines : t.bulk * D.matrix = D.matrix * t.reduced := by
  ext i j
  rw [t.column,Matrix.mul_apply]
  by_cases h : i ∈ Set.range t.orbit
  · obtain ⟨⟨k,g⟩,rfl⟩ := h
    have hz (k g) := (t.neutral (t.orbit (k,g))).mpr ⟨_,rfl⟩
    simp only [hz,t.row,ite_mul,_root_.one_mul,zero_mul]
    rw [Finset.sum_ite_eq,ite_eq_left (Finset.mem_univ _)]
    simp only [Finset.sum_const,Finset.card_univ,nsmul_eq_mul,_root_.mul_one,reduced,bulk]
    rw [t.symmetric,t.shift,hz,_root_.one_mul,t.symmetric]
  · have hn := mt (t.neutral i).mp h
    push Not at hn
    obtain ⟨g,hg⟩ := hn
    have zero : ∑ x, t.charge i x = 0 := by
      apply (mul_eq_zero.mp (show (t.charge i g - 1) * ∑ x, t.charge i x = 0 from ?_)).resolve_left
        (sub_ne_zero.mpr hg)
      rw [sub_mul,_root_.one_mul,Finset.mul_sum,sub_eq_zero]
      simp only [← map_mul]
      exact Equiv.sum_comp (Equiv.mulLeft g) (t.charge i)
    have ne (k g) : i ≠ t.orbit (k,g) := fun e => h ⟨_,e.symm⟩
    simp [zero,t.branch,ne]

theorem OrbitTrace.degree (closed : IsAlgClosed ℂ) (k) :
    (F.fpdim (D.obj k).obj.X : ℂ) =
      Fintype.card G * (F.fpdim (F.representative (t.orbit (k,1))) : ℂ) := by
  rw [A.restriction closed,Complex.ofReal_sum]
  simp only [Complex.ofReal_mul,Complex.ofReal_natCast]
  change ∑ i, D.matrix i k * (F.fpdim (F.representative i) : ℂ) = _
  simp only [t.branch,Finset.sum_mul,ite_mul,_root_.one_mul,zero_mul]
  rw [Finset.sum_comm]
  simp only [Finset.sum_ite_eq',Finset.mem_univ,ite_true,← t.vacuum]
  have h := (t.neutral (t.orbit (D.vacuum,1))).mpr ⟨_,rfl⟩
  conv => lhs; arg 2; ext g; rw [t.shift,h,_root_.one_mul]
  simp

include t in
theorem OrbitTrace.size (closed : IsAlgClosed ℂ) : F.fpdim A.X = Fintype.card G := by
  have h := t.degree closed D.vacuum
  rw [D.unit,F.dim_iso t.unit,F.dim_unit,Complex.ofReal_one,_root_.mul_one] at h
  exact_mod_cast h

theorem OrbitTrace.normalization (closed : IsAlgClosed ℂ) :
    (t.total / Fintype.card G) ^ 2 = D.dimension := by
  let v := t.orbit (D.vacuum,1)
  have nz : (t.total : ℂ) ≠ 0 := by exact_mod_cast t.pos.ne'
  have sq (k) : (t.bulk * t.bulk) v k = if v = k then 1 else 0 := by
    have h := t.orthogonal v k
    have real (i) : star (t.link i v) = t.link v i := by
      rw [t.symmetric i v,t.vacuum,Complex.star_def,Complex.conj_ofReal]
    simp only [real] at h
    rw [Matrix.mul_apply]
    simp only [bulk,div_mul_div_comm,← Finset.sum_div,← sq,h,ite_div,div_self (pow_ne_zero 2 nz),zero_div]
  have eq := congrArg (fun m => (t.bulk * m) v D.vacuum) t.intertwines
  rw [← Matrix.mul_assoc,← Matrix.mul_assoc, t.intertwines,Matrix.mul_apply] at eq
  simp only [sq,ite_mul,_root_.one_mul,zero_mul,Finset.sum_ite_eq,Finset.mem_univ,ite_true] at eq
  have row (k) : (D.matrix * t.reduced) v k = t.reduced D.vacuum k := by
    simp [v,Matrix.mul_apply,t.row]
  rw [Matrix.mul_apply] at eq
  simp only [row,v,t.row,ite_true] at eq
  have w (k) : (A.weight (D.obj k).obj : ℂ) = F.fpdim (F.representative (t.orbit (k,1))) := by
    rw [weight,Complex.ofReal_div,t.degree closed,t.size closed,Complex.ofReal_natCast,
      mul_div_cancel_left₀ _ (by exact_mod_cast Fintype.card_ne_zero (α := G))]
  have c : (Fintype.card G : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero (α := G)
  apply Complex.ofReal_injective
  rw [dimension,Complex.ofReal_sum,Complex.ofReal_pow,Complex.ofReal_div,Complex.ofReal_natCast]
  conv => lhs; rw [← _root_.one_mul ((_ / _) ^ 2),eq,Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro k _
  rw [Complex.ofReal_pow,w,reduced,reduced,bulk,bulk,t.symmetric _ (t.orbit (D.vacuum,1)),
    t.vacuum]
  field_simp

end

inductive TraceWitness : Matrix (Fin F.rank) (Fin F.rank) ℂ →
    Matrix (Fin D.rank) (Fin D.rank) ℂ → Fin F.rank → Prop
  | link {s u : Matrix (Fin F.rank) (Fin F.rank) ℂ}
      {l r : Matrix (Fin D.rank) (Fin D.rank) ℂ} {v : Fin F.rank}
      (h : D.LinkTrace s r v) (left : u * s = 1) (right : r * l = 1)
      (twist : D.shear h.phase D.matrix = D.matrix) : TraceWitness s l v
  | orbit {G : Type} [Group G] [Fintype G] (t : D.OrbitTrace G) :
      TraceWitness t.bulk t.reduced (t.orbit (D.vacuum,1))

theorem TraceWitness.intertwines {D : A.LocalSpectrum}
    {s : Matrix (Fin F.rank) (Fin F.rank) ℂ} {l : Matrix (Fin D.rank) (Fin D.rank) ℂ}
    {v : Fin F.rank} (w : D.TraceWitness s l v) (unit : F.representative v ≅ 𝟙_ C) :
    s * D.matrix = D.matrix * l := by
  cases w with
  | link h left right twist => exact h.intertwines unit twist _ _ left right
  | orbit t => exact t.intertwines

structure ModularData where
  bulk : Matrix (Fin F.rank) (Fin F.rank) ℂ
  localS : Matrix (Fin D.rank) (Fin D.rank) ℂ
  vacuum : Fin F.rank
  unit : F.representative vacuum ≅ 𝟙_ C
  total : ℝ
  condensed : ℝ
  total_sq : total ^ 2 = ∑ i, F.fpdim (F.representative i) ^ 2
  condensed_sq : condensed ^ 2 = D.dimension
  total_pos : 0 < total
  condensed_pos : 0 < condensed
  row : ∀ i, bulk vacuum i = (F.fpdim (F.representative i) : ℂ) / total
  entry : localS D.vacuum D.vacuum = 1 / (condensed : ℂ)
  trace : D.TraceWitness bulk localS vacuum

theorem ModularData.intertwines {D : A.LocalSpectrum} (S : D.ModularData) :
    S.bulk * D.matrix = D.matrix * S.localS := S.trace.intertwines S.unit

variable (S : D.ModularData)
include S closed

theorem local_dimension :
    D.dimension * F.fpdim A.X ^ 2 = ∑ i, F.fpdim (F.representative i) ^ 2 := by
  classical
  have h := congrFun (congrFun S.intertwines S.vacuum) D.vacuum
  rw [Matrix.mul_apply,Matrix.mul_apply,Finset.sum_eq_single_of_mem D.vacuum
    (Finset.mem_univ D.vacuum)] at h
  · have hv : D.matrix S.vacuum D.vacuum = 1 := by
      unfold matrix branch
      rw [D.unit,(Linear.homCongr ℂ S.unit (Iso.refl _)).finrank_eq]
      exact_mod_cast A.connected
    rw [hv,_root_.one_mul,S.entry] at h
    simp only [matrix,D.unit,S.row,div_mul_eq_mul_div,← Finset.sum_div] at h
    have num : ∑ i, (F.fpdim (F.representative i) : ℂ) * (A.branch i (Mod.regular A.X) : ℂ) =
        (F.fpdim A.X : ℂ) := by
      have t := A.restriction closed (Mod.regular A.X)
      rw [show F.fpdim A.X = _ from t,Complex.ofReal_sum]
      simp [mul_comm]
    rw [num,div_eq_div_iff (by exact_mod_cast S.total_pos.ne')
      (by exact_mod_cast S.condensed_pos.ne'),_root_.one_mul] at h
    have eq : F.fpdim A.X * S.condensed = S.total := by exact_mod_cast h
    rw [← S.total_sq,← S.condensed_sq,← eq,mul_pow,mul_comm]
  · intro j _ ne
    unfold matrix branch
    rw [(Linear.homCongr ℂ S.unit (Iso.refl _)).finrank_eq,D.isolated j ne,Nat.cast_zero,zero_mul]

theorem maximal_iff :
    F.fpdim A.X ^ 2 = ∑ i, F.fpdim (F.representative i) ^ 2 ↔ ∀ j, j = D.vacuum := by
  rw [← D.local_dimension closed S,← D.trivial_iff]
  constructor
  · intro h
    exact mul_right_cancel₀ (pow_pos A.positive 2).ne' (h.symm.trans (_root_.one_mul _).symm)
  · intro h
    rw [h,_root_.one_mul]

theorem lagrangian_iff :
    F.fpdim A.X ^ 2 = ∑ i, F.fpdim (F.representative i) ^ 2 ↔
      ∀ M : A.Local, A.SplitsOver M.obj (fun _ : Fin 1 => Mod.regular A.X) := by
  rw [D.maximal_iff closed S]
  constructor
  · intro h M
    have t := D.complete M
    have eq : (fun j => (D.obj j).obj) = fun _ => Mod.regular A.X := by
      funext j
      rw [h j,D.unit]
    rw [eq] at t
    obtain ⟨m,f,u,v,p,q,r⟩ := t
    exact ⟨m,fun _ => 0,u,v,p,q,r⟩
  · intro h j
    by_contra ne
    obtain ⟨m,f,u,v,p,_,_⟩ := h (D.obj j)
    have z := D.schur D.vacuum j (Ne.symm ne)
    rw [D.unit] at z
    apply D.nonzero j
    rw [← p]
    exact Finset.sum_eq_zero fun k _ => by rw [z (u k),comp_zero]

end LocalSpectrum

end
end CondensableAlgebra

end WeylLib.Topo
