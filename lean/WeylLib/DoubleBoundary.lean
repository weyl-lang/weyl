import WeylLib.DoubleFiber
import WeylLib.ModularObstructions
import Mathlib.Analysis.Complex.Polynomial.Basic
import WeylLib.BoundaryDisk

namespace WeylLib.Topo.DoubleRep

open CategoryTheory
open WeylLib.Ribbon.Loop WeylLib.Ribbon.Loop.EdgePair
noncomputable section

variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
  (H : Subgroup G) [Fintype H] (ω : H → H → ℂˣ)
  (c : ∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d))
  (norm : ∀ x, ω 1 x = 1)

omit [Fintype H] [Fintype G] [DecidableEq G] in
theorem transversal :
    Function.Bijective (fun p : (G ⧸ H) × H => p.1.out * p.2.val) :=
  by
    have proj (i : G ⧸ H) (h : H) : (↑(i.out * h.val) : G ⧸ H) = i :=
      (QuotientGroup.mk_mul_of_mem i.out h.property).trans (Quotient.out_eq' i)
    constructor
    · rintro ⟨i,a⟩ ⟨j,b⟩ e
      change i.out * a.val = j.out * b.val at e
      have eq : i = j := by rw [← proj i a,e,proj]
      subst j
      exact Prod.ext rfl (Subtype.ext (mul_left_cancel e))
    · intro g
      let i : G ⧸ H := g
      have h : i.out⁻¹*g ∈ H := QuotientGroup.eq.mp (Quotient.out_eq' i)
      exact ⟨(i,⟨_,h⟩),mul_inv_cancel_left _ _⟩

def channels : DoubleRealization (fiber G) (DoubleModule.channels H ω c) :=
  realization _ (by
    intro a b x
    change flux H a (flux H b x) = if a = b then flux H b x else 0
    ext q p
    simp only [flux_apply,mask]
    split <;> split <;> simp_all [mask])

def boundary : LagrangianAlgebra (DoubleRep G) := by
  classical
  letI := Fintype.ofFinite (G ⧸ H)
  exact DoubleRealization.fromRegular H ω c norm Quotient.out (transversal H)
    (regMaps (reg G)) (channels H ω c) inferInstance

/-- On a subgroup channel the flux acts by conjugating its own label.
The two cocycle factors coincide, including for nontrivial cocycles. -/
theorem boundary_twist :
    modular.twist.hom.app (boundary H ω c norm).X = 𝟙 _ := by
  have fixed (X : LocalOp H) (hx : X ∈ channelSpace H ω) :
      (DoubleModule.channels H ω c).twist X = X := by
    induction hx using Submodule.span_induction with
    | zero => exact map_zero _
    | add _ _ _ _ ha hb => rw [map_add,ha,hb]
    | smul _ _ _ ha => rw [map_smul,ha]
    | mem _ hx =>
      obtain ⟨⟨x,g⟩,rfl⟩ := hx
      dsimp only
      have hg : flux H (source x.val g) (channel H ω x g) = channel H ω x g := by
        rw [flux_channel H ω c,ite_eq_left rfl]
      have hx : channel H ω x g ∈ channelSpace H ω := Submodule.subset_span ⟨(x,g),rfl⟩
      rw [DoubleModule.twist_grade (DoubleModule.channels H ω c) _ hx hg]
      change rightAction H (source x.val g) (channel H ω x g) = _
      rw [right_channel H ω c,show g * source x.val g = x.val*g by simp [source,mul_assoc],
        channel_shift H ω c]
      simp [phase,source]
  change modular.twist.hom.app (ofSpace (DoubleModule.channels H ω c)) = 𝟙 _
  apply hom_ext
  intro x
  rw [twist_formula, lin_id]
  apply Subtype.ext
  have eq := fixed x.val x.property
  simp only [DoubleModule.twist, LinearMap.sum_apply] at eq ⊢
  erw [Submodule.coe_sum]
  exact eq

/-- Only bosons can occur in a subgroup boundary of the untwisted double. -/
theorem boundary_spin (t : Fin (modular (G := G)).rank → ℂ)
    (spins : ∀ i, modular.twist.hom.app ((modular (G := G)).representative i) = t i • 𝟙 _)
    (i : Fin (modular (G := G)).rank) (nonzero : (boundary H ω c norm).multiplicity i ≠ 0) :
    t i = 1 :=
  (boundary H ω c norm).spin_of_multiplicity (boundary_twist H ω c norm) t spins i nonzero

def character (X : DoubleRep G) (a t : G) :=
  LinearMap.trace ℂ X.carrier ((X.data.act t).comp (X.data.grade a))

variable {R : Type} [Fintype R] (rep : R → G)
  (cosets : Function.Bijective (fun p : R × H => rep p.1 * p.2.val))

include c cosets in
theorem character_formula [DecidablePred (· ∈ H)] (a t : G) :
    character (ofSpace (DoubleModule.channels H ω c)) a t =
      ∑ i, inducedValue H ω (source a (rep i)) (source t (rep i)) := by
  classical
  let B : Module.Basis (R × H) ℂ (channelSpace H ω) :=
    (Module.Basis.span (representative_independent H ω c rep cosets)).map
      (LinearEquiv.ofEq _ _ (representative_span H ω c rep cosets))
  let T := (doubleAction H a t).restrict (fun _ hx => double_closed H ω c a t hx)
  have col (z : R × H) : T (B z) = ∑ w, channelMatrix H ω rep a t w z • B w := by
    apply Subtype.ext
    have ev (w : R × H) : (B w).val = representative H ω rep w := by
      dsimp only [B]
      rw [Module.Basis.map_apply]
      exact Module.Basis.coe_span_apply (representative_independent H ω c rep cosets) w
    change doubleAction H a t (B z).val = _
    rw [ev]
    simp only [Submodule.coe_sum,Submodule.coe_smul_of_tower,ev]
    have hx : representative H ω rep z ∈ channelSpace H ω :=
      Submodule.subset_span ⟨(z.2,(rep z.1)⁻¹),rfl⟩
    exact (coordinates H ω c rep cosets _ (double_closed H ω c a t hx)).symm
  change LinearMap.trace ℂ (channelSpace H ω) T = _
  rw [LinearMap.trace_eq_matrix_trace ℂ B,← induced_trace H ω c rep a t]
  apply congrArg Matrix.trace
  ext w z
  rw [LinearMap.toMatrix_apply,col]
  exact congrFun (B.repr_sum_self (fun w => channelMatrix H ω rep a t w z)) w

section CharacterTest
open CategoryTheory.Limits

local notation "M" => (modular (G := G))

/-- Expand a Lagrangian algebra in the actual simple characters using the
trace of the channel projectors and Schur's lemma. -/
theorem character_expansion (A : LagrangianAlgebra (DoubleRep G)) (a t : G) :
    character A.X a t = ∑ i, (A.multiplicity i : ℂ) * character ((M).representative i) a t := by
  classical
  let b := A.resolution
  let R j := (M).representative (b.label j)
  have count (i : Fin (M).rank) :
      (A.multiplicity i : ℂ) = ∑ j, if i = b.label j then (1 : ℂ) else 0 := by
    unfold LagrangianAlgebra.multiplicity
    rw [(Linear.homCongr ℂ (Iso.refl _) b.basis).finrank_eq,
      (FusionCategory.toSum _ _).finrank_eq, Module.finrank_pi_fintype, Nat.cast_sum]
    apply Finset.sum_congr rfl
    intro j _
    have := (M).simple i
    have := (M).simple (b.label j)
    by_cases h : i = b.label j
    · rw [ite_eq_left h,h,finrank_endomorphism_simple_eq_one ℂ _,Nat.cast_one]
    · rw [ite_eq_right h,finrank_hom_simple_simple_eq_zero_of_not_iso ℂ
        (fun e => h ((M).distinct _ _ ⟨e⟩)),Nat.cast_zero]
  simp only [count, Finset.sum_mul,ite_mul,one_mul,zero_mul]
  rw [Finset.sum_comm]
  simp only [Finset.sum_ite_eq',Finset.mem_univ,ite_true]
  let op (X : DoubleRep G) := (X.data.act t).comp (X.data.grade a)
  have total := congrArg (fun f => (linMap f).comp (op A.X)) (LagrangianAlgebra.channel_sum b)
  rw [map_sum] at total
  have dist : (∑ x, linMap (LagrangianAlgebra.channel b x)).comp (op A.X) =
      ∑ x, (linMap (LagrangianAlgebra.channel b x)).comp (op A.X) := by
    ext y
    simp [LinearMap.sum_apply]
  change LinearMap.trace ℂ A.X.carrier ((linMap (𝟙 A.X)).comp (op A.X)) = _
  rw [← total, dist, map_sum]
  apply Finset.sum_congr rfl
  intro j _
  let p : A.X ⟶ R j := b.basis.hom ≫ biproduct.π R j
  let q : R j ⟶ A.X := biproduct.ι R j ≫ b.basis.inv
  have pq : q ≫ p = 𝟙 _ := by
    unfold p q
    rw [Category.assoc,b.basis.inv_hom_id_assoc,biproduct.ι_π_self]
  have sq : (lin p).comp (op A.X) = (op (R j)).comp (lin p) := by
    ext x
    simp [op,p.property.1,p.property.2]
  have ch : LagrangianAlgebra.channel b j = p ≫ q := (Category.assoc _ _ _).symm
  rw [ch]
  change LinearMap.trace ℂ _ ((lin q).comp ((lin p).comp (op A.X))) = _
  rw [sq,LinearMap.trace_comp_comm',LinearMap.comp_assoc]
  change LinearMap.trace ℂ _ ((op (R j)).comp (lin (q ≫ p))) = _
  rw [pq]
  rfl

include c norm cosets in
/-- Summing the formula over translated transversals gives the denominator-free
fixed-point sum used by `ModularCheck.DoubleTable.absorbs`. -/
theorem fixed_point_sum [DecidablePred (· ∈ H)] (a t : G) :
    (Fintype.card H : ℂ) * character (boundary H ω c norm).X a t =
    ∑ x : G, inducedValue H ω (source a x) (source t x) := by
  let e := Equiv.ofBijective (fun p : R × H => rep p.1 * p.2.val) cosets
  rw [← Equiv.sum_comp e, Fintype.sum_prod_type, Finset.sum_comm]
  have shift (h : H) : Function.Bijective (fun p : R × H => rep p.1 * h.val * p.2.val) := by
    let f := (Equiv.refl R).prodCongr (Equiv.mulLeft h)
    simpa [f,Function.comp_def,mul_assoc] using cosets.comp f.bijective
  have eq (h : H) : ∑ r, inducedValue H ω (source a (e (r,h))) (source t (e (r,h))) =
      character (boundary H ω c norm).X a t :=
    (character_formula H ω c (fun r => rep r * h.val) (shift h) a t).symm
  simp only [eq,Finset.sum_const,Finset.card_univ,nsmul_eq_mul]

include c norm cosets in
/-- Given orthogonality on commuting pairs and the fixed-point test, the
constructed algebra has exactly the candidate multiplicities. This uses
the simple characters of `DoubleRep G`; identification of an input character
table with those characters is a separate hypothesis at the point of use. -/
theorem boundary_multiplicity [DecidablePred (· ∈ H)]
    (v : Fin (M).rank → ℕ)
    (pairs : Finset (G × G)) (comm : ∀ p ∈ pairs, Commute p.1 p.2)
    (orthogonal : ∀ i j : Fin (M).rank, ∑ p ∈ pairs,
      character ((M).representative i) p.1 p.2⁻¹ * character ((M).representative j) p.1 p.2 =
        if i = j then (Fintype.card G : ℂ) else 0)
    (absorbs : ∀ a t : G, Commute a t →
      (Fintype.card H : ℂ) * ∑ i, (v i : ℂ) * character ((M).representative i) a t =
        ∑ x : G, inducedValue H ω (source a x) (source t x)) :
    (boundary H ω c norm).multiplicity = v := by
  let A := boundary H ω c norm
  funext i
  let χ (j : Fin (M).rank) (p : G × G) := character ((M).representative j) p.1 p.2
  let w (p : G × G) := character ((M).representative i) p.1 p.2⁻¹
  have extract (u : Fin (M).rank → ℕ) :
      ∑ p ∈ pairs, w p * ∑ j, (u j : ℂ) * χ j p = u i * (Fintype.card G : ℂ) := by
    simp only [Finset.mul_sum,mul_left_comm (w _)]
    rw [Finset.sum_comm]
    simp only [← Finset.mul_sum, w, χ, orthogonal, mul_ite, mul_zero, Finset.sum_ite_eq,
      Finset.mem_univ, ite_true]
  apply Nat.cast_injective (R := ℂ)
  apply mul_right_cancel₀ (show (Fintype.card G : ℂ) ≠ 0 by exact_mod_cast Fintype.card_ne_zero)
  rw [← extract A.multiplicity, ← extract v]
  apply Finset.sum_congr rfl
  intro p hp
  unfold χ
  rw [← character_expansion]
  apply congrArg (w p * ·)
  apply mul_left_cancel₀ (show (Fintype.card H : ℂ) ≠ 0 by exact_mod_cast Fintype.card_ne_zero)
  exact (fixed_point_sum H ω c norm rep cosets p.1 p.2).trans (absorbs _ _ (comm p hp)).symm

end CharacterTest

open BoundaryLattice WeylLib WeylLib.Ribbon

section DiskEndpoints
variable {I : Type} [Fintype I] [DecidableEq I] (σ : Equiv.Perm I)
  (cycle : ∀ i j : I, ∃ n : ℕ, σ^[n] j = i) (i : I)

local notation "V" => Disk.sector σ H ω i
local notation "L" => realize (Disk.radial σ i) H ω
local notation "B" => ofSpace (DoubleModule.channels H ω c)

def lowAction : (V).comap L →ₗ[ℂ] V :=
  ((L).comp ((V).comap L).subtype).codRestrict V (fun x => x.property)

include c cycle cosets in
theorem sector_image : V = (channelSpace H ω).map L :=
  (Disk.sector_eq σ H cycle rep cosets ω c i).trans
    (absorbed_eq (Disk.radial σ i) H ω c rep cosets)

def diskChannels : (B).carrier ≃ₗ[ℂ] V := by
  let f : channelSpace H ω →ₗ[ℂ] V :=
    ((L).comp (channelSpace H ω).subtype).codRestrict V (fun x => by
      rw [sector_image H ω c rep cosets σ cycle i]
      exact ⟨x,x.property,rfl⟩)
  refine LinearEquiv.ofBijective f ⟨?_,?_⟩
  · apply LinearMap.ker_eq_bot.mp
    apply bot_unique
    intro x hx
    change f x = 0 at hx
    change x = 0
    apply Subtype.ext
    exact realize_faithful (Disk.radial σ i) H ω c (Disk.end_face σ i) _
      ((channel_complete H ω c _).mp x.property).1 (congrArg Subtype.val hx)
  · intro y
    have h := (show V ≤ (channelSpace H ω).map L from
      (sector_image H ω c rep cosets σ cycle i).le) y.property
    obtain ⟨x,hx,e⟩ := h
    exact ⟨⟨x,hx⟩,Subtype.ext e⟩

def endpointQuotient :
    ((V).comap L ⧸ LinearMap.ker (lowAction H ω σ i)) ≃ₗ[ℂ] (boundary H ω c norm).X.carrier :=
  (LinearMap.quotKerEquivOfSurjective (lowAction H ω σ i) (by
    intro y
    obtain ⟨x,rfl⟩ := (diskChannels H ω c rep cosets σ cycle i).surjective y
    exact ⟨⟨x.val,(diskChannels H ω c rep cosets σ cycle i x).property⟩,rfl⟩)).trans
      (diskChannels H ω c rep cosets σ cycle i).symm

def diskHom (S : DoubleRep G) : Submodule ℂ (S.carrier →ₗ[ℂ] V) where
  carrier := {f | ∀ a t x, (f (S.data.act t (S.data.grade a x))).val =
    (terminalOp (Disk.radial σ i) H ω i a t).mulVec (f x).val}
  zero_mem' := by intros a t x; simp
  add_mem' := by
    intro f g hf hg a t x
    simp only [LinearMap.add_apply,Submodule.coe_add,Matrix.mulVec_add,hf a t x,hg a t x]
  smul_mem' := by
    intro z f hf a t x
    simp only [LinearMap.smul_apply,Submodule.coe_smul_of_tower,Matrix.mulVec_smul,hf a t x]

theorem disk_iff (S : DoubleRep G) (f : S.carrier →ₗ[ℂ] (B).carrier) :
    (diskChannels H ω c rep cosets σ cycle i).toLinearMap.comp f ∈ diskHom H ω σ i S ↔
      f ∈ maps S B := by
  let e := diskChannels H ω c rep cosets σ cycle i
  have key (a t : G) (x : S.carrier) :
      (terminalOp (Disk.radial σ i) H ω i a t).mulVec (e (f x)).val =
        (e ((B).data.act t ((B).data.grade a (f x)))).val :=
    intertwine (Disk.radial σ i) H ω c (Disk.end_face σ i) a t _ (f x).property
  change (∀ a t x, (e (f (S.data.act t (S.data.grade a x)))).val =
    (terminalOp (Disk.radial σ i) H ω i a t).mulVec (e (f x)).val) ↔ _
  simp only [key,Subtype.val_inj,e.injective.eq_iff]
  constructor
  · intro h
    constructor
    · intro a x
      simpa only [S.data.identity _ (S.mem _),(B).data.identity _ ((B).mem _)] using h a 1 x
    · intro t x
      have eq := Finset.sum_congr (s₁ := Finset.univ) rfl (fun a _ => h a t x)
      rwa [← map_sum,← map_sum,← map_sum,S.data.total x (S.mem x),(B).data.total _ ((B).mem _)] at eq
  · rintro ⟨p,q⟩ a t x
    rw [q,p]

include cycle cosets in
theorem disk_multiplicity (S : DoubleRep G) :
    Module.finrank ℂ (diskHom H ω σ i S) =
      Module.finrank ℂ (S ⟶ (boundary H ω c norm).X) := by
  let e := diskChannels H ω c rep cosets σ cycle i
  let T : (S.carrier →ₗ[ℂ] (B).carrier) ≃ₗ[ℂ] (S.carrier →ₗ[ℂ] V) :=
    LinearEquiv.arrowCongr (LinearEquiv.refl ℂ S.carrier) e
  have eq : (maps S B).map T.toLinearMap = diskHom H ω σ i S := by
    ext y
    obtain ⟨f,rfl⟩ := T.surjective y
    have h := disk_iff H ω c rep cosets σ cycle i S f
    constructor
    · rintro ⟨g,hg,he⟩
      exact h.mpr (T.injective he ▸ hg)
    · exact fun hf => ⟨f,h.mp hf,rfl⟩
  rw [← eq]
  exact (T.submoduleMap (maps S B)).finrank_eq.symm

include c cycle cosets norm in
theorem disk_lagrangian :
    let F := (inferInstance : FusionCategory (DoubleRep G))
    (∑ j, (Module.finrank ℂ (diskHom H ω σ i (F.representative j)) : ℝ) *
      F.fpdim (F.representative j)) ^ 2 = ∑ j, F.fpdim (F.representative j) ^ 2 := by
  simp only [disk_multiplicity H ω c norm rep cosets σ cycle i]
  rw [← FusionCategory.dim_by_channels inferInstance]
  exact (boundary H ω c norm).maximal

end DiskEndpoints

theorem disk_character {I : Type} [Fintype I] [DecidableEq I]
    (σ : Equiv.Perm I) (cycle : ∀ i j : I, ∃ n : ℕ, σ^[n] j = i) (i : I) (a t : G) :
    character (boundary H ω c norm).X a t = Disk.response σ H cycle rep cosets ω c i a t := by
  classical
  exact (character_formula H ω c rep cosets a t).trans
    (Disk.sector_character σ H cycle rep cosets ω c i a t).symm

variable (μ : G → G → ℂˣ)
  (cμ : ∀ a b d, μ a b * μ (a*b) d = μ b d * μ a (b*d))
  (nμ : ∀ a, μ 1 a = 1)

def fullBoundary : LagrangianAlgebra (DoubleRep G) := by
  classical
  exact boundary (⊤ : Subgroup G) (fun x y => μ x.val y.val)
    (fun x y z => cμ x.val y.val z.val) (fun x => nμ x.val)

theorem full_character (a t : G) (h : Commute a t) :
    character (fullBoundary μ cμ nμ).X a t = ↑(μ a t / μ t a) := by
  classical
  have cycle : ∀ i j : Unit, ∃ n : ℕ, (Equiv.refl Unit)^[n] j = i :=
    fun _ _ => ⟨0,rfl⟩
  exact (disk_character (⊤ : Subgroup G) (fun x y => μ x.val y.val)
    (fun x y z => cμ x.val y.val z.val) (fun x => nμ x.val)
    Disk.singleRep Disk.singleCover _ cycle () a t).trans
    (Disk.full_trace _ cycle μ cμ () a t h)

theorem scalar_iff :
    (∃ P : Ribbon G ℂ, Consistent P ∧ ∀ a t, Commute a t →
      bulkCharacter P a t = character (fullBoundary μ cμ nμ).X a t) ↔
    ∃ C : Group.Abelianization (⊤ : Subgroup G) → Group.Abelianization (⊤ : Subgroup G) → ℂ,
      AltBichar ⊤ C ∧ ∀ x y : (⊤ : Subgroup G), Commute x.val y.val →
        C (Group.Abelianization.of x) (Group.Abelianization.of y) = ↑(μ x y / μ y x) := by
  have cycle : ∀ i j : Unit, ∃ n : ℕ, (Equiv.refl Unit)^[n] j = i :=
    fun _ _ => ⟨0,rfl⟩
  rw [← Disk.scalar_iff _ cycle μ cμ ()]
  apply exists_congr
  intro P
  apply and_congr_right
  intro _
  apply forall_congr'
  intro a
  apply forall_congr'
  intro t
  apply forall_congr'
  intro h
  rw [full_character μ cμ nμ a t h,Disk.full_trace _ cycle μ cμ () a t h]

open SquareDouble in
theorem square_obstruction :
    ∃ L : LagrangianAlgebra (DoubleRep D),
      ¬ ∃ P : Ribbon D ℂ, Consistent P ∧
        ∀ a t, Commute a t → bulkCharacter P a t = character L.X a t := by
  refine ⟨fullBoundary twist twist_cocycle (fun x => (twist_normalized x).1),?_⟩
  rintro ⟨P,ok,agrees⟩
  exact no_bulk_realization ⟨P,ok,fun a t h =>
    (agrees a t h).trans (full_character _ _ _ a t h)⟩

end
end WeylLib.Topo.DoubleRep
