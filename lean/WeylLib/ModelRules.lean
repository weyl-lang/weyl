import WeylLib.DoubleFusion
import Mathlib.LinearAlgebra.Isomorphisms
import Mathlib.GroupTheory.Coset.Card
import Mathlib.GroupTheory.QuotientGroup.Basic
import Mathlib.GroupTheory.GroupAction.Defs

namespace WeylLib.ModelRules
noncomputable section

variable {A B C : Type} [Ring A] [StarRing A] [Ring B] [StarRing B] [Ring C] [StarRing C]
variable {G H : Type} [Group G] [Group H]

structure Model (G A : Type) [Group G] [Ring A] [StarRing A] [DistribMulAction G A]
    (localOps : AddSubgroup A) where
  h : A
  hermitian : star h = h
  local_mem : h ∈ localOps
  invariant : ∀ g : G, g • h = h

variable [DistribMulAction G A] [DistribMulAction H B]
variable {L : AddSubgroup A} {M : AddSubgroup B} {N : AddSubgroup C}

def couple (m : Model G A L) (v : A) (hv : star v = v) (hl : v ∈ L) :
    Model (MulAction.stabilizer G v) A L where
  h := m.h + v
  hermitian := by rw [star_add,m.hermitian,hv]
  local_mem := L.add_mem m.local_mem hl
  invariant g := by
    change g.val • (m.h + v) = _
    rw [smul_add,m.invariant, MulAction.mem_stabilizer_iff.mp g.property]

theorem couple_fixed (m : Model G A L) (v : A) (hv : star v = v) (hl : v ∈ L) :
    (couple m v hv hl).h = m.h ↔ v = 0 := add_eq_left

def stack [DistribMulAction (G × H) C] (m : Model G A L) (n : Model H B M)
    (i : A →+* C) (j : B →+* C)
    (si : ∀ x, star (i x) = i (star x)) (sj : ∀ x, star (j x) = j (star x))
    (li : ∀ x ∈ L, i x ∈ N) (lj : ∀ x ∈ M, j x ∈ N)
    (gi : ∀ (g : G × H) x, g • i x = i (g.1 • x))
    (gj : ∀ (g : G × H) x, g • j x = j (g.2 • x)) : Model (G × H) C N where
  h := i m.h + j n.h
  hermitian := by rw [star_add,si,sj,m.hermitian,n.hermitian]
  local_mem := N.add_mem (li _ m.local_mem) (lj _ n.local_mem)
  invariant g := by rw [smul_add,gi,gj,m.invariant,n.invariant]

def dual (m : Model G A L) (d : A ≃+* B) (r : H →* G)
    (hs : ∀ x, star (d x) = d (star x)) (hl : ∀ x ∈ L, d x ∈ M)
    (hg : ∀ (g : H) x, g • d x = d (r g • x)) : Model H B M where
  h := d m.h
  hermitian := by rw [hs,m.hermitian]
  local_mem := hl _ m.local_mem
  invariant g := by rw [hg,m.invariant]

structure GaugeMap (K : Subgroup G) [K.Normal] (L : AddSubgroup A) (M : AddSubgroup B)
    [DistribMulAction ((G ⧸ K) × H) B] (anomaly : K → K → K → ℂˣ) where
  trivialization : K → K → ℂˣ
  cancels : ∀ x y z, anomaly x y z * trivialization (x*y) z * trivialization x y =
    trivialization y z * trivialization x (y*z)
  lift : A → B
  adjoint : ∀ x, star (lift x) = lift (star x)
  locality : ∀ x ∈ L, lift x ∈ M
  residual : ∀ (g : G) (χ : H) x, ((QuotientGroup.mk g : G ⧸ K), χ) • lift x = lift (g • x)

def gauge (m : Model G A L) {K : Subgroup G} [K.Normal] [DistribMulAction ((G ⧸ K) × H) B]
    {ω : K → K → K → ℂˣ} (u : GaugeMap (H := H) K L M ω) : Model ((G ⧸ K) × H) B M where
  h := u.lift m.h
  hermitian := by rw [u.adjoint,m.hermitian]
  local_mem := u.locality _ m.local_mem
  invariant := by
    rintro ⟨g,χ⟩
    obtain ⟨x,rfl⟩ := QuotientGroup.mk_surjective g
    rw [u.residual, m.invariant]

structure Sectors (I : Type) [Fintype I] (h : A) where
  proj : I → A
  selfAdjoint : ∀ i, star (proj i) = proj i
  idempotent : ∀ i, proj i * proj i = proj i
  disjoint : ∀ i j, i ≠ j → proj i * proj j = 0
  present : ∀ i, proj i ≠ 0
  complete : ∑ i, proj i = 1
  conserved : ∀ i, Commute h (proj i)

namespace Sectors
variable {I J : Type} [Fintype I] [Fintype J]

def coupled (m : Model G A L) (s : Sectors I m.h) (v : A) (hv : star v = v)
    (hl : v ∈ L) (off : v = 0) : Sectors I (couple m v hv hl).h :=
  (couple_fixed m v hv hl |>.mpr off).symm ▸ s

def transport {h : A} (s : Sectors I h) (d : A ≃+* B)
    (adj : ∀ x, star (d x) = d (star x)) : Sectors I (d h) where
  proj k := d (s.proj k)
  selfAdjoint k := by rw [adj,s.selfAdjoint]
  idempotent k := by rw [← map_mul,s.idempotent]
  disjoint k l ne := by rw [← map_mul,s.disjoint k l ne,map_zero]
  present k := fun eq => s.present k (d.injective (eq.trans (map_zero d).symm))
  complete := by rw [← map_sum,s.complete,map_one]
  conserved k := (s.conserved k).map d

def product {h : A} {k : B} (s : Sectors I h) (t : Sectors J k)
    (i : A →+* C) (j : B →+* C)
    (si : ∀ x, star (i x) = i (star x)) (sj : ∀ x, star (j x) = j (star x))
    (independent : ∀ a b, Commute (i a) (j b))
    (faithful : ∀ a b, a ≠ 0 → b ≠ 0 → i a * j b ≠ 0) :
    Sectors (I × J) (i h + j k) where
  proj p := i (s.proj p.1) * j (t.proj p.2)
  selfAdjoint p := by
    rw [star_mul,si,sj,s.selfAdjoint,t.selfAdjoint,(independent _ _).eq]
  idempotent p := by
    rw [mul_assoc,← mul_assoc (j _),(independent _ _).symm.eq,mul_assoc (i _),
      ← mul_assoc,← map_mul,← map_mul,s.idempotent,t.idempotent]
  disjoint p q ne := by
    rw [mul_assoc,← mul_assoc (j _),(independent _ _).symm.eq,mul_assoc (i _),
      ← mul_assoc,← map_mul,← map_mul]
    by_cases e : p.1 = q.1
    · rw [t.disjoint _ _ (fun h => ne (Prod.ext e h)),map_zero,mul_zero]
    · rw [s.disjoint _ _ e,map_zero,zero_mul]
  present p := faithful _ _ (s.present _) (t.present _)
  complete := by
    rw [Fintype.sum_prod_type]
    simp only [← Finset.mul_sum,← map_sum,t.complete,map_one,mul_one,s.complete]
  conserved p := ((s.conserved _).map i |>.mul_right (independent _ _)).add_left
    ((independent _ _).symm.mul_right ((t.conserved _).map j))

end Sectors

section
open CategoryTheory CategoryTheory.Limits CategoryTheory.Preadditive WeylLib.Topo
universe u v
variable {D : Type u} [F : FusionCategory.{v} D]

open CategoryTheory.MonoidalCategory
universe w x y z
variable {E : Type w} [T : FusionCategory.{x} E] {P : Type y} [U : FusionCategory.{z} P]

structure DeligneFactors (D : Type u) (E : Type w) (P : Type y) [F : FusionCategory D] [T : FusionCategory E]
    [U : FusionCategory P] where
  pair : D → E → P
  labels : Fin F.rank × Fin T.rank ≃ Fin U.rank
  simple : ∀ p, U.representative (labels p) ≅ pair (F.representative p.1) (T.representative p.2)
  tensor : ∀ X Y X' Y', pair X Y ⊗ pair X' Y' ≅ pair (X ⊗ X') (Y ⊗ Y')
  hom : ∀ X Y X' Y', (pair X Y ⟶ pair X' Y') ≃ₗ[ℂ] TensorProduct ℂ (X ⟶ X') (Y ⟶ Y')

def multiplicity (F : FusionCategory D) (i j k : Fin F.rank) : ℕ :=
  Module.finrank ℂ (F.representative k ⟶ F.representative i ⊗ F.representative j)

theorem DeligneFactors.fusion (d : DeligneFactors D E P) (a b c : Fin F.rank × Fin T.rank) :
    multiplicity U (d.labels a) (d.labels b) (d.labels c) =
      multiplicity F a.1 b.1 c.1 * multiplicity T a.2 b.2 c.2 := by
  let e := (Linear.homCongr ℂ (d.simple c)
    ((tensorIso (d.simple a) (d.simple b)) ≪≫ d.tensor _ _ _ _)).trans (d.hom _ _ _ _)
  unfold multiplicity
  rw [e.finrank_eq,Module.finrank_tensorProduct]

def DeligneFactors.stackSectors (d : DeligneFactors D E P) {h : A} {k : B}
    (s : Sectors (Fin F.rank) h) (t : Sectors (Fin T.rank) k)
    (i : A →+* C) (j : B →+* C)
    (si : ∀ x, star (i x) = i (star x)) (sj : ∀ x, star (j x) = j (star x))
    (independent : ∀ a b, Commute (i a) (j b))
    (faithful : ∀ a b, a ≠ 0 → b ≠ 0 → i a * j b ≠ 0) :
    Sectors (Fin U.rank) (i h + j k) :=
  let r := s.product t i j si sj independent faithful
  { proj := r.proj ∘ d.labels.symm
    selfAdjoint := fun _ => r.selfAdjoint _
    idempotent := fun _ => r.idempotent _
    disjoint := fun _ _ ne => r.disjoint _ _ (d.labels.symm.injective.ne ne)
    present := fun _ => r.present _
    complete := (Equiv.sum_comp d.labels.symm r.proj).trans r.complete
    conserved := fun _ => r.conserved _ }

theorem central_sectors (R : D) (detect : ∀ i, ∃ f : R ⟶ F.representative i, f ≠ 0) :
    ∃ P : Fin F.rank → (R ⟶ R),
      (∀ i j (f : R ⟶ F.representative j), P i ≫ f = if i = j then f else 0) ∧
      (∀ i, P i ≠ 0) ∧ (∑ i, P i = 𝟙 R) ∧
      (∀ i j, P i ≫ P j = if i = j then P j else 0) ∧
      ∀ i (f : R ⟶ R), P i ≫ f = f ≫ P i := by
  obtain ⟨n,t,⟨e⟩⟩ := F.decompose R
  let T := fun i => F.representative (t i)
  let p (i : Fin n) := e.hom ≫ biproduct.π T i
  let u (i : Fin n) := biproduct.ι T i ≫ e.inv
  let P := fun i => ∑ a, if i = t a then p a ≫ u a else 0
  have total : ∑ i, P i = 𝟙 R := by
    unfold P
    rw [Finset.sum_comm]
    simp [p,u,← comp_sum,T]
    simp only [← Category.assoc,← sum_comp,biproduct.total,Category.comp_id,Iso.hom_inv_id]
  have separate (f g : R ⟶ R) (h : ∀ i, f ≫ p i = g ≫ p i) : f = g := by
    apply (cancel_mono e.hom).mp
    apply biproduct.hom_ext
    intro j
    rw [Category.assoc,Category.assoc]
    exact h j
  have eval (i : Fin F.rank) (j : Fin n) :
      P i ≫ p j = if i = t j then p j else 0 := by
    unfold P
    rw [sum_comp,Finset.sum_eq_single j]
    · split <;> simp [p,u,T]
    · intro k _ ne
      split <;> simp [p,u,T,ne]
    · simp
  have action (i j) (f : R ⟶ F.representative j) :
      P i ≫ f = if i = j then f else 0 := by
    have vanish (k) (ne : k ≠ j) : P k ≫ f = 0 := by
      unfold P
      rw [sum_comp]
      apply Finset.sum_eq_zero
      intro a _
      split
      · rename_i eq
        have := F.simple (t a)
        have := F.simple j
        have v : u a ≫ f = 0 := by
          by_contra nz
          have := isIso_of_hom_simple nz
          exact ne (eq.trans (F.distinct _ _ ⟨asIso (u a ≫ f)⟩))
        rw [Category.assoc,v,comp_zero]
      · exact zero_comp
    split
    · subst i
      have h := congrArg (· ≫ f) total
      rw [sum_comp,Finset.sum_eq_single_of_mem j (Finset.mem_univ _) (fun k _ ne => vanish k ne),
        Category.id_comp] at h
      exact h
    · exact vanish _ ‹_›
  refine ⟨P,action,?_,total,?_,?_⟩
  · intro i zero
    obtain ⟨f,h⟩ := detect i
    have e := action i i f
    rw [zero,zero_comp,ite_eq_left rfl] at e
    exact h e.symm
  · intro i j
    apply separate
    intro k
    rw [Category.assoc,eval]
    split_ifs with a b <;> simp_all
  · intro i f
    apply separate
    intro k
    rw [Category.assoc,Category.assoc,action i (t k),eval]
    split <;> simp

structure Realization (R : D) (h : B) where
  act : (R ⟶ R) →+ B
  one : act (𝟙 R) = 1
  comp : ∀ f g, act (f ≫ g) = act g * act f
  faithful : Function.Injective act
  closed : ∀ f, ∃ g, act g = star (act f)
  dynamics : ∃ f, act f = h

theorem Realization.sectors [IsProperStar B] {R : D} {h : B} (r : Realization R h)
    (detect : ∀ i, ∃ f : R ⟶ F.representative i, f ≠ 0) :
    Nonempty (Sectors (Fin F.rank) h) := by
  obtain ⟨P,_,nz,total,mul,central⟩ := central_sectors R detect
  have idem (i) : r.act (P i) * r.act (P i) = r.act (P i) := by
    rw [← r.comp,mul,ite_eq_left rfl]
  have comm (i f) : Commute (r.act (P i)) (r.act f) := by
    rw [Commute,SemiconjBy,← r.comp,← r.comp,central]
  refine ⟨⟨fun i => r.act (P i),?_,idem,?_,?_,?_,?_⟩⟩
  · intro i
    let p := r.act (P i)
    obtain ⟨f,hf⟩ := r.closed (P i)
    have c : p * star p = star p * p := hf ▸ (comm i f).eq
    have pp : p * p = p := idem i
    have ss : star p * star p = star p := by rw [← star_mul,pp]
    have eq : p - star p * p = 0 := by
      rw [← star_mul_self_eq_zero,star_sub,star_mul,star_star,sub_mul,mul_sub,mul_sub,
        ← mul_assoc,ss,mul_assoc,pp,mul_assoc,← mul_assoc p,c,mul_assoc,pp,← mul_assoc,ss,sub_self]
    have a := sub_eq_zero.mp eq
    exact (congrArg star a).trans (by rw [star_mul,star_star,a.symm])
  · intro i j ne
    rw [← r.comp,mul,ite_eq_right (Ne.symm ne),map_zero]
  · intro i e
    exact nz i (r.faithful (e.trans (map_zero _).symm))
  · rw [← map_sum,total,r.one]
  · intro i
    obtain ⟨f,hf⟩ := r.dynamics
    exact Eq.mp (congrArg (fun x => Commute x (r.act (P i))) hf) (comm i f).symm

open WeylLib.Cohomology

omit [DistribMulAction H B] in
theorem gauged_order [IsProperStar B] (m : Model G A L) {K : Subgroup G} [K.Normal]
    [Fintype K] [DecidableEq K] [DistribMulAction ((G ⧸ K) × H) B]
    {a : K → K → K → ℂˣ} (u : GaugeMap (H := H) K L M a)
    (r : Realization (DoubleRep.reg K) (gauge m u).h) :
    Nonempty (Sectors (Fin (DoubleRep.modular (G := K)).rank) (gauge m u).h) := by
  apply r.sectors
  intro i
  let D := DoubleRep.modular (G := K)
  let X := D.representative i
  have : Simple X := D.simple i
  obtain ⟨x,hx⟩ := Module.finrank_pos_iff_exists_ne_zero.mp (DoubleRep.dim_pos X)
  exact ⟨X.value.symm x,(map_ne_zero_iff X.value.symm X.value.symm.injective).mpr hx⟩

theorem twisted_order [IsProperStar B] {K : Type} [Group K] [Fintype K] [DecidableEq K]
    (ω : Twist K) (m : Model H B M)
    (r : Realization ω.regularObject m.h) :
    Nonempty (Sectors (Fin (TwistedDouble.modular (ω := ω)).rank) m.h) := by
  apply r.sectors
  intro i
  let D := TwistedDouble.modular (ω := ω)
  let X := D.representative i
  have : Simple X := D.simple i
  obtain ⟨k⟩ := Fintype.card_pos_iff.mp (TwistedDouble.positive (id_ne_zero X))
  exact ⟨TwistedDouble.orbit X k,TwistedDouble.orbit_ne X k⟩

end

variable {P : Type} [CommGroup P]

def Condensed (L O : Subgroup P) := O ⧸ L.subgroupOf O

theorem condense_dimension (L O : Subgroup P) (iso : L ≤ O)
    (perfect : Nat.card O * Nat.card L = Nat.card P) :
    Nat.card (Condensed L O) * Nat.card L ^ 2 = Nat.card P := by
  have eq := Subgroup.card_eq_card_quotient_mul_card_subgroup (L.subgroupOf O)
  rw [Nat.card_congr (Subgroup.subgroupOfEquivOfLe iso).toEquiv] at eq
  unfold Condensed
  rw [← perfect, pow_two, ← Nat.mul_assoc, ← eq]

theorem boundary {E : Type} [CommGroup E] (charge : E →* P) (commuting trivial : Subgroup E)
    (_hc : trivial ≤ commuting) (ht : trivial ≤ charge.ker) (L : Subgroup P) :
    Set.range (QuotientGroup.lift (trivial.subgroupOf commuting) (charge.comp commuting.subtype)
      (by intro x hx; exact ht (show x.val ∈ trivial from hx))) = (L : Set P) ↔
      commuting.map charge = L := by
  have eq : Set.range (QuotientGroup.lift (trivial.subgroupOf commuting)
      (charge.comp commuting.subtype) (by intro x hx; exact ht (show x.val ∈ trivial from hx))) =
      (commuting.map charge : Set P) := by
    ext p
    constructor
    · rintro ⟨x,rfl⟩
      obtain ⟨y,rfl⟩ := QuotientGroup.mk_surjective x
      exact ⟨y.val,y.property,rfl⟩
    · rintro ⟨x,hx,rfl⟩
      exact ⟨QuotientGroup.mk (⟨x,hx⟩ : commuting),rfl⟩
  rw [eq, SetLike.coe_set_eq]

section
variable {E F V W : Type} [AddCommGroup E] [Module ℂ E] [AddCommGroup F] [Module ℂ F]
  [AddCommGroup V] [Module ℂ V] [AddCommGroup W] [Module ℂ W]

def absorbed (act : E →ₗ[ℂ] V) := Module.finrank ℂ (E ⧸ LinearMap.ker act)

theorem absorption_rank (act : E →ₗ[ℂ] V) :
    absorbed act = Module.finrank ℂ (LinearMap.range act) :=
  act.quotKerEquivRange.finrank_eq

theorem absorption_transport (act : E →ₗ[ℂ] V) (other : F →ₗ[ℂ] W)
    (change : E →ₗ[ℂ] F) (onto : Function.Surjective change) (U : V ≃ₗ[ℂ] W)
    (intertwine : ∀ e, U (act e) = other (change e)) :
    absorbed act = absorbed other := by
  have hr : (LinearMap.range act).map U.toLinearMap = LinearMap.range other := by
    ext w
    constructor
    · rintro ⟨_,⟨e,rfl⟩,rfl⟩
      exact ⟨change e, (intertwine e).symm⟩
    · rintro ⟨f,rfl⟩
      obtain ⟨e,rfl⟩ := onto f
      exact ⟨act e,⟨e,rfl⟩,intertwine e⟩
  rw [absorption_rank, absorption_rank, ← hr]
  exact (U.submoduleMap _).finrank_eq

end
end
end WeylLib.ModelRules
