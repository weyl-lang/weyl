import WeylLib.BoundaryRibbon

namespace WeylLib.Ribbon.Loop.BoundaryLattice.Disk

open WeylLib.Gauge

variable {I G : Type*} [Fintype I] [DecidableEq I] (σ : Equiv.Perm I)

noncomputable section

def rim : Lattice (I ⊕ Unit) (I ⊕ I) I where
  out v := ((Finset.univ : Finset (I ⊕ I)).filter (fun e =>
    Sum.elim Sum.inl Sum.inl e = v)).toList
  into v := ((Finset.univ : Finset (I ⊕ I)).filter (fun e =>
    Sum.elim (Sum.inl ∘ σ) (fun _ => Sum.inr ()) e = v)).toList
  bdy i := [(.inr (σ i),false),(.inl i,false),(.inr i,true)]
  bdyV := Set.range Sum.inl
  bdyE := Set.range Sum.inl

def fan : Geometry I Unit I I where
  next := σ
  src := Sum.inl
  dst := fun _ => .inr ()
  lattice := rim σ
  outgoing := by intros; simp [rim]
  incoming := by intros; simp [rim]
  closed := by
    intro v i
    simp [Lattice.ClosedAt,Lattice.closedPath,Lattice.chainTo,Lattice.startsAt,Lattice.endsAt,rim]

def radial (i : I) : Strip (fan σ) where
  initial := i
  terminal := ()
  spine := [i]
  route := Path.step (L := fan σ) (i := i) (es := []) (e := i) Path.start
  cut := fun _ => none
  access := by simp
  clean := by simp
  separate := by simp

theorem end_face (i : I) : detects (radial σ i) i := by
  have h := Segment.boundary (S := radial σ i) i
  rw [ite_eq_left (show i = (radial σ i).initial from rfl)] at h
  exact Segment.join (Segment.reverse (Segment.cross (S := radial σ i) (σ i)))
    (Segment.join (Segment.reverse h) (Segment.follow [] i rfl))

theorem other_faces (i j : I) (ne : j ≠ i) : internalFace (radial σ i) j := by
  have h := Segment.boundary (S := radial σ i) j
  rw [ite_eq_right (show j ≠ (radial σ i).initial from ne)] at h
  exact ⟨none,Segment.join (Segment.reverse (Segment.cross (S := radial σ i) (σ j)))
    (Segment.join (Segment.reverse h) (Segment.cross (S := radial σ i) j))⟩

variable [Group G] (H : Subgroup G)

def regular (i : I) (p : Config H I I) : Prop :=
  ∀ j, j ≠ i → p.2 j = (p.1 j).val * p.2 (σ j)

omit [Fintype I] [DecidableEq I] in
theorem propagate (i : I) (p : Config H I I) (ok : regular σ H i p)
    (j : I) (n : ℕ) (reach : σ^[n] j = i) : p.2 j * (p.2 i)⁻¹ ∈ H := by
  classical
  induction n generalizing j with
  | zero =>
    have e : j = i := reach
    simp [e]
  | succ n ih =>
    by_cases h : j = i
    · simp [h]
    · rw [ok j h,mul_assoc]
      exact H.mul_mem (p.1 j).property (ih (σ j) (by rwa [Function.iterate_succ_apply] at reach))

def baseConfig (i : I) (x : H) (g : G) : Config H I I :=
  (fun j => if j = i then x else 1,fun _ => g)

variable (cycle : ∀ i j : I, ∃ n : ℕ, σ^[n] j = i)
  {R : Type*} (rep : R → G)
  (cosets : Function.Bijective (fun p : R × H => rep p.1 * p.2.val))

include cycle cosets in
theorem normal_form (i : I) (p : Config H I I) (ok : regular σ H i p) :
    ∃ (a : I → H) (r : R) (x : H),
      shift (fan σ) H (a,1) p = baseConfig H i x (rep r)⁻¹ := by
  obtain ⟨⟨r,t⟩,e⟩ := cosets.surjective (p.2 i)⁻¹
  change rep r * t.val = (p.2 i)⁻¹ at e
  have mem (j : I) : (rep r)⁻¹ * (p.2 j)⁻¹ ∈ H := by
    obtain ⟨n,h⟩ := cycle i j
    have m := H.mul_mem t.property (H.inv_mem (propagate σ H i p ok j n h))
    rw [← e] at m
    simpa [mul_assoc] using m
  let a : I → H := fun j => ⟨_,mem j⟩
  refine ⟨a,r,a i * p.1 i * (a (σ i))⁻¹,?_⟩
  apply Prod.ext
  · funext j
    by_cases h : j = i
    · subst j
      simp [shift,baseConfig,fan]
    · change a j * p.1 j * (a (σ j))⁻¹ = if j = i then _ else 1
      rw [ite_eq_right h,mul_inv_eq_one]
      apply Subtype.ext
      simp [a,ok j h,mul_assoc]
  · funext j
    simp [shift,atVertex,fan,a,baseConfig,mul_assoc]

variable [DecidableEq G] [Fintype G] [Fintype H] (ω : H → H → ℂˣ)
  (c : ∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d))

def stable (i : I) (ψ : Config H I I → ℂ) : Prop :=
  (∀ j, (vertex (fan σ) H ω (.inl j)).mulVec ψ = ψ) ∧
  ∀ j, j ≠ i → (face (fan σ) H j).mulVec ψ = ψ

theorem stable_support {i : I} {ψ : Config H I I → ℂ} (h : stable σ H ω i ψ)
    (p : Config H I I) (ne : ψ p ≠ 0) : regular σ H i p := by
  intro j hj
  have e := congrFun (h.2 j hj) p
  have flat : holonomy (labels H p) ((fan σ).lattice.bdy j) = 1 := by
    by_contra bad
    apply ne
    exact (show 0 = ψ p by simpa [face,Matrix.mulVec_diagonal,bad] using e).symm
  simp only [fan,rim,holonomy,stepVal,labels,List.map_cons,List.map_nil,List.prod_cons,
    List.prod_nil,Sum.elim_inl,Sum.elim_inr,mul_one,ite_true,Bool.false_eq_true,ite_false] at flat
  rw [inv_mul_eq_one,eq_inv_mul_iff_mul_eq] at flat
  exact flat.symm

include c in
theorem stable_shift {i : I} {ψ : Config H I I → ℂ} (h : stable σ H ω i ψ)
    (a : I → H) (p : Config H I I) (ne : ψ p ≠ 0) :
    ψ (shift (fan σ) H (a,1) p) ≠ 0 := by
  classical
  have fixed : (action (fan σ) H ω (a,1)).mulVec ψ = ψ := by
    suffices ∀ s : Finset I, ∀ d : I → H, (∀ j ∉ s, d j = 1) →
        (action (fan σ) H ω (d,1)).mulVec ψ = ψ from
      this Finset.univ a (by simp)
    intro s
    induction s using Finset.induction_on with
    | empty =>
      intro d hd
      have e : (d,(1 : Unit → G)) = (1 : Change H I Unit) :=
        Prod.ext (funext (fun j => hd j (by simp))) rfl
      rw [e,action_one H ω c,Matrix.one_mulVec]
    | @insert j s hj ih =>
      intro d hd
      let k := initialChange (radial σ j) H (d j)
      let b := fun l => if l = j then (1 : H) else d l
      have eq : (d,(1 : Unit → G)) = k.val * (b,1) := by
        apply Prod.ext
        · funext l
          by_cases e : l = j <;> simp [k,b,initialChange,radial,e]
        · exact (one_mul (1 : Unit → G)).symm
      have single := h.1 j
      have localEq : (action (fan σ) H ω k.val).mulVec ψ = ψ := by
        calc
          _ = (action (fan σ) H ω k.val).mulVec ((vertex (fan σ) H ω (.inl j)).mulVec ψ) :=
            by rw [single]
          _ = ψ := by
            rw [Matrix.mulVec_mulVec]
            have e : action (fan σ) H ω k.val * vertex (fan σ) H ω (.inl j) =
                vertex (fan σ) H ω (.inl j) := action_vertex H ω c k
            rw [e,single]
      have rest : ∀ l ∉ s, b l = 1 := by
        intro l hl
        by_cases e : l = j
        · simp [b,e]
        · simp [b,e,hd l (by simp [e,hl])]
      rw [eq,← action_mul _ _ _ c,← Matrix.mulVec_mulVec,ih b rest,localEq]
  have e := congrFun fixed (shift (fan σ) H (a,1) p)
  rw [Matrix.mulVec,dotProduct,Finset.sum_eq_single_of_mem p (Finset.mem_univ _)] at e
  · rw [← e,action,ite_eq_left rfl]
    exact mul_ne_zero (Units.ne_zero _) ne
  · intro q _ neq
    have different : shift (fan σ) H (a,1) p ≠ shift (fan σ) H (a,1) q := by
      intro same
      have r := congrArg (shift (fan σ) H (a,1)⁻¹) same
      simp only [shift_mul,inv_mul_cancel,shift_one] at r
      exact neq r.symm
    simp [action,different]

include c cycle cosets in
theorem determined {i : I} {ψ : Config H I I → ℂ} (h : stable σ H ω i ψ)
    (zero : ∀ z : R × H, ψ (baseConfig H i z.2 (rep z.1)⁻¹) = 0) : ψ = 0 := by
  ext p
  by_contra ne
  obtain ⟨a,r,x,e⟩ := normal_form σ H cycle rep cosets i p (stable_support σ H ω h p ne)
  exact stable_shift σ H ω c h a p ne (e.symm ▸ zero (r,x))

theorem stable_sub {i : I} {ψ φ : Config H I I → ℂ} (h : stable σ H ω i ψ)
    (k : stable σ H ω i φ) : stable σ H ω i (ψ - φ) := by
  exact ⟨fun j => by rw [Matrix.mulVec_sub,h.1 j,k.1 j],
    fun j ne => by rw [Matrix.mulVec_sub,h.2 j ne,k.2 j ne]⟩

include c cosets in
theorem absorbed_stable (i : I) {ψ : Config H I I → ℂ}
    (hx : ψ ∈ absorbed (radial σ i) H ω rep) : stable σ H ω i ψ := by
  have h := ((all_terms_iff (radial σ i) H ω c rep cosets (end_face σ i)
    (other_faces σ i) ψ).mp hx).2
  exact ⟨fun j => h (.inl (.inl j)) (by simp) (by simp),
    fun j ne => h (.inr j) (by simp) (by simpa using ne)⟩

variable [Fintype R]

include c cycle cosets in
theorem complete (i : I) (ψ : Config H I I → ℂ) :
    ψ ∈ absorbed (radial σ i) H ω rep ↔ stable σ H ω i ψ := by
  refine ⟨absorbed_stable σ H rep cosets ω c i,?_⟩
  intro h
  let eval : (Config H I I → ℂ) →ₗ[ℂ] (R × H → ℂ) :=
    { toFun := fun φ z => φ (baseConfig H i z.2 (rep z.1)⁻¹)
      map_add' := by intros; rfl
      map_smul' := by intros; rfl }
  let read := eval.comp (absorbed (radial σ i) H ω rep).subtype
  have inj : Function.Injective read := by
    intro x y e
    have hx := absorbed_stable σ H rep cosets ω c i x.property
    have hy := absorbed_stable σ H rep cosets ω c i y.property
    apply Subtype.ext
    apply sub_eq_zero.mp
    apply determined σ H cycle rep cosets ω c (stable_sub σ H ω hx hy)
    exact fun z => sub_eq_zero.mpr (congrFun e z)
  have dim : Module.finrank ℂ (absorbed (radial σ i) H ω rep) =
      Module.finrank ℂ (R × H → ℂ) := by
    rw [absorbed_dimension (radial σ i) H ω c rep cosets (end_face σ i),Module.finrank_pi]
    exact (Fintype.card_congr (Equiv.ofBijective _ cosets)).symm
  have onto : Function.Surjective read :=
    (LinearMap.injective_iff_surjective_of_finrank_eq_finrank dim).mp inj
  obtain ⟨x,hx⟩ := onto (eval ψ)
  have e := determined σ H cycle rep cosets ω c
    (stable_sub σ H ω (absorbed_stable σ H rep cosets ω c i x.property) h)
    (fun z => sub_eq_zero.mpr (congrFun hx z))
  exact (sub_eq_zero.mp e) ▸ x.property

def sector (i : I) : Submodule ℂ (Config H I I → ℂ) where
  carrier := {ψ | stable σ H ω i ψ}
  zero_mem' := by constructor <;> intros <;> simp
  add_mem' := by
    intro x y hx hy
    exact ⟨fun j => by rw [Matrix.mulVec_add,hx.1 j,hy.1 j],
      fun j ne => by rw [Matrix.mulVec_add,hx.2 j ne,hy.2 j ne]⟩
  smul_mem' := by
    intro d x hx
    exact ⟨fun j => by rw [Matrix.mulVec_smul,hx.1 j],
      fun j ne => by rw [Matrix.mulVec_smul,hx.2 j ne]⟩

include cycle c cosets in
theorem sector_eq (i : I) : sector σ H ω i = absorbed (radial σ i) H ω rep :=
  Submodule.ext (fun ψ => (complete σ H cycle rep cosets ω c i ψ).symm)

include cycle c cosets in
theorem sector_dimension (i : I) :
    Module.finrank ℂ (sector σ H ω i) = Fintype.card G := by
  rw [sector_eq σ H cycle rep cosets ω c i]
  exact absorbed_dimension (radial σ i) H ω c rep cosets (end_face σ i)

include cycle c cosets in
theorem sector_closed (i : I) (a t : G) :
    ∀ ψ ∈ sector σ H ω i, Matrix.toLin' (terminalOp (radial σ i) H ω i a t) ψ ∈
      sector σ H ω i := by
  rw [sector_eq σ H cycle rep cosets ω c i]
  exact fun _ h => terminal_closed (radial σ i) H ω c rep cosets (end_face σ i) a t h

def response (i : I) (a t : G) : ℂ :=
  LinearMap.trace ℂ (sector σ H ω i)
    ((Matrix.toLin' (terminalOp (radial σ i) H ω i a t)).restrict
      (sector_closed σ H cycle rep cosets ω c i a t))

include cycle c cosets in
theorem sector_character [DecidablePred (· ∈ H)] (i : I) (a t : G) :
    response σ H cycle rep cosets ω c i a t =
      ∑ r, EdgePair.inducedValue H ω (source a (rep r)) (source t (rep r)) := by
  have onSpace (U : Submodule ℂ (Config H I I → ℂ))
      (eq : U = absorbed (radial σ i) H ω rep)
      (h : ∀ ψ ∈ U, Matrix.toLin' (terminalOp (radial σ i) H ω i a t) ψ ∈ U) :
      LinearMap.trace ℂ U ((Matrix.toLin' (terminalOp (radial σ i) H ω i a t)).restrict h) =
        ∑ r, EdgePair.inducedValue H ω (source a (rep r)) (source t (rep r)) := by
    subst U
    exact absorption_character (radial σ i) H ω c rep cosets (end_face σ i) a t
  exact onSpace _ (sector_eq σ H cycle rep cosets ω c i)
    (sector_closed σ H cycle rep cosets ω c i a t)

open scoped Classical

def singleRep (_ : Unit) : G := 1

omit [DecidableEq G] [Fintype G] in
theorem singleCover :
    Function.Bijective (fun p : Unit × (⊤ : Subgroup G) => singleRep p.1 * p.2.val) := by
  constructor
  · rintro ⟨⟨⟩,x⟩ ⟨⟨⟩,y⟩ h
    simp [singleRep] at h
    simp [h]
  · intro g
    exact ⟨((),⟨g,Subgroup.mem_top g⟩),one_mul g⟩

variable (μ : G → G → ℂˣ)
    (cμ : ∀ a b d, μ a b * μ (a*b) d = μ b d * μ a (b*d))

def fullResponse (i : I) (a t : G) :=
  response σ (⊤ : Subgroup G) cycle singleRep singleCover (fun x y => μ x.val y.val)
    (fun x y z => cμ x.val y.val z.val) i a t

include cycle cμ in
theorem full_trace (i : I) (a t : G) (h : Commute a t) :
    fullResponse σ cycle μ cμ i a t = (μ a t / μ t a : ℂˣ) := by
  unfold fullResponse
  rw [sector_character]
  have comm : Commute (⟨a,Subgroup.mem_top a⟩ : (⊤ : Subgroup G)) ⟨t,Subgroup.mem_top t⟩ :=
    Subtype.ext h.eq
  simp [singleRep,source,EdgePair.inducedValue,EdgePair.fixedWeight,comm]

include cycle cμ in
theorem scalar_iff (i : I) :
    (∃ A : Ribbon G ℂ, Consistent A ∧ ∀ a t, Commute a t →
      bulkCharacter A a t = fullResponse σ cycle μ cμ i a t) ↔
    ∃ C : Group.Abelianization (⊤ : Subgroup G) → Group.Abelianization (⊤ : Subgroup G) → ℂ,
      AltBichar ⊤ C ∧ ∀ x y : (⊤ : Subgroup G), Commute x.val y.val →
        C (Group.Abelianization.of x) (Group.Abelianization.of y) = ↑(μ x y / μ y x) := by
  have norm (a : G) (_ : a ∈ (⊤ : Subgroup G)) : μ a 1 = μ 1 a := by
    have e := cμ a 1 a
    rw [mul_one,one_mul] at e
    exact mul_right_cancel e
  rw [← label_iff_abelianization ⊤ μ norm]
  constructor
  · rintro ⟨A,ok,matchA⟩
    exact ⟨A,ok,full_bulk_label ok μ (fun a t h =>
      (matchA a t h).trans (full_trace σ cycle μ cμ i a t h))⟩
  · rw [label_extension_iff ⊤ μ norm]
    rintro ⟨β,hβ,agrees⟩
    obtain ⟨ok,character⟩ := induced_solution ⊤ hβ μ agrees singleRep singleCover
    refine ⟨_,ok,?_⟩
    intro a t h
    rw [character a t h,full_trace σ cycle μ cμ i a t h]
    simp [singleRep]

include cycle in
theorem square_obstruction (i : I) :
    ¬ ∃ A : Ribbon SquareDouble.D ℂ, Consistent A ∧
      ∀ a t, Commute a t → bulkCharacter A a t =
        fullResponse σ cycle SquareDouble.twist SquareDouble.twist_cocycle i a t := by
  rintro ⟨A,ok,h⟩
  exact SquareDouble.no_bulk_realization ⟨A,ok,fun a t e =>
    (h a t e).trans (full_trace σ cycle _ SquareDouble.twist_cocycle i a t e)⟩

end

end WeylLib.Ribbon.Loop.BoundaryLattice.Disk
