import WeylLib.BoundaryLattice
import WeylLib.Condensation

namespace WeylLib.Ribbon.Loop.BoundaryLattice

open WeylLib.Gauge

variable {G I J E P : Type*} [Group G] [DecidableEq I]

inductive Path (L : Geometry I J E P) (i : I) : List E → I ⊕ J → Prop
  | start : Path L i [] (.inl i)
  | step {es : List E} {e : E} : Path L i es (L.src e) → Path L i (es ++ [e]) (L.dst e)

structure Strip (L : Geometry I J E P) where
  initial : I
  terminal : J
  spine : List E
  route : Path L initial spine (.inr terminal)
  cut : E → Option (List E)
  access : ∀ e es, cut e = some es → Path L initial es (L.src e)
  clean : ∀ e ∈ spine, cut e = none
  separate : ∀ e es, cut e = some es → ∀ b ∈ es, cut b = none

variable {L : Geometry I J E P} (S : Strip L) (H : Subgroup G)

def along (p : Config H I E) (es : List E) : G := (es.map p.2).prod

omit [DecidableEq I] in
theorem along_shift {i : I} {es : List E} {v : I ⊕ J} (path : Path L i es v)
    (a : Change H I J) (p : Config H I E) :
    along H (shift L H a p) es = (a.1 i).val * along H p es * (atVertex H a v)⁻¹ := by
  induction path with
  | start => simp [along,atVertex]
  | @step es e _ ih =>
    simp only [along,List.map_append,List.prod_append,List.map_singleton,List.prod_singleton] at *
    rw [ih]
    simp [shift,mul_assoc]

def carried (p : Config H I E) (x : H) : Option (List E) → G
  | none => 1
  | some es => source x.val (along H p es)

def insertFlux (x : H) (p : Config H I E) : Config H I E :=
  (fun i => if i = S.initial then x*p.1 i else p.1 i,
   fun e => carried H p x (S.cut e) * p.2 e)

theorem along_insert (x : H) (p : Config H I E) (es : List E)
    (clear : ∀ e ∈ es, S.cut e = none) :
    along H (insertFlux S H x p) es = along H p es := by
  unfold along
  rw [List.map_congr_left (g := p.2) (fun e he => by simp [insertFlux,clear e he,carried])]

theorem insert_mul (x y : H) (p : Config H I E) :
    insertFlux S H x (insertFlux S H y p) = insertFlux S H (x*y) p := by
  apply Prod.ext
  · funext i
    by_cases h : i = S.initial <;> simp [insertFlux,h,mul_assoc]
  · funext e
    change carried H (insertFlux S H y p) x (S.cut e) * (carried H p y (S.cut e) * p.2 e) =
      carried H p (x*y) (S.cut e) * p.2 e
    cases h : S.cut e with
    | none => simp [carried]
    | some es =>
      simp only [carried,along_insert S H y p es (S.separate e es h)]
      simp [source,mul_assoc]

theorem insert_shift (x : H) (a : Change H I J) (p : Config H I E) :
    insertFlux S H x (shift L H a p) =
      shift L H a (insertFlux S H (source x (a.1 S.initial)) p) := by
  apply Prod.ext
  · funext i
    by_cases h : i = S.initial <;> simp [insertFlux,shift,h,source,mul_assoc]
  · funext e
    have eq : carried H (shift L H a p) x (S.cut e) * atVertex H a (L.src e) =
        atVertex H a (L.src e) * carried H p (source x (a.1 S.initial)) (S.cut e) := by
      cases h : S.cut e with
      | none => simp [carried]
      | some es =>
        simp only [carried,along_shift H (S.access e es h)]
        simp [source,mul_assoc]
    change carried H (shift L H a p) x (S.cut e) *
      (atVertex H a (L.src e) * p.2 e * (atVertex H a (L.dst e))⁻¹) = _
    rw [← mul_assoc,← mul_assoc,eq]
    simp [shift,insertFlux,mul_assoc]

abbrev Mark (E : Type*) := Option (List E)

inductive Segment (S : Strip L) : Mark E → List ((I ⊕ E) × Bool) → Mark E → Prop
  | boundary (i : I) : Segment S (if i = S.initial then some [] else none) [(.inl i,true)] none
  | cross (e : E) : Segment S (S.cut e) [(.inr e,true)] none
  | follow (es : List E) (e : E) (clear : S.cut e = none) :
      Segment S (some es) [(.inr e,true)] (some (es ++ [e]))
  | reverse {a b : Mark E} {e : I ⊕ E} :
      Segment S a [(e,true)] b → Segment S b [(e,false)] a
  | join {a b d : Mark E} {u v} :
      Segment S a u b → Segment S b v d → Segment S a (u ++ v) d

theorem segment_transport {a b : Mark E} {es} (path : Segment S a es b)
    (x : H) (p : Config H I E) :
    holonomy (labels H (insertFlux S H x p)) es =
      carried H p x a * holonomy (labels H p) es * (carried H p x b)⁻¹ := by
  induction path with
  | boundary i =>
    by_cases h : i = S.initial <;>
      simp [holonomy,stepVal,labels,insertFlux,h,carried,source,along]
  | cross e => simp [holonomy,stepVal,labels,insertFlux,carried]
  | follow es e h => simp [holonomy,stepVal,labels,insertFlux,h,carried,source,along,mul_assoc]
  | reverse _ ih =>
    simp only [holonomy,List.map_singleton,List.prod_singleton,stepVal,ite_true] at ih
    simp [holonomy,stepVal,ih,mul_assoc]
  | join _ _ hu hv =>
    simp only [holonomy,List.map_append,List.prod_append] at *
    rw [hu,hv]
    simp [mul_assoc]

def internalFace (f : P) : Prop := ∃ a, Segment S a (L.lattice.bdy f) a

theorem flat_insert {f : P} (inside : internalFace S f) (x : H) (p : Config H I E) :
    holonomy (labels H (insertFlux S H x p)) (L.lattice.bdy f) = 1 ↔
      holonomy (labels H p) (L.lattice.bdy f) = 1 := by
  obtain ⟨a,path⟩ := inside
  rw [segment_transport S H path,mul_inv_eq_one]
  simp

variable (ω : H → H → ℂˣ)
  (c : ∀ a b d, ω a b * ω (a*b) d = ω b d * ω a (b*d))

include c in
omit [DecidableEq I] in
theorem edge_slide (x l r p : H) :
    ω x (l*p*r⁻¹) * edge H ω l r p =
      phase ω x l * (edge H ω l r (source x l*p) * ω (source x l) p) := by
  have h := c x (l*p*r⁻¹) r
  rw [inv_mul_cancel_right] at h
  have k := c l (source x l) p
  have m : l * source x l = x*l := by simp [source,mul_assoc]
  rw [m] at k
  have d := c x l p
  unfold phase edge
  rw [← mul_assoc l,m,show x*l*p*r⁻¹ = x*(l*p*r⁻¹) by simp [mul_assoc]]
  rw [← mul_div_assoc,div_mul_eq_mul_div (ω l (source x l*p)),div_mul_eq_mul_div,← mul_div_assoc,div_div]
  apply div_eq_div_iff_mul_eq_mul.mpr
  simp only [mul_assoc]
  calc
    _ = (ω x (l*p*r⁻¹) * ω (x*(l*p*r⁻¹)) r) * (ω l p * ω l (source x l)) := by ac_rfl
    _ = ω (l*p*r⁻¹) r * (ω l (source x l) * (ω l p * ω x (l*p))) := by rw [h]; ac_rfl
    _ = ω (l*p*r⁻¹) r * (ω x l * (ω l (source x l) * ω (x*l) p)) := by rw [← d]; ac_rfl
    _ = _ := by rw [k]; ac_rfl

variable [Fintype I]

include c in
theorem weight_slide (x : H) (a : Change H I J) (p : Config H I E) :
    ω x ((shift L H a p).1 S.initial) * weight L H ω a p =
      phase ω x (a.1 S.initial) * (weight L H ω a
        (insertFlux S H (source x (a.1 S.initial)) p) * ω (source x (a.1 S.initial)) (p.1 S.initial)) := by
  unfold weight
  rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ S.initial),
    ← Finset.mul_prod_erase _ (fun i => edge H ω (a.1 i) (a.1 (L.next i))
      ((insertFlux S H (source x (a.1 S.initial)) p).1 i)) (Finset.mem_univ S.initial)]
  simp only [insertFlux,shift,ite_true]
  have e : (∏ i ∈ Finset.univ.erase S.initial, edge H ω (a.1 i) (a.1 (L.next i))
      (if i = S.initial then source x (a.1 S.initial)*p.1 i else p.1 i)) =
      ∏ i ∈ Finset.univ.erase S.initial, edge H ω (a.1 i) (a.1 (L.next i)) (p.1 i) := by
    apply Finset.prod_congr rfl
    intro i hi
    rw [ite_eq_right (Finset.mem_erase.mp hi).1]
  rw [e,← mul_assoc,edge_slide H ω c,mul_assoc,mul_right_comm _ (ω (source _ _) _)]

variable [Fintype E] [DecidableEq E] [Fintype G] [DecidableEq G] [Fintype H]

abbrev RibbonOp (I E : Type*) := Matrix (Config H I E) (Config H I E) ℂ

noncomputable def ribbon (x : H) (g : G) : RibbonOp H I E :=
  fun q p => if along H p S.spine = g then
    if q = insertFlux S H x p then (ω x (p.1 S.initial) : ℂ) else 0 else 0

theorem ribbon_face (f : P) (inside : internalFace S f) (x : H) (g : G) :
    Commute (face L H f) (ribbon S H ω x g) := by
  ext q p
  simp only [face,Matrix.diagonal_mul,Matrix.mul_diagonal,ribbon]
  by_cases h : q = insertFlux S H x p
  · subst q
    simp [flat_insert S H inside,mul_comm]
  · simp [h]

include c in
theorem ribbon_mul (x y : H) (g h : G) :
    ribbon S H ω x g * ribbon S H ω y h =
      if g = h then (ω x y : ℂ) • ribbon S H ω (x*y) h else 0 := by
  ext q p
  by_cases ph : along H p S.spine = h
  · subst h
    by_cases e : g = along H p S.spine
    · subst g
      rw [ite_eq_left rfl,Matrix.smul_apply,smul_eq_mul]
      simp only [Matrix.mul_apply,ribbon,ite_true,mul_ite,mul_zero,Finset.sum_ite_eq',
        Finset.mem_univ,along_insert S H y p S.spine S.clean,insert_mul,ite_mul,zero_mul]
      rw [show (insertFlux S H y p).1 S.initial = y*p.1 S.initial by simp [insertFlux]]
      simp only [← Units.val_mul,mul_comm (ω x (y*_)),← c]
    · rw [ite_eq_right e]
      simp only [Matrix.mul_apply,ribbon,ite_true,mul_ite,mul_zero,Finset.sum_ite_eq',
        Finset.mem_univ,along_insert S H y p S.spine S.clean,ite_eq_right (Ne.symm e),
        zero_mul,Matrix.zero_apply]
  · split <;> simp [Matrix.mul_apply,ribbon,ph]

include c in
theorem ribbon_action (x : H) (g : G) (a : Change H I J) :
    let l := a.1 S.initial
    ribbon S H ω x g * action L H ω a =
      (phase ω x l : ℂ) • (action L H ω a * ribbon S H ω (source x l)
        (l.val⁻¹*g*a.2 S.terminal)) := by
  intro l
  ext q p
  have e : along H (shift L H a p) S.spine = g ↔
      along H p S.spine = l.val⁻¹*g*a.2 S.terminal := by
    rw [along_shift H S.route,mul_inv_eq_iff_eq_mul]
    change l.val * _ = g * a.2 S.terminal ↔ _
    rw [mul_assoc l.val⁻¹,eq_inv_mul_iff_mul_eq]
  simp only [Matrix.smul_apply,smul_eq_mul,Matrix.mul_apply,ribbon,action,mul_ite,mul_zero,
    Finset.sum_ite_eq',Finset.mem_univ,ite_true,e,insert_shift]
  by_cases h : along H p S.spine = l.val⁻¹*g*a.2 S.terminal
  · simp only [h,ite_true,mul_ite,mul_zero,Finset.sum_ite_eq',Finset.mem_univ,ite_mul,zero_mul]
    split
    · exact congrArg Units.val (weight_slide S H ω c x a p)
    · rfl
  · simp [h]

noncomputable def dressed (x : H) (g : G) : RibbonOp H I E :=
  ∑ k : H, (phase ω x k : ℂ) • ribbon S H ω (source x k) (k.val⁻¹*g)

include c in
theorem dressed_action (x : H) (g : G) (a : Change H I J) :
    dressed S H ω x g * action L H ω a =
      action L H ω a * dressed S H ω x (g*a.2 S.terminal) := by
  unfold dressed
  rw [Finset.sum_mul,Finset.mul_sum]
  conv => rhs; rw [← Equiv.sum_comp (Equiv.mulRight (a.1 S.initial))]
  apply Finset.sum_congr rfl
  intro k _
  rw [smul_mul_assoc,ribbon_action S H ω c,smul_smul,← Units.val_mul,← phase_transport ω c,
    ← source_mul,show Equiv.mulRight (a.1 S.initial) k = k*a.1 S.initial from rfl,
    mul_smul_comm,Subgroup.coe_mul,mul_inv_rev]
  simp only [mul_assoc]

theorem dressed_face (f : P) (inside : internalFace S f) (x : H) (g : G) :
    Commute (face L H f) (dressed S H ω x g) := by
  unfold Commute SemiconjBy dressed
  rw [Finset.mul_sum,Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro k _
  rw [mul_smul_comm,smul_mul_assoc,(ribbon_face S H ω f inside _ _).eq]

variable [Fintype J] [DecidableEq J]

include c in
theorem dressed_vertex (v : I ⊕ J) (ne : v ≠ Sum.inr S.terminal) (x : H) (g : G) :
    Commute (vertex L H ω v) (dressed S H ω x g) := by
  unfold Commute SemiconjBy vertex
  rw [smul_mul_assoc,mul_smul_comm,Finset.sum_mul,Finset.mul_sum]
  apply congrArg (_ • ·)
  apply Finset.sum_congr rfl
  intro a _
  have e : a.val.2 S.terminal = 1 := a.property _ (Ne.symm ne)
  rw [dressed_action S H ω c,e,mul_one]

include c in
theorem dressed_preserves (x : H) (g : G) (i : (I ⊕ J) ⊕ P)
    (away : Sum.elim (fun v => v ≠ Sum.inr S.terminal) (internalFace S) i) :
    term L H ω i * (dressed S H ω x g * groundFamily L H ω) =
      dressed S H ω x g * groundFamily L H ω := by
  have comm : Commute (term L H ω i) (dressed S H ω x g) := by
    cases i with
    | inl v => exact dressed_vertex S H ω c v away x g
    | inr f => exact dressed_face S H ω f away x g
  rw [← mul_assoc,comm.eq,mul_assoc,term_ground L H ω c]

def detects (f : P) : Prop := Segment S none (L.lattice.bdy f) (some S.spine)

omit [Fintype I] [Fintype J] [Fintype E] [Fintype G] [Fintype H] [DecidableEq E]
  [DecidableEq G] [DecidableEq J] in
theorem distinguish {f : P} (endFace : detects S f) {p q : Config H I E}
    (fp : Flat L H p) (fq : Flat L H q) {x y : H}
    (eq : insertFlux S H x p = insertFlux S H y q) : x = y ∧ p = q := by
  have spine := congrArg (fun r => along H r S.spine) eq
  simp only [along_insert S H _ _ _ S.clean] at spine
  have e := congrArg (fun r => holonomy (labels H r) (L.lattice.bdy f)) eq
  rw [segment_transport S H endFace,segment_transport S H endFace,fp f,fq f] at e
  simp [carried,source,spine] at e
  subst y
  have cancel (r : Config H I E) : insertFlux S H x⁻¹ (insertFlux S H x r) = r := by
    rw [insert_mul,inv_mul_cancel]
    apply Prod.ext
    · simp [insertFlux]
    · funext b
      cases d : S.cut b <;> simp [insertFlux,d,carried,source]
  exact ⟨rfl,(cancel p).symm.trans ((congrArg (insertFlux S H x⁻¹) eq).trans (cancel q))⟩

omit [Fintype J] [DecidableEq J] in
theorem ribbon_ground_entry {f : P} (endFace : detects S f) (ψ : Config H I E → ℂ)
    (support : ∀ r, ψ r ≠ 0 → Flat L H r) {p : Config H I E} (fp : Flat L H p)
    (x y : H) (g : G) :
    (ribbon S H ω y g).mulVec ψ (insertFlux S H x p) =
      if (x,along H p S.spine) = (y,g) then (ω x (p.1 S.initial) : ℂ) * ψ p else 0 := by
  rw [Matrix.mulVec,dotProduct,Finset.sum_eq_single_of_mem p (Finset.mem_univ _)]
  · by_cases e : x = y
    · subst y
      simp [ribbon]
    · have ne : insertFlux S H x p ≠ insertFlux S H y p :=
        fun h => e (distinguish S H endFace fp fp h).1
      simp [ribbon,e,ne]
  · intro q _ ne
    by_cases h : ψ q = 0
    · rw [h,mul_zero]
    · have d : insertFlux S H x p ≠ insertFlux S H y q :=
        fun e => ne (distinguish S H endFace fp (support q h) e).2.symm
      simp [ribbon,d]

theorem ground_support (p : Config H I E) (ne : groundState L H ω p ≠ 0) : Flat L H p := by
  by_contra h
  apply ne
  simp [groundState,groundFamily,flatProj,Matrix.diagonal_mul,h,Matrix.col_apply]

def terminalChange (t : G) : Change H I J :=
  (1,fun j => if j = S.terminal then t⁻¹ else 1)

include c in
theorem local_ground {v : I ⊕ J} (a : Change H I J) (loc : a ∈ localGroup H v) :
    action L H ω a * groundFamily L H ω = groundFamily L H ω := by
  classical
  have comm : Commute (flatProj L H) (action L H ω a) := by
    ext q r
    simp only [flatProj,Matrix.diagonal_mul,Matrix.mul_diagonal,action]
    by_cases e : q = shift L H a r
    · subst q
      have flat : Flat L H (shift L H a r) ↔ Flat L H r :=
        flat_shift L H (v := v) ⟨a,loc⟩ r
      simp [mul_comm]
      exact if_congr flat rfl rfl
    · simp [e]
  rw [groundFamily,← mul_assoc,← comm.eq,mul_assoc,orbitSum,Finset.mul_sum]
  simp only [action_mul L H ω c]
  exact congrArg (flatProj L H * ·) (Equiv.sum_comp (Equiv.mulLeft a) (action L H ω))

include c in
theorem terminal_ground (g : G) :
    action L H ω (terminalChange S H g) * groundFamily L H ω = groundFamily L H ω := by
  classical
  let a := terminalChange S H g
  have loc : a ∈ localGroup H (.inr S.terminal) := by
    intro w ne
    cases w with
    | inl i => rfl
    | inr j => simp [atVertex,a,terminalChange,show j ≠ S.terminal from fun e => ne (congrArg Sum.inr e)]
  change action L H ω a * groundFamily L H ω = groundFamily L H ω
  exact local_ground H ω c a loc

include c in
theorem spine_ground (g : G) :
    ∃ p, along H p S.spine = g ∧ groundState L H ω p ≠ 0 := by
  let a := terminalChange S H g
  let p := shift L H a 1
  refine ⟨p,?_,?_⟩
  · have e : along H (1 : Config H I E) S.spine = 1 := by
      simp [along,show (1 : E → G) = fun _ => 1 by rfl]
    rw [show p = shift L H a 1 from rfl,along_shift H S.route,e]
    simp [atVertex,a,terminalChange]
  · have h : action L H ω a * groundFamily L H ω = groundFamily L H ω := terminal_ground S H ω c g
    have e := congrFun (congrFun h p) 1
    rw [Matrix.mul_apply,Finset.sum_eq_single_of_mem 1 (Finset.mem_univ _)] at e
    · change groundFamily L H ω p 1 ≠ 0
      rw [← e,action,ite_eq_left (show p = shift L H a 1 from rfl)]
      exact mul_ne_zero (Units.ne_zero _) (ground_entry L H ω c)
    · intro r _ ne
      have d : p ≠ shift L H a r := by
        intro eq
        have k := congrArg (shift L H a⁻¹) eq
        simp only [p,shift_mul,inv_mul_cancel,shift_one] at k
        exact ne k.symm
      simp [action,d]

noncomputable def excitation (x : H) (g : G) :=
  (dressed S H ω x g).mulVec (groundState L H ω)

theorem excitation_entry {f : P} (endFace : detects S f) {p : Config H I E}
    (fp : Flat L H p) (x y : H) (g : G) :
    excitation S H ω y g (insertFlux S H x p) =
      ∑ k : H, (phase ω y k : ℂ) *
        (if (x,along H p S.spine) = (source y k,k.val⁻¹*g) then
          (ω x (p.1 S.initial) : ℂ) * groundState L H ω p else 0) := by
  rw [excitation,dressed,Matrix.sum_mulVec]
  simp only [Finset.sum_apply,Matrix.smul_mulVec,Pi.smul_apply,smul_eq_mul,
    ribbon_ground_entry S H ω endFace _ (ground_support (L := L) H ω) fp]

variable {R : Type*} (rep : R → G)
  (cosets : Function.Bijective (fun p : R × H => rep p.1 * p.2.val))

include c cosets in
theorem excitation_independent [Fintype R] {f : P} (endFace : detects S f) :
    LinearIndependent ℂ (fun z : R × H => excitation S H ω z.2 (rep z.1)⁻¹) := by
  classical
  apply Fintype.linearIndependent_iff.mpr
  intro a ha
  rintro ⟨i,x⟩
  obtain ⟨p,hp,ne⟩ := spine_ground S H ω c (rep i)⁻¹
  have read (j : R) (y : H) :
      excitation S H ω y (rep j)⁻¹ (insertFlux S H x p) =
        if (i,x) = (j,y) then (ω x (p.1 S.initial) : ℂ) * groundState L H ω p else 0 := by
    rw [excitation_entry S H ω endFace (ground_support (L := L) H ω p ne),Finset.sum_eq_single_of_mem 1
      (Finset.mem_univ _)]
    · have inj : Function.Injective rep := by
        intro r s e
        have h : (r,(1 : H)) = (s,1) := cosets.injective (by simp [e])
        exact congrArg Prod.fst h
      simp [hp,(phase_transport ω c).identity,source,inj.eq_iff,and_comm]
    · intro k _ hk
      have h : along H p S.spine ≠ k.val⁻¹*(rep j)⁻¹ := by
        rw [hp,← mul_inv_rev,Ne,inv_inj]
        intro e
        have same : (i,(1 : H)) = (j,k) := cosets.injective (by simpa using e)
        exact hk (congrArg Prod.snd same.symm)
      simp [h]
  have e := congrFun ha (insertFlux S H x p)
  simp only [Finset.sum_apply,Pi.smul_apply,read,smul_eq_mul,mul_ite,mul_zero,
    Finset.sum_ite_eq,Finset.mem_univ,ite_true,Pi.zero_apply] at e
  exact (mul_eq_zero.mp e).resolve_right (mul_ne_zero (Units.ne_zero _) ne)

noncomputable def fluxRead (f : P) (b : G) : RibbonOp H I E :=
  Matrix.diagonal (fun p => if (holonomy (labels H p) (L.lattice.bdy f))⁻¹ = b then 1 else 0)

omit [Fintype J] [DecidableEq J] in
theorem read_ribbon {f : P} (endFace : detects S f) (b : G) (x : H) (g : G) :
    fluxRead (L := L) H f b * (ribbon S H ω x g * flatProj L H) =
      (if source x.val g = b then (1 : ℂ) else 0) • (ribbon S H ω x g * flatProj L H) := by
  classical
  ext q p
  simp only [fluxRead,Matrix.diagonal_mul,Matrix.smul_apply,smul_eq_mul,flatProj,
    Matrix.mul_diagonal,ribbon]
  by_cases flat : Flat L H p
  · by_cases h : along H p S.spine = g
    · by_cases e : q = insertFlux S H x p
      · subst q
        rw [segment_transport S H endFace x p,flat f]
        simp [carried,h]
      · simp [e]
    · simp [h]
  · simp [flat]

theorem read_excitation {f : P} (endFace : detects S f) (b : G) (x : H) (g : G) :
    (fluxRead (L := L) H f b).mulVec (excitation S H ω x g) =
      (if source x.val g = b then (1 : ℂ) else 0) • excitation S H ω x g := by
  have e : fluxRead (L := L) H f b * (dressed S H ω x g * flatProj L H) =
      (if source x.val g = b then (1 : ℂ) else 0) • (dressed S H ω x g * flatProj L H) := by
    rw [dressed,Finset.sum_mul,Finset.mul_sum,Finset.smul_sum]
    apply Finset.sum_congr rfl
    intro k _
    rw [smul_mul_assoc,mul_smul_comm,read_ribbon S H ω endFace,
      show source (source x k).val (k.val⁻¹*g) = source x.val g by simp [source,mul_assoc],
      smul_comm]
  have h := congrArg (fun M => Matrix.col (M * orbitSum L H ω) 1) e
  simp only [smul_mul_assoc,mul_assoc] at h
  exact h

include c in
theorem move_excitation (x : H) (g t : G) :
    (action L H ω (terminalChange S H t)).mulVec (excitation S H ω x g) =
      excitation S H ω x (g*t) := by
  have h := dressed_action S H ω c x (g*t) (terminalChange S H t)
  rw [show (terminalChange S H t).2 S.terminal = t⁻¹ by simp [terminalChange],
      mul_inv_cancel_right] at h
  have e := congrArg (fun M => Matrix.col (M * groundFamily L H ω) 1) h.symm
  simp only [mul_assoc,terminal_ground S H ω c] at e
  exact e

open EdgePair

noncomputable def realize :
    LocalOp H →ₗ[ℂ] (Config H I E → ℂ) where
  toFun X := ∑ z : H × G, (X (z.1,1,z.2) (1,1,z.2) / (ω z.1 1 : ℂ)) •
    (ribbon S H ω z.1 z.2).mulVec (groundState L H ω)
  map_add' := by
    intro X Y
    simp only [Matrix.add_apply,add_div,add_smul,Finset.sum_add_distrib]
  map_smul' := by
    intro d X
    simp only [Matrix.smul_apply,smul_eq_mul,mul_div_assoc,mul_smul,Finset.smul_sum,
      RingHom.id_apply]

theorem realize_endpoint (x : H) (g : G) :
    realize S H ω (endpoint H ω x g) =
      (ribbon S H ω x g).mulVec (groundState L H ω) := by
  change (∑ z : H × G, (endpoint H ω x g (z.1,1,z.2) (1,1,z.2) / (ω z.1 1 : ℂ)) • _) = _
  rw [Finset.sum_eq_single_of_mem (x,g) (Finset.mem_univ _)]
  · simp [endpoint,Units.ne_zero]
  · rintro ⟨y,h⟩ _ ne
    by_cases e : h = g
    · subst h
      simp [endpoint,show y ≠ x from fun eq => ne (by rw [eq])]
    · simp [endpoint,e]

include c in
theorem realize_channel (x : H) (g : G) :
    realize S H ω (channel H ω x g) = excitation S H ω x g := by
  rw [channel_expansion H ω c,excitation,dressed,Matrix.sum_mulVec,map_sum]
  conv => lhs; rw [← Equiv.sum_comp (Equiv.inv H)]
  apply Finset.sum_congr rfl
  intro k _
  rw [show Equiv.inv H k = k⁻¹ from rfl,inv_inv,Subgroup.coe_inv,map_smul,realize_endpoint,
    Matrix.smul_mulVec]

include c cosets in
theorem excitation_coordinates [Fintype R] (X : LocalOp H) (hx : X ∈ channelSpace H ω) :
    ∑ z : R × H, coefficient H ω rep z X • excitation S H ω z.2 (rep z.1)⁻¹ =
      realize S H ω X := by
  have h := congrArg (realize S H ω) (coordinates H ω c rep cosets X hx)
  simp only [map_sum,map_smul,representative,realize_channel S H ω c] at h
  exact h

include c in
theorem realize_faithful {f : P} (endFace : detects S f)
    (X : LocalOp H) (hx : X ∈ endpointSpace H ω) (zero : realize S H ω X = 0) : X = 0 := by
  rw [endpointSpace,Submodule.mem_span_range_iff_exists_fun] at hx
  obtain ⟨d,rfl⟩ := hx
  rw [map_sum] at zero
  have h (z : H × G) : d z = 0 := by
    obtain ⟨p,hp,ne⟩ := spine_ground S H ω c z.2
    have e := congrFun zero (insertFlux S H z.1 p)
    have fp := ground_support (L := L) H ω p ne
    simp only [map_smul,realize_endpoint,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,
      ribbon_ground_entry S H ω endFace _ (ground_support (L := L) H ω) fp,hp,Prod.mk.eta,
      mul_ite,mul_zero,Finset.sum_ite_eq,Finset.mem_univ,ite_true,Pi.zero_apply] at e
    exact (mul_eq_zero.mp e).resolve_right (mul_ne_zero (Units.ne_zero _) ne)
  simp [h]

noncomputable def terminalOp (f : P) (b t : G) :=
  action L H ω (terminalChange S H t) * fluxRead (L := L) H f b

include c in
theorem intertwine {f : P} (endFace : detects S f) (b t : G)
    (X : LocalOp H) (hx : X ∈ channelSpace H ω) :
    (terminalOp S H ω f b t).mulVec (realize S H ω X) =
      realize S H ω (doubleAction H b t X) := by
  induction hx using Submodule.span_induction with
  | zero => simp
  | add _ _ _ _ ha hb => rw [map_add,Matrix.mulVec_add,ha,hb,map_add,map_add]
  | smul _ _ _ ha => rw [map_smul,Matrix.mulVec_smul,ha,map_smul,map_smul]
  | mem _ h =>
    obtain ⟨⟨x,g⟩,rfl⟩ := h
    dsimp only
    rw [terminalOp,← Matrix.mulVec_mulVec,realize_channel S H ω c,
      read_excitation S H ω endFace,Matrix.mulVec_smul,move_excitation S H ω c,
      doubleAction,LinearMap.comp_apply,flux_channel H ω c]
    split <;> simp [right_channel H ω c,realize_channel S H ω c]

include c cosets in
theorem terminal_matrix [Fintype R] {f : P} (endFace : detects S f)
    (b t : G) (z : R × H) :
    (terminalOp S H ω f b t).mulVec (excitation S H ω z.2 (rep z.1)⁻¹) =
      ∑ w : R × H, channelMatrix H ω rep b t w z • excitation S H ω w.2 (rep w.1)⁻¹ := by
  have hx : representative H ω rep z ∈ channelSpace H ω :=
    Submodule.subset_span ⟨(z.2,(rep z.1)⁻¹),rfl⟩
  rw [← realize_channel S H ω c]
  refine (intertwine S H ω c endFace b t _ hx).trans ?_
  exact (excitation_coordinates S H ω c rep cosets _ (double_closed H ω c b t hx)).symm

def initialChange (k : H) : localGroup H (Sum.inl S.initial : I ⊕ J) :=
  ⟨(fun i => if i = S.initial then k else 1,1),by
    intro w ne
    cases w with
    | inr j => rfl
    | inl i => simp [atVertex,show i ≠ S.initial from fun e => ne (congrArg Sum.inl e)]⟩

include c in
omit [Fintype J] [DecidableEq J] [DecidableEq I] [DecidableEq E] [Fintype G] [Fintype H] in
theorem action_one : action L H ω 1 = 1 := by
  ext q p
  have e := weight_mul L H ω c 1 1 p
  rw [shift_one,one_mul] at e
  have h : weight L H ω 1 p = 1 := mul_right_cancel (e.trans (one_mul _).symm)
  simp [action,h,shift_one,Matrix.one_apply]

include c in
theorem action_vertex {v : I ⊕ J} (a : localGroup H v) :
    action L H ω a.val * vertex L H ω v = vertex L H ω v := by
  classical
  rw [vertex,mul_smul_comm,Finset.mul_sum]
  simp only [action_mul L H ω c]
  exact congrArg ((Fintype.card (localGroup H v) : ℂ)⁻¹ • ·)
    (Equiv.sum_comp (Equiv.mulLeft a) (fun b : localGroup H v => action L H ω b.val))

include c in
theorem rotate (X : LocalOp H) (hx : X ∈ endpointSpace H ω) (k : H) :
    let Y := EdgePair.vertex H ω k⁻¹ * X * EdgePair.vertex H ω k
    Y ∈ endpointSpace H ω ∧
      realize S H ω Y =
        (action L H ω (initialChange S H k).val⁻¹).mulVec (realize S H ω X) := by
  dsimp only
  induction hx using Submodule.span_induction with
  | zero => simp
  | add _ _ _ _ ha hb =>
    rw [mul_add,add_mul,map_add,map_add,Matrix.mulVec_add,ha.2,hb.2]
    exact ⟨Submodule.add_mem _ ha.1 hb.1,rfl⟩
  | smul d _ _ ha =>
    rw [mul_smul_comm,smul_mul_assoc,map_smul,map_smul,Matrix.mulVec_smul,ha.2]
    exact ⟨Submodule.smul_mem _ d ha.1,rfl⟩
  | mem _ h =>
    obtain ⟨⟨x,g⟩,rfl⟩ := h
    dsimp only
    rw [mul_assoc,endpoint_vertex H ω c,mul_smul_comm,← mul_assoc,vertex_mul H ω c,
      inv_mul_cancel,vertex_one H ω c,one_mul]
    refine ⟨Submodule.smul_mem _ _ (Submodule.subset_span ⟨(source x k,k.val⁻¹*g),rfl⟩),?_⟩
    rw [map_smul,realize_endpoint,realize_endpoint]
    let a := initialChange S H k
    have e := ribbon_action S H ω c x g a.val
    have ek : a.val.1 S.initial = k := by simp [a,initialChange]
    dsimp only at e
    rw [ek,show a.val.2 S.terminal = 1 from rfl,mul_one] at e
    have h := congrArg (fun M => action L H ω a.val⁻¹ * M * groundFamily L H ω) e

    rw [mul_assoc, mul_assoc (ribbon S H ω x g),local_ground H ω c a.val a.property,
      mul_smul_comm,← mul_assoc (action L H ω a.val⁻¹) (action L H ω a.val),
      action_mul L H ω c,inv_mul_cancel,action_one H ω c,one_mul,smul_mul_assoc] at h
    exact congrArg (fun M => Matrix.col M 1) h.symm

include c in
theorem absorption_iff {f : P} (endFace : detects S f) (X : LocalOp H)
    (hx : X ∈ endpointSpace H ω) :
    (vertex L H ω (.inl S.initial)).mulVec (realize S H ω X) = realize S H ω X ↔
      X ∈ channelSpace H ω := by
  constructor
  · intro fixed
    refine (channel_complete H ω c X).mpr ⟨hx,?_⟩
    have comm (k : H) : EdgePair.vertex H ω k * X = X * EdgePair.vertex H ω k := by
      obtain ⟨mem,e⟩ := rotate S H ω c X hx k
      have stable : (action L H ω (initialChange S H k).val⁻¹).mulVec (realize S H ω X) =
          realize S H ω X := by
        calc
          _ = (action L H ω (initialChange S H k).val⁻¹).mulVec
                ((vertex L H ω (.inl S.initial)).mulVec (realize S H ω X)) := by rw [fixed]
          _ = _ := by
            have e := action_vertex (L := L) H ω c (initialChange S H k)⁻¹
            rw [Subgroup.coe_inv] at e
            rw [Matrix.mulVec_mulVec,e,fixed]
      have eq := realize_faithful S H ω c endFace _ (Submodule.sub_mem _ mem hx)
        (by rw [map_sub,e,stable,sub_self])
      have h := congrArg (EdgePair.vertex H ω k * ·) (sub_eq_zero.mp eq)

      rw [← mul_assoc,← mul_assoc,vertex_mul H ω c,mul_inv_cancel,vertex_one H ω c,one_mul] at h
      exact h.symm
    unfold Commute SemiconjBy EdgePair.projector
    rw [smul_mul_assoc,mul_smul_comm,Finset.sum_mul,Finset.mul_sum]
    simp only [comm]
  · intro h
    clear hx
    induction h using Submodule.span_induction with
    | zero => simp
    | add _ _ _ _ ha hb => rw [map_add,Matrix.mulVec_add,ha,hb]
    | smul _ _ _ ha => rw [map_smul,Matrix.mulVec_smul,ha]
    | mem _ h =>
      obtain ⟨⟨x,g⟩,rfl⟩ := h
      dsimp only
      rw [realize_channel S H ω c]
      exact congrArg (fun M => Matrix.col M 1)
        (dressed_preserves S H ω c x g (.inl (.inl S.initial)) (by simp))

noncomputable def absorbed := Submodule.span ℂ
  (Set.range (fun z : R × H => excitation S H ω z.2 (rep z.1)⁻¹))

include c cosets in
theorem absorbed_eq :
    absorbed S H ω rep = (channelSpace H ω).map (realize S H ω) := by
  rw [← representative_span H ω c rep cosets,Submodule.map_span,← Set.range_comp]
  simp only [absorbed,Function.comp_def,representative,realize_channel S H ω c]

include c cosets in
theorem all_terms_iff {f : P} (endFace : detects S f)
    (cover : ∀ p, p ≠ f → internalFace S p) (ψ : Config H I E → ℂ) :
    ψ ∈ absorbed S H ω rep ↔
      ψ ∈ (endpointSpace H ω).map (realize S H ω) ∧
      ∀ i : (I ⊕ J) ⊕ P, i ≠ .inl (.inr S.terminal) → i ≠ .inr f →
        (term L H ω i).mulVec ψ = ψ := by
  rw [absorbed_eq S H ω c rep cosets]
  constructor
  · rintro ⟨X,hx,rfl⟩
    refine ⟨⟨X,((channel_complete H ω c X).mp hx).1,rfl⟩,?_⟩
    intro i hv hf
    have away : Sum.elim (fun v => v ≠ Sum.inr S.terminal) (internalFace S) i := by
      cases i with
      | inl v => exact fun e => hv (congrArg Sum.inl e)
      | inr p => exact cover p (fun e => hf (congrArg Sum.inr e))
    induction hx using Submodule.span_induction with
    | zero => simp
    | add _ _ _ _ ha hb => rw [map_add,Matrix.mulVec_add,ha,hb]
    | smul _ _ _ ha => rw [map_smul,Matrix.mulVec_smul,ha]
    | mem _ h =>
      obtain ⟨⟨x,g⟩,rfl⟩ := h
      dsimp only
      rw [realize_channel S H ω c]
      exact congrArg (fun M => Matrix.col M 1) (dressed_preserves S H ω c x g i away)
  · rintro ⟨⟨X,hx,rfl⟩,stable⟩
    exact ⟨X,(absorption_iff S H ω c endFace X hx).mp
      (stable (.inl (.inl S.initial)) (by simp) (by simp)),rfl⟩

include c cosets in
theorem terminal_closed {f : P} (endFace : detects S f) (b t : G)
    {ψ : Config H I E → ℂ} (h : ψ ∈ absorbed S H ω rep) :
    (terminalOp S H ω f b t).mulVec ψ ∈ absorbed S H ω rep := by
  rw [absorbed_eq S H ω c rep cosets] at h ⊢
  obtain ⟨X,hx,rfl⟩ := h
  exact ⟨_,double_closed H ω c b t hx,(intertwine S H ω c endFace b t X hx).symm⟩

variable [Fintype R]

include c cosets in
theorem absorbed_dimension {f : P} (endFace : detects S f) :
    Module.finrank ℂ (absorbed S H ω rep) = Fintype.card G :=
  (Module.finrank_eq_card_basis
    (Module.Basis.span (excitation_independent S H ω c rep cosets endFace))).trans
    (Fintype.card_congr (Equiv.ofBijective _ cosets))

noncomputable def terminalRestriction {f : P} (endFace : detects S f) (b t : G) :
    Module.End ℂ (absorbed S H ω rep) :=
  (Matrix.toLin' (terminalOp S H ω f b t)).restrict
    (fun _ h => terminal_closed S H ω c rep cosets endFace b t h)

include c cosets in
theorem absorption_character [DecidablePred (· ∈ H)] {f : P} (endFace : detects S f) (b t : G) :
    LinearMap.trace ℂ (absorbed S H ω rep) (terminalRestriction S H ω c rep cosets endFace b t) =
      ∑ i, inducedValue H ω (source b (rep i)) (source t (rep i)) := by
  classical
  let B : Module.Basis (R × H) ℂ (absorbed S H ω rep) :=
    Module.Basis.span (excitation_independent S H ω c rep cosets endFace)
  let T := terminalRestriction S H ω c rep cosets endFace b t
  have col (z : R × H) : T (B z) = ∑ w, channelMatrix H ω rep b t w z • B w := by
    apply Subtype.ext
    have ev (w : R × H) : (B w).val = excitation S H ω w.2 (rep w.1)⁻¹ :=
      Module.Basis.coe_span_apply _ _
    change (terminalOp S H ω f b t).mulVec (B z).val = _
    rw [ev,terminal_matrix S H ω c rep cosets endFace]
    simp only [Submodule.coe_sum,Submodule.coe_smul_of_tower,ev]
  rw [LinearMap.trace_eq_matrix_trace ℂ B,← induced_trace H ω c rep b t]
  apply congrArg Matrix.trace
  ext w z
  rw [LinearMap.toMatrix_apply]
  change B.repr (T (B z)) w = _
  rw [col]
  exact congrFun (B.repr_sum_self (fun w => channelMatrix H ω rep b t w z)) w

end WeylLib.Ribbon.Loop.BoundaryLattice
