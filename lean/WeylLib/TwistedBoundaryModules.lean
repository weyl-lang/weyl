import WeylLib.TwistedBoundaryAlgebra

/-!
A module over the electric algebra is an equivariant family over the
regular G-set. Evaluation at its identity site and induction are inverse:
the projectors below are obtained from the given module structure.
-/
namespace WeylLib.Cohomology.TwistedDouble.Electric
open CategoryTheory MonoidalCategory Graded Twist Topo Induction
open scoped MonObj
noncomputable section
variable {G : Type} [Group G] {ω : Twist G} [Fintype G] [DecidableEq G]
abbrev Modules (ω : Twist G) := Mod (TwistedDouble ω) (bulk ω)
variable {M N : Modules ω} {V W : Graded ω}

def induced (V : Graded ω) : Modules ω where
  X := obj V
  mod := { smul := action V, one_smul := unit_action V, mul_smul := mul_action V }

def P (M : Modules ω) (s : G) : M.X.1 ⟶ M.X.1 where
  mat i j := γ[bulk ω,M.X].f.mat (((),s),i) j
  preserves i j h := by
    have e : (bulk ω).1.deg ((),s) * M.X.1.deg i = M.X.1.deg j :=
      γ[bulk ω,M.X].f.preserves _ _ h
    rwa [neutral,one_mul] at e

theorem P_mul (M : Modules ω) (s t : G) :
    P M s ≫ P M t = if t=s then P M t else 0 := by
  have h := ModObj.mul_smul_self (bulk ω) M.X
  apply Map.ext
  intro i j
  have q := congrArg (fun f : (bulk ω ⊗ bulk ω) ⊗ M.X ⟶ M.X =>
    f.f.mat ((((),t),((),s)),i) j) h
  change (mul ω ▷ M.X ≫ γ[bulk ω,M.X]).f.mat _ _ =
    ((α_ (bulk ω) (bulk ω) M.X).hom ≫ (bulk ω ◁ γ[bulk ω,M.X]) ≫ γ[bulk ω,M.X]).f.mat _ _ at q
  erw [action_right (V:=𝟙_ (Graded ω)) (Z:=M.X),Center.comp_f,Center.associator_hom_f,
    assoc_before,neutral,first_one,Units.val_one,one_mul] at q
  change (if t=s then (P M s).mat i j else 0) =
    ∑ p : (Unit × G) × M.X.1.I, ((if ((),t)=p.1 then (1:ℂ) else 0) *
      (P M s).mat i p.2) * (P M p.1.2).mat p.2 j at q
  rw [Fintype.sum_prod_type] at q
  simp only [ite_mul,zero_mul,one_mul,Finset.sum_ite_irrel,Finset.sum_const_zero,
    Finset.sum_ite_eq,Finset.mem_univ,ite_true] at q
  change (∑ k, (P M s).mat i k * (P M t).mat k j) = _
  rw [← q]
  split
  · next e => rw [e]
  · rfl

theorem P_total (M : Modules ω) (i j : M.X.1.I) :
    ∑ s, (P M s).mat i j = (1 : Matrix M.X.1.I M.X.1.I ℂ) i j := by
  have h := ModObj.one_smul_self (bulk ω) M.X
  have q := congrArg (fun f : 𝟙_ (TwistedDouble ω) ⊗ M.X ⟶ M.X =>
    f.f.mat ((),i) j) h
  change (∑ p : (Unit × G) × M.X.1.I, ((1:ℂ) * (if i=p.2 then 1 else 0)) *
    (P M p.1.2).mat p.2 j) = if i=j then ↑(1:ℂˣ) else 0 at q
  simpa [Fintype.sum_prod_type,ite_mul,Matrix.one_apply] using q

theorem P_natural (f : M ⟶ N) (s : G) :
    P M s ≫ f.hom.f = f.hom.f ≫ P N s := by
  apply Map.ext
  intro i j
  have h : γ[bulk ω,M.X] ≫ f.hom = bulk ω ◁ f.hom ≫ γ[bulk ω,N.X] := IsModHom.smul_hom
  have q := congrArg (fun k : bulk ω ⊗ M.X ⟶ N.X => k.f.mat (((),s),i) j) h
  change _ = ∑ p : (Unit × G) × N.X.1.I, ((if ((),s)=p.1 then (1:ℂ) else 0) *
    f.hom.f.mat i p.2) * (P N p.1.2).mat p.2 j at q
  rw [Fintype.sum_prod_type] at q
  simp only [ite_mul,zero_mul,one_mul,Finset.sum_ite_irrel,Finset.sum_const_zero,
    Finset.sum_ite_eq,Finset.mem_univ,ite_true] at q
  exact q

theorem P_shift (M : Modules ω) (s x : G) :
    (P M s).mat * act M.X x = act M.X x * (P M (s*x)).mat := by
  ext i j
  let a := γ[bulk ω,M.X]
  have q := congrFun₂ ((commute _ _ a.f).mp a.comm x) (((),s),i) j
  change _ = ∑ p : (Unit × G) × M.X.1.I, act (bulk ω ⊗ M.X) x (((),s),i) p *
    (P M p.1.2).mat p.2 j at q
  rw [Fintype.sum_prod_type, Fintype.sum_eq_single ((),s*x)] at q
  · refine q.trans ?_
    apply Finset.sum_congr rfl
    intro k _
    erw [act_tensor,neutral, gamma_unit,shift,ite_eq_left rfl,Units.val_one,one_mul,one_mul]
  · rintro ⟨⟨⟩,t⟩ ne
    apply Finset.sum_eq_zero
    intro k _
    erw [act_tensor,shift,ite_eq_right (fun e => ne (by rw [e])),zero_mul,mul_zero,zero_mul]

theorem detected {f g : M ⟶ N} (e : P M 1 ≫ f.hom.f = P M 1 ≫ g.hom.f) : f=g := by
  have all (s : G) : (P M s).mat * f.hom.f.mat = (P M s).mat * g.hom.f.mat := by
    have h := congrArg (fun u => u.mat * act N.X s) e
    change (P M 1).mat * f.hom.f.mat * act N.X s = (P M 1).mat * g.hom.f.mat * act N.X s at h
    rw [Matrix.mul_assoc, (commute _ _ _).mp f.hom.comm, ← Matrix.mul_assoc, P_shift,
      one_mul,Matrix.mul_assoc _ g.hom.f.mat, (commute _ _ _).mp g.hom.comm,
      ← Matrix.mul_assoc (P M 1).mat, P_shift, one_mul, Matrix.mul_assoc, Matrix.mul_assoc] at h
    have eq := congrArg (undo M.X s * ·) h
    rwa [← Matrix.mul_assoc,mul_eq_one_comm.mp (act_undo _ _), Matrix.one_mul,
      ← Matrix.mul_assoc,mul_eq_one_comm.mp (act_undo _ _), Matrix.one_mul] at eq
  have total : (∑ s, (P M s).mat) = 1 := by
    ext i j
    rw [Matrix.sum_apply]
    exact P_total M i j
  have h := Finset.sum_congr (s₁:=Finset.univ) rfl (fun s _ => all s)
  rw [← Matrix.sum_mul, ← Matrix.sum_mul,total,Matrix.one_mul,Matrix.one_mul] at h
  exact Mod.hom_ext _ _ (Center.ext _ _ (Map.ext (congrFun₂ h)))

/-- Projection and inclusion of the identity fibre, forgetting equivariance. -/
def first (V : Graded ω) : (obj V).1 ⟶ V where
  mat (p : V.I × G) i := if p = (i,1) then 1 else 0
  preserves p i h := by
    split at h
    · next e =>
        rw [e]
        change conjugate (V.deg i) 1 = _
        simp [conjugate]
    · contradiction

def embed (V : Graded ω) : V ⟶ (obj V).1 where
  mat i (p : V.I × G) := if (i,1) = p then 1 else 0
  preserves i p h := by
    split at h
    · next e =>
        rw [← e]
        change _ = conjugate (V.deg i) 1
        simp [conjugate]
    · contradiction

theorem embed_first (V : Graded ω) : embed V ≫ first V = 𝟙 _ := by
  apply Map.ext
  intro i j
  change (∑ p : V.I × G, (if (i,1)=p then (1:ℂ) else 0) *
    (if p=(j,1) then 1 else 0)) = (1:Matrix V.I V.I ℂ) i j
  simp [Matrix.one_apply]

theorem first_embed (V : Graded ω) : first V ≫ embed V = P (induced V) 1 := by
  apply Map.ext
  rintro ⟨i,s⟩ ⟨j,t⟩
  change (∑ k, (if (i,s)=(k,1) then (1:ℂ) else 0) * (if (k,1)=(j,t) then 1 else 0)) =
    if 1=s ∧ (i,s)=(j,t) then 1 else 0
  by_cases h : 1=s
  · subst s; simp [ite_and]; grind
  · simp [h,Ne.symm h]

theorem P_first (V : Graded ω) (s : G) :
    P (induced V) s ≫ first V = if 1=s then first V else 0 := by
  have h := P_mul (induced V) s 1
  erw [← first_embed, ← Category.assoc] at h
  have e := congrArg (· ≫ first V) h
  erw [Category.assoc,embed_first,Category.comp_id] at e
  by_cases hs : 1=s
  · erw [ite_eq_left hs,Category.assoc,embed_first,Category.comp_id] at e
    erw [ite_eq_left hs]
    exact e
  · erw [ite_eq_right hs,CategoryTheory.Limits.zero_comp] at e
    erw [ite_eq_right hs]
    exact e

theorem restrict_eq {X : TwistedDouble ω} (f : X ⟶ obj V) :
    restrict f = f.f ≫ first V := by
  apply Map.ext
  intro i j
  change f.f.mat i (j,1) =
    ∑ p : V.I × G, f.f.mat i p * (if p=(j,1) then (1:ℂ) else 0)
  erw [Fintype.sum_eq_single (j,1)]
  · simp
  · intro p ne; simp [ne]

def moduleLift (M : Modules ω) (f : M.X.1 ⟶ V) (h : P M 1 ≫ f = f) :
    M ⟶ induced V :=
  Mod.Hom.mk' (lift f) (by
    change γ[bulk ω,M.X] ≫ lift f = bulk ω ◁ lift f ≫ action V
    apply Induction.ext
    rintro ⟨⟨⟨⟩,s⟩,i⟩ j
    have hs : P M s ≫ f = if 1=s then f else 0 := by
      conv => lhs; rhs; rw [← h]
      rw [← Category.assoc,P_mul]
      split <;> simp [h]
    have lhs : (P M s ≫ restrict (lift f)).mat i j = (if s=1 then f.mat i j else 0) := by
      rw [restrict_lift,hs]
      split_ifs <;> first | rfl | grind
    refine lhs.trans ?_
    change _ = (∑ p : (Unit × G) × V.I × G,
      ((if ((),s)=p.1 then (1:ℂ) else 0) * (lift f).f.mat i p.2) *
      (if p.1.2=p.2.2 ∧ p.2=(j,1) then 1 else 0))
    erw [Fintype.sum_eq_single (((),1),(j,1))]
    · have e := congrArg (fun m : M.X.1 ⟶ V => m.mat i j) (restrict_lift f)
      change (lift f).f.mat i (j,1) = f.mat i j at e
      simp [e,ite_mul]
    · rintro ⟨⟨⟨⟩,a⟩,p⟩ ne
      rw [ite_eq_right (show ¬ (a=p.2 ∧ p=(j,1)) by rintro ⟨ha,rfl⟩; exact ne (by simp_all)), mul_zero])

theorem lift_first (f : M.X.1 ⟶ V) (h : P M 1 ≫ f = f) :
    (moduleLift M f h).hom.f ≫ first V = f :=
  (restrict_eq (lift f)).symm.trans (restrict_lift f)

theorem hom_ext {f g : M ⟶ induced V}
    (h : f.hom.f ≫ first V = g.hom.f ≫ first V) : f=g := by
  apply Mod.hom_ext
  apply (homEquiv M.X V).injective
  exact (restrict_eq f.hom).trans (h.trans (restrict_eq g.hom).symm)


def map (f : V ⟶ W) : induced V ⟶ induced W :=
  moduleLift _ (first V ≫ f) (by erw [← Category.assoc,P_first,ite_eq_left rfl])

theorem map_first (f : V ⟶ W) : (map f).hom.f ≫ first W = first V ≫ f :=
  lift_first _ _

def induce (ω : Twist G) : Graded ω ⥤ Modules ω where
  obj := induced
  map := map
  map_id V := by
    apply hom_ext
    change (map (𝟙 V)).hom.f ≫ first V = 𝟙 _ ≫ first V
    erw [map_first,Category.id_comp,Category.comp_id]
  map_comp {U V W} f g := by
    apply hom_ext
    change (map (f ≫ g)).hom.f ≫ first W = ((map f).hom.f ≫ (map g).hom.f) ≫ first W
    erw [map_first,Category.assoc,map_first,← Category.assoc (map f).hom.f,map_first,Category.assoc]
    rfl

theorem map_recover (f : V ⟶ W) : embed V ≫ (map f).hom.f ≫ first W = f := by
  erw [map_first,← Category.assoc,embed_first,Category.id_comp]

instance faithful (ω : Twist G) : (induce ω).Faithful where
  map_injective {V W f g} e := by
    change map f = map g at e
    erw [← map_recover f,e,map_recover]

instance full (ω : Twist G) : (induce ω).Full where
  map_surjective {V W} f := by
    change induced V ⟶ induced W at f
    refine ⟨embed V ≫ f.hom.f ≫ first W,?_⟩
    apply hom_ext
    erw [map_first, ← Category.assoc,first_embed,← Category.assoc,
      P_natural,Category.assoc,P_first,ite_eq_left rfl]
    rfl

set_option maxHeartbeats 1000000 in
theorem essential (M : Modules ω) : ∃ V, Nonempty (induced V ≅ M) := by
  obtain ⟨V,i,r,hi,hr⟩ := graded_split (P M 1) (by erw [P_mul,ite_eq_left rfl])
  have h : P M 1 ≫ r = r := by erw [← hr,Category.assoc,hi,Category.comp_id]
  let f := moduleLift M r h
  have hf : f.hom.f ≫ first V = r := lift_first r h
  have ip : i ≫ P M 1 = i := by rw [← hr,← Category.assoc,hi,Category.id_comp]
  have iso : i ≫ f.hom.f = embed V := by
    have lemma₁ (m : M.X.1 ⟶ (obj V).1) (h₁ : m ≫ first V = r)
        (h₂ : P M 1 ≫ m = m ≫ first V ≫ embed V) : i ≫ m = embed V := by
      have e := congrArg (i ≫ ·) h₂
      erw [← Category.assoc i (P M 1), ip, ← Category.assoc m, h₁,
        ← Category.assoc i r, hi, Category.id_comp] at e
      exact e
    apply lemma₁ f.hom.f hf
    erw [first_embed]
    exact P_natural f 1
  have mono : Mono f := by
    constructor
    intro Z a b e
    have q := congrArg (fun g : Z ⟶ induced V => g.hom.f ≫ first V) e
    change (a.hom.f ≫ f.hom.f) ≫ first V = (b.hom.f ≫ f.hom.f) ≫ first V at q
    erw [Category.assoc,Category.assoc,hf] at q
    apply detected
    erw [P_natural, P_natural, ← hr, ← Category.assoc, ← Category.assoc,q]
  have epi : Epi f := by
    constructor
    intro Z a b e
    have q := congrArg (fun g : M ⟶ Z => i ≫ g.hom.f) e
    change i ≫ f.hom.f ≫ a.hom.f = i ≫ f.hom.f ≫ b.hom.f at q
    erw [← Category.assoc,← Category.assoc,iso] at q
    apply detected
    erw [← first_embed,Category.assoc,Category.assoc,q]
  obtain ⟨g,hg⟩ := (algebra ω).inner_inverse f
  have e : g ≫ f = 𝟙 _ := (cancel_epi f).mp (hg.trans (Category.comp_id _).symm)
  have k : f ≫ g = 𝟙 _ := (cancel_mono f).mp
    ((Category.assoc _ _ _).trans (hg.trans (Category.id_comp _).symm))
  exact ⟨V,⟨⟨g,f,e,k⟩⟩⟩

instance essSurj (ω : Twist G) : (induce ω).EssSurj where
  mem_essImage := essential

instance isEquivalence (ω : Twist G) : (induce ω).IsEquivalence where

def equivalence (ω : Twist G) : Graded ω ≌ (algebra ω).Modules := (induce ω).asEquivalence

/-- Extend from the identity fibre by the projective action on the codomain. -/
def fromFibre {Y : TwistedDouble ω} (f : V ⟶ Y.1) : obj V ⟶ Y where
  f := {
    mat p j := (f.mat * act Y p.2) p.1 j
    preserves := by
      rintro ⟨i,s⟩ j h
      obtain ⟨k,_,ne⟩ := Finset.exists_ne_zero_of_sum_ne_zero
        (show ∑ k, f.mat i k * act Y s k j ≠ 0 from h)
      change conjugate (V.deg i) s = _
      rw [f.preserves _ _ (left_ne_zero_of_mul ne),shifted Y _ _ _ (right_ne_zero_of_mul ne)] }
  comm := (commute _ _ _).mpr (by
    intro x
    ext ⟨i,s⟩ j
    change ((f.mat * act Y s) * act Y x) i j =
      ∑ p : V.I × G, act (obj V) x (i,s) p * (f.mat * act Y p.2) p.1 j
    erw [Fintype.sum_eq_single (i,s*x),act_eq,ite_eq_left rfl,Matrix.mul_assoc]
    · change _ = _ * (f.mat * act Y (s*x)) i j
      rw [Matrix.mul_apply,Matrix.mul_apply,Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro k _
      rw [projective]
      by_cases e : f.mat i k = 0
      · simp [e]
      rw [f.preserves _ _ e,mul_left_comm]
    · rintro ⟨k,t⟩ ne
      erw [act_eq,ite_eq_right (Ne.symm ne),zero_mul])

theorem embed_fromFibre {Y : TwistedDouble ω} (f : V ⟶ Y.1) :
    embed V ≫ (fromFibre f).f = f := by
  apply Map.ext
  intro i j
  change (∑ p : V.I × G, (if (i,1)=p then (1:ℂ) else 0) *
    (f.mat * act Y p.2) p.1 j) = _
  simp [ite_mul,act_one]

theorem fromFibre_unique {Y : TwistedDouble ω} {f g : obj V ⟶ Y}
    (h : embed V ≫ f.f = embed V ≫ g.f) : f=g := by
  apply Center.ext
  apply Map.ext
  rintro ⟨i,s⟩ j
  have eq (r : obj V ⟶ Y) :
      ((embed V ≫ r.f).mat * act Y s) i j = r.f.mat (i,s) j := by
    change ((embed V).mat * r.f.mat * act Y s) i j = _
    rw [Matrix.mul_assoc,(commute _ _ _).mp r.comm]
    change (∑ p : V.I × G, (if (i,1)=p then (1:ℂ) else 0) *
      (act (obj V) s * r.f.mat) p j) = _
    simp only [ite_mul,one_mul,zero_mul,Finset.sum_ite_eq,Finset.mem_univ,ite_true]
    change (∑ p : V.I × G, act (obj V) s (i,1) p * r.f.mat p j) = _
    erw [Fintype.sum_eq_single (i,s),act_eq,one_mul,ite_eq_left rfl,theta_start,Units.val_one,one_mul]
    rintro ⟨k,t⟩ ne
    erw [act_eq,one_mul,ite_eq_right (Ne.symm ne),zero_mul]
  rw [← eq f, ← eq g, h]

end
end WeylLib.Cohomology.TwistedDouble.Electric
