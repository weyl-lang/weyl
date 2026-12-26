import WeylLib.TwistedBoundaryModules

/-! The tensorator on induced modules is the relative tensor product.
Its universal arrow is projection onto equal sites. At site one this is
the ordinary tensor product, so reassociation is precisely the given ω. -/
namespace WeylLib.Cohomology.TwistedDouble.Electric
open CategoryTheory MonoidalCategory Graded Twist Topo Induction
open scoped MonObj
noncomputable section
set_option maxHeartbeats 600000
variable {G : Type} [Group G] {ω : Twist G} [Fintype G] [DecidableEq G]
variable {U V W : Graded ω} {Y : TwistedDouble ω}

def q (V W : Graded ω) : obj V ⊗ obj W ⟶ obj (V ⊗ W) :=
  lift (first V ⊗ₘ first W)

theorem q_first (V W : Graded ω) :
    (q V W).f ≫ first (V ⊗ W) = first V ⊗ₘ first W :=
  (restrict_eq (q V W)).symm.trans (restrict_lift _)

theorem q_one (i : V.I) (j : W.I) (s t : G) (k : V.I × W.I) :
    (q V W).f.mat ((i,s),(j,t)) (k,1) =
      (if (i,s)=(k.1,1) then (1:ℂ) else 0) * (if (j,t)=(k.2,1) then 1 else 0) :=
  congrArg (fun f : (obj V ⊗ obj W).1 ⟶ V ⊗ W => f.mat ((i,s),(j,t)) k)
    (restrict_lift (X:=obj V ⊗ obj W) (first V ⊗ₘ first W))

theorem transport_pair (f : obj V ⊗ obj W ⟶ Y) (i : V.I) (j : W.I) (s t x : G) (k : Y.1.I) :
    (f.f.mat * act Y x) ((i,s),(j,t)) k =
      ↑(gamma ω (conjugate (V.deg i) s) (conjugate (W.deg j) t) x *
        (ω.theta (V.deg i) s x * ω.theta (W.deg j) t x)) *
      f.f.mat ((i,s*x),(j,t*x)) k := by
  erw [(commute _ _ _).mp f.comm]
  change (∑ p : (V.I × G) × (W.I × G),
    act (obj V ⊗ obj W) x ((i,s),(j,t)) p * f.f.mat p k) = _
  erw [Fintype.sum_eq_single ((i,s*x),(j,t*x))]
  · erw [act_tensor,act_eq,act_eq,ite_eq_left rfl,ite_eq_left rfl]
    rfl
  · rintro ⟨⟨m,u⟩,n,v⟩ ne
    erw [act_tensor,act_eq,act_eq]
    split_ifs <;> simp_all

theorem q_support (i : V.I) (j : W.I) (s t : G) (k : V.I × W.I) (u : G)
    (ne : (q V W).f.mat ((i,s),(j,t)) (k,u) ≠ 0) : s=u ∧ t=u := by
  have e := transport_pair (q V W) i j s t u⁻¹ (k,u*u⁻¹)
  have p := push (X:=obj V ⊗ obj W) (V:=V ⊗ W) (q V W).f u⁻¹ u ((i,s),(j,t)) k
  have h := p.symm.trans e
  have good₀ := congrArg (fun x => (q V W).f.mat ((i,s*u⁻¹),(j,t*u⁻¹)) (k,x)) (mul_inv_cancel u)
  have h₀ := good₀.trans (q_one (V:=V) (W:=W) i j _ _ k)
  have good := mul_ne_zero ne (ω.theta ((V ⊗ W).deg k) u u⁻¹).ne_zero
  have e₁ := right_ne_zero_of_mul (mt h.trans good)
  have ne₁ := mt h₀.trans e₁
  clear * - ne₁
  split_ifs at ne₁ <;> simp_all [mul_inv_eq_one]

theorem q_embed (V W : Graded ω) :
    (embed V ⊗ₘ embed W) ≫ (q V W).f = embed (V ⊗ W) := by
  apply Map.ext
  rintro ⟨i,j⟩ ⟨⟨k,l⟩,u⟩
  change (∑ p : (V.I × G) × (W.I × G),
    ((if (i,1)=p.1 then (1:ℂ) else 0) * (if (j,1)=p.2 then 1 else 0)) *
    (q V W).f.mat p ((k,l),u)) =
      if ((i,j),1)=((k,l),u) then 1 else 0
  erw [Fintype.sum_eq_single ((i,1),(j,1))]
  · by_cases hu : 1=u
    · subst u
      erw [q_one]
      simp
      grind
    · have ht : (q V W).f.mat ((i,1),(j,1)) ((k,l),u) = 0 :=
        not_not.mp (fun ne => hu (q_support _ _ _ _ _ _ ne).1)
      simp [hu]; exact ht
  · rintro ⟨p,r⟩ ne
    split_ifs <;> simp_all


theorem trivial_cross (V : Graded ω) :
    Acts (β_ (obj V) (bulk ω)).hom.f (fun p => (p.2,p.1)) (fun _ => 1) := by
  rintro ⟨i,⟨⟩,s⟩ ⟨⟨⟨⟩,t⟩,j⟩
  change ((obj V).2.β (bulk ω).1).hom.mat (i,((),s)) (((),t),j) = _
  erw [braid_entry,neutral,act_one,Matrix.one_apply]
  change (if ((),s)=((),t) then (if i=j then (1:ℂ) else 0) else 0) =
    if (((),s),i)=(((),t),j) then 1 else 0
  simp [ite_and]

theorem right_action (V : Graded ω) (i : V.I) (s t : G) (k : V.I × G) :
    ((algebra ω).rightAction (induced V)).f.mat ((i,s),((),t)) k =
      if t=s ∧ (i,s)=k then 1 else 0 := by
  change ((β_ (obj V) (bulk ω)).hom.f ≫ (action V).f).mat ((i,s),((),t)) k = _
  erw [before (trivial_cross V),one_mul]
  rfl

def Balanced (f : obj V ⊗ obj W ⟶ Y) : Prop :=
  (algebra ω).rightAction (induced V) ▷ obj W ≫ f =
    (α_ (obj V) (bulk ω) (obj W)).hom ≫ obj V ◁ action W ≫ f

theorem balanced_iff (f : obj V ⊗ obj W ⟶ Y) :
    Balanced f ↔ ∀ (i : V.I) (j : W.I) (s t : G), s ≠ t →
      ∀ k, f.f.mat ((i,s),(j,t)) k = 0 := by
  have l (i : V.I) (j : W.I) (s t u : G) k :
      ((algebra ω).rightAction (induced V) ▷ obj W ≫ f).f.mat (((i,s),((),u)),(j,t)) k =
        if u=s then f.f.mat ((i,s),(j,t)) k else 0 := by
    change (∑ p : (V.I × G) × (W.I × G),
      (((algebra ω).rightAction (induced V)).f.mat ((i,s),((),u)) p.1 *
        (if (j,t)=p.2 then (1:ℂ) else 0)) * f.f.mat p k) = _
    erw [Fintype.sum_eq_single ((i,s),(j,t)),right_action]
    · simp [ite_mul]; rfl
    · rintro ⟨p,q⟩ ne
      erw [right_action]
      split_ifs <;> simp_all
  have r (i : V.I) (j : W.I) (s t u : G) k :
      ((α_ (obj V) (bulk ω) (obj W)).hom ≫ obj V ◁ action W ≫ f).f.mat (((i,s),((),u)),(j,t)) k =
        if u=t then f.f.mat ((i,s),(j,t)) k else 0 := by
    erw [Center.comp_f,Center.associator_hom_f,assoc_before,neutral,ω.normalized,Units.val_one,one_mul]
    exact action_left (Z:=obj V) f u t j (i,s) k
  constructor
  · intro h i j s t ne k
    unfold Balanced at h
    have eq := l i j s t s k
    erw [h,r,ite_eq_left rfl,ite_eq_right ne] at eq
    exact eq.symm
  · intro h
    apply Center.ext
    apply Map.ext
    rintro ⟨⟨⟨i,s⟩,⟨⟩,u⟩,j,t⟩ k
    refine (l i j s t u k).trans (Eq.trans ?_ (r i j s t u k).symm)
    by_cases e : s=t
    · subst t; rfl
    · rw [h i j s t e]; simp

theorem q_balanced (V W : Graded ω) : Balanced (q V W) := by
  apply (balanced_iff _).mpr
  rintro i j s t ne ⟨k,u⟩
  by_contra hn
  obtain ⟨a,b⟩ := q_support i j s t k u hn
  exact ne (a.trans b.symm)

theorem balanced_ext {f g : obj V ⊗ obj W ⟶ Y} (hf : Balanced f) (hg : Balanced g)
    (h : (embed V ⊗ₘ embed W) ≫ f.f = (embed V ⊗ₘ embed W) ≫ g.f) : f=g := by
  have base (i : V.I) (j : W.I) (k : Y.1.I) :
      f.f.mat ((i,1),(j,1)) k = g.f.mat ((i,1),(j,1)) k := by
    have e (p : obj V ⊗ obj W ⟶ Y) :
        ((embed V ⊗ₘ embed W) ≫ p.f).mat (i,j) k = p.f.mat ((i,1),(j,1)) k := by
      change (∑ r : (V.I × G) × W.I × G,
        ((if (i,1)=r.1 then (1:ℂ) else 0) * (if (j,1)=r.2 then 1 else 0)) * p.f.mat r k) = _
      erw [Fintype.sum_eq_single ((i,1),(j,1))]
      · simp; rfl
      · rintro ⟨p,r⟩ ne
        split_ifs <;> simp_all
    erw [← e f,h,e g]
  apply Center.ext
  apply Map.ext
  rintro ⟨⟨i,s⟩,j,t⟩ k
  by_cases eq : s=t
  · subst t
    have tr : (f.f.mat * act Y s) ((i,1),(j,1)) k =
        (g.f.mat * act Y s) ((i,1),(j,1)) k := by
      apply Finset.sum_congr rfl
      intro r _
      exact congrArg (· * act Y s r k) (base i j r)
    erw [transport_pair, transport_pair,one_mul] at tr
    exact mul_left_cancel₀ (Units.ne_zero _) tr
  · exact ((balanced_iff _).mp hf i j s t eq k).trans
      ((balanced_iff _).mp hg i j s t eq k).symm

theorem balanced_comp {f : obj V ⊗ obj W ⟶ Y} (hf : Balanced f)
    {Z : TwistedDouble ω} (g : Y ⟶ Z) : Balanced (f ≫ g) := by
  unfold Balanced at *
  erw [← Category.assoc _ f g, hf, Category.assoc, Category.assoc]
  rfl

theorem quotient (f : obj V ⊗ obj W ⟶ Y) (hf : Balanced f) :
    ∃! g : obj (V ⊗ W) ⟶ Y, q V W ≫ g = f := by
  refine ⟨fromFibre ((embed V ⊗ₘ embed W) ≫ f.f), ?_, ?_⟩
  · apply balanced_ext (balanced_comp (q_balanced _ _) _) hf
    erw [Center.comp_f,← Category.assoc,q_embed,embed_fromFibre]
  · intro g hg
    apply fromFibre_unique
    refine Eq.trans ?_ (embed_fromFibre (Y:=Y) ((embed V ⊗ₘ embed W) ≫ f.f)).symm
    erw [← hg, Center.comp_f, ← Category.assoc, q_embed]

end
end WeylLib.Cohomology.TwistedDouble.Electric
