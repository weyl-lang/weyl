import WeylLib.TwistedBoundaryInduction

/-! The algebra of functions on the regular G-set, in Z(Vec_G^ω).
The diagonal is a bimodule section of pointwise multiplication. -/
namespace WeylLib.Cohomology.TwistedDouble.Electric
open CategoryTheory MonoidalCategory Graded Twist Topo Induction
noncomputable section
variable {G : Type} [Group G] {ω : Twist G} [Fintype G] [DecidableEq G]

abbrev bulk (ω : Twist G) := obj (𝟙_ (Graded ω))

theorem neutral (a : G) : (bulk ω).1.deg ((),a) = 1 := by
  change conjugate 1 a = 1
  simp [conjugate]

theorem shift (x a b : G) : act (bulk ω) x ((),a) ((),b) =
    if a*x = b then (1:ℂ) else 0 := by
  erw [act_eq]
  change (if ((),a*x) = ((),b) then ↑(ω.theta 1 a x) else (0:ℂ)) = _
  simp [theta_unit]

theorem act_unit (x : G) : act (𝟙_ (TwistedDouble ω)) x () () = 1 := by
  have e := transparent_flip (𝟙_ (TwistedDouble ω)) (transparent_unit ω) (line ω x)
  unfold act
  erw [e, ite_eq_left rfl]

def unit (ω : Twist G) : 𝟙_ (TwistedDouble ω) ⟶ bulk ω where
  f := { mat := fun _ _ => 1
         preserves := fun _ b _ => (neutral (ω:=ω) b.2).symm }
  comm := (commute _ _ _).mpr (by
    intro x
    ext ⟨⟩ ⟨⟨⟩,b⟩
    change (∑ p : Unit × G, (1:ℂ) * act (bulk ω) x p ((),b)) =
      ∑ _ : Unit, act (𝟙_ (TwistedDouble ω)) x () () * 1
    erw [Fintype.sum_eq_single ((),b*x⁻¹), shift]
    · simp [act_unit]
    · rintro ⟨⟨⟩,a⟩ ne
      erw [shift,ite_eq_right (fun e => ne (by rw [← e, mul_inv_cancel_right])),mul_zero])

def action (V : Graded ω) : bulk ω ⊗ obj V ⟶ obj V where
  f := {
    mat := fun p q => if p.1.2 = p.2.2 ∧ p.2 = q then 1 else 0
    preserves := by
      rintro ⟨⟨⟨⟩,s⟩,i,t⟩ q h
      change (bulk ω).1.deg ((),s) * (obj V).1.deg (i,t) = _
      erw [neutral,one_mul]
      split at h
      · next e => exact congrArg _ e.2
      · contradiction }
  comm := (commute _ _ _).mpr (by
    intro x
    ext ⟨⟨⟨⟩,s⟩,i,t⟩ ⟨j,u⟩
    change (∑ p : V.I × G, (if s=t ∧ (i,t)=p then (1:ℂ) else 0) *
      act (obj V) x p (j,u)) =
      ∑ p : (Unit × G) × (V.I × G), act (bulk ω ⊗ obj V) x (((),s),(i,t)) p *
        (if p.1.2 = p.2.2 ∧ p.2 = (j,u) then (1:ℂ) else 0)
    erw [Fintype.sum_eq_single (i,t), Fintype.sum_eq_single (((),u),(j,u))]
    · erw [act_tensor,neutral, gamma_unit,shift,act_eq]
      by_cases h : (i,t*x) = (j,u)
      · cases h
        simp
      · simp [h]
    · rintro ⟨⟨⟨⟩,a⟩,p⟩ ne
      rw [ite_eq_right (by rintro ⟨h,rfl⟩; exact ne (by simp_all)),mul_zero]
    · intro p ne
      simp [Ne.symm ne])

abbrev mul (ω : Twist G) := action (𝟙_ (Graded ω))

def diagonal (ω : Twist G) : bulk ω ⟶ bulk ω ⊗ bulk ω where
  f := {
    mat := fun (p : Unit × G) (q : (Unit × G) × (Unit × G)) => if (p,p) = q then 1 else 0
    preserves := by
      rintro ⟨⟨⟩,s⟩ ⟨⟨⟨⟩,t⟩,⟨⟩,u⟩ _
      change (bulk ω).1.deg ((),s) = (bulk ω).1.deg ((),t) * (bulk ω).1.deg ((),u)
      erw [neutral,neutral,neutral,one_mul] }
  comm := (commute _ _ _).mpr (by
    intro x
    ext ⟨⟨⟩,s⟩ ⟨⟨⟨⟩,t⟩,⟨⟩,u⟩
    change (∑ p : (Unit × G) × (Unit × G),
      (if (((),s),((),s)) = p then (1:ℂ) else 0) *
        act (bulk ω ⊗ bulk ω) x p (((),t),((),u))) =
      ∑ p : Unit × G, act (bulk ω) x ((),s) p *
        (if (p,p) = (((),t),((),u)) then (1:ℂ) else 0)
    erw [Fintype.sum_eq_single (((),s),((),s)),act_tensor,neutral, gamma_unit,shift,shift]
    · erw [Fintype.sum_eq_single ((),s*x),shift]
      · simp [mul_ite]
        grind
      · rintro ⟨⟨⟩,a⟩ ne
        erw [shift,ite_eq_right (fun e => ne (by rw [e])),zero_mul]
    · intro p ne
      simp [Ne.symm ne])

variable {Y Z : TwistedDouble ω} {V : Graded ω}

theorem action_comp (f : obj V ⟶ Y) (s t : G) (i : V.I) (j : Y.1.I) :
    (action V ≫ f).f.mat (((),s),(i,t)) j = if s=t then f.f.mat (i,t) j else 0 := by
  change (∑ p : V.I × G, (if s=t ∧ (i,t)=p then (1:ℂ) else 0) * f.f.mat p j) = _
  simp [ite_mul, ite_and]

theorem action_right (f : obj V ⊗ Z ⟶ Y) (s t : G) (i : V.I) (k : Z.1.I) (j : Y.1.I) :
    (action V ▷ Z ≫ f).f.mat ((((),s),(i,t)),k) j =
      if s=t then f.f.mat ((i,t),k) j else 0 := by
  change (∑ p : (V.I × G) × Z.1.I, ((if s=t ∧ (i,t)=p.1 then (1:ℂ) else 0) *
    (if k=p.2 then 1 else 0)) * f.f.mat p j) = _
  simp [Fintype.sum_prod_type,ite_mul, ite_and]
  rfl

theorem action_left (f : Z ⊗ obj V ⟶ Y) (s t : G) (i : V.I) (k : Z.1.I) (j : Y.1.I) :
    (Z ◁ action V ≫ f).f.mat (k,((),s),(i,t)) j =
      if s=t then f.f.mat (k,i,t) j else 0 := by
  change (∑ p : Z.1.I × (V.I × G), ((if k=p.1 then (1:ℂ) else 0) *
    (if s=t ∧ (i,t)=p.2 then 1 else 0)) * f.f.mat p j) = _
  simp [Fintype.sum_prod_type,ite_mul, ite_and]
  rfl

theorem unit_action (V : Graded ω) :
    unit ω ▷ obj V ≫ action V = (λ_ (obj V)).hom := by
  apply Center.ext
  apply Map.ext
  rintro ⟨⟨⟩,i,s⟩ ⟨j,t⟩
  change (∑ p : (Unit × G) × V.I × G, ((1:ℂ) * (if (i,s)=p.2 then 1 else 0)) *
    (if p.1.2=p.2.2 ∧ p.2=(j,t) then 1 else 0)) = _
  erw [Fintype.sum_eq_single (((),t),(j,t))]
  · change _ = if (i,s) = (j,t) then (↑(1:ℂˣ) : ℂ) else 0
    simp
  · rintro ⟨⟨⟨⟩,a⟩,p⟩ ne
    rw [ite_eq_right (show ¬ (a=p.2 ∧ p=(j,t)) by rintro ⟨h,rfl⟩; exact ne (by simp_all)), mul_zero]

theorem action_unit (ω : Twist G) :
    bulk ω ◁ unit ω ≫ mul ω = (ρ_ (bulk ω)).hom := by
  apply Center.ext
  apply Map.ext
  rintro ⟨⟨⟨⟩,s⟩,⟨⟩⟩ ⟨⟨⟩,t⟩
  change (∑ p : (Unit × G) × Unit × G, ((if ((),s)=p.1 then (1:ℂ) else 0) * 1) *
    (if p.1.2=p.2.2 ∧ p.2=((),t) then 1 else 0)) = _
  erw [Fintype.sum_eq_single (((),t),((),t))]
  · change _ = if ((),s) = ((),t) then (↑(1:ℂˣ) : ℂ) else 0
    simp
  · rintro ⟨⟨⟨⟩,a⟩,p⟩ ne
    rw [ite_eq_right (show ¬ (a=p.2 ∧ p=((),t)) by rintro ⟨h,rfl⟩; exact ne (by simp_all)), mul_zero]

theorem mul_action (V : Graded ω) :
    mul ω ▷ obj V ≫ action V =
      (α_ (bulk ω) (bulk ω) (obj V)).hom ≫ bulk ω ◁ action V ≫ action V := by
  apply Center.ext
  apply Map.ext
  rintro ⟨⟨⟨⟨⟩,s⟩,⟨⟩,t⟩,i,u⟩ ⟨j,v⟩
  have h := action_right (V := 𝟙_ (Graded ω)) (Z:=obj V) (action V) s t () (i,u) (j,v)
  have k := action_left (Z := bulk ω) (action V) t u i ((),s) (j,v)
  refine h.trans ?_
  erw [Center.comp_f, Center.associator_hom_f, assoc_before, neutral, first_one, Units.val_one,one_mul,k]
  change (if s=t then (if t=u ∧ (i,u)=(j,v) then (1:ℂ) else 0) else 0) =
    (if t=u then (if s=u ∧ (i,u)=(j,v) then 1 else 0) else 0)
  by_cases htu : t=u
  · subst u; simp [ite_and]
  · simp [htu]

instance mon (ω : Twist G) : MonObj (bulk ω) where
  one := unit ω
  mul := mul ω
  one_mul := unit_action _
  mul_one := action_unit ω
  mul_assoc := mul_action _

instance comm (ω : Twist G) : IsCommMonObj (bulk ω) where
  mul_comm := by
    apply Center.ext
    apply Map.ext
    rintro ⟨⟨⟨⟩,s⟩,⟨⟩,t⟩ ⟨⟨⟩,u⟩
    change (∑ p : (Unit × G) × Unit × G, ((bulk ω).2.β (bulk ω).1).hom.mat
      (((),s),((),t)) p * (if p.1.2=p.2.2 ∧ p.2=((),u) then (1:ℂ) else 0)) = _
    erw [Fintype.sum_eq_single (((),u),((),u))]
    · erw [braid_entry, neutral, shift]
      change _ = if s=t ∧ ((),t)=((),u) then (1:ℂ) else 0
      by_cases h : t=u
      · subst u; simp; exact fun ne => (ne rfl).elim
      · simp [h]; exact fun eq => (h (congrArg Prod.snd eq)).elim
    · rintro ⟨⟨⟨⟩,a⟩,p⟩ ne
      rw [ite_eq_right (by rintro ⟨h,rfl⟩; exact ne (by simp_all)),mul_zero]

omit [Fintype G] [DecidableEq G] in
theorem before {U V W : Graded ω} {f : U ⟶ V} {e : U.I → V.I} {c : U.I → ℂ}
    (h : Acts f e c) (g : V ⟶ W) (i : U.I) (j : W.I) :
    (f ≫ g).mat i j = c i * g.mat (e i) j := by
  change ∑ k, f.mat i k * g.mat k j = _
  simp [h _,ite_mul]

theorem diag_act (ω : Twist G) :
    Acts (diagonal ω).f (fun i => (i,i)) (fun _ => 1) := fun _ _ => rfl

theorem split_id (ω : Twist G) : diagonal ω ≫ mul ω = 𝟙 _ := by
  apply Center.ext
  apply Map.ext
  rintro ⟨⟨⟩,s⟩ ⟨⟨⟩,t⟩
  erw [Center.comp_f, before (diag_act ω)]
  change (1:ℂ) * (if s=s ∧ ((),s)=((),t) then 1 else 0) =
    if ((),s)=((),t) then 1 else 0
  simp

theorem split_left (ω : Twist G) :
    mul ω ≫ diagonal ω =
      bulk ω ◁ diagonal ω ≫ (α_ (bulk ω) (bulk ω) (bulk ω)).inv ≫ mul ω ▷ bulk ω := by
  let A := bulk ω
  have h := ((actId A.1).tensor (diag_act ω)).comp (actInv A.1 A.1 A.1)
  apply Center.ext
  apply Map.ext
  rintro ⟨⟨⟨⟩,s⟩,⟨⟩,t⟩ ⟨⟨⟨⟩,u⟩,⟨⟩,v⟩
  refine (action_comp (V:=𝟙_ (Graded ω)) (diagonal ω) s t () (((),u),((),v))).trans ?_
  erw [← Category.assoc, Center.comp_f, Center.comp_f, Center.whiskerLeft_f,
    Center.associator_inv_f, before h]
  change (if s=t then (if (((),t),((),t)) = (((),u),((),v)) then (1:ℂ) else 0) else 0) =
    (1*1 * ↑((ω.phase ((bulk ω).1.deg ((),s)) ((bulk ω).1.deg ((),t))
      ((bulk ω).1.deg ((),t)))⁻¹)) * ((if s=t ∧ ((),t)=((),u) then 1 else 0) *
        (if ((),t)=((),v) then 1 else 0))
  erw [neutral, first_one]
  simp
  grind

theorem split_right (ω : Twist G) :
    mul ω ≫ diagonal ω =
      diagonal ω ▷ bulk ω ≫ (α_ (bulk ω) (bulk ω) (bulk ω)).hom ≫ bulk ω ◁ mul ω := by
  let A := bulk ω
  have h := ((diag_act ω).tensor (actId A.1)).comp (actAssoc A.1 A.1 A.1)
  apply Center.ext
  apply Map.ext
  rintro ⟨⟨⟨⟩,s⟩,⟨⟩,t⟩ ⟨⟨⟨⟩,u⟩,⟨⟩,v⟩
  refine (action_comp (V:=𝟙_ (Graded ω)) (diagonal ω) s t () (((),u),((),v))).trans ?_
  erw [← Category.assoc, Center.comp_f, Center.comp_f, Center.whiskerRight_f,
    Center.associator_hom_f, before h]
  change (if s=t then (if (((),t),((),t)) = (((),u),((),v)) then (1:ℂ) else 0) else 0) =
    (1*1 * ↑(ω.phase ((bulk ω).1.deg ((),s)) ((bulk ω).1.deg ((),s))
      ((bulk ω).1.deg ((),t)))) * ((if ((),s)=((),u) then 1 else 0) *
        (if s=t ∧ ((),t)=((),v) then 1 else 0))
  erw [neutral, first_one]
  simp
  grind

omit [Fintype G] in
theorem line_dimension (ω : Twist G) (g h : G) :
    Module.finrank ℂ (line ω g ⟶ line ω h) = if g=h then 1 else 0 := by
  by_cases e : g=h
  · subst h
    let E : (line ω g ⟶ line ω g) ≃ₗ[ℂ] ℂ :=
      { toFun := fun f => f.mat () ()
        invFun := fun z => { mat := fun _ _ => z, preserves := fun _ _ _ => rfl }
        left_inv := fun f => Map.ext (by rintro ⟨⟩ ⟨⟩; rfl)
        right_inv := fun _ => rfl
        map_add' := fun _ _ => rfl
        map_smul' := fun _ _ => rfl }
    rw [E.finrank_eq, Module.finrank_self, ite_eq_left rfl]
  · have z (f : line ω g ⟶ line ω h) : f = 0 := by
      apply Map.ext
      intro i j
      exact not_not.mp (fun hn => e (f.preserves i j hn))
    let : Subsingleton (line ω g ⟶ line ω h) := ⟨fun f k => (z f).trans (z k).symm⟩
    rw [ite_eq_right e]; exact Module.finrank_zero_of_subsingleton

def algebra (ω : Twist G) : LagrangianAlgebra (TwistedDouble ω) where
  X := bulk ω
  connected := by
    rw [(homEquiv _ _).finrank_eq]
    exact (line_dimension ω 1 1).trans (ite_eq_left rfl)
  splitMul := diagonal ω
  split_id := split_id ω
  linear_left := split_left ω
  linear_right := split_right ω
  maximal := by
    rw [global_dimension]
    change (Fintype.card (Unit × G) : ℝ)^2 = _
    simp

theorem multiplicity (a : Charge ω) :
    Module.finrank ℂ (a.obj ⟶ (algebra ω).X) = if a.g=1 then 1 else 0 := by
  erw [(homEquiv a.obj (𝟙_ (Graded ω))).finrank_eq]
  exact line_dimension ω a.g 1

theorem trivial_twist (ω : Twist G) : rotation (algebra ω).X = 𝟙 _ := by
  apply Center.ext
  apply Map.ext
  rintro ⟨⟨⟩,s⟩ ⟨⟨⟩,t⟩
  change act (bulk ω) ((bulk ω).1.deg ((),s)) ((),s) ((),t) =
    if ((),s)=((),t) then 1 else 0
  erw [neutral,shift]
  simp

end
end WeylLib.Cohomology.TwistedDouble.Electric
