import WeylLib.TwistedBoundaryTensor
import WeylLib.TwistedBoundaryLines

/-! The tensor, associativity and unit maps of the electric boundary. -/
namespace WeylLib.Cohomology.TwistedDouble.Electric
open CategoryTheory MonoidalCategory Graded Twist Topo Induction
noncomputable section
set_option maxHeartbeats 600000
variable {G : Type} [Group G] {ω : Twist G} [Fintype G] [DecidableEq G]
variable {U V W T : Graded ω} {Y : TwistedDouble ω}

theorem first_ext {f g : Y ⟶ obj V} (h : f.f ≫ first V = g.f ≫ first V) : f = g :=
  (homEquiv Y V).injective ((restrict_eq f).trans (h.trans (restrict_eq g).symm))

theorem q_post (f : V ⊗ W ⟶ U) :
    (q V W ≫ (map f).hom).f ≫ first U = (first V ⊗ₘ first W) ≫ f := by
  erw [Center.comp_f,Category.assoc,map_first,← Category.assoc,q_first]
  rfl

theorem natural (f : U ⟶ V) (g : T ⟶ W) :
    ((map f).hom ⊗ₘ (map g).hom) ≫ q V W = q U T ≫ (map (f ⊗ₘ g)).hom := by
  apply first_ext
  refine Eq.trans ?_ (q_post (V:=U) (W:=T) (f ⊗ₘ g)).symm
  erw [Center.comp_f,Center.tensor_f,Category.assoc,q_first,
    tensorHom_comp_tensorHom,map_first,map_first,tensorHom_comp_tensorHom]
  rfl

theorem associativity (U V W : Graded ω) :
    q U V ▷ obj W ≫ q (U ⊗ V) W ≫ (map (α_ U V W).hom).hom =
      (α_ (obj U) (obj V) (obj W)).hom ≫ obj U ◁ q V W ≫ q U (V ⊗ W) := by
  apply first_ext
  erw [Center.comp_f,Category.assoc,q_post,Center.whiskerRight_f,
    ← Category.assoc,whiskerRight_comp_tensorHom,q_first,associator_naturality]
  erw [Center.comp_f,Category.assoc,Center.comp_f,Category.assoc,q_first,
    Center.associator_hom_f,Center.whiskerLeft_f,whiskerLeft_comp_tensorHom,q_first]
  rfl

theorem left_unit (V : Graded ω) :
    q (𝟙_ (Graded ω)) V ≫ (map (λ_ V).hom).hom = action V := by
  apply first_ext
  erw [q_post, ← restrict_eq]
  apply Map.ext
  rintro ⟨⟨⟨⟩,s⟩,i,t⟩ j
  change (∑ p : Unit × V.I, ((if ((),s)=(p.1,1) then (1:ℂ) else 0) *
    (if (i,t)=(p.2,1) then 1 else 0)) * (if p.2=j then (↑(1:ℂˣ) : ℂ) else 0)) =
      if s=t ∧ (i,t)=(j,1) then 1 else 0
  simp [Fintype.sum_prod_type,mul_ite]
  grind

theorem right_unit (V : Graded ω) :
    q V (𝟙_ (Graded ω)) ≫ (map (ρ_ V).hom).hom = (algebra ω).rightAction (induced V) := by
  apply first_ext
  erw [q_post, ← restrict_eq]
  apply Map.ext
  rintro ⟨⟨i,s⟩,⟨⟩,t⟩ j
  refine Eq.trans ?_ (right_action V i s t (j,1)).symm
  change (∑ p : V.I × Unit, ((if (i,s)=(p.1,1) then (1:ℂ) else 0) *
    (if ((),t)=(p.2,1) then 1 else 0)) * (if p.1=j then (↑(1:ℂˣ) : ℂ) else 0)) = _
  simp [Fintype.sum_prod_type,mul_ite]
  split_ifs <;> simp_all

theorem after_action (f : Y ⟶ obj T) (u : G) (x : Y.1.I) (k : T.I) :
    (bulk ω ◁ f ≫ action T).f.mat (((),u),x) (k,1) =
      if u=1 then f.f.mat x (k,1) else 0 := by
  symm
  change _ = ∑ p : (Unit × G) × T.I × G,
    ((if ((),u)=p.1 then (1:ℂ) else 0) * f.f.mat x p.2) *
    (if p.1.2=p.2.2 ∧ p.2=(k,1) then 1 else 0)
  erw [Fintype.sum_eq_single (((),1),(k,1))]
  · simp [ite_mul]
  · rintro ⟨⟨⟨⟩,a⟩,p⟩ ne
    rw [ite_eq_right (show ¬ (a=p.2 ∧ p=(k,1)) by rintro ⟨ha,rfl⟩; exact ne (by simp_all)),mul_zero]

theorem after_action_assoc (f : obj V ⊗ obj W ⟶ obj T) (u : G)
    (x : (obj V).1.I) (y : (obj W).1.I) (k : T.I) :
    ((α_ (bulk ω) (obj V) (obj W)).hom ≫ bulk ω ◁ f ≫ action T).f.mat
      ((((),u),x),y) (k,1) = if u=1 then f.f.mat (x,y) (k,1) else 0 := by
  erw [Center.comp_f,Center.associator_hom_f,assoc_before,neutral,first_one,Units.val_one,one_mul]
  exact after_action f u (x,y) k

theorem module_action (V W : Graded ω) :
    action V ▷ obj W ≫ q V W =
      (α_ (bulk ω) (obj V) (obj W)).hom ≫ bulk ω ◁ q V W ≫ action (V ⊗ W) := by
  apply Induction.ext
  rintro ⟨⟨⟨⟨⟩,u⟩,i,s⟩,j,t⟩ k
  refine (action_right (Z:=obj W) (q V W) u s i (j,t) (k,1)).trans ?_
  refine Eq.trans ?_ (after_action_assoc (q V W) u (i,s) (j,t) k).symm
  · by_cases e : (q V W).f.mat ((i,s),(j,t)) (k,1) = 0
    · rw [e]; simp
    · obtain ⟨rfl,rfl⟩ := q_support _ _ _ _ _ _ e
      rfl

theorem relative (V W : Graded ω) :
    ∃ e : (algebra ω).relative (induced V) (induced W) ≅ obj (V ⊗ W),
      (algebra ω).quotient (induced V) (induced W) ≫ e.hom = q V W := by
  let p := (algebra ω).quotient (induced V) (induced W)
  have hp : Balanced (V:=V) (W:=W) p := by
    unfold Balanced
    erw [← Category.assoc (α_ _ _ _).hom]
    exact Limits.coequalizer.condition _ _
  obtain ⟨a,ha,ua⟩ := (algebra ω).relative_universal (induced V) (induced W)
    (q V W) (q_balanced V W)
  obtain ⟨b,hb,ub⟩ := quotient p hp
  refine ⟨⟨a,b,?_,?_⟩,ha⟩
  · obtain ⟨c,_,uc⟩ := (algebra ω).relative_universal (induced V) (induced W) p hp
    exact (uc _ ((Category.assoc _ _ _).symm.trans
      ((congrArg (· ≫ b) ha).trans hb))).trans (uc _ (Category.comp_id p)).symm
  · obtain ⟨c,_,uc⟩ := quotient (q V W) (q_balanced V W)
    exact (uc _ ((Category.assoc _ _ _).symm.trans
      ((congrArg (· ≫ a) hb).trans ha))).trans (uc _ (Category.comp_id _)).symm

end
end WeylLib.Cohomology.TwistedDouble.Electric
