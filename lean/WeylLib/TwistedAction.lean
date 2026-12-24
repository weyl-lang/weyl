import WeylLib.TwistedFusion

namespace WeylLib.Cohomology.TwistedDouble
open CategoryTheory MonoidalCategory Graded Twist
noncomputable section
variable {G : Type} [Group G] {ω : Twist G}

def line (ω : Twist G) (g : G) : Graded ω where
  I := Unit
  deg _ := g

def act (X : TwistedDouble ω) (g : G) : Matrix X.1.I X.1.I ℂ :=
  fun i j => (X.2.β (line ω g)).hom.mat (i,()) ((),j)

theorem shifted (X : TwistedDouble ω) (g : G) (i j : X.1.I) (h : act X g i j ≠ 0) :
    X.1.deg j = conjugate (X.1.deg i) g := by
  have t : X.1.deg i * g = g * X.1.deg j :=
    (X.2.β (line ω g)).hom.preserves (i,()) ((),j) h
  exact mul_left_cancel (t.symm.trans (move _ _))

def pick (Y : Graded ω) (y : Y.I) : line ω (Y.deg y) ⟶ Y where
  mat _ j := if y = j then 1 else 0
  preserves _ j h := by
    by_cases e : y = j
    · exact congrArg Y.deg e
    · exact (h (ite_eq_right e)).elim

theorem braid_entry (X : TwistedDouble ω) (Y : Graded ω) (i j : X.1.I) (y z : Y.I) :
    (X.2.β Y).hom.mat (i,y) (z,j) = if y = z then act X (Y.deg y) i j else 0 := by
  have eq := congrArg (fun f => Map.mat f (i,()) (z,j)) (X.2.naturality (pick Y y))
  change (∑ k : X.1.I × Y.I, ((if i = k.1 then (1:ℂ) else 0) *
    (if y = k.2 then 1 else 0)) * (X.2.β Y).hom.mat k (z,j)) =
    ∑ k : Unit × X.1.I, act X (Y.deg y) i k.2 *
      ((if y = z then 1 else 0) * (if k.2 = j then 1 else 0)) at eq
  simpa [Fintype.sum_prod_type,ite_mul,mul_ite] using eq

theorem commute (X Y : TwistedDouble ω) (f : X.1 ⟶ Y.1) :
    (∀ U, f ▷ U ≫ (Y.2.β U).hom = (X.2.β U).hom ≫ U ◁ f) ↔
      ∀ g, f.mat * act Y g = act X g * f.mat := by
  have entry (U : Graded ω) (i : X.1.I) (j : Y.1.I) (y z : U.I) :
      (f ▷ U ≫ (Y.2.β U).hom).mat (i,y) (z,j) =
        (if y = z then (f.mat * act Y (U.deg y)) i j else 0) ∧
      ((X.2.β U).hom ≫ U ◁ f).mat (i,y) (z,j) =
        (if y = z then (act X (U.deg y) * f.mat) i j else 0) := by
    change (∑ k : Y.1.I × U.I, (f.mat i k.1 * (if y = k.2 then (1:ℂ) else 0)) *
      (Y.2.β U).hom.mat k (z,j)) = _ ∧
      (∑ k : U.I × X.1.I, (X.2.β U).hom.mat (i,y) k *
        ((if k.1 = z then (1:ℂ) else 0) * f.mat k.2 j)) = _
    by_cases h : y = z <;>
      simp [Fintype.sum_prod_type,braid_entry,ite_mul,mul_ite,h,Matrix.mul_apply]
  constructor
  · intro h g
    ext i j
    obtain ⟨l,r⟩ := entry (line ω g) i j () ()
    rw [h] at l
    simpa [line] using l.symm.trans r
  · intro h U
    apply Map.ext
    rintro ⟨i,y⟩ ⟨z,j⟩
    obtain ⟨l,r⟩ := entry U i j y z
    rw [l,r,h]

theorem assoc_before (X Y Z W : Graded ω) (f : X ⊗ (Y ⊗ Z) ⟶ W)
    (x : X.I) (y : Y.I) (z : Z.I) (w : W.I) :
    ((α_ X Y Z).hom ≫ f).mat ((x,y),z) w =
      ↑(ω.phase (X.deg x) (Y.deg y) (Z.deg z)) * f.mat (x,y,z) w := by
  erw [perm_comp]
  · rfl
  · exact fun _ => mul_assoc _ _ _

theorem assoc_after (X Y Z W : Graded ω) (f : W ⟶ (X ⊗ Y) ⊗ Z)
    (x : X.I) (y : Y.I) (z : Z.I) (w : W.I) :
    (f ≫ (α_ X Y Z).hom).mat w (x,y,z) =
      f.mat w ((x,y),z) * ↑(ω.phase (X.deg x) (Y.deg y) (Z.deg z)) := by
  erw [comp_perm]
  · rfl
  · exact fun _ => mul_assoc _ _ _

theorem hex (X : TwistedDouble ω) (Y Z : Graded ω) :
    (α_ X.1 Y Z).hom ≫ (X.2.β (Y ⊗ Z)).hom ≫ (α_ Y Z X.1).hom =
      ((X.2.β Y).hom ▷ Z) ≫ (α_ Y X.1 Z).hom ≫ (Y ◁ (X.2.β Z).hom) := by
  rw [X.2.monoidal]
  simp only [Category.assoc, Iso.inv_hom_id, Category.comp_id, Iso.hom_inv_id_assoc]

theorem projective (X : TwistedDouble ω) (x y : G) (i j : X.1.I) :
    (act X x * act X y) i j = ↑(ω.theta (X.1.deg i) x y) * act X (x*y) i j := by
  let Y := line ω x
  let Z := line ω y
  have eq := congrArg (fun f => Map.mat f ((i,()),()) ((),(),j)) (hex X Y Z)
  erw [assoc_before,assoc_after,braid_entry] at eq
  have rhs :
      (((X.2.β Y).hom ▷ Z) ≫ (α_ Y X.1 Z).hom ≫ (Y ◁ (X.2.β Z).hom)).mat
        ((i,()),()) ((),(),j) =
        (ω.phase x (conjugate (X.1.deg i) x) y : ℂ) * (act X x * act X y) i j := by
    change (∑ k : (Unit × X.1.I) × Unit, (act X x i k.1.2 * (1 : Matrix Unit Unit ℂ) () k.2) *
      ((α_ Y X.1 Z).hom ≫ Y ◁ (X.2.β Z).hom).mat k ((),(),j)) = _
    rw [Fintype.sum_prod_type]
    simp only [Fintype.sum_unique, Fintype.sum_prod_type, Matrix.one_apply, ite_true,
      mul_one, Matrix.mul_apply, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    erw [assoc_before]
    change act X x i k * (↑(ω.phase x (X.1.deg k) y) *
      ((1 : Matrix Unit Unit ℂ) () () * act X y k j)) = _
    by_cases hk : act X x i k = 0
    · simp [hk]
    rw [shifted X x i k hk, Matrix.one_apply, ite_eq_left rfl, one_mul, mul_left_comm]
  erw [rhs,ite_eq_left rfl] at eq
  change ↑(ω.phase (X.1.deg i) x y) * (act X (x*y) i j *
    ↑(ω.phase x y (X.1.deg j))) = _ at eq
  apply mul_left_cancel₀ (ω.phase x (conjugate (X.1.deg i) x) y).ne_zero
  rw [← eq]
  by_cases hz : act X (x*y) i j = 0
  · simp [hz]
  rw [shifted X _ i j hz,theta]
  simp only [Units.val_div_eq_div_val, Units.val_mul]
  field_simp

def undo (X : TwistedDouble ω) (x : G) : Matrix X.1.I X.1.I ℂ :=
  fun i j => (X.2.β (line ω x)).inv.mat ((),i) (j,())

theorem act_undo (X : TwistedDouble ω) (x : G) : act X x * undo X x = 1 := by
  ext i j
  have h := congrArg (fun f => Map.mat f (i,()) (j,())) (X.2.β (line ω x)).hom_inv_id
  change (∑ k : Unit × X.1.I, act X x i k.2 * undo X x k.2 j) =
    (1 : Matrix (X.1.I × Unit) (X.1.I × Unit) ℂ) (i,()) (j,()) at h
  simpa [Matrix.mul_apply,Matrix.one_apply,Fintype.sum_prod_type] using h

theorem act_one (X : TwistedDouble ω) : act X 1 = 1 := by
  have h : act X 1 * act X 1 = act X 1 := by
    ext i j
    rw [projective,theta_one,one_mul,Units.val_one,one_mul]
  simpa only [Matrix.mul_assoc,act_undo,Matrix.mul_one] using congrArg (· * undo X 1) h

def turn (X : TwistedDouble ω) : X.1 ⟶ X.1 where
  mat i j := act X (X.1.deg i) i j
  preserves i j h := by simpa [conjugate] using (shifted X _ i j h).symm

theorem act_turn (X : TwistedDouble ω) (x : G) (i j : X.1.I) :
    (act X x * (turn X).mat) i j =
      (act X x * act X (conjugate (X.1.deg i) x)) i j := by
  apply Finset.sum_congr rfl
  intro k _
  by_cases h : act X x i k = 0
  · simp [h]
  exact congrArg (fun a => act X x i k * act X a k j) (shifted X x i k h)

theorem theta_move (ω : Twist G) (g x : G) :
    ω.theta g g x = ω.theta g x (conjugate g x) := by
  have e : conjugate g (g*x) = conjugate g x := by simp [conjugate,mul_assoc]
  rw [theta,theta,← move,e]
  simp [conjugate,div_eq_mul_inv,mul_comm,mul_assoc,mul_left_comm]

def rotation (X : TwistedDouble ω) : X ⟶ X where
  f := turn X
  comm := (commute X X (turn X)).mpr (by
    intro x
    ext i j
    rw [act_turn]
    change (act X (X.1.deg i) * act X x) i j = _
    rw [projective,projective,theta_move,← move])

def reverseTurn (X : TwistedDouble ω) : X.1 ⟶ X.1 where
  mat i j := ↑((ω.theta (X.1.deg i) (X.1.deg i) (X.1.deg i)⁻¹)⁻¹) *
    act X (X.1.deg i)⁻¹ i j
  preserves i j h := by
    simpa [conjugate,mul_assoc] using (shifted X _ i j (right_ne_zero_of_mul h)).symm

theorem turn_reverse (X : TwistedDouble ω) : (turn X).mat * (reverseTurn X).mat = 1 := by
  ext i j
  let g := X.1.deg i
  calc
    _ = ↑((ω.theta g g g⁻¹)⁻¹) * (act X g * act X g⁻¹) i j := by
      rw [Matrix.mul_apply,Matrix.mul_apply,Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro k _
      by_cases h : (turn X).mat i k = 0
      · change (turn X).mat i k * _ = _ * ((turn X).mat i k * _)
        rw [h,zero_mul,zero_mul,mul_zero]
      simp only [reverseTurn, ← (turn X).preserves i k h]
      exact mul_left_comm _ _ _
    _ = _ := by rw [projective,mul_inv_cancel,act_one,← mul_assoc,← Units.val_mul,inv_mul_cancel,Units.val_one,one_mul]

theorem rotation_iso (X : TwistedDouble ω) : IsIso (rotation X) := by
  have h : IsIso (rotation X).f :=
    ⟨reverseTurn X, Graded.Map.ext (congrFun₂ (turn_reverse X)),
      Graded.Map.ext (congrFun₂ (mul_eq_one_comm.mp (turn_reverse X)))⟩
  infer_instance

def ribbonTwist (ω : Twist G) : 𝟭 (TwistedDouble ω) ≅ 𝟭 (TwistedDouble ω) :=
  NatIso.ofComponents (fun X => @asIso _ _ X X (rotation X) (rotation_iso X)) (by
    intro X Y f
    apply Center.ext
    apply Map.ext
    intro i j
    have t := (commute X Y f.f).mp f.comm (X.1.deg i)
    change (f.f.mat * (turn Y).mat) i j = (act X (X.1.deg i) * f.f.mat) i j
    rw [← t]
    apply Finset.sum_congr rfl
    intro k _
    by_cases h : f.f.mat i k = 0
    · simp [h]
    exact congrArg (fun a => f.f.mat i k * act Y a k j) (f.f.preserves i k h).symm)

def gamma (ω : Twist G) (g h x : G) :=
  ω.phase g h x * (ω.phase g x (conjugate h x))⁻¹ *
    ω.phase x (conjugate g x) (conjugate h x)

theorem assoc_inv_before (X Y Z W : Graded ω) (f : (X ⊗ Y) ⊗ Z ⟶ W)
    (x : X.I) (y : Y.I) (z : Z.I) (w : W.I) :
    ((α_ X Y Z).inv ≫ f).mat (x,y,z) w =
      ↑((ω.phase (X.deg x) (Y.deg y) (Z.deg z))⁻¹) * f.mat ((x,y),z) w := by
  erw [perm_comp]
  · rfl
  · exact fun _ => (mul_assoc _ _ _).symm

theorem act_tensor (X Y : TwistedDouble ω) (x : G) (i k : X.1.I) (j l : Y.1.I) :
    act (X ⊗ Y) x (i,j) (k,l) =
      ↑(gamma ω (X.1.deg i) (Y.1.deg j) x) * (act X x i k * act Y x j l) := by
  let V := line ω x
  let a := X.1 ◁ (Y.2.β V).hom
  let b := (X.2.β V).hom ▷ Y.1
  change ((α_ X.1 Y.1 V).hom ≫ a ≫ (α_ X.1 V Y.1).inv ≫ b ≫
    (α_ V X.1 Y.1).hom).mat ((i,j),()) ((),k,l) = _
  erw [assoc_before]
  have step : (a ≫ (α_ X.1 V Y.1).inv ≫ b ≫ (α_ V X.1 Y.1).hom).mat (i,j,()) ((),k,l) =
      act Y x j l * (↑((ω.phase (X.1.deg i) x (Y.1.deg l))⁻¹) *
      (act X x i k * ↑(ω.phase x (X.1.deg k) (Y.1.deg l)))) := by
    change (∑ r : X.1.I × Unit × Y.1.I, ((if i = r.1 then (1:ℂ) else 0) * act Y x j r.2.2) *
      ((α_ X.1 V Y.1).inv ≫ b ≫ (α_ V X.1 Y.1).hom).mat r ((),k,l)) = _
    rw [Finset.sum_eq_single_of_mem (i,(),l) (Finset.mem_univ _)]
    · erw [assoc_inv_before,assoc_after]
      change ((if i = i then (1:ℂ) else 0) * act Y x j l) *
        (_ * (act X x i k * (if l = l then 1 else 0) * _)) = _
      rw [ite_eq_left rfl,ite_eq_left rfl,one_mul,mul_one]
      rfl
    · rintro ⟨m,⟨⟩,n⟩ _ hn
      erw [assoc_inv_before,assoc_after]
      change ((if i = m then (1:ℂ) else 0) * act Y x j n) *
        (_ * (act X x m k * (if n = l then 1 else 0) * _)) = _
      by_cases he : i = m
      · subst m
        have ne : n ≠ l := fun h => hn (by rw [h])
        simp [ne]
      · simp [he]
  erw [step]
  by_cases hk : act X x i k = 0
  · simp [hk]
  by_cases hl : act Y x j l = 0
  · simp [hl]
  rw [shifted X x i k hk,shifted Y x j l hl]
  simp only [gamma, Units.val_mul, V, line]
  ring

theorem gamma_balance (ω : Twist G) (g h : G) :
    gamma ω g h (g*h) = ω.theta g g h * ω.theta h h (conjugate g h) := by
  have e : conjugate g (g*h) = conjugate g h := by simp [conjugate,mul_assoc]
  have k : conjugate h (g*h) = conjugate h (conjugate g h) := by
    rw [move g h,← twice]
    simp [conjugate,mul_assoc]
  have a := ω.cocycle g h (conjugate g h) (conjugate h (g*h))
  rw [← move, k, ← move] at a
  rw [gamma,e,theta_move,theta_move]
  have s (u v : G) : ω.theta u v (conjugate u v) = ω.phase u v (conjugate u v) := by
    have eq : conjugate u (v * conjugate u v) = conjugate u v := by
      rw [← move]; simp [conjugate,mul_assoc]
    rw [theta,eq,mul_div_cancel_right]
  rw [s,s,k]
  rw [← move] at a
  apply mul_right_cancel (b := ω.phase g (g*h) (conjugate h (conjugate g h)))
  calc
    _ = ω.phase (g*h) (conjugate g h) (conjugate h (conjugate g h)) * ω.phase g h (g*h) := by
      simp [mul_comm,mul_left_comm,mul_assoc]
    _ = _ := a.symm.trans (by ac_rfl)

def crossing (X Y : TwistedDouble ω) := rotation X ▷ Y ≫ (β_ X Y).hom

theorem crossing_entry (X Y : TwistedDouble ω) (i k : X.1.I) (j l : Y.1.I) :
    (crossing X Y).f.mat (i,j) (l,k) =
      if j = l then ↑(ω.theta (X.1.deg i) (X.1.deg i) (Y.1.deg j)) *
        act X (X.1.deg i * Y.1.deg j) i k else 0 := by
  change (∑ r : X.1.I × Y.1.I, (act X (X.1.deg i) i r.1 *
    (if j = r.2 then (1:ℂ) else 0)) * (X.2.β Y.1).hom.mat r (l,k)) = _
  rw [← projective]
  by_cases h : j = l <;>
    simp [Fintype.sum_prod_type,braid_entry,ite_mul,mul_ite,h,Matrix.mul_apply]

theorem balanced (X Y : TwistedDouble ω) :
    rotation (X ⊗ Y) = (rotation X ⊗ₘ rotation Y) ≫ (β_ X Y).hom ≫ (β_ Y X).hom := by
  rw [tensorHom_def,Category.assoc,← Category.assoc (X ◁ rotation Y),
    BraidedCategory.braiding_naturality_right, Category.assoc, ← Category.assoc]
  change rotation (X ⊗ Y) = crossing X Y ≫ crossing Y X
  apply Center.ext
  apply Map.ext
  rintro ⟨i,j⟩ ⟨k,l⟩
  change act (X ⊗ Y) (X.1.deg i * Y.1.deg j) (i,j) (k,l) =
    ∑ r : Y.1.I × X.1.I, (crossing X Y).f.mat (i,j) r * (crossing Y X).f.mat r (k,l)
  rw [act_tensor, gamma_balance,Finset.sum_eq_single_of_mem (j,k) (Finset.mem_univ _)]
  · erw [crossing_entry, crossing_entry,ite_eq_left rfl,ite_eq_left rfl]
    by_cases h : act X (X.1.deg i * Y.1.deg j) i k = 0
    · simp [h]
    have hk : X.1.deg k = conjugate (X.1.deg i) (Y.1.deg j) := by
      rw [shifted X _ i k h]; simp [conjugate,mul_assoc]
    rw [hk, ← move, Units.val_mul]
    ring
  · rintro ⟨a,b⟩ _ ne
    erw [crossing_entry,crossing_entry]
    by_cases ha : j = a
    · subst a
      have hb : b ≠ k := fun h => ne (by rw [h])
      simp [hb]
    · simp [ha]

end
end WeylLib.Cohomology.TwistedDouble
