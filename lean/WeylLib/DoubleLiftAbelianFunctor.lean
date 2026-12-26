import WeylLib.DoubleLiftAbelianSpectrum

/-! Relabel a double module on its original carrier by changing every joint
eigenspace, with inverse relabeling the inverse permutation. -/
namespace WeylLib.Topo.DoubleRep.Spectrum
open CategoryTheory MonoidalCategory DoubleModule
open WeylLib.Ribbon.Loop
open scoped TensorProduct
noncomputable section

variable {G I : Type} [Group G] [Fintype G] [DecidableEq G] [Fintype I] [DecidableEq I]
  (S : Spectrum G I) (p : Equiv.Perm I) {X Y : DoubleRep G}

def grade (X : DoubleRep G) (a : G) : Module.End ℂ X.carrier :=
  ∑ i, if a = S.flux (p i) then S.proj X i else 0

def act (X : DoubleRep G) (t : G) : Module.End ℂ X.carrier :=
  ∑ i, S.phase (p i) t • S.proj X i

lemma grade_apply {i : I} {x : X.carrier} (h : S.Eigen X i x) (a : G) :
    S.grade p X a x = if a = S.flux (p i) then x else 0 := by
  rw [grade,LinearMap.sum_apply,Finset.sum_eq_single_of_mem i (Finset.mem_univ _)]
  · split <;> simp [h.proj]
  · intro j _ ne
    split <;> simp [h.proj,ne]

lemma act_apply {i : I} {x : X.carrier} (h : S.Eigen X i x) (t : G) :
    S.act p X t x = S.phase (p i) t • x := by
  simp [act,LinearMap.sum_apply,h.proj,smul_ite]

abbrev obj (X : DoubleRep G) : DoubleRep G where
  carrier := X.carrier
  data := {
    space := ⊤
    grade := S.grade p X
    act := S.act p X
    grade_mem := by simp
    act_mem := by simp
    total := by
      intro x _
      rw [← LinearMap.sum_apply]
      suffices ∑ a, S.grade p X a = LinearMap.id by rw [this]; rfl
      apply S.ext X
      intro i y e
      simp [LinearMap.sum_apply,S.grade_apply p e]
    orthogonal := by
      intro a b x _
      rw [← S.total X x,map_sum,map_sum]
      split
      · next eq =>
        apply Finset.sum_congr rfl
        intro i _
        have e := S.project X i x
        rw [S.grade_apply p e]
        split <;> simp_all [S.grade_apply p e]
      · next ne =>
        apply Finset.sum_eq_zero
        intro i _
        have e := S.project X i x
        rw [S.grade_apply p e]
        split <;> simp_all [S.grade_apply p e]
    identity := by
      intro x _
      suffices S.act p X 1 = LinearMap.id by rw [this]; rfl
      apply S.ext X
      intro i y e
      rw [S.act_apply p e,S.trivial,one_smul]
      rfl
    product := by
      intro t u x _
      rw [← S.total X x,map_sum,map_sum,map_sum]
      apply Finset.sum_congr rfl
      intro i _
      have e := S.project X i x
      rw [S.act_apply p e,map_smul,S.act_apply p e,S.act_apply p e,smul_smul,S.character]
    covariance := by
      intro a t x _
      rw [S.abelian,← S.total X x,map_sum,map_sum,map_sum,map_sum]
      apply Finset.sum_congr rfl
      intro i _
      have e := S.project X i x
      rw [S.act_apply p e,map_smul,S.grade_apply p e]
      split <;> simp [S.act_apply p e] }
  full := rfl

lemma eigen_obj {i : I} {x : X.carrier} (h : S.Eigen X i x) :
    S.Eigen (S.obj p X) (p i) x :=
  ⟨(S.grade_apply p h _).trans (ite_eq_left rfl),S.act_apply p h⟩

lemma maps_of_eigen {Z : DoubleRep G} (f : X.carrier →ₗ[ℂ] Z.carrier)
    (h : ∀ i x, S.Eigen X i x → S.Eigen Z (p i) (f x)) :
    f ∈ maps (S.obj p X) Z := by
  constructor
  · intro a x
    change f (S.grade p X a x) = Z.data.grade a (f x)
    rw [← S.total X x,map_sum,map_sum,map_sum,map_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [S.grade_apply p (S.project _ _ _),(h i _ (S.project _ _ _)).deg]
    split <;> simp
  · intro t x
    change f (S.act p X t x) = Z.data.act t (f x)
    rw [← S.total X x,map_sum,map_sum,map_sum,map_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [S.act_apply p (S.project _ _ _),map_smul,(h i _ (S.project _ _ _)).act]

abbrev regrade : DoubleRep G ⥤ DoubleRep G where
  obj := S.obj p
  map {X Y} f := ⟨f.val,S.maps_of_eigen p (X := X) (Z := S.obj p Y) f.val fun _ _ h => S.eigen_obj p (h.map f)⟩
  map_id _ := rfl
  map_comp _ _ := rfl

instance : (S.regrade p).Linear ℂ where
  map_smul := by intros; rfl

def cancel (X : DoubleRep G) : X ≅ S.obj p.symm (S.obj p X) :=
  isoOfEquiv (LinearEquiv.refl ℂ X.carrier) (by
    have h (i : I) (x : X.carrier) (e : S.Eigen X i x) :
        S.Eigen (S.obj p.symm (S.obj p X)) i x := by
      simpa only [Equiv.symm_apply_apply] using S.eigen_obj p.symm (S.eigen_obj p e)
    constructor
    · intro a x
      change X.data.grade a x = (S.obj p.symm (S.obj p X)).data.grade a x
      rw [← S.total X x,map_sum,map_sum]
      exact Finset.sum_congr rfl fun i _ =>
        ((S.project X i x).deg a).trans ((h _ _ (S.project X i x)).deg a).symm
    · intro t x
      change X.data.act t x = (S.obj p.symm (S.obj p X)).data.act t x
      rw [← S.total X x,map_sum,map_sum]
      exact Finset.sum_congr rfl fun i _ =>
        ((S.project X i x).act t).trans ((h _ _ (S.project X i x)).act t).symm)

def back : 𝟭 _ ≅ S.regrade p ⋙ S.regrade p.symm :=
  NatIso.ofComponents (S.cancel p) (by intros; rfl)

instance : (S.regrade p).IsEquivalence :=
  (CategoryTheory.Equivalence.mk (S.regrade p) (S.regrade p.symm) (S.back p)
    (S.back p.symm).symm).isEquivalence_functor

end
end WeylLib.Topo.DoubleRep.Spectrum
