import WeylLib.GaugeClaims
import WeylLib.DoubleOrthogonality
namespace WeylLib.Gauge.Cylinder
open Matrix
noncomputable section
variable {G : Type} [Group G] [Fintype G] [DecidableEq G]

def lattice : Lattice Bool (Fin 3) Unit where
  out v := if v then [1] else [0,2]
  into v := if v then [1,2] else [0]
  bdy _ := [(0,true),(2,true),(1,false),(2,false)]
  bdyV := Set.univ
  bdyE := {0,1}

lemma wellFormed : lattice.WellFormed := by
  constructor <;> decide +kernel

abbrev Model (G : Type) := Families Bool (Fin 3) Unit G
abbrev Op (G : Type) := Mat (Fin 3) G
abbrev State (G : Type) := (Fin 3 → G) → ℂ

def fixed (A : Op G) : Submodule ℂ (State G) := LinearMap.ker (A.toLin' - LinearMap.id)

omit [Group G] in
lemma mem_fixed {A : Op G} {x : State G} : x ∈ fixed A ↔ A.toLin' x = x := by
  simp [fixed,sub_eq_zero]

omit [Group G] in
lemma projection {A : Op G} (h : Projector A) : LinearMap.IsProj (fixed A) A.toLin' := by
  refine ⟨fun x => mem_fixed.mpr ?_,fun _ hx => mem_fixed.mp hx⟩
  rw [← LinearMap.comp_apply,← Matrix.toLin'_mul,h.2]

omit [Group G] in
lemma intersection {A B : Op G} {p : Submodule ℂ (State G)}
    (h : LinearMap.IsProj p A.toLin') (g : Projector B) (c : Commute A B) :
    LinearMap.IsProj (p ⊓ fixed B) (A*B).toLin' := by
  constructor
  · intro x
    constructor
    · rw [Matrix.toLin'_mul,LinearMap.comp_apply]
      exact h.map_mem _
    · rw [c.eq,Matrix.toLin'_mul,LinearMap.comp_apply]
      exact (projection g).map_mem _
  · intro x hx
    rw [Matrix.toLin'_mul,LinearMap.comp_apply,mem_fixed.mp hx.2,h.map_id x hx.1]

/-- The simultaneous +1 eigenspace of all five submitted terms.
The two rings carry independent boundary conditions. -/
def ground (A B : Model G) :=
  fixed (A.label 0) ⊓ fixed (B.label 1) ⊓ fixed (A.face ()) ⊓
    fixed (A.vertex false) ⊓ fixed (B.vertex true)

def dimGround (A B : Model G) := Module.finrank ℂ (ground A B)

variable (K L : Subgroup G) [DecidablePred (· ∈ K)] [DecidablePred (· ∈ L)]

def product : Op G := edge K 0 * edge L 1 * holProj lattice () *
    average lattice K false * average lattice L true

lemma dim_trace :
    (↑(dimGround (standard lattice K) (standard lattice L)) : ℂ) = (product K L).trace := by
  have proj : LinearMap.IsProj (ground (standard lattice K) (standard lattice L))
      (product K L).toLin' := by
    unfold ground product standard
    dsimp only
    refine intersection (intersection (intersection (intersection
      (projection (edge_projector K 0)) (edge_projector L 1) (diag_commute_diag K L 0 1))
        (face_projector lattice ()) ?_) (average_projector lattice K (wellFormed.simple false)) ?_)
        (average_projector lattice L (wellFormed.simple true)) ?_
    · exact ((holProj_commute_diag lattice () K 0).mul_right
        (holProj_commute_diag lattice () L 1)).symm
    · exact (((average_edge lattice K false 0).mul_right
        (average_away lattice K (v := false) (l := 1) (by decide) L)).mul_right
        (average_face lattice K (wellFormed.simple false) (wellFormed.closed false ()))).symm
    · exact ((((average_away lattice L (v := true) (l := 0) (by decide) K).mul_right
        (average_edge lattice L true 1)).mul_right
        (average_face lattice L (wellFormed.simple true) (wellFormed.closed true ()))).mul_right
        (average_commute lattice L (wellFormed.apart true false (by decide)) K)).symm
  rw [← Matrix.trace_toLin'_eq]
  exact proj.trace.symm
open Topo Topo.DoubleRep Ribbon.Loop Ribbon.Loop.EdgePair
def weight (a t : G) : ℂ :=
  if a ∈ K ∧ t ∈ K ∧ a * t = t * a then 1 else 0

def χ (a t : G) : ℂ := character (boundaryData K).A.X a t

lemma χ_eq (a t : G) :
    (Fintype.card K : ℂ) * χ K a t = ∑ x : G, weight K (source a x) (source t x) := by
  classical
  let := Fintype.ofFinite (G ⧸ K)
  refine Eq.trans (fixed_point_sum K (fun _ _ => 1) (by simp) (by simp)
    Quotient.out (transversal K) a t) ?_
  refine Finset.sum_congr rfl fun x _ => ?_
  unfold inducedValue fixedWeight weight
  split_ifs <;> simp_all [Commute,SemiconjBy,Subtype.ext_iff]

lemma χ_source (a t x : G) : χ K (source a x) (source t x) = χ K a t := by
  apply mul_left_cancel₀ (show (Fintype.card K : ℂ) ≠ 0 by simp)
  rw [χ_eq,χ_eq]
  simp only [← source_mul]
  exact Equiv.sum_comp (Equiv.mulLeft x) fun h : G => weight K (source a h) (source t h)

omit [Fintype G] in
lemma weight_inv (a t : G) : weight K a t⁻¹ = weight K a t := by
  have e : a * t⁻¹ = t⁻¹ * a ↔ a * t = t * a := by
    change Commute a t⁻¹ ↔ Commute a t
    exact ⟨fun h => by simpa using h.inv_right,fun h => h.inv_right⟩
  simp [weight,e]

lemma overlap :
    (Fintype.card K : ℂ) *
      (↑(∑ i, (boundaryData K).A.multiplicity i * (boundaryData L).A.multiplicity i) : ℂ) =
        ∑ p : G × G, weight K p.1 p.2 * χ L p.1 p.2 := by
  apply mul_left_cancel₀ (show (Fintype.card G : ℂ) ≠ 0 by simp)
  rw [mul_left_comm,← DoubleRep.inner]
  change _ * (∑ p : G × G, χ K p.1 p.2⁻¹ * χ L p.1 p.2) = _
  simp only [Finset.mul_sum,← mul_assoc,χ_eq,Finset.sum_mul]
  rw [Finset.sum_comm]
  have move (x : G) :
      ∑ p : G × G, weight K (source p.1 x) (source p.2⁻¹ x) * χ L p.1 p.2 =
      ∑ p : G × G, weight K p.1 p.2 * χ L p.1 p.2 := by
    let e := (MulAut.conj x⁻¹).toEquiv
    have eq (a : G) : e a = source a x := by simp [e,source]
    conv_rhs => rw [← Equiv.sum_comp (e.prodCongr e)]
    have inv (a : G) : source a⁻¹ x = (source a x)⁻¹ := by simp [source,mul_assoc]
    simp only [Equiv.prodCongr_apply,Prod.map,eq,χ_source,inv,weight_inv]
  simp only [move,Finset.sum_const,Finset.card_univ,nsmul_eq_mul,Finset.mul_sum,mul_assoc]

def step (u v : G) : Op G :=
  edge K 0 * edge L 1 * holProj lattice () *
    (if u ∈ K then vertexOp lattice false u else 0) *
    (if v ∈ L then vertexOp lattice true v else 0)

lemma trace_product :
    (Fintype.card K : ℂ) * Fintype.card L * (product K L).trace =
      ∑ u, ∑ v, (step K L u v).trace := by
  unfold product average step
  rw [mul_smul_comm,mul_smul_comm,smul_mul_assoc,trace_smul,trace_smul,
    smul_eq_mul,smul_eq_mul]
  simp only [Finset.mul_sum,Finset.sum_mul,trace_sum]
  field_simp
  exact Finset.sum_comm

lemma vertex_diag (c : Fin 3 → G) (u v : G) :
    (vertexOp (R := ℂ) lattice false u * vertexOp lattice true v : Op G) c c =
      if c 0 * u = u * c 0 ∧ c 1 * v = v * c 1 ∧ v = source u (c 2)
      then 1 else 0 := by
  rw [Matrix.mul_apply]
  simp only [vertex_entry lattice (wellFormed.simple _),ite_mul,one_mul,zero_mul,
    Finset.sum_ite_eq',Finset.mem_univ,ite_true]
  have eq (a t : G) : a = t⁻¹ * a * t ↔ a*t = t*a := by
    rw [mul_assoc,eq_inv_mul_iff_mul_eq,eq_comm]
  have e (x : G) : x = u⁻¹ * x * v ↔ v = source u x := by
    rw [mul_assoc,eq_inv_mul_iff_mul_eq,source,mul_assoc x⁻¹,
      eq_inv_mul_iff_mul_eq,eq_comm]
  simp [funext_iff,Fin.forall_fin_succ,gauge,lattice,eq,e]

omit [Fintype G] [DecidableEq G] in
lemma flat (c : Fin 3 → G) :
    holonomy c (lattice.bdy ()) = 1 ↔ c 1 = source (c 0) (c 2) := by
  simp only [lattice,holonomy,List.map_cons,List.map_nil,List.prod_cons,List.prod_nil,stepVal,
    ite_true,Bool.false_eq_true,ite_false,mul_one]
  rw [← mul_assoc,← mul_assoc,mul_inv_eq_one,mul_inv_eq_iff_eq_mul,
    source,mul_assoc (c 2)⁻¹,eq_inv_mul_iff_mul_eq,eq_comm]

lemma entry (c : Fin 3 → G) (u v : G) :
    step K L u v c c = if c 1 = source (c 0) (c 2) then
      if v = source u (c 2) then weight K (c 0) u * weight L (c 1) v else 0 else 0 := by
  unfold step
  by_cases hu : u ∈ K
  · by_cases hv : v ∈ L
    · rw [ite_eq_left hu,ite_eq_left hv,mul_assoc,edge_eq,edge_eq,holProj,
        diagonal_mul_diagonal,diagonal_mul_diagonal,diagonal_mul,vertex_diag]
      simp only [flat,weight,hu,hv,ite_mul,mul_ite,zero_mul,mul_zero,one_mul,ite_and,
        ite_true]
      split_ifs <;> simp_all
    · simp [hv,weight]
  · simp [hu,weight]

def configurations : (G × G × G) ≃ (Fin 3 → G) where
  toFun x := ![x.1,x.2.2,x.2.1]
  invFun c := (c 0,c 2,c 1)
  left_inv _ := rfl
  right_inv c := by funext i; fin_cases i <;> rfl

lemma trace_step (u v : G) :
    (step K L u v).trace =
      ∑ a, ∑ h : G, if v = source u h then
        weight K a u * weight L (source a h) v else 0 := by
  rw [trace,← Equiv.sum_comp configurations,Fintype.sum_prod_type]
  simp only [Fintype.sum_prod_type,Matrix.diag_apply,entry]
  apply Finset.sum_congr rfl
  intro a _
  apply Finset.sum_congr rfl
  intro h _
  change ∑ b : G, (if b = source a h then
    if v = source u h then weight K a u * weight L b v else 0 else 0) = _
  rw [Finset.sum_ite_eq',ite_eq_left (Finset.mem_univ _)]

theorem dimension :
    dimGround (standard lattice K) (standard lattice L) =
      ∑ i, (boundaryData K).A.multiplicity i * (boundaryData L).A.multiplicity i := by
  apply Nat.cast_injective (R := ℂ)
  rw [dim_trace]
  apply mul_left_cancel₀ (show (Fintype.card K : ℂ) * Fintype.card L ≠ 0 by simp)
  rw [trace_product,mul_comm (Fintype.card K : ℂ),mul_assoc,overlap,Fintype.sum_prod_type,
    Finset.sum_comm (s := (Finset.univ : Finset G)) (f := fun a t => weight K a t * χ L a t),
    Finset.mul_sum]
  simp only [trace_step]
  apply Finset.sum_congr rfl
  intro u _
  rw [Finset.sum_comm,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro a _
  rw [Finset.sum_comm,mul_left_comm,χ_eq,Finset.mul_sum]
  simp only [Finset.sum_ite_eq',Finset.mem_univ,ite_true]

end
end WeylLib.Gauge.Cylinder
