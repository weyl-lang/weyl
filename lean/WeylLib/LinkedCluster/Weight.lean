import Mathlib.Algebra.BigOperators.Group.Finset.Powerset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Module.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Abel
/-!

# The linked-cluster theorem

## i. Overview

A linked-cluster expansion computes a quantity `P` of a large system from its values on
small clusters of sites. Every cluster `c` is given a weight, the part of `P c` that is
not already accounted for by the proper subclusters of `c`, so that `P c` is the sum of
the weights of all subclusters of `c`.

The linked-cluster theorem states that the weight of a cluster vanishes when the cluster
consists of two parts that do not interact and `P` is additive over such parts, as an
extensive quantity is. Only linked clusters then contribute, which is what makes the
expansion a finite calculation at each order.

The statements here are combinatorial. `P` is any function from finite sets of sites to
an additive group: a ground-state energy, the logarithm of a partition function, or a
coefficient of an effective Hamiltonian. The interaction is any relation on the sites.

## ii. Key results

- `weight` : the weight of a cluster.
- `sum_powerset_weight` : `P c` is the sum of the weights of the subclusters of `c`.
- `weight_union_eq_zero` : the weight of a union of two parts over which `P` is additive
  vanishes.
- `IsExtensive`, `IsLinked` : additivity over parts that do not interact, and clusters
  that are not a union of two such parts.
- `eq_sum_weight_of_isExtensive` : an extensive `P` is the sum of the weights of the linked
  subclusters.

## iii. Table of contents

- A. The weight of a cluster
- B. The subcluster expansion
- C. Vanishing of the weight of a union of independent parts
- D. Linked clusters

## iv. References

- C. Domb, Adv. Phys. 9, 149 (1960).
- M. P. Gelfand, R. R. P. Singh and D. A. Huse, J. Stat. Phys. 59, 1093 (1990).
- J. Oitmaa, C. Hamer and W. Zheng, Series Expansion Methods for Strongly Interacting
  Lattice Models, Cambridge University Press (2006).

-/

namespace WeylLib.LinkedCluster

open Finset

variable {ι M : Type*} [DecidableEq ι] [AddCommGroup M]

/-!

## A. The weight of a cluster

-/

/-- The weight of the cluster `c` for the quantity `P`: the alternating sum of `P` over
the subclusters of `c`. -/
def weight (P : Finset ι → M) (c : Finset ι) : M :=
  ∑ s ∈ c.powerset, (-1 : ℤ) ^ (#c + #s) • P s

/-- Adding a site `a` to a cluster gives the weight of the change of the quantity under
adding `a`. -/
lemma weight_insert {a : ι} {c : Finset ι} (ha : a ∉ c) (P : Finset ι → M) :
    weight P (insert a c) = weight (fun s => P (insert a s) - P s) c := by
  simp only [weight]
  rw [sum_powerset_insert ha, ← sum_add_distrib]
  refine sum_congr rfl fun t ht => ?_
  have hat : a ∉ t := fun h => ha (mem_powerset.mp ht h)
  have h1 : (-1 : ℤ) ^ (#c + 1 + #t) = -(-1) ^ (#c + #t) := by ring
  have h2 : (-1 : ℤ) ^ (#c + 1 + (#t + 1)) = (-1) ^ (#c + #t) := by ring
  rw [card_insert_of_notMem ha, card_insert_of_notMem hat, smul_sub, h1, h2, neg_smul]
  abel

/-- The weight of a cluster vanishes when the quantity does not depend on one of its
sites. -/
lemma weight_insert_eq_zero {b : ι} {c : Finset ι} (hb : b ∉ c) {P : Finset ι → M}
    (h : ∀ s ⊆ c, P (insert b s) = P s) : weight P (insert b c) = 0 := by
  rw [weight_insert hb]
  simp only [weight]
  exact sum_eq_zero fun s hs => by rw [h s (mem_powerset.mp hs), sub_self, smul_zero]

/-!

## B. The subcluster expansion

-/

/-- The quantity on a cluster is the sum of the weights of its subclusters. -/
theorem sum_powerset_weight (P : Finset ι → M) (c : Finset ι) :
    ∑ s ∈ c.powerset, weight P s = P c := by
  induction c using Finset.induction_on generalizing P with
  | empty => simp [weight]
  | insert a c ha ih =>
    rw [sum_powerset_insert ha, ih, sum_congr rfl fun s hs =>
      weight_insert (fun h => ha (mem_powerset.mp hs h)) P, ih]
    exact add_sub_cancel _ _

/-!

## C. Vanishing of the weight of a union of independent parts

-/

/-- The weight of a cluster made of two non-empty parts vanishes when the quantity is
additive over the subclusters of the two parts. -/
theorem weight_union_eq_zero {A B : Finset ι} (hAB : Disjoint A B) (hA : A.Nonempty)
    (hB : B.Nonempty) {P : Finset ι → M} (h : ∀ s ⊆ A, ∀ t ⊆ B, P (s ∪ t) = P s + P t) :
    weight P (A ∪ B) = 0 := by
  obtain ⟨a, ha⟩ := hA
  obtain ⟨b, hb⟩ := hB
  have haB : a ∉ B := fun h' => disjoint_left.mp hAB ha h'
  have hbA : b ∉ A := fun h' => disjoint_left.mp hAB h' hb
  have hab : a ≠ b := fun e => haB (e ▸ hb)
  have hc : A ∪ B = insert a (insert b (A.erase a ∪ B.erase b)) := by
    rw [← union_insert, insert_erase hb, ← insert_union, insert_erase ha]
  rw [hc, weight_insert (by simp [hab, haB])]
  refine weight_insert_eq_zero (by simp [hbA]) fun u hu => ?_
  have e4 : u = u ∩ A ∪ u ∩ B := by
    ext x
    have := @hu x
    simp only [mem_union, mem_inter, mem_erase] at this ⊢
    tauto
  have hs : u ∩ A ⊆ A := inter_subset_right
  have ht : u ∩ B ⊆ B := inter_subset_right
  have hsa : insert a (u ∩ A) ⊆ A := insert_subset ha hs
  have htb : insert b (u ∩ B) ⊆ B := insert_subset hb ht
  have p1 : P (insert a (insert b u)) = P (insert a (u ∩ A)) + P (insert b (u ∩ B)) := by
    rw [← h _ hsa _ htb, insert_union, union_insert, ← e4]
  have p2 : P (insert b u) = P (u ∩ A) + P (insert b (u ∩ B)) := by
    rw [← h _ hs _ htb, union_insert, ← e4]
  have p3 : P (insert a u) = P (insert a (u ∩ A)) + P (u ∩ B) := by
    rw [← h _ hsa _ ht, insert_union, ← e4]
  have p4 : P u = P (u ∩ A) + P (u ∩ B) := (congrArg P e4).trans (h _ hs _ ht)
  show P (insert a (insert b u)) - P (insert b u) = P (insert a u) - P u
  rw [p1, p2, p3, p4]
  abel

/-!

## D. Linked clusters

-/

/-- A quantity is extensive for the interaction `adj` when it is additive over two
disjoint clusters with no interaction between them. -/
def IsExtensive (adj : ι → ι → Prop) (P : Finset ι → M) : Prop :=
  ∀ s t : Finset ι, Disjoint s t → (∀ i ∈ s, ∀ j ∈ t, ¬ adj i j) → P (s ∪ t) = P s + P t

/-- A cluster is linked for the interaction `adj` when any two non-empty parts into which
it is divided interact. -/
def IsLinked (adj : ι → ι → Prop) (c : Finset ι) : Prop :=
  ∀ A B : Finset ι, A.Nonempty → B.Nonempty → Disjoint A B → A ∪ B = c →
    ∃ i ∈ A, ∃ j ∈ B, adj i j

/-- The linked-cluster theorem: for an extensive quantity the weight of a cluster that is
not linked vanishes. -/
theorem weight_eq_zero_of_not_isLinked {adj : ι → ι → Prop} {P : Finset ι → M}
    (hP : IsExtensive adj P) {c : Finset ι} (hc : ¬ IsLinked adj c) : weight P c = 0 := by
  unfold IsLinked at hc
  push Not at hc
  obtain ⟨A, B, hA, hB, hAB, rfl, hadj⟩ := hc
  exact weight_union_eq_zero hAB hA hB fun s hs t ht =>
    hP s t (disjoint_of_subset_left hs (disjoint_of_subset_right ht hAB))
      fun i hi j hj => hadj i (hs hi) j (ht hj)

open Classical in
/-- An extensive quantity on a cluster is the sum of the weights of the linked
subclusters. -/
theorem eq_sum_weight_of_isExtensive {adj : ι → ι → Prop} {P : Finset ι → M}
    (hP : IsExtensive adj P) (c : Finset ι) :
    P c = ∑ s ∈ c.powerset with IsLinked adj s, weight P s :=
  (sum_powerset_weight P c).symm.trans (sum_filter_of_ne fun _ _ hs =>
    by_contra fun h => hs (weight_eq_zero_of_not_isLinked hP h)).symm

end WeylLib.LinkedCluster
