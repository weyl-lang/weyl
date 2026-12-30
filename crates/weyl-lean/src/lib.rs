//! The Lean 4 theorem backend.
//!
//! A `theorem` declaration goes through four stages, in this order:
//!
//! 1. [`eval::falsify`] — the Weyl kernel evaluates every claim exactly on the listed
//!    finite instances. A counterexample ends the pipeline: nothing is sent to Lean.
//! 2. [`translate::translate_claim`] — each claim becomes a Lean statement in `WeylLib`,
//!    with a correspondence table for review.
//! 3. [`compare_instances`] — the two-sided check of the translation: on the instances,
//!    Lean's kernel decides the translated statement and must agree with the Weyl kernel
//!    case by case.
//! 4. [`prove::search`] — tactics are proposed inside the sandbox, and only
//!    [`prove::Sandbox::check`] turns them into a proof: a fresh Lean process, the whole
//!    file, the axioms audited.
//!
//! A proposer's output never becomes a conclusion; only a proof Lean's kernel accepted
//! does. Finite instances and general statements stay apart: stage 1 never promotes
//! "true on these groups" to "true".

pub mod anomaly;
pub mod completeness;
pub mod derivation;
pub mod diagram;
pub mod eval;
pub mod fusion;
mod fusion_diagram;
pub mod fusion_trace;
pub mod ir;
pub mod lean;
pub mod library;
pub mod modular;
mod mpo;
pub mod prove;
pub mod realize;
pub mod ribbon;
pub mod stabilizer;
pub mod string_diagram;
pub mod sw;
pub mod tensor;
pub mod translate;

use ir::{ProofSource, Theorem};
use lean::LeanProject;
use prove::{Outcome, ProofBudget, ProofReport, Sandbox, TacticPolicy};

/// The Lean side of one instance comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstanceComparison {
    pub group: String,
    pub claim: String,
    /// How many cases the Weyl kernel found true and false.
    pub holds: usize,
    pub fails: usize,
    /// `None` when Lean's kernel agreed on every case.
    pub disagreement: Option<String>,
}

/// Stage 3: on every `falsify` instance, have Lean decide the translated claim and
/// compare with the Weyl kernel. `groups` limits the instances (all when `None`).
pub fn compare_instances(
    project: &LeanProject,
    theorem: &Theorem,
    groups: Option<&[&str]>,
) -> Result<Vec<InstanceComparison>, String> {
    let mut out = Vec::new();
    let mut jobs = Vec::new();
    for name in &theorem.falsify {
        if groups.is_some_and(|g| !g.contains(&name.as_str())) {
            continue;
        }
        let group = library::instance(name)
            .ok_or_else(|| format!("`{name}` is not a known finite group"))?;
        for claim in &theorem.claims {
            let cases = eval::evaluate_claim(theorem, claim, &group)?;
            let (mut source, names) = translate::instance_source(theorem, claim, &group, &cases)?;
            for n in &names {
                source.push_str(&format!("#print axioms {n}\n"));
            }
            jobs.push((source, names));
            out.push(InstanceComparison {
                group: name.clone(),
                claim: claim.name.clone(),
                holds: cases.iter().filter(|c| c.holds).count(),
                fails: cases.iter().filter(|c| !c.holds).count(),
                disagreement: None,
            });
        }
    }
    for ((comparison, (_, names)), output) in out
        .iter_mut()
        .zip(&jobs)
        .zip(prove::verify_batch(project, &jobs)?)
    {
        comparison.disagreement = lean::audit_error(&output, names, &[]);
    }
    Ok(out)
}

/// The status of one claim after the pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClaimStatus {
    /// Proved, with the axioms the proof rests on.
    Proved(ProofReport),
    /// Not proved: the remaining goals are in the report's outcome.
    Unproved(ProofReport),
    /// Assumed by citation; recorded as an unproved hypothesis.
    Assumed { cite: String },
}

/// The outcome of the whole pipeline for a theorem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TheoremStatus {
    /// `falsify` found a counterexample; nothing was sent to Lean.
    Refuted(eval::Counterexample),
    /// Lean and the Weyl kernel disagree on an instance: the translation is wrong.
    TranslationMismatch(InstanceComparison),
    /// Each claim with its status, in order.
    Checked(Vec<(String, ClaimStatus)>),
}

impl TheoremStatus {
    /// Whether every claim was proved by Lean's kernel.
    pub fn is_proved(&self) -> bool {
        matches!(self, Self::Checked(claims) if claims.iter().all(|(_, s)| matches!(s, ClaimStatus::Proved(_))))
    }
}

/// Run the pipeline. `policy_for` supplies a proposer for each claim; `compare_on` limits
/// the instances used for the translation check (all of the `falsify` list when `None`).
pub fn check_theorem(
    project: &LeanProject,
    theorem: &Theorem,
    budget: ProofBudget,
    compare_on: Option<&[&str]>,
    policy_for: &mut dyn FnMut(&str) -> Box<dyn TacticPolicy>,
) -> Result<TheoremStatus, String> {
    theorem.validate()?;
    if let Some(counterexample) = eval::falsify(theorem)?.counterexample {
        return Ok(TheoremStatus::Refuted(counterexample));
    }
    if let Some(reason) = project.unavailable() {
        return Err(format!("Lean is not available: {reason}"));
    }
    for comparison in compare_instances(project, theorem, compare_on)? {
        if comparison.disagreement.is_some() {
            return Ok(TheoremStatus::TranslationMismatch(comparison));
        }
    }
    let mut claims = Vec::new();
    for claim in &theorem.claims {
        let status = match &theorem.proof {
            ProofSource::Axiom { cite } => ClaimStatus::Assumed { cite: cite.clone() },
            ProofSource::LeanFile { path } => {
                let source = std::fs::read_to_string(path)
                    .map_err(|e| format!("failed to read external Lean proof `{path}`: {e}"))?;
                let translation = translate::translate_claim(theorem, claim)?;
                let mut sandbox =
                    Sandbox::new(project, &theorem.name, translation.statement, budget);
                let outcome = match sandbox.apply_tactic(&source)? {
                    prove::GoalState::Error(reason) => Outcome::Rejected {
                        reason: format!("{path}: {reason}"),
                    },
                    prove::GoalState::Open(goals) => Outcome::Open { goals },
                    prove::GoalState::Closed => sandbox.check()?,
                };
                let report = prove::ProofReport {
                    policy: format!("lean-file:{path}"),
                    outcome: outcome.clone(),
                    tactics: vec![source],
                    log: sandbox.log().clone(),
                };
                if matches!(outcome, Outcome::Proved { .. }) {
                    ClaimStatus::Proved(report)
                } else {
                    ClaimStatus::Unproved(report)
                }
            }
            ProofSource::Auto { minutes } => {
                let translation = translate::translate_claim(theorem, claim)?;
                let budget = ProofBudget {
                    max_seconds: budget.max_seconds.min(u64::from(*minutes) * 60),
                    ..budget
                };
                let mut sandbox =
                    Sandbox::new(project, &theorem.name, translation.statement, budget);
                let mut policy = policy_for(&claim.name);
                let report = prove::search(&mut sandbox, policy.as_mut())?;
                if matches!(report.outcome, Outcome::Proved { .. }) {
                    ClaimStatus::Proved(report)
                } else {
                    ClaimStatus::Unproved(report)
                }
            }
        };
        claims.push((claim.name.clone(), status));
    }
    Ok(TheoremStatus::Checked(claims))
}

pub fn prove_sir_rewrite(
    before: &weyl_egraph::SirModel,
    after: &weyl_egraph::SirModel,
) -> Result<weyl_egraph::EquivalenceProof, weyl_egraph::RewriteRejection> {
    use weyl_egraph::{EquivalenceProof, RewriteRejection, proof};
    let goals = proof::lean_obligations(before, after)?;
    verify_products_and_sums(goals).map_err(RewriteRejection::LeanProof)?;
    let mut certificate = EquivalenceProof::proposal(before, after, proof::RULE_LEAN);
    certificate.verified = true;
    Ok(certificate)
}

fn verify_products_and_sums(goals: weyl_egraph::proof::LeanObligations) -> Result<(), String> {
    let mut source = String::from(
        r#"import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Algebra.GroupWithZero.Action.Units
import Mathlib.Tactic.NormNum
import WeylLib.SchriefferWolff.PauliString
open WeylLib.SchriefferWolff

def weylAxis : Nat → Nat × Nat × Nat
  | 1 => (1, 0, 0)
  | 2 => (1, 1, 1)
  | 3 => (0, 1, 0)
  | _ => (0, 0, 0)

def weylMul (a : Nat × Nat × Nat) (axis : Nat) : Nat × Nat × Nat :=
  let (x,z,k) := a
  let (u,v,l) := weylAxis axis
  ((x + u) % 2, (z + v) % 2, (k + l + 2*z*u) % 4)

def weylHad (a : Nat × Nat × Nat) : Nat × Nat × Nat :=
  let (x,z,k) := a
  (z, x, (k + 2*x*z) % 4)

variable {K : Type} [Field K]

private theorem pow_mod4 (i : K) (hi : i^2 = -1) (m : Nat) : i ^ (m % 4) = i ^ m := by
  have four : i^4 = 1 := by rw [show 4 = 2*2 by rfl, pow_mul, hi]; ring
  conv => rhs; rw [← Nat.mod_add_div m 4, pow_add, pow_mul, four, one_pow, mul_one]

noncomputable def singlePauli (i : K) (a : Nat × Nat × Nat) :=
  i ^ a.2.2 • pauliString K (ι := Fin 1) (fun _ => a.1, fun _ => a.2.1)

noncomputable def hadamard1 (K : Type) [Field K] :
    Matrix (Fin 1 → ZMod 2) (Fin 1 → ZMod 2) K :=
  pauliString K (ι := Fin 1) (fun _ => 1, fun _ => 0) +
  pauliString K (ι := Fin 1) (fun _ => 0, fun _ => 1)

theorem weylMul_sound (i : K) (hi : i^2 = -1) (a : Nat × Nat × Nat) (b : Nat) :
    singlePauli i (weylMul a b) = singlePauli i a * singlePauli i (weylAxis b) := by
  rcases a with ⟨x,z,k⟩
  unfold weylMul
  generalize weylAxis b = v
  rcases v with ⟨u,w,l⟩
  simp only [singlePauli, smul_mul_smul_comm, pauliString_mul, smul_smul, dotProduct,
    Fin.sum_univ_one, pow_mod4 i hi, ZMod.natCast_mod, Nat.cast_add, ← Nat.cast_mul, bitSign_natCast]
  rw [pow_add, pow_add, Nat.mul_assoc, pow_mul, hi]
  rfl

theorem weylFold_sound (i : K) (hi : i^2 = -1) (w : List Nat) (a : Nat × Nat × Nat) :
    singlePauli i (w.foldl weylMul a) =
      singlePauli i a * (w.map fun b => singlePauli i (weylAxis b)).prod := by
  induction w generalizing a with
  | nil => simp
  | cons b w ih => simp only [List.foldl_cons, ih, weylMul_sound i hi, List.map_cons, List.prod_cons, mul_assoc]

private theorem hadamard1_pauli (x z : ZMod 2) :
    hadamard1 K * pauliString K (ι := Fin 1) (fun _ => x, fun _ => z) * hadamard1 K =
      (2 : K) • (bitSign K (x * z) • pauliString K (ι := Fin 1) (fun _ => z, fun _ => x)) := by
  have pmul (u v u' v' : ZMod 2) :
      pauliString K (ι := Fin 1) (fun _ => u, fun _ => v) *
      pauliString K (ι := Fin 1) (fun _ => u', fun _ => v') =
        bitSign K (v * u') • pauliString K (ι := Fin 1) (fun _ => u + u', fun _ => v + v') := by
    rw [pauliString_mul]; simp only [dotProduct, Fin.sum_univ_one]; rfl
  have h11 : (1 : ZMod 2) + 1 = 0 := by decide
  have h1ne : (1 : ZMod 2) ≠ 0 := by decide
  rw [two_smul]
  rcases zmod_two_eq_zero_or_one x with rfl | rfl <;>
  rcases zmod_two_eq_zero_or_one z with rfl | rfl <;>
  · simp only [hadamard1, add_mul, mul_add, pmul, smul_mul_assoc, smul_smul,
      zero_add, add_zero, h11, mul_zero, zero_mul, mul_one, one_mul,
      bitSign_zero, bitSign_of_ne_zero h1ne, one_smul, neg_one_smul,
      mul_neg, neg_mul, neg_neg]
    abel

theorem hadamard1_sq : hadamard1 K * hadamard1 K = (2 : K) • 1 := by
  have h := hadamard1_pauli (K := K) 0 0
  have h0 : pauliString K (ι := Fin 1) (fun _ => (0 : ZMod 2), fun _ => (0 : ZMod 2)) = 1 := pauliString_zero
  simpa only [h0, mul_one, mul_zero, bitSign_zero, one_smul] using h

theorem weylHadamard_sound (i : K) (hi : i^2 = -1) (h2 : (2 : K) ≠ 0) (a : Nat × Nat × Nat) :
    (2 : K)⁻¹ • (hadamard1 K * singlePauli i a * hadamard1 K) = singlePauli i (weylHad a) := by
  have h : hadamard1 K * singlePauli i a * hadamard1 K = (2 : K) • singlePauli i (weylHad a) := by
    rcases a with ⟨x, z, k⟩
    simp only [singlePauli, weylHad, mul_smul_comm, smul_mul_assoc, hadamard1_pauli,
      pow_mod4 i hi, pow_add, Nat.mul_assoc, pow_mul, hi, ← Nat.cast_mul, bitSign_natCast, smul_smul]
    congr 1
    ring
  rw [h, inv_smul_smul₀ h2]

noncomputable def sitePauli (i : K) (n : Nat) (j : Fin n) (a : Nat × Nat × Nat) :
    Matrix (Fin n → ZMod 2) (Fin n → ZMod 2) K :=
  i ^ a.2.2 • pauliString K (ι := Fin n)
    (Pi.single j (a.1 : ZMod 2), Pi.single j (a.2.1 : ZMod 2))

noncomputable def siteHad (K : Type) [Field K] (n : Nat) (j : Fin n) :
    Matrix (Fin n → ZMod 2) (Fin n → ZMod 2) K :=
  pauliString K (ι := Fin n) (Pi.single j 1, Pi.single j 0) +
  pauliString K (ι := Fin n) (Pi.single j 0, Pi.single j 1)

noncomputable def allHad (K : Type) [Field K] (n : Nat) :
    Matrix (Fin n → ZMod 2) (Fin n → ZMod 2) K :=
  ((List.finRange n).map (siteHad K n)).prod

private theorem dot_single_self {n : Nat} (j : Fin n) (a b : ZMod 2) :
    (Pi.single j a : Fin n → ZMod 2) ⬝ᵥ Pi.single j b = a * b := by
  rw [dotProduct, Finset.sum_eq_single j]
  · simp [Pi.single_eq_same]
  · intro m _ hm; simp [Pi.single_eq_of_ne hm]
  · intro h; exact absurd (Finset.mem_univ j) h

private theorem dot_single_ne {n : Nat} {j k : Fin n} (h : j ≠ k) (a b : ZMod 2) :
    (Pi.single j a : Fin n → ZMod 2) ⬝ᵥ Pi.single k b = 0 := by
  rw [dotProduct]
  refine Finset.sum_eq_zero fun m _ => ?_
  by_cases h1 : m = j
  · subst h1; simp [Pi.single_eq_of_ne h]
  · simp [Pi.single_eq_of_ne h1]

private theorem sitePauli_pauli_mul {n : Nat} (j : Fin n) (u v u' v' : ZMod 2) :
    pauliString K (ι := Fin n) (Pi.single j u, Pi.single j v) *
    pauliString K (ι := Fin n) (Pi.single j u', Pi.single j v') =
      bitSign K (v * u') •
        pauliString K (ι := Fin n) (Pi.single j (u + u'), Pi.single j (v + v')) := by
  rw [pauliString_mul, dot_single_self]
  apply congrArg (fun p => bitSign K (v * u') • pauliString K (ι := Fin n) p)
  exact Prod.ext (Pi.single_add j u u').symm (Pi.single_add j v v').symm

theorem siteMul_sound (i : K) (hi : i^2 = -1) (n : Nat) (j : Fin n)
    (a : Nat × Nat × Nat) (b : Nat) :
    sitePauli i n j (weylMul a b) = sitePauli i n j a * sitePauli i n j (weylAxis b) := by
  rcases a with ⟨x, z, k⟩
  unfold weylMul
  generalize weylAxis b = v
  rcases v with ⟨u, w, l⟩
  simp only [sitePauli, smul_mul_smul_comm, sitePauli_pauli_mul, smul_smul,
    pow_mod4 i hi, ZMod.natCast_mod, Nat.cast_add, ← Nat.cast_mul, bitSign_natCast]
  rw [pow_add, pow_add, Nat.mul_assoc, pow_mul, hi]
  rfl

theorem siteFold_sound (i : K) (hi : i^2 = -1) (n : Nat) (j : Fin n)
    (w : List Nat) (a : Nat × Nat × Nat) :
    sitePauli i n j (w.foldl weylMul a) =
      sitePauli i n j a * (w.map fun b => sitePauli i n j (weylAxis b)).prod := by
  induction w generalizing a with
  | nil => simp
  | cons b w ih =>
    simp only [List.foldl_cons, ih, siteMul_sound i hi, List.map_cons, List.prod_cons, mul_assoc]

private theorem siteFold_zero (i : K) (hi : i^2 = -1) (n : Nat) (j : Fin n) (w : List Nat) :
    (w.map fun b => sitePauli i n j (weylAxis b)).prod =
      sitePauli i n j (w.foldl weylMul (0, 0, 0)) := by
  have h0 : sitePauli i n j (0, 0, 0) = 1 := by
    simp only [sitePauli, pow_zero, one_smul, Nat.cast_zero, Pi.single_zero]
    exact pauliString_zero
  simpa only [h0, one_mul] using (siteFold_sound i hi n j w (0, 0, 0)).symm

private theorem siteHad_pauli {n : Nat} (j : Fin n) (x z : ZMod 2) :
    siteHad K n j * pauliString K (ι := Fin n) (Pi.single j x, Pi.single j z) * siteHad K n j =
      (2 : K) • (bitSign K (x * z) • pauliString K (ι := Fin n) (Pi.single j z, Pi.single j x)) := by
  have h11 : (1 : ZMod 2) + 1 = 0 := by decide
  have h1ne : (1 : ZMod 2) ≠ 0 := by decide
  rw [two_smul]
  rcases zmod_two_eq_zero_or_one x with rfl | rfl <;>
  rcases zmod_two_eq_zero_or_one z with rfl | rfl <;>
  · simp only [siteHad, add_mul, mul_add, sitePauli_pauli_mul, smul_mul_assoc, smul_smul,
      zero_add, add_zero, h11, mul_zero, zero_mul, mul_one, one_mul,
      bitSign_zero, bitSign_of_ne_zero h1ne, one_smul, neg_one_smul,
      mul_neg, neg_mul, neg_neg]
    abel

theorem siteHad_sound (i : K) (hi : i^2 = -1) (n : Nat) (j : Fin n) (a : Nat × Nat × Nat) :
    siteHad K n j * sitePauli i n j a * siteHad K n j =
      (2 : K) • sitePauli i n j (weylHad a) := by
  rcases a with ⟨x, z, k⟩
  simp only [sitePauli, weylHad, mul_smul_comm, smul_mul_assoc, siteHad_pauli,
    pow_mod4 i hi, pow_add, Nat.mul_assoc, pow_mul, hi, ← Nat.cast_mul, bitSign_natCast, smul_smul]
  congr 1
  ring

private theorem pauli_comm_ne {n : Nat} {j k : Fin n} (h : j ≠ k) (u v u' v' : ZMod 2) :
    Commute (pauliString K (ι := Fin n) (Pi.single j u, Pi.single j v))
            (pauliString K (ι := Fin n) (Pi.single k u', Pi.single k v')) := by
  rw [Commute, SemiconjBy, pauliString_mul_comm]
  have hsymp : symplectic (Pi.single j u, Pi.single j v) (Pi.single k u', Pi.single k v') = 0 := by
    simp only [symplectic, dot_single_ne h, dot_single_ne h.symm, add_zero]
  rw [hsymp, bitSign_zero, one_smul]

private theorem siteHad_comm_pauli {i : K} {n : Nat} {j k : Fin n} (h : j ≠ k)
    (a : Nat × Nat × Nat) :
    Commute (siteHad K n j) (sitePauli i n k a) :=
  ((pauli_comm_ne h 1 0 a.1 a.2.1).add_left (pauli_comm_ne h 0 1 a.1 a.2.1)).smul_right _

private theorem siteHad_comm_siteHad {n : Nat} {j k : Fin n} (h : j ≠ k) :
    Commute (siteHad K n j) (siteHad K n k) :=
  ((pauli_comm_ne h 1 0 1 0).add_left (pauli_comm_ne h 0 1 1 0)).add_right
    ((pauli_comm_ne h 1 0 0 1).add_left (pauli_comm_ne h 0 1 0 1))

private theorem conj_prod_list {n : Nat} (js : List (Fin n)) (hnd : js.Nodup)
    (f : Fin n → Matrix (Fin n → ZMod 2) (Fin n → ZMod 2) K)
    (hf : ∀ j k, j ≠ k → Commute (siteHad K n j) (f k)) :
    (js.map (siteHad K n)).prod * (js.map f).prod * (js.map (siteHad K n)).prod =
      (js.map fun j => siteHad K n j * f j * siteHad K n j).prod := by
  induction js with
  | nil => simp
  | cons j rest ih =>
    rw [List.nodup_cons] at hnd
    simp only [List.map_cons, List.prod_cons]
    have hH_rest : Commute (siteHad K n j) (rest.map (siteHad K n)).prod := by
      apply Commute.list_prod_right
      intro m hm
      rcases List.mem_map.mp hm with ⟨k, hk, rfl⟩
      exact siteHad_comm_siteHad (fun h => hnd.1 (h ▸ hk))
    have hH_frest : Commute (siteHad K n j) (rest.map f).prod := by
      apply Commute.list_prod_right
      intro m hm
      rcases List.mem_map.mp hm with ⟨k, hk, rfl⟩
      exact hf j k (fun h => hnd.1 (h ▸ hk))
    have hf_Hrest : Commute (f j) (rest.map (siteHad K n)).prod := by
      apply Commute.list_prod_right
      intro m hm
      rcases List.mem_map.mp hm with ⟨k, hk, rfl⟩
      exact (hf k j (fun h => hnd.1 (h.symm ▸ hk))).symm
    calc
      siteHad K n j * (rest.map (siteHad K n)).prod * (f j * (rest.map f).prod) *
          (siteHad K n j * (rest.map (siteHad K n)).prod)
        = siteHad K n j * ((rest.map (siteHad K n)).prod * f j) * (rest.map f).prod *
            siteHad K n j * (rest.map (siteHad K n)).prod := by simp only [mul_assoc]
      _ = siteHad K n j * (f j * (rest.map (siteHad K n)).prod) * (rest.map f).prod *
            siteHad K n j * (rest.map (siteHad K n)).prod := by rw [hf_Hrest.symm.eq]
      _ = siteHad K n j * f j * (rest.map (siteHad K n)).prod *
            ((rest.map f).prod * siteHad K n j) * (rest.map (siteHad K n)).prod := by
            simp only [mul_assoc]
      _ = siteHad K n j * f j * (rest.map (siteHad K n)).prod *
            (siteHad K n j * (rest.map f).prod) * (rest.map (siteHad K n)).prod := by
            rw [hH_frest.symm.eq]
      _ = siteHad K n j * f j * ((rest.map (siteHad K n)).prod * siteHad K n j) *
            (rest.map f).prod * (rest.map (siteHad K n)).prod := by simp only [mul_assoc]
      _ = siteHad K n j * f j * (siteHad K n j * (rest.map (siteHad K n)).prod) *
            (rest.map f).prod * (rest.map (siteHad K n)).prod := by rw [hH_rest.symm.eq]
      _ = (siteHad K n j * f j * siteHad K n j) *
            ((rest.map (siteHad K n)).prod * (rest.map f).prod *
              (rest.map (siteHad K n)).prod) := by simp only [mul_assoc]
      _ = (siteHad K n j * f j * siteHad K n j) *
            (rest.map fun k => siteHad K n k * f k * siteHad K n k).prod := by rw [ih hnd.2]

private theorem list_prod_smul {α : Type*} {n : Nat} (l : List α) (c : K)
    (f : α → Matrix (Fin n → ZMod 2) (Fin n → ZMod 2) K) :
    (l.map fun x => c • f x).prod = c ^ l.length • (l.map f).prod := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.prod_cons, List.length_cons, ih, smul_mul_smul_comm, pow_succ']

private theorem prod_sitePauli_list (i : K) {n : Nat}
    (js : List (Fin n)) (hnd : js.Nodup) (g : Fin n → Nat × Nat × Nat) :
    (js.map fun j => sitePauli i n j (g j)).prod =
      i ^ (js.map fun j => (g j).2.2).sum •
        pauliString K (ι := Fin n)
          (fun j => if j ∈ js then ((g j).1 : ZMod 2) else 0,
           fun j => if j ∈ js then ((g j).2.1 : ZMod 2) else 0) := by
  induction js with
  | nil =>
    simp only [List.map_nil, List.prod_nil, List.sum_nil, pow_zero, one_smul,
      List.not_mem_nil, ↓reduceIte]
    exact pauliString_zero.symm
  | cons j rest ih =>
    rw [List.nodup_cons] at hnd
    simp only [List.map_cons, List.prod_cons, List.sum_cons, ih hnd.2]
    unfold sitePauli
    rw [smul_mul_smul_comm, pauliString_mul, smul_smul]
    have hdot : (Pi.single j ((g j).2.1 : ZMod 2) : Fin n → ZMod 2) ⬝ᵥ
        (fun k => if k ∈ rest then ((g k).1 : ZMod 2) else 0) = 0 := by
      rw [dotProduct]
      refine Finset.sum_eq_zero fun k _ => ?_
      by_cases hk : k = j
      · subst hk; simp [hnd.1]
      · simp [Pi.single_eq_of_ne hk]
    rw [hdot, bitSign_zero, mul_one, ← pow_add]
    apply congrArg (fun p => i ^ ((g j).2.2 + (rest.map fun k => (g k).2.2).sum) •
      pauliString K (ι := Fin n) p)
    refine Prod.ext (funext fun k => ?_) (funext fun k => ?_)
    · simp only [Pi.add_apply, List.mem_cons]
      by_cases hk : k = j
      · subst hk; simp [Pi.single_eq_same, hnd.1]
      · simp [Pi.single_eq_of_ne hk, hk]
    · simp only [Pi.add_apply, List.mem_cons]
      by_cases hk : k = j
      · subst hk; simp [Pi.single_eq_same, hnd.1]
      · simp [Pi.single_eq_of_ne hk, hk]

private theorem list_map_finRange {α β : Type*} (l : List α) (f : α → β) :
    (List.finRange l.length).map (fun j : Fin l.length => f l[j.val]) = l.map f := by
  apply List.ext_getElem <;> simp

noncomputable def weylMatrix (i : K) (n : Nat) (p : List (Nat × Nat) × Nat) :=
  i ^ p.2 • pauliString K (ι := Fin n) (fun j => p.1[j.val]!.1, fun j => p.1[j.val]!.2)

def weylSiteStep (hadamard : Bool) (w : List Nat) : Nat × Nat × Nat :=
  let a := w.foldl weylMul (0, 0, 0)
  match hadamard with
  | true => weylHad a
  | false => a

def weylProduct (hadamard : Bool) (sites : List (List Nat)) : List (Nat × Nat) × Nat :=
  let words := sites.map (weylSiteStep hadamard)
  (words.map (fun w => (w.1, w.2.1)), (words.map (fun w => w.2.2)).sum % 4)

def weylExpected (axes : List Nat) (phase : Nat) : List (Nat × Nat) × Nat :=
  let words := axes.map weylAxis
  (words.map (fun w => (w.1, w.2.1)), ((words.map (fun w => w.2.2)).sum + phase) % 4)

noncomputable def weylRaw (i : K) (n : Nat) (sites : List (List Nat)) :
    Matrix (Fin n → ZMod 2) (Fin n → ZMod 2) K :=
  ((List.finRange n).map fun j =>
    ((sites[j.val]?.getD []).map fun b => sitePauli i n j (weylAxis b)).prod).prod

noncomputable def weylApply (i : K) (n : Nat) : Bool → List (List Nat) →
    Matrix (Fin n → ZMod 2) (Fin n → ZMod 2) K
  | true, sites => allHad K n * weylRaw i n sites * allHad K n
  | false, sites => weylRaw i n sites

noncomputable def weylScale (K : Type) [Field K] (n : Nat) : Bool → K
  | true => (2 : K) ^ n
  | false => 1

theorem allHad_sq (n : Nat) : allHad K n * allHad K n = (2 : K) ^ n • 1 := by
  have h1 : ((List.finRange n).map fun _ => (1 : Matrix (Fin n → ZMod 2) (Fin n → ZMod 2) K)).prod = 1 :=
    List.prod_eq_one (by simp)
  have h := conj_prod_list (K := K) (List.finRange n) (List.nodup_finRange n)
    (fun _ => 1) (fun _ _ _ => Commute.one_right _)
  rw [h1, mul_one] at h
  unfold allHad
  rw [h]
  have hstep :
      ((List.finRange n).map fun j => siteHad K n j * 1 * siteHad K n j) =
      ((List.finRange n).map fun _ => (2 : K) • (1 : Matrix (Fin n → ZMod 2) (Fin n → ZMod 2) K)) := by
    refine List.map_congr_left fun j _ => ?_
    have hp := siteHad_pauli (K := K) j 0 0
    have h0 : pauliString K (ι := Fin n) (Pi.single j (0 : ZMod 2), Pi.single j (0 : ZMod 2)) = 1 := by
      simp only [Pi.single_zero]; exact pauliString_zero
    simpa only [h0, mul_one, mul_zero, bitSign_zero, one_smul] using hp
  rw [hstep, list_prod_smul, List.length_finRange, h1]

theorem weylProduct_sound (i : K) (hi : i^2 = -1) (h2 : (2 : K) ≠ 0) (hadamard : Bool)
    (sites : List (List Nat)) :
    (weylScale K sites.length hadamard)⁻¹ • weylApply i sites.length hadamard sites =
      weylMatrix i sites.length (weylProduct hadamard sites) := by
  have hscaled : weylApply i sites.length hadamard sites =
      weylScale K sites.length hadamard • weylMatrix i sites.length (weylProduct hadamard sites) := by
    have hraw : weylRaw i sites.length sites =
        ((List.finRange sites.length).map fun j =>
          sitePauli i sites.length j (sites[j.val].foldl weylMul (0, 0, 0))).prod := by
      unfold weylRaw
      congr 1
      refine List.map_congr_left fun j _ => ?_
      rw [List.getElem?_eq_getElem j.isLt, Option.getD_some, siteFold_zero i hi]
    have hstep : weylApply i sites.length hadamard sites =
        weylScale K sites.length hadamard •
          ((List.finRange sites.length).map fun j =>
            sitePauli i sites.length j (weylSiteStep hadamard sites[j.val])).prod := by
      cases hadamard with
      | false =>
        simp only [weylApply, weylScale, weylSiteStep, one_smul]
        exact hraw
      | true =>
        simp only [weylApply, weylScale, weylSiteStep, allHad, hraw]
        rw [conj_prod_list (List.finRange sites.length) (List.nodup_finRange sites.length) _
          (fun j k hjk => siteHad_comm_pauli hjk _)]
        have hmap :
            ((List.finRange sites.length).map fun j =>
              siteHad K sites.length j *
                sitePauli i sites.length j (sites[j.val].foldl weylMul (0, 0, 0)) *
                siteHad K sites.length j) =
            ((List.finRange sites.length).map fun j =>
              (2 : K) • sitePauli i sites.length j
                (weylHad (sites[j.val].foldl weylMul (0, 0, 0)))) := by
          refine List.map_congr_left fun j _ => siteHad_sound i hi _ _ _
        rw [hmap, list_prod_smul, List.length_finRange]
    rw [hstep, prod_sitePauli_list i (List.finRange sites.length) (List.nodup_finRange sites.length)]
    congr 1
    simp only [weylMatrix, weylProduct, List.mem_finRange, ↓reduceIte, pow_mod4 i hi]
    have hsum :
        ((List.finRange sites.length).map fun j => (weylSiteStep hadamard sites[j.val]).2.2).sum =
        ((sites.map (weylSiteStep hadamard)).map fun w => w.2.2).sum := by
      rw [List.map_map]
      exact congrArg List.sum (list_map_finRange sites (fun w => (weylSiteStep hadamard w).2.2))
    rw [hsum]
    apply congrArg (fun p => i ^ ((sites.map (weylSiteStep hadamard)).map fun w => w.2.2).sum •
      pauliString K (ι := Fin sites.length) p)
    refine Prod.ext (funext fun j => ?_) (funext fun j => ?_)
    · have hj : j.val < ((sites.map (weylSiteStep hadamard)).map fun w => (w.1, w.2.1)).length := by
        simp [j.isLt]
      rw [getElem!_pos _ _ hj, List.getElem_map, List.getElem_map]
    · have hj : j.val < ((sites.map (weylSiteStep hadamard)).map fun w => (w.1, w.2.1)).length := by
        simp [j.isLt]
      rw [getElem!_pos _ _ hj, List.getElem_map, List.getElem_map]
  have hscale_ne : weylScale K sites.length hadamard ≠ 0 := by
    cases hadamard with
    | false => exact one_ne_zero
    | true => exact pow_ne_zero sites.length h2
  rw [hscaled, inv_smul_smul₀ hscale_ne]

"#,
    );
    let mut names = Vec::new();
    if !goals.products.is_empty() {
        for theorem in ["weylFold_sound", "weylHadamard_sound", "weylProduct_sound"] {
            source.push_str(&format!("#print axioms {theorem}\n"));
            names.push(theorem.into());
        }
    }
    for (i, p) in goals.products.iter().enumerate() {
        let name = format!("weyl_product_{i}");
        source.push_str(&format!(
            "theorem {name} : weylProduct {} {:?} = weylExpected {:?} {} := by decide\n#print axioms {name}\n",
            p.hadamard, p.sites, p.axes, p.phase
        ));
        let n = p.sites.len();
        if p.hadamard {
            source.push_str(&format!(
                "theorem {name}_matrix (i : K) (hi : i^2 = -1) (h2 : (2 : K) ≠ 0) : ((2 : K) ^ {n})⁻¹ • (allHad K {n} * weylRaw i {n} {:?} * allHad K {n}) = weylMatrix i {n} (weylExpected {:?} {}) := by\n  rw [← {name}]\n  exact weylProduct_sound i hi h2 true {:?}\n#print axioms {name}_matrix\n",
                p.sites, p.axes, p.phase, p.sites
            ));
        } else {
            source.push_str(&format!(
                "theorem {name}_matrix (i : K) (hi : i^2 = -1) (h2 : (2 : K) ≠ 0) : weylRaw i {n} {:?} = weylMatrix i {n} (weylExpected {:?} {}) := by\n  rw [← {name}]\n  simpa only [weylApply, weylScale, inv_one, one_smul] using weylProduct_sound i hi h2 false {:?}\n#print axioms {name}_matrix\n",
                p.sites, p.axes, p.phase, p.sites
            ));
        }
        names.push(format!("{name}_matrix"));
        names.push(name);
    }
    for (i, row) in goals.sums.iter().enumerate() {
        let name = format!("weyl_coefficient_{i}");
        let expression = row
            .iter()
            .map(|q| format!("(({} : ℚ) / {})", q.numer(), q.denom()))
            .collect::<Vec<_>>()
            .join(" + ");
        source.push_str(&format!(
            "theorem {name} : {expression} = 0 := by norm_num\n#print axioms {name}\n"
        ));
        names.push(name);
    }
    if names.is_empty() {
        return Err("empty Pauli certificate".into());
    }
    lean::LeanProject::discover().certify(&source, &names)
}
