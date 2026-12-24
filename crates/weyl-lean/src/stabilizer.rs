//! Stabilizer selection rules as instances of the Lean theorem
//! `WeylLib.SchriefferWolff.exists_hasEnergyTransfer_hermitianPauli`.
//!
//! For $H_0 = -\sum_t w_t G_t$ with commuting signed Pauli words $G_t$ and a Pauli word
//! $P$, the bits computed here are the hypotheses of that theorem: the symplectic vectors
//! of the $G_t$ and of $P$, the signs, the weights, and the set of terms that anticommute
//! with $P$. Lean's kernel decides the statements about bits; the theorem then gives the
//! decomposition of $P$ into parts of definite energy transfer.

use std::collections::BTreeSet;
use std::fmt::Write;

use weyl_canonical::{PauliWord, Phase, SymplecticVec};
use weyl_group::stabilizer::HamiltonianTerm;

use crate::lean::{LeanProject, audited};

/// The bits of one signed Pauli word $(-1)^{\sigma} \bigotimes_q \sigma_q^{(x_q, z_q)}$.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedBits {
    pub x: Vec<bool>,
    pub z: Vec<bool>,
    pub negative: bool,
    pub weight: u64,
}

/// The data of one instance of the selection rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectionRuleInstance {
    pub n_qubits: usize,
    pub stabilizers: Vec<SignedBits>,
    pub perturbation_x: Vec<bool>,
    pub perturbation_z: Vec<bool>,
    /// The terms that anticommute with the perturbation, in increasing order.
    pub anticommuting: Vec<usize>,
    /// The sum of the weights of the anticommuting terms.
    pub anticommuting_weight: u64,
    /// The weights as functions of parameters, when the instance is stated for every value
    /// of them: term `t` has weight `constant + Σ_i linear[i] · n_i`.
    pub affine_weights: Option<Vec<(i64, Vec<i64>)>>,
}

fn lean_affine(constant: i128, linear: &[i128]) -> String {
    let mut parts = Vec::new();
    for (i, &b) in linear.iter().enumerate() {
        match b {
            0 => {}
            1 => parts.push(format!("n{i}")),
            b if b < 0 => parts.push(format!("({b}) * n{i}")),
            b => parts.push(format!("{b} * n{i}")),
        }
    }
    if constant < 0 {
        parts.push(format!("({constant})"));
    } else if constant > 0 || parts.is_empty() {
        parts.push(constant.to_string());
    }
    parts.join(" + ")
}

fn bits(vec: &SymplecticVec) -> (Vec<bool>, Vec<bool>) {
    let n = vec.n_qubits();
    (
        (0..n).map(|q| vec.x_bit(q)).collect(),
        (0..n).map(|q| vec.z_bit(q)).collect(),
    )
}

fn lean_bits(bits: &[bool]) -> String {
    let entries: Vec<&str> = bits.iter().map(|&b| if b { "1" } else { "0" }).collect();
    format!("![{}]", entries.join(", "))
}

impl SelectionRuleInstance {
    /// The instance for $H_0 = -\sum_t w_t G_t$ and the Pauli word `perturbation` on
    /// `n_qubits` qubits. The terms must be Hermitian (phase $\pm 1$), of positive weight
    /// and pairwise commuting.
    pub fn new(
        n_qubits: usize,
        terms: &[HamiltonianTerm],
        perturbation: &PauliWord,
    ) -> Result<Self, String> {
        let mut vecs = Vec::with_capacity(terms.len());
        let mut stabilizers = Vec::with_capacity(terms.len());
        for (index, term) in terms.iter().enumerate() {
            let negative = match term.phase {
                Phase::One => false,
                Phase::MinusOne => true,
                Phase::I | Phase::MinusI => {
                    return Err(format!("term {index} is not Hermitian"));
                }
            };
            if term.weight == 0 {
                return Err(format!("term {index} has zero weight"));
            }
            let vec = SymplecticVec::from_pauli_word(n_qubits, &term.word, Phase::One)
                .map_err(|e| format!("term {index}: {e}"))?;
            let (x, z) = bits(&vec);
            stabilizers.push(SignedBits {
                x,
                z,
                negative,
                weight: term.weight,
            });
            vecs.push(vec);
        }
        for (i, a) in vecs.iter().enumerate() {
            for (j, b) in vecs.iter().enumerate().skip(i + 1) {
                if !a.commutes_with(b) {
                    return Err(format!("terms {i} and {j} anticommute"));
                }
            }
        }
        let p = SymplecticVec::from_pauli_word(n_qubits, perturbation, Phase::One)
            .map_err(|e| format!("perturbation: {e}"))?;
        let (perturbation_x, perturbation_z) = bits(&p);
        let anticommuting: Vec<usize> = (0..vecs.len())
            .filter(|&t| !p.commutes_with(&vecs[t]))
            .collect();
        let anticommuting_weight = anticommuting
            .iter()
            .try_fold(0u64, |acc, &t| acc.checked_add(terms[t].weight))
            .ok_or("the weights overflow")?;
        Ok(Self {
            n_qubits,
            stabilizers,
            perturbation_x,
            perturbation_z,
            anticommuting,
            anticommuting_weight,
            affine_weights: None,
        })
    }

    /// State the instance for every value of `n` parameters: term `t` has the weight
    /// `weights[t].0 + Σ_i weights[t].1[i] · n_i`, which must be the weight the instance
    /// was built with when every parameter is one.
    pub fn with_affine_weights(mut self, weights: Vec<(i64, Vec<i64>)>) -> Result<Self, String> {
        if weights.len() != self.stabilizers.len() {
            return Err("one affine weight per term is needed".to_string());
        }
        let n = weights.first().map_or(0, |w| w.1.len());
        for (t, ((constant, linear), term)) in weights.iter().zip(&self.stabilizers).enumerate() {
            if linear.len() != n {
                return Err(format!(
                    "term {t}: {} parameters, expected {n}",
                    linear.len()
                ));
            }
            let at_one = linear
                .iter()
                .fold(i128::from(*constant), |acc, &b| acc + i128::from(b));
            if at_one != i128::from(term.weight) {
                return Err(format!(
                    "term {t}: the affine weight is {at_one} with every parameter at one, the term has {}",
                    term.weight
                ));
            }
        }
        self.affine_weights = Some(weights);
        Ok(self)
    }

    /// The changes of $\sum_t w_t (1 - G_t)/2$ that the parts of the perturbation can
    /// produce: the weight of the anticommuting terms minus twice the weight of any subset
    /// of them. The changes of $H_0$ are twice these.
    pub fn transfers(&self) -> BTreeSet<i128> {
        let mut subset_weights = BTreeSet::from([0i128]);
        for &t in &self.anticommuting {
            let weight = i128::from(self.stabilizers[t].weight);
            let shifted: Vec<i128> = subset_weights.iter().map(|s| s + weight).collect();
            subset_weights.extend(shifted);
        }
        let total = i128::from(self.anticommuting_weight);
        subset_weights.iter().map(|s| total - 2 * s).collect()
    }

    /// [`Self::transfers`] as functions of the parameters of
    /// [`Self::with_affine_weights`]: each is `constant + Σ_i linear[i] · n_i`.
    pub fn affine_transfers(&self) -> BTreeSet<(i128, Vec<i128>)> {
        let Some(affine) = &self.affine_weights else {
            return self
                .transfers()
                .into_iter()
                .map(|t| (t, Vec::new()))
                .collect();
        };
        let n = affine.first().map_or(0, |w| w.1.len());
        let mut sums = BTreeSet::from([(0i128, vec![0i128; n])]);
        for &t in &self.anticommuting {
            let (constant, linear) = &affine[t];
            sums = sums
                .iter()
                .flat_map(|(a, b)| {
                    [1i128, -1].map(|sign| {
                        (
                            a + sign * i128::from(*constant),
                            b.iter()
                                .zip(linear)
                                .map(|(x, y)| x + sign * i128::from(*y))
                                .collect::<Vec<_>>(),
                        )
                    })
                })
                .collect();
        }
        sums
    }

    /// A Lean file that states the selection rule for this instance as the theorem `name`
    /// and proves it from the library theorem, the statements about bits being decided by
    /// the kernel.
    pub fn lean_source(&self, name: &str) -> String {
        lean_file(&[(name.to_string(), self.clone())])
    }

    fn declaration(&self, name: &str, owner: &str) -> String {
        let n = self.n_qubits;
        let m = self.stabilizers.len();
        let vectors: Vec<String> = self
            .stabilizers
            .iter()
            .map(|s| format!("({}, {})", lean_bits(&s.x), lean_bits(&s.z)))
            .collect();
        let signs: Vec<&str> = self
            .stabilizers
            .iter()
            .map(|s| if s.negative { "1" } else { "0" })
            .collect();
        let n_params = self
            .affine_weights
            .as_ref()
            .and_then(|w| w.first())
            .map_or(0, |w| w.1.len());
        let wide = |v: &[i64]| v.iter().map(|&b| i128::from(b)).collect::<Vec<_>>();
        let weights: Vec<String> = match &self.affine_weights {
            Some(affine) => affine
                .iter()
                .map(|(a, b)| lean_affine(i128::from(*a), &wide(b)))
                .collect(),
            None => self
                .stabilizers
                .iter()
                .map(|s| s.weight.to_string())
                .collect(),
        };
        let params: String = (0..n_params).map(|i| format!(" n{i}")).collect();
        let binder = if n_params == 0 {
            String::new()
        } else {
            format!(" ({} : ℂ)", params.trim_start())
        };
        let set = if self.anticommuting.is_empty() {
            format!("(∅ : Finset (Fin {m}))")
        } else {
            let members: Vec<String> = self.anticommuting.iter().map(usize::to_string).collect();
            format!("({{{}}} : Finset (Fin {m}))", members.join(", "))
        };
        let total = match &self.affine_weights {
            Some(affine) => {
                let mut constant = 0i128;
                let mut linear = vec![0i128; n_params];
                for &t in &self.anticommuting {
                    constant += i128::from(affine[t].0);
                    for (sum, &b) in linear.iter_mut().zip(&affine[t].1) {
                        *sum += i128::from(b);
                    }
                }
                lean_affine(constant, &linear)
            }
            None => self.anticommuting_weight.to_string(),
        };
        let mut out = String::new();
        if owner == name {
            let _ = writeln!(out, "namespace {owner}\n");
            let _ = writeln!(
                out,
                "def s : Fin {m} → (Fin {n} → ZMod 2) × (Fin {n} → ZMod 2) :=\n  ![{}]\n",
                vectors.join(",\n    ")
            );
            let _ = writeln!(out, "def σ : Fin {m} → ZMod 2 := ![{}]\n", signs.join(", "));
            let _ = writeln!(
                out,
                "def w{binder} : Fin {m} → ℂ := ![{}]\n",
                weights.join(", ")
            );
            let _ = writeln!(
                out,
                "theorem orthogonal : ∀ k ∈ (Finset.univ : Finset (Fin {m})),\n    ∀ l ∈ (Finset.univ : Finset (Fin {m})), symplectic (s k) (s l) = 0 := by\n  decide +kernel\n"
            );
            let _ = writeln!(out, "end {owner}\n");
        }
        let _ = writeln!(
            out,
            "def {name}.p : (Fin {n} → ZMod 2) × (Fin {n} → ZMod 2) :=\n  ({}, {})\n",
            lean_bits(&self.perturbation_x),
            lean_bits(&self.perturbation_z)
        );
        let _ = writeln!(
            out,
            "theorem {name}{binder} :\n    ∃ T : Finset (Fin {m}) → Matrix (Fin {n} → ZMod 2) (Fin {n} → ZMod 2) ℂ,\n      ∑ b ∈ {set}.powerset, T b = pauliString ℂ {name}.p ∧\n      ∀ b ⊆ {set}, HasEnergyTransfer\n        (violations ℂ (fun k => hermitianPauli Complex.I ({owner}.σ k) ({owner}.s k))\n          ({owner}.w{params}) Finset.univ)\n        ({total} - 2 * ∑ k ∈ b, {owner}.w{params} k) (T b) := by"
        );
        let _ = writeln!(
            out,
            "  have h := exists_hasEnergyTransfer_hermitianPauli (𝕜 := ℂ) two_ne_zero\n    Complex.I_mul_I {owner}.σ (s := {owner}.s) ({owner}.w{params}) (t := Finset.univ)\n    {owner}.orthogonal {name}.p"
        );
        let _ = writeln!(
            out,
            "  have hu : (Finset.univ.filter fun k => symplectic {name}.p ({owner}.s k) ≠ 0) =\n      {set} := by\n    decide +kernel"
        );
        let _ = writeln!(
            out,
            "  have hw : ∑ k ∈ {set}, {owner}.w{params} k = {total} := by\n    simp [{owner}.w] <;> ring"
        );
        out.push_str("  rw [hu, hw] at h\n  exact h\n\n");
        let _ = writeln!(out, "#print axioms {name}");
        out
    }

    /// Have Lean check the instance: the file elaborates without errors and the theorem
    /// depends on the standard axioms only.
    pub fn check(&self, project: &LeanProject, name: &str) -> Result<(), String> {
        check_all(project, &[(name.to_string(), self.clone())])
    }
}

/// A Lean file with one theorem per named instance. Instances of the same unperturbed
/// Hamiltonian share its definitions and the proof that its terms commute.
pub fn lean_file(instances: &[(String, SelectionRuleInstance)]) -> String {
    let mut out = String::new();
    out.push_str("import WeylLib.SchriefferWolff.PauliString\n");
    out.push_str("import Mathlib.Basic.Complex.Basic\n\n");
    out.push_str("open WeylLib.SchriefferWolff\n\n");
    for (i, (name, instance)) in instances.iter().enumerate() {
        let owner = instances[..i]
            .iter()
            .find(|(_, earlier)| {
                earlier.n_qubits == instance.n_qubits
                    && earlier.stabilizers == instance.stabilizers
                    && earlier.affine_weights == instance.affine_weights
            })
            .map_or(name, |(owner, _)| owner);
        out.push_str(&instance.declaration(name, owner));
        out.push('\n');
    }
    out
}

/// Have Lean check every named instance in one file: it elaborates without errors and
/// each theorem depends on the standard axioms only.
pub fn check_all(
    project: &LeanProject,
    instances: &[(String, SelectionRuleInstance)],
) -> Result<(), String> {
    let names: Vec<String> = instances.iter().map(|(name, _)| name.clone()).collect();
    let output = project.verified(&lean_file(instances), &names, &[])?;
    if audited(&output, &names, &[]) {
        Ok(())
    } else {
        Err(output
            .first_error()
            .unwrap_or_else(|| "Lean did not report the axioms of every instance".to_string()))
    }
}
