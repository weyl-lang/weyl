//! Stabilizer coordinate transform via Symplectic Gram–Schmidt and dynamic $\Delta Q$
//! selection rule.
//!
//! Consumes [`weyl_canonical::symplectic`] for bit-packed symplectic arithmetic and
//! $\mathbb{F}_2$ Gaussian elimination, constructs commuting destabilizers $\{D_j\}$
//! and logical pairs $\{(\bar{X}_m, \bar{Z}_m)\}$ normalized to `Phase::One` ($O^2 = +I$),
//! decomposes arbitrary Pauli operators into the canonical basis, and evaluates dynamic
//! $\Delta Q = Q(s', \ell') - Q(s, \ell)$ over arbitrary (including redundant or signed)
//! $H_0$ stabilizer Hamiltonians.

use serde::{Deserialize, Serialize};
use weyl_canonical::{
    PauliAxis, PauliWord, Phase, SymplecticElimination, SymplecticVec, f2_gaussian_elimination,
};

/// An unperturbed stabilizer generator term in $H_0 = -\sum_t w_t G_t$,
/// where $G_t = \text{phase} \cdot \text{word}$ is Hermitian ($G_t^2 = +I$) and $w_t > 0$.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HamiltonianTerm {
    pub phase: Phase,
    pub word: PauliWord,
    pub weight: u64,
}

/// Dependency relation $G_t = (-1)^{\sigma_t} \prod_{j : \text{dep\_mask}[j]} S_j$
/// for a term $G_t$ in $H_0$ relative to the chosen independent stabilizer basis $\{S_j\}$.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StabilizerRelation {
    pub term_index: usize,
    pub cost: i64,
    pub sign_flip: bool,
    pub dep_mask: Vec<bool>,
}

/// A logical operator pair `(X̄_r, Z̄_r)`, each with its phase.
pub type LogicalPair = ((Phase, PauliWord), (Phase, PauliWord));

/// Canonical stabilizer tableau $(S_j, D_j, \bar{X}_m, \bar{Z}_m)$ on $N$ qubits
/// with $r$ independent stabilizers and $k = N - r$ logical qubits.
///
/// Stabilizers $S_j$ preserve the exact input generator sign ($\pm 1$), whereas
/// destabilizers $D_j$ and logical operators $\bar{X}_m, \bar{Z}_m$ are normalized
/// to `Phase::One` in the $Y$-factorized [`PauliWord`] convention so $O^2 = +I$.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StabilizerTableau {
    n_qubits: usize,
    generators: Vec<(Phase, PauliWord)>,
    stabilizers: Vec<(Phase, PauliWord)>,
    destabilizers: Vec<(Phase, PauliWord)>,
    logicals: Vec<LogicalPair>,
    stab_vecs: Vec<SymplecticVec>,
    destab_vecs: Vec<SymplecticVec>,
    logical_x_vecs: Vec<SymplecticVec>,
    logical_z_vecs: Vec<SymplecticVec>,
    relations: Vec<StabilizerRelation>,
}

/// Canonical decomposition of a Pauli operator $P$ in the tableau basis:
/// $$P = i^{\phi} \left(\prod_{j=0}^{r-1} D_j^{a_j}\right) \left(\prod_{j=0}^{r-1} S_j^{b_j}\right) \left(\prod_{m=0}^{k-1} \bar{X}_m^{u_m} \bar{Z}_m^{v_m}\right).$$
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PauliDecomp {
    pub phase: Phase,
    pub destabilizer_bits: Vec<bool>,
    pub stabilizer_bits: Vec<bool>,
    pub logical_x_bits: Vec<bool>,
    pub logical_z_bits: Vec<bool>,
}

/// Basis state $|s, \ell\rangle = \big(\prod_j D_j^{s_j}\big)\big(\prod_m \bar{X}_m^{\ell_m}\big)|0,0\rangle$
/// labeled by stabilizer syndrome $s \in \mathbb{F}_2^r$ and logical bits $\ell \in \mathbb{F}_2^k$.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StabilizerState {
    pub syndrome: Vec<bool>,
    pub logical: Vec<bool>,
}

impl StabilizerState {
    /// Ground / reference state $|0, 0\rangle$ with all syndrome and logical bits cleared.
    pub fn zero(n_stabilizers: usize, n_logical: usize) -> Self {
        Self {
            syndrome: vec![false; n_stabilizers],
            logical: vec![false; n_logical],
        }
    }
}

impl PauliDecomp {
    /// Apply this decomposed operator to $|s, \ell\rangle$:
    /// $$P |s, \ell\rangle = i^\phi (-1)^{b \cdot s + v \cdot \ell} |s \oplus a, \ell \oplus u\rangle.$$
    pub fn apply(&self, state: &StabilizerState) -> (StabilizerState, Phase) {
        StabilizerTableau::apply_decomp(state, self)
    }
}

/// Dynamic $\Delta Q = Q(s', \ell') - Q(s, \ell)$ evaluator for an unperturbed
/// stabilizer Hamiltonian $H_0 = -\sum_t w_t G_t = E_{\mathrm{ref}} + \varepsilon_0 Q$.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaQRule {
    tableau: StabilizerTableau,
    epsilon_0: i64,
    e_ref: i64,
    terms: Vec<StabilizerRelation>,
}

impl StabilizerTableau {
    /// Construct a full canonical stabilizer tableau from `generators` on `n_qubits` qubits.
    ///
    /// Empty `generators` is supported ($r = 0, k = n\_qubits$).
    pub fn from_generators(
        n_qubits: usize,
        generators: &[(Phase, PauliWord)],
    ) -> Result<Self, String> {
        let mut symp_gens = Vec::with_capacity(generators.len());
        for (phase, word) in generators {
            let v = SymplecticVec::from_pauli_word(n_qubits, word, *phase)
                .map_err(|e| e.to_string())?;
            symp_gens.push(v);
        }

        let elim: SymplecticElimination = if symp_gens.is_empty() {
            SymplecticElimination {
                n_qubits,
                independent_indices: Vec::new(),
                independent_stabilizers: Vec::new(),
                relations: Vec::new(),
            }
        } else {
            f2_gaussian_elimination(&symp_gens).map_err(|e| e.to_string())?
        };

        let r = elim.rank();
        let k = n_qubits
            .checked_sub(r)
            .ok_or_else(|| format!("rank {r} exceeds n_qubits {n_qubits}"))?;

        let stab_vecs = elim.independent_stabilizers;
        let stabilizers: Vec<(Phase, PauliWord)> =
            stab_vecs.iter().map(|v| v.to_phased_pauli_word()).collect();

        let relations: Vec<StabilizerRelation> = elim
            .relations
            .iter()
            .map(|rel| StabilizerRelation {
                term_index: rel.generator_index,
                cost: 1,
                sign_flip: rel.sign_flip,
                dep_mask: (0..r).map(|j| rel.uses_stabilizer(j)).collect(),
            })
            .collect();

        // Dual basis {v^(j)} satisfying omega(v^(j), S_i) = delta_{i, j} via RREF of [H_stab | I_r].
        let dual_vecs = compute_dual_basis(n_qubits, &stab_vecs)?;

        // Commuting destabilizers {D_j} normalized to Phase::One (D_j^2 = +I).
        let mut destab_vecs: Vec<SymplecticVec> = Vec::with_capacity(r);
        let mut destabilizers: Vec<(Phase, PauliWord)> = Vec::with_capacity(r);
        // The index addresses several parallel tables.
        #[allow(clippy::needless_range_loop)]
        for j in 0..r {
            let mut d = dual_vecs[j].clone();
            for i in 0..j {
                if d.symplectic_inner(&destab_vecs[i]) == 1 {
                    d = d.mul(&stab_vecs[i]);
                }
            }
            d = d.normalize_positive();
            destabilizers.push(d.to_phased_pauli_word());
            destab_vecs.push(d);
        }

        // Logical pairs {(X_bar_m, Z_bar_m)} via Symplectic Gram–Schmidt on S^\perp \cap D^\perp.
        let mut pool: Vec<SymplecticVec> = Vec::with_capacity(2 * n_qubits);
        for q in 0..n_qubits {
            for axis in [PauliAxis::X, PauliAxis::Z] {
                let mut v = SymplecticVec::single(n_qubits, q, axis).map_err(|e| e.to_string())?;
                for j in 0..r {
                    let a = v.symplectic_inner(&stab_vecs[j]);
                    let b = v.symplectic_inner(&destab_vecs[j]);
                    if a == 1 {
                        v = v.mul(&destab_vecs[j]);
                    }
                    if b == 1 {
                        v = v.mul(&stab_vecs[j]);
                    }
                }
                if !v.is_identity_pauli() {
                    pool.push(v);
                }
            }
        }

        let mut logicals = Vec::with_capacity(k);
        let mut logical_x_vecs = Vec::with_capacity(k);
        let mut logical_z_vecs = Vec::with_capacity(k);

        while !pool.is_empty() {
            let u = pool.swap_remove(0).normalize_positive();
            let partner_idx = pool
                .iter()
                .position(|w| u.symplectic_inner(w) == 1)
                .ok_or_else(|| {
                    "symplectic Gram–Schmidt failed to find anticommuting logical partner"
                        .to_string()
                })?;
            let w = pool.swap_remove(partner_idx).normalize_positive();

            for v in &mut pool {
                let cw = v.symplectic_inner(&w);
                let cu = v.symplectic_inner(&u);
                if cw == 1 {
                    *v = v.mul(&u);
                }
                if cu == 1 {
                    *v = v.mul(&w);
                }
            }
            pool.retain(|v| !v.is_identity_pauli());

            logicals.push((u.to_phased_pauli_word(), w.to_phased_pauli_word()));
            logical_x_vecs.push(u);
            logical_z_vecs.push(w);
        }

        if logicals.len() != k {
            return Err(format!(
                "expected {k} logical pairs, constructed {}",
                logicals.len()
            ));
        }

        Ok(Self {
            n_qubits,
            generators: generators.to_vec(),
            stabilizers,
            destabilizers,
            logicals,
            stab_vecs,
            destab_vecs,
            logical_x_vecs,
            logical_z_vecs,
            relations,
        })
    }

    pub fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    pub fn rank(&self) -> usize {
        self.stabilizers.len()
    }

    pub fn n_logical(&self) -> usize {
        self.logicals.len()
    }

    pub fn stabilizers(&self) -> &[(Phase, PauliWord)] {
        &self.stabilizers
    }

    pub fn destabilizers(&self) -> &[(Phase, PauliWord)] {
        &self.destabilizers
    }

    pub fn logicals(&self) -> &[LogicalPair] {
        &self.logicals
    }

    pub fn relations(&self) -> &[StabilizerRelation] {
        &self.relations
    }

    /// Explicitly verify all stabilizer tableau commutation, anticommutation, involution,
    /// dimensionality, and redundant-relation axioms.
    pub fn verify_axioms(&self) -> Result<(), String> {
        let r = self.rank();
        let k = self.n_logical();

        if self.destabilizers.len() != r || self.stab_vecs.len() != r || self.destab_vecs.len() != r
        {
            return Err("stabilizer/destabilizer count mismatch".to_string());
        }
        if self.logical_x_vecs.len() != k || self.logical_z_vecs.len() != k {
            return Err("logical vector count mismatch".to_string());
        }
        if r + k != self.n_qubits {
            return Err(format!(
                "dimension mismatch: r={r} + k={k} != n_qubits={}",
                self.n_qubits
            ));
        }

        let check_involution = |name: &str, idx: usize, v: &SymplecticVec| -> Result<(), String> {
            if !v.is_hermitian() {
                return Err(format!(
                    "{name}[{idx}] is not Hermitian (phase {})",
                    v.phase
                ));
            }
            if !v.mul(v).is_identity() {
                return Err(format!("{name}[{idx}] does not square to +I"));
            }
            Ok(())
        };

        for (j, s) in self.stab_vecs.iter().enumerate() {
            check_involution("S", j, s)?;
        }
        for (j, d) in self.destab_vecs.iter().enumerate() {
            if d.phase != Phase::One {
                return Err(format!("D[{j}] phase {} is not +1", d.phase));
            }
            check_involution("D", j, d)?;
        }
        for m in 0..k {
            if self.logical_x_vecs[m].phase != Phase::One {
                return Err(format!(
                    "X_bar[{m}] phase {} is not +1",
                    self.logical_x_vecs[m].phase
                ));
            }
            if self.logical_z_vecs[m].phase != Phase::One {
                return Err(format!(
                    "Z_bar[{m}] phase {} is not +1",
                    self.logical_z_vecs[m].phase
                ));
            }
            check_involution("X_bar", m, &self.logical_x_vecs[m])?;
            check_involution("Z_bar", m, &self.logical_z_vecs[m])?;
        }

        // [S_i, S_j] = 0, [D_i, D_j] = 0, omega(D_i, S_j) = delta_{ij}
        for i in 0..r {
            for j in 0..r {
                if self.stab_vecs[i].symplectic_inner(&self.stab_vecs[j]) != 0 {
                    return Err(format!("S[{i}] and S[{j}] do not commute"));
                }
                if self.destab_vecs[i].symplectic_inner(&self.destab_vecs[j]) != 0 {
                    return Err(format!("D[{i}] and D[{j}] do not commute"));
                }
                let expected = u8::from(i == j);
                let got = self.destab_vecs[i].symplectic_inner(&self.stab_vecs[j]);
                if got != expected {
                    return Err(format!(
                        "omega(D[{i}], S[{j}]) = {got}, expected {expected}"
                    ));
                }
            }
        }

        // Logicals commute with all S_j and D_j, and satisfy canonical symplectic relations.
        for m in 0..k {
            let xm = &self.logical_x_vecs[m];
            let zm = &self.logical_z_vecs[m];
            for j in 0..r {
                if xm.symplectic_inner(&self.stab_vecs[j]) != 0 {
                    return Err(format!("X_bar[{m}] anticommutes with S[{j}]"));
                }
                if zm.symplectic_inner(&self.stab_vecs[j]) != 0 {
                    return Err(format!("Z_bar[{m}] anticommutes with S[{j}]"));
                }
                if xm.symplectic_inner(&self.destab_vecs[j]) != 0 {
                    return Err(format!("X_bar[{m}] anticommutes with D[{j}]"));
                }
                if zm.symplectic_inner(&self.destab_vecs[j]) != 0 {
                    return Err(format!("Z_bar[{m}] anticommutes with D[{j}]"));
                }
            }
            for n in 0..k {
                if xm.symplectic_inner(&self.logical_x_vecs[n]) != 0 {
                    return Err(format!("X_bar[{m}] anticommutes with X_bar[{n}]"));
                }
                if zm.symplectic_inner(&self.logical_z_vecs[n]) != 0 {
                    return Err(format!("Z_bar[{m}] anticommutes with Z_bar[{n}]"));
                }
                let expected = u8::from(m == n);
                let got = xm.symplectic_inner(&self.logical_z_vecs[n]);
                if got != expected {
                    return Err(format!(
                        "omega(X_bar[{m}], Z_bar[{n}]) = {got}, expected {expected}"
                    ));
                }
            }
        }

        // Verify every recorded generator relation matches G_t == (-1)^{sigma_t} prod S_j.
        if self.relations.len() != self.generators.len() {
            return Err("relation count does not match generator count".to_string());
        }
        for rel in &self.relations {
            if rel.dep_mask.len() != r {
                return Err(format!(
                    "relation {} dep_mask length {} != rank {r}",
                    rel.term_index,
                    rel.dep_mask.len()
                ));
            }
            let (gp, gw) = &self.generators[rel.term_index];
            let expected = SymplecticVec::from_pauli_word(self.n_qubits, gw, *gp)
                .map_err(|e| e.to_string())?;
            let mut prod = SymplecticVec::identity(self.n_qubits);
            for (j, &in_prod) in rel.dep_mask.iter().enumerate() {
                if in_prod {
                    prod = prod.mul(&self.stab_vecs[j]);
                }
            }
            if rel.sign_flip {
                prod.phase = prod.phase.neg();
            }
            if prod != expected {
                return Err(format!(
                    "relation {} failed exact product check",
                    rel.term_index
                ));
            }
        }

        Ok(())
    }

    /// Decompose a phaseless [`PauliWord`] (`Phase::One`) in the canonical tableau basis.
    pub fn decompose(&self, word: &PauliWord) -> PauliDecomp {
        self.decompose_phased(Phase::One, word)
    }

    /// Decompose a phased Pauli operator `(phase, word)` in the canonical tableau basis.
    pub fn decompose_phased(&self, phase: Phase, word: &PauliWord) -> PauliDecomp {
        let vec = SymplecticVec::from_pauli_word(self.n_qubits, word, phase)
            .expect("PauliWord site out of bounds for StabilizerTableau");
        self.decompose_symplectic(&vec)
    }

    /// Decompose a [`SymplecticVec`] in the canonical tableau basis.
    pub fn decompose_symplectic(&self, vec: &SymplecticVec) -> PauliDecomp {
        assert_eq!(
            vec.n_qubits(),
            self.n_qubits,
            "SymplecticVec n_qubits mismatch"
        );
        let r = self.rank();
        let k = self.n_logical();

        let mut destabilizer_bits = Vec::with_capacity(r);
        let mut stabilizer_bits = Vec::with_capacity(r);
        let mut logical_x_bits = Vec::with_capacity(k);
        let mut logical_z_bits = Vec::with_capacity(k);

        let mut w_basis = SymplecticVec::identity(self.n_qubits);

        for j in 0..r {
            let aj = vec.symplectic_inner(&self.stab_vecs[j]) == 1;
            destabilizer_bits.push(aj);
            if aj {
                w_basis = w_basis.mul(&self.destab_vecs[j]);
            }
        }
        for j in 0..r {
            let bj = vec.symplectic_inner(&self.destab_vecs[j]) == 1;
            stabilizer_bits.push(bj);
            if bj {
                w_basis = w_basis.mul(&self.stab_vecs[j]);
            }
        }
        for m in 0..k {
            let um = vec.symplectic_inner(&self.logical_z_vecs[m]) == 1;
            let vm = vec.symplectic_inner(&self.logical_x_vecs[m]) == 1;
            logical_x_bits.push(um);
            logical_z_bits.push(vm);
            if um {
                w_basis = w_basis.mul(&self.logical_x_vecs[m]);
            }
            if vm {
                w_basis = w_basis.mul(&self.logical_z_vecs[m]);
            }
        }

        debug_assert_eq!(w_basis.x_words(), vec.x_words());
        debug_assert_eq!(w_basis.z_words(), vec.z_words());
        let phase = vec.phase * w_basis.phase.conj();

        PauliDecomp {
            phase,
            destabilizer_bits,
            stabilizer_bits,
            logical_x_bits,
            logical_z_bits,
        }
    }

    /// Reconstruct the phased [`SymplecticVec`] from a [`PauliDecomp`] via exact ordered multiplication.
    pub fn recompose_symplectic(&self, decomp: &PauliDecomp) -> SymplecticVec {
        let r = self.rank();
        let k = self.n_logical();
        assert_eq!(decomp.destabilizer_bits.len(), r);
        assert_eq!(decomp.stabilizer_bits.len(), r);
        assert_eq!(decomp.logical_x_bits.len(), k);
        assert_eq!(decomp.logical_z_bits.len(), k);

        let mut acc = SymplecticVec::identity(self.n_qubits).with_phase(decomp.phase);
        for (j, &bit) in decomp.destabilizer_bits.iter().enumerate() {
            if bit {
                acc = acc.mul(&self.destab_vecs[j]);
            }
        }
        for (j, &bit) in decomp.stabilizer_bits.iter().enumerate() {
            if bit {
                acc = acc.mul(&self.stab_vecs[j]);
            }
        }
        for m in 0..k {
            if decomp.logical_x_bits[m] {
                acc = acc.mul(&self.logical_x_vecs[m]);
            }
            if decomp.logical_z_bits[m] {
                acc = acc.mul(&self.logical_z_vecs[m]);
            }
        }
        acc
    }

    /// Apply `decomp` to `state` $|s, \ell\rangle$, returning $(|s \oplus a, \ell \oplus u\rangle, i^\phi (-1)^{b\cdot s + v\cdot \ell})$.
    pub fn apply_decomp(state: &StabilizerState, decomp: &PauliDecomp) -> (StabilizerState, Phase) {
        assert_eq!(
            state.syndrome.len(),
            decomp.destabilizer_bits.len(),
            "syndrome/destabilizer length mismatch"
        );
        assert_eq!(
            state.syndrome.len(),
            decomp.stabilizer_bits.len(),
            "syndrome/stabilizer length mismatch"
        );
        assert_eq!(
            state.logical.len(),
            decomp.logical_x_bits.len(),
            "logical/X_bar length mismatch"
        );
        assert_eq!(
            state.logical.len(),
            decomp.logical_z_bits.len(),
            "logical/Z_bar length mismatch"
        );

        let mut parity = false;
        for (&b, &s) in decomp.stabilizer_bits.iter().zip(state.syndrome.iter()) {
            if b && s {
                parity = !parity;
            }
        }
        for (&v, &l) in decomp.logical_z_bits.iter().zip(state.logical.iter()) {
            if v && l {
                parity = !parity;
            }
        }

        let out_phase = if parity {
            decomp.phase.neg()
        } else {
            decomp.phase
        };
        let next_syndrome = state
            .syndrome
            .iter()
            .zip(decomp.destabilizer_bits.iter())
            .map(|(&s, &a)| s ^ a)
            .collect();
        let next_logical = state
            .logical
            .iter()
            .zip(decomp.logical_x_bits.iter())
            .map(|(&l, &u)| l ^ u)
            .collect();

        (
            StabilizerState {
                syndrome: next_syndrome,
                logical: next_logical,
            },
            out_phase,
        )
    }
}

/// Apply `decomp` to `state` $|s, \ell\rangle$.
pub fn apply_decomp(state: &StabilizerState, decomp: &PauliDecomp) -> (StabilizerState, Phase) {
    StabilizerTableau::apply_decomp(state, decomp)
}

impl DeltaQRule {
    /// Construct a dynamic $\Delta Q$ rule for $H_0 = -\sum_t w_t G_t$ with integer weights $w_t > 0$.
    pub fn from_weighted_terms(n_qubits: usize, terms: &[HamiltonianTerm]) -> Result<Self, String> {
        if terms.is_empty() {
            let tableau = StabilizerTableau::from_generators(n_qubits, &[])?;
            tableau.verify_axioms()?;
            return Ok(Self {
                tableau,
                epsilon_0: 2,
                e_ref: 0,
                terms: Vec::new(),
            });
        }

        for (idx, t) in terms.iter().enumerate() {
            if t.weight == 0 {
                return Err(format!(
                    "Hamiltonian term {idx} must have positive weight > 0"
                ));
            }
        }

        let g = terms.iter().fold(0u64, |acc, t| gcd_u64(acc, t.weight));
        let epsilon_0 = i64::try_from(g.checked_mul(2).ok_or("epsilon_0 overflow")?)
            .map_err(|_| "epsilon_0 exceeds i64".to_string())?;
        let sum_w: i128 = terms.iter().map(|t| i128::from(t.weight)).sum();
        let max_energy =
            i64::try_from(sum_w).map_err(|_| "energy bound exceeds i64".to_string())?;
        let e_ref = -max_energy;

        let gens: Vec<(Phase, PauliWord)> =
            terms.iter().map(|t| (t.phase, t.word.clone())).collect();
        let tableau = StabilizerTableau::from_generators(n_qubits, &gens)?;
        tableau.verify_axioms()?;

        let mut weighted_relations = Vec::with_capacity(terms.len());
        for rel in tableau.relations() {
            let cost_u64 = terms[rel.term_index].weight / g;
            let cost = i64::try_from(cost_u64).map_err(|_| "term cost exceeds i64".to_string())?;
            weighted_relations.push(StabilizerRelation {
                term_index: rel.term_index,
                cost,
                sign_flip: rel.sign_flip,
                dep_mask: rel.dep_mask.clone(),
            });
        }

        Ok(Self {
            tableau,
            epsilon_0,
            e_ref,
            terms: weighted_relations,
        })
    }

    pub fn tableau(&self) -> &StabilizerTableau {
        &self.tableau
    }

    pub fn epsilon_0(&self) -> i64 {
        self.epsilon_0
    }

    pub fn e_ref(&self) -> i64 {
        self.e_ref
    }

    pub fn terms(&self) -> &[StabilizerRelation] {
        &self.terms
    }

    pub fn zero_state(&self) -> StabilizerState {
        StabilizerState::zero(self.tableau.rank(), self.tableau.n_logical())
    }

    /// Integer excitation count $Q(s, \ell) = \sum_t \mathrm{cost}_t \cdot ((\sigma_t + c^{(t)} \cdot s) \bmod 2)$.
    pub fn energy_q(&self, state: &StabilizerState) -> i64 {
        assert_eq!(
            state.syndrome.len(),
            self.tableau.rank(),
            "syndrome length mismatch"
        );
        let mut q = 0i64;
        for rel in &self.terms {
            let mut excited = rel.sign_flip;
            for (&in_dep, &s_bit) in rel.dep_mask.iter().zip(state.syndrome.iter()) {
                if in_dep && s_bit {
                    excited = !excited;
                }
            }
            if excited {
                q += rel.cost;
            }
        }
        q
    }

    /// Exact $H_0$ eigenvalue $E_{\mathrm{ref}} + \varepsilon_0 Q(s, \ell)$.
    pub fn energy_h0(&self, state: &StabilizerState) -> i64 {
        (i128::from(self.e_ref) + i128::from(self.epsilon_0) * i128::from(self.energy_q(state)))
            as i64
    }

    /// Apply a phaseless [`PauliWord`] (`Phase::One`) to `state`, returning
    /// `(next_state, action_phase, delta_q)` where `delta_q = Q(next_state) - Q(state)`.
    pub fn step(&self, state: &StabilizerState, word: &PauliWord) -> (StabilizerState, Phase, i64) {
        self.step_phased(state, Phase::One, word)
    }

    /// Apply `(phase, word)` to `state`, returning `(next_state, action_phase, delta_q)`.
    pub fn step_phased(
        &self,
        state: &StabilizerState,
        phase: Phase,
        word: &PauliWord,
    ) -> (StabilizerState, Phase, i64) {
        let decomp = self.tableau.decompose_phased(phase, word);
        self.step_decomp(state, &decomp)
    }

    /// Apply a pre-decomposed operator to `state`, returning `(next_state, action_phase, delta_q)`.
    pub fn step_decomp(
        &self,
        state: &StabilizerState,
        decomp: &PauliDecomp,
    ) -> (StabilizerState, Phase, i64) {
        let q_before = self.energy_q(state);
        let (next_state, out_phase) = StabilizerTableau::apply_decomp(state, decomp);
        let q_after = self.energy_q(&next_state);
        (next_state, out_phase, q_after - q_before)
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Build dual vectors $\{v^{(j)}\}$ satisfying $\omega(v^{(j)}, S_i) = \delta_{ij}$
/// via $\mathbb{F}_2$ Gauss–Jordan RREF of $[H_{\text{stab}} \mid I_r]$.
fn compute_dual_basis(
    n_qubits: usize,
    stab_vecs: &[SymplecticVec],
) -> Result<Vec<SymplecticVec>, String> {
    let r = stab_vecs.len();
    if r == 0 {
        return Ok(Vec::new());
    }
    let total_cols = 2 * n_qubits + r;
    let row_words = total_cols.div_ceil(64);
    let mut mat = vec![vec![0u64; row_words]; r];

    for (i, s) in stab_vecs.iter().enumerate() {
        for q in 0..n_qubits {
            if s.z_bit(q) {
                set_bit(&mut mat[i], q);
            }
            if s.x_bit(q) {
                set_bit(&mut mat[i], n_qubits + q);
            }
        }
        set_bit(&mut mat[i], 2 * n_qubits + i);
    }

    let mut pivot_row = 0usize;
    let mut pivot_cols = Vec::with_capacity(r);
    for col in 0..(2 * n_qubits) {
        let Some(found) = (pivot_row..r).find(|&row| get_bit(&mat[row], col)) else {
            continue;
        };
        if found != pivot_row {
            mat.swap(pivot_row, found);
        }
        let piv = mat[pivot_row].clone();
        for (row_idx, row) in mat.iter_mut().enumerate() {
            if row_idx != pivot_row && get_bit(row, col) {
                for (dst, &src) in row.iter_mut().zip(piv.iter()) {
                    *dst ^= src;
                }
            }
        }
        pivot_cols.push(col);
        pivot_row += 1;
        if pivot_row == r {
            break;
        }
    }

    if pivot_cols.len() != r {
        return Err(format!(
            "stabilizer matrix rank {} != expected {r}",
            pivot_cols.len()
        ));
    }

    let mut duals = Vec::with_capacity(r);
    for j in 0..r {
        let mut v = SymplecticVec::identity(n_qubits);
        for (m, &pcol) in pivot_cols.iter().enumerate() {
            if get_bit(&mat[m], 2 * n_qubits + j) {
                if pcol < n_qubits {
                    v.set_x_bit(pcol, true);
                } else {
                    v.set_z_bit(pcol - n_qubits, true);
                }
            }
        }
        duals.push(v);
    }
    Ok(duals)
}

#[inline]
fn set_bit(row: &mut [u64], col: usize) {
    row[col / 64] |= 1u64 << (col % 64);
}

#[inline]
fn get_bit(row: &[u64], col: usize) -> bool {
    ((row[col / 64] >> (col % 64)) & 1) != 0
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    type C = (i64, i64);

    #[inline]
    fn phase_to_c(p: Phase) -> C {
        match p {
            Phase::One => (1, 0),
            Phase::I => (0, 1),
            Phase::MinusOne => (-1, 0),
            Phase::MinusI => (0, -1),
        }
    }

    #[inline]
    fn cmul(a: C, b: C) -> C {
        (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
    }

    #[inline]
    fn cadd(a: C, b: C) -> C {
        (a.0 + b.0, a.1 + b.1)
    }

    #[inline]
    fn cconj(a: C) -> C {
        (a.0, -a.1)
    }

    fn apply_pauli_spin_basis(n_qubits: usize, op: &SymplecticVec, state: &[C], out: &mut [C]) {
        let dim = 1usize << n_qubits;
        debug_assert_eq!(state.len(), dim);
        debug_assert_eq!(out.len(), dim);
        let x_mask = if n_qubits == 0 {
            0usize
        } else {
            op.x_words()[0] as usize
        };
        let z_mask = if n_qubits == 0 {
            0usize
        } else {
            op.z_words()[0] as usize
        };
        let n_y = (x_mask & z_mask).count_ones() as u8;
        let base_phase = op.phase * Phase::from_quarter_turns(n_y & 3);
        let base_c = phase_to_c(base_phase);
        let neg_c = (-base_c.0, -base_c.1);

        for (z, &amp) in state.iter().enumerate() {
            let z_next = z ^ x_mask;
            let odd = ((z & z_mask).count_ones() & 1) != 0;
            let coeff = if odd { neg_c } else { base_c };
            out[z_next] = cmul(coeff, amp);
        }
    }

    fn norm_sq_vec(v: &[C]) -> i128 {
        v.iter()
            .map(|&(re, im)| i128::from(re) * i128::from(re) + i128::from(im) * i128::from(im))
            .sum()
    }

    fn project_zero_zero_state(tableau: &StabilizerTableau) -> (Vec<C>, i128) {
        let n = tableau.n_qubits();
        let dim = 1usize << n;
        let mut scratch = vec![(0, 0); dim];

        for z0 in 0..dim {
            let mut psi = vec![(0, 0); dim];
            psi[z0] = (1, 0);
            for (p, w) in tableau.stabilizers() {
                let sv = SymplecticVec::from_pauli_word(n, w, *p).unwrap();
                apply_pauli_spin_basis(n, &sv, &psi, &mut scratch);
                for (dst, &src) in psi.iter_mut().zip(scratch.iter()) {
                    *dst = cadd(*dst, src);
                }
            }
            for (_, (zp, zw)) in tableau.logicals() {
                let zv = SymplecticVec::from_pauli_word(n, zw, *zp).unwrap();
                apply_pauli_spin_basis(n, &zv, &psi, &mut scratch);
                for (dst, &src) in psi.iter_mut().zip(scratch.iter()) {
                    *dst = cadd(*dst, src);
                }
            }
            let nsq = norm_sq_vec(&psi);
            if nsq > 0 {
                return (psi, nsq);
            }
        }
        panic!("failed to find non-zero |0,0> stabilizer eigenstate");
    }

    fn build_cylinder_l3_w1_terms(j_weight: u64) -> Vec<HamiltonianTerm> {
        let l = 3usize;
        let d = |i: usize| (i % l) as u32;
        let h0 = |i: usize| (l + (i % l)) as u32;
        let u0 = |i: usize| (2 * l + (i % l)) as u32;
        let h1 = |i: usize| (3 * l + (i % l)) as u32;

        let mut terms = Vec::with_capacity(12);
        // A_{i, 0} = X_{d_i} X_{h_{i-1,0}} X_{h_{i,0}} X_{u_{i,0}}
        for i in 0..l {
            let im1 = (i + l - 1) % l;
            let (ph, w) = PauliWord::from_factors([
                (d(i), PauliAxis::X),
                (h0(im1), PauliAxis::X),
                (h0(i), PauliAxis::X),
                (u0(i), PauliAxis::X),
            ]);
            terms.push(HamiltonianTerm {
                phase: ph,
                word: w,
                weight: j_weight,
            });
        }
        // A_{i, 1} = X_{h_{i-1,1}} X_{h_{i,1}} X_{u_{i,0}}
        for i in 0..l {
            let im1 = (i + l - 1) % l;
            let (ph, w) = PauliWord::from_factors([
                (h1(im1), PauliAxis::X),
                (h1(i), PauliAxis::X),
                (u0(i), PauliAxis::X),
            ]);
            terms.push(HamiltonianTerm {
                phase: ph,
                word: w,
                weight: j_weight,
            });
        }
        // B_{i, 0} = Z_{h_{i,0}} Z_{u_{i,0}} Z_{h_{i,1}} Z_{u_{i+1,0}}
        for i in 0..l {
            let ip1 = (i + 1) % l;
            let (ph, w) = PauliWord::from_factors([
                (h0(i), PauliAxis::Z),
                (u0(i), PauliAxis::Z),
                (h1(i), PauliAxis::Z),
                (u0(ip1), PauliAxis::Z),
            ]);
            terms.push(HamiltonianTerm {
                phase: ph,
                word: w,
                weight: j_weight,
            });
        }
        // P_i = Z_{d_i} Z_{h_{i,0}} Z_{d_{i+1}}
        for i in 0..l {
            let ip1 = (i + 1) % l;
            let (ph, w) = PauliWord::from_factors([
                (d(i), PauliAxis::Z),
                (h0(i), PauliAxis::Z),
                (d(ip1), PauliAxis::Z),
            ]);
            terms.push(HamiltonianTerm {
                phase: ph,
                word: w,
                weight: 1,
            });
        }
        terms
    }

    #[test]
    fn empty_and_trivial_tableaus_satisfy_axioms() {
        let t0 = StabilizerTableau::from_generators(0, &[]).unwrap();
        t0.verify_axioms().unwrap();
        assert_eq!(t0.rank(), 0);
        assert_eq!(t0.n_logical(), 0);
        let d0 = t0.decompose_phased(Phase::MinusI, &PauliWord::identity());
        assert_eq!(d0.phase, Phase::MinusI);
        let s0 = StabilizerState::zero(0, 0);
        assert_eq!(
            StabilizerTableau::apply_decomp(&s0, &d0),
            (s0, Phase::MinusI)
        );

        let t3 = StabilizerTableau::from_generators(3, &[]).unwrap();
        t3.verify_axioms().unwrap();
        assert_eq!(t3.rank(), 0);
        assert_eq!(t3.n_logical(), 3);
        let w =
            PauliWord::from_factors([(0, PauliAxis::X), (1, PauliAxis::Y), (2, PauliAxis::Z)]).1;
        let dec = t3.decompose_phased(Phase::I, &w);
        assert_eq!(
            t3.recompose_symplectic(&dec),
            SymplecticVec::from_pauli_word(3, &w, Phase::I).unwrap()
        );
    }

    #[test]
    fn cylinder_l3_w1_delta_q_sets_and_full_4096_matrix_parity() {
        for &j_weight in &[1u64, 2, 3] {
            let j_i64 = j_weight as i64;
            let terms = build_cylinder_l3_w1_terms(j_weight);
            let rule = DeltaQRule::from_weighted_terms(12, &terms).unwrap();
            let tab = rule.tableau();

            tab.verify_axioms().unwrap();
            assert_eq!(tab.n_qubits(), 12);
            assert_eq!(tab.rank(), 12);
            assert_eq!(tab.n_logical(), 0);
            assert_eq!(rule.epsilon_0(), 2);
            assert_eq!(rule.e_ref(), -(9 * j_i64 + 3));

            let mut x_d_sets = [BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];
            let mut z_d_sets = [BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];
            let mut z_h0_sets = [BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];

            let x_d: Vec<PauliWord> = (0..3u32)
                .map(|i| PauliWord::single(i, PauliAxis::X))
                .collect();
            let z_d: Vec<PauliWord> = (0..3u32)
                .map(|i| PauliWord::single(i, PauliAxis::Z))
                .collect();
            let z_h0: Vec<PauliWord> = (0..3u32)
                .map(|i| PauliWord::single(3 + i, PauliAxis::Z))
                .collect();

            for idx in 0..(1usize << 12) {
                let syndrome: Vec<bool> = (0..12).map(|b| ((idx >> b) & 1) != 0).collect();
                let st = StabilizerState {
                    syndrome,
                    logical: Vec::new(),
                };
                for i in 0..3 {
                    x_d_sets[i].insert(rule.step(&st, &x_d[i]).2);
                    z_d_sets[i].insert(rule.step(&st, &z_d[i]).2);
                    z_h0_sets[i].insert(rule.step(&st, &z_h0[i]).2);
                }
            }

            let expected_xd: BTreeSet<i64> = [-2, 0, 2].into_iter().collect();
            let expected_zd: BTreeSet<i64> = [-j_i64, j_i64].into_iter().collect();
            let expected_zh0: BTreeSet<i64> = [-2 * j_i64, 0, 2 * j_i64].into_iter().collect();

            for i in 0..3 {
                assert_eq!(x_d_sets[i], expected_xd);
                assert_eq!(z_d_sets[i], expected_zd);
                assert_eq!(z_h0_sets[i], expected_zh0);
            }
        }

        // Exact 2^12 x 2^12 matrix element parity across ALL 4096 eigenbasis states for J = 2
        let terms = build_cylinder_l3_w1_terms(2);
        let rule = DeltaQRule::from_weighted_terms(12, &terms).unwrap();
        let tab = rule.tableau();
        let (psi_00, nsq_00) = project_zero_zero_state(tab);
        assert!(nsq_00 > 0);

        let stab_vecs: Vec<SymplecticVec> = tab
            .stabilizers()
            .iter()
            .map(|(p, w)| SymplecticVec::from_pauli_word(12, w, *p).unwrap())
            .collect();
        let destab_vecs: Vec<SymplecticVec> = tab
            .destabilizers()
            .iter()
            .map(|(p, w)| SymplecticVec::from_pauli_word(12, w, *p).unwrap())
            .collect();
        let term_vecs: Vec<(i64, SymplecticVec)> = terms
            .iter()
            .map(|t| {
                (
                    t.weight as i64,
                    SymplecticVec::from_pauli_word(12, &t.word, t.phase).unwrap(),
                )
            })
            .collect();

        let composite_word =
            PauliWord::from_factors([(0, PauliAxis::X), (3, PauliAxis::Y), (6, PauliAxis::Z)]).1;
        let test_ops: Vec<(Phase, PauliWord)> = vec![
            (Phase::One, PauliWord::single(0, PauliAxis::X)),
            (Phase::One, PauliWord::single(0, PauliAxis::Z)),
            (Phase::One, PauliWord::single(3, PauliAxis::Z)),
            (Phase::I, composite_word),
        ];
        let prepared_ops: Vec<(SymplecticVec, PauliDecomp, SymplecticVec)> = test_ops
            .iter()
            .map(|(ph, w)| {
                let pv = SymplecticVec::from_pauli_word(12, w, *ph).unwrap();
                let dec = tab.decompose_phased(*ph, w);
                let mut flip_only = dec.clone();
                flip_only.phase = Phase::One;
                flip_only.stabilizer_bits.fill(false);
                flip_only.logical_z_bits.fill(false);
                let w_flip = tab.recompose_symplectic(&flip_only);
                (pv, dec, w_flip)
            })
            .collect();

        let dim = 1usize << 12;
        let mut cur_psi = psi_00;
        let mut tmp_psi = vec![(0, 0); dim];
        let mut flip_psi = vec![(0, 0); dim];
        let mut h0_acc = vec![(0, 0); dim];
        let mut prev_gray = 0usize;

        for t in 0..dim {
            let gray = t ^ (t >> 1);
            if t > 0 {
                let diff_bit = (gray ^ prev_gray).trailing_zeros() as usize;
                apply_pauli_spin_basis(12, &destab_vecs[diff_bit], &cur_psi, &mut tmp_psi);
                std::mem::swap(&mut cur_psi, &mut tmp_psi);
                prev_gray = gray;
            }
            assert_eq!(norm_sq_vec(&cur_psi), nsq_00);

            let syndrome: Vec<bool> = (0..12).map(|b| ((gray >> b) & 1) != 0).collect();
            let state = StabilizerState {
                syndrome,
                logical: Vec::new(),
            };

            // Verify S_j |s> == (-1)^{s_j} |s> on every state (proves orthogonality & eigenvalue)
            for (j, sj) in stab_vecs.iter().enumerate() {
                apply_pauli_spin_basis(12, sj, &cur_psi, &mut tmp_psi);
                let sign = if state.syndrome[j] { -1 } else { 1 };
                for (got, &orig) in tmp_psi.iter().zip(cur_psi.iter()) {
                    assert_eq!(*got, (sign * orig.0, sign * orig.1));
                }
            }

            // Verify H_0^{spin} |s> == energy_h0(s) |s>
            h0_acc.fill((0, 0));
            for (w_t, tv) in &term_vecs {
                apply_pauli_spin_basis(12, tv, &cur_psi, &mut tmp_psi);
                for (acc, &v) in h0_acc.iter_mut().zip(tmp_psi.iter()) {
                    acc.0 -= w_t * v.0;
                    acc.1 -= w_t * v.1;
                }
            }
            let e_expected = rule.energy_h0(&state);
            for (got, &orig) in h0_acc.iter().zip(cur_psi.iter()) {
                assert_eq!(*got, (e_expected * orig.0, e_expected * orig.1));
            }

            // Verify P^{spin} |s> == action_phase * |s ^ a> across all 4096 columns
            for (pv, dec, w_flip) in &prepared_ops {
                apply_pauli_spin_basis(12, pv, &cur_psi, &mut tmp_psi);
                apply_pauli_spin_basis(12, w_flip, &cur_psi, &mut flip_psi);
                let (_, action_phase) = StabilizerTableau::apply_decomp(&state, dec);
                let ph_c = phase_to_c(action_phase);
                for (&got, &target_basis) in tmp_psi.iter().zip(flip_psi.iter()) {
                    assert_eq!(got, cmul(ph_c, target_basis));
                }
            }
        }
    }

    fn build_torus_2x2_terms(flip_a11_sign: bool) -> Vec<HamiltonianTerm> {
        let h = |x: usize, y: usize| (y * 2 + x) as u32;
        let u = |x: usize, y: usize| (4 + y * 2 + x) as u32;

        let mut terms = Vec::with_capacity(8);
        for x in 0..2 {
            for y in 0..2 {
                let (ph, w) = PauliWord::from_factors([
                    (h(0, y), PauliAxis::X),
                    (h(1, y), PauliAxis::X),
                    (u(x, 0), PauliAxis::X),
                    (u(x, 1), PauliAxis::X),
                ]);
                let phase = if flip_a11_sign && x == 1 && y == 1 {
                    ph.neg()
                } else {
                    ph
                };
                terms.push(HamiltonianTerm {
                    phase,
                    word: w,
                    weight: 2,
                });
            }
        }
        for x in 0..2 {
            for y in 0..2 {
                let (ph, w) = PauliWord::from_factors([
                    (h(x, 0), PauliAxis::Z),
                    (h(x, 1), PauliAxis::Z),
                    (u(0, y), PauliAxis::Z),
                    (u(1, y), PauliAxis::Z),
                ]);
                terms.push(HamiltonianTerm {
                    phase: ph,
                    word: w,
                    weight: 1,
                });
            }
        }
        terms
    }

    fn verify_torus_dense_256_matrix_parity(rule: &DeltaQRule, terms: &[HamiltonianTerm]) {
        let tab = rule.tableau();
        let n = tab.n_qubits();
        assert_eq!(n, 8);
        let dim = 1usize << n;
        let (psi_00, nsq_00) = project_zero_zero_state(tab);
        assert!(nsq_00 > 0);

        let destab_vecs: Vec<SymplecticVec> = tab
            .destabilizers()
            .iter()
            .map(|(p, w)| SymplecticVec::from_pauli_word(n, w, *p).unwrap())
            .collect();
        let logx_vecs: Vec<SymplecticVec> = tab
            .logicals()
            .iter()
            .map(|((xp, xw), _)| SymplecticVec::from_pauli_word(n, xw, *xp).unwrap())
            .collect();

        // Build full 256 x 256 basis matrix U where column col is |s, l> in spin basis.
        let r = tab.rank();
        let k = tab.n_logical();
        let mut basis_cols: Vec<Vec<C>> = Vec::with_capacity(dim);
        let mut scratch = vec![(0, 0); dim];
        for col in 0..dim {
            let mut v = psi_00.clone();
            // The index addresses several parallel tables.
            #[allow(clippy::needless_range_loop)]
            for j in 0..r {
                if ((col >> j) & 1) != 0 {
                    apply_pauli_spin_basis(n, &destab_vecs[j], &v, &mut scratch);
                    std::mem::swap(&mut v, &mut scratch);
                }
            }
            // The index addresses several parallel tables.
            #[allow(clippy::needless_range_loop)]
            for m in 0..k {
                if ((col >> (r + m)) & 1) != 0 {
                    apply_pauli_spin_basis(n, &logx_vecs[m], &v, &mut scratch);
                    std::mem::swap(&mut v, &mut scratch);
                }
            }
            assert_eq!(norm_sq_vec(&v), nsq_00);
            basis_cols.push(v);
        }

        // Verify orthonormality U^\dagger U == nsq_00 * I_256
        for i in 0..dim {
            for j in 0..dim {
                let mut dot = (0i128, 0i128);
                for row in 0..dim {
                    let a = cconj(basis_cols[i][row]);
                    let b = basis_cols[j][row];
                    dot.0 += i128::from(a.0) * i128::from(b.0) - i128::from(a.1) * i128::from(b.1);
                    dot.1 += i128::from(a.0) * i128::from(b.1) + i128::from(a.1) * i128::from(b.0);
                }
                let expected = if i == j { (nsq_00, 0) } else { (0, 0) };
                assert_eq!(dot, expected, "orthonormality failed at ({i}, {j})");
            }
        }

        let decode_col = |col: usize| -> StabilizerState {
            StabilizerState {
                syndrome: (0..r).map(|j| ((col >> j) & 1) != 0).collect(),
                logical: (0..k).map(|m| ((col >> (r + m)) & 1) != 0).collect(),
            }
        };
        let encode_state = |st: &StabilizerState| -> usize {
            let mut col = 0usize;
            for (j, &b) in st.syndrome.iter().enumerate() {
                if b {
                    col |= 1usize << j;
                }
            }
            for (m, &b) in st.logical.iter().enumerate() {
                if b {
                    col |= 1usize << (r + m);
                }
            }
            col
        };

        // Check H_0 dense 256 x 256 parity: U^\dagger H_0 U == nsq_00 * diag(energy_h0)
        let term_vecs: Vec<(i64, SymplecticVec)> = terms
            .iter()
            .map(|t| {
                (
                    t.weight as i64,
                    SymplecticVec::from_pauli_word(n, &t.word, t.phase).unwrap(),
                )
            })
            .collect();
        let mut h0_cols = vec![vec![(0, 0); dim]; dim];
        for (col, basis_col) in basis_cols.iter().enumerate() {
            for (w_t, tv) in &term_vecs {
                apply_pauli_spin_basis(n, tv, basis_col, &mut scratch);
                for (row, &val) in scratch.iter().enumerate() {
                    h0_cols[col][row].0 -= w_t * val.0;
                    h0_cols[col][row].1 -= w_t * val.1;
                }
            }
        }
        // The index addresses several parallel tables.
        #[allow(clippy::needless_range_loop)]
        for i in 0..dim {
            let st_i = decode_col(i);
            let e_i = i128::from(rule.energy_h0(&st_i));
            // The index addresses several parallel tables.
            #[allow(clippy::needless_range_loop)]
            for j in 0..dim {
                let mut dot = (0i128, 0i128);
                for row in 0..dim {
                    let a = cconj(basis_cols[i][row]);
                    let b = h0_cols[j][row];
                    dot.0 += i128::from(a.0) * i128::from(b.0) - i128::from(a.1) * i128::from(b.1);
                    dot.1 += i128::from(a.0) * i128::from(b.1) + i128::from(a.1) * i128::from(b.0);
                }
                let expected = if i == j { (nsq_00 * e_i, 0) } else { (0, 0) };
                assert_eq!(dot, expected, "H0 matrix mismatch at ({i}, {j})");
            }
        }

        // Check full 256 x 256 U^\dagger M_spin(P) U == nsq_00 * M_stab(P) on all basis & test operators
        let mut test_ops: Vec<(Phase, PauliWord)> = Vec::new();
        test_ops.extend(tab.stabilizers().iter().cloned());
        test_ops.extend(tab.destabilizers().iter().cloned());
        for (xbar, zbar) in tab.logicals() {
            test_ops.push(xbar.clone());
            test_ops.push(zbar.clone());
        }
        test_ops.push((Phase::One, PauliWord::single(2, PauliAxis::Z))); // Z_{h_{0,1}}
        test_ops.push((Phase::One, PauliWord::single(3, PauliAxis::X))); // X_{h_{1,1}}
        test_ops.push((
            Phase::I,
            PauliWord::from_factors([(0, PauliAxis::Y), (3, PauliAxis::Z), (5, PauliAxis::X)]).1,
        ));

        for (op_idx, (ph, w)) in test_ops.iter().enumerate() {
            let pv = SymplecticVec::from_pauli_word(n, w, *ph).unwrap();
            let decomp = tab.decompose_phased(*ph, w);
            for (j, basis_j) in basis_cols.iter().enumerate() {
                apply_pauli_spin_basis(n, &pv, basis_j, &mut scratch);
                let st_j = decode_col(j);
                let (next_st, act_ph) = StabilizerTableau::apply_decomp(&st_j, &decomp);
                let target_i = encode_state(&next_st);
                let ph_c = phase_to_c(act_ph);
                let expected_nz = (nsq_00 * i128::from(ph_c.0), nsq_00 * i128::from(ph_c.1));

                for (i, basis_i) in basis_cols.iter().enumerate() {
                    let mut dot = (0i128, 0i128);
                    for row in 0..dim {
                        let a = cconj(basis_i[row]);
                        let b = scratch[row];
                        dot.0 +=
                            i128::from(a.0) * i128::from(b.0) - i128::from(a.1) * i128::from(b.1);
                        dot.1 +=
                            i128::from(a.0) * i128::from(b.1) + i128::from(a.1) * i128::from(b.0);
                    }
                    let expected = if i == target_i { expected_nz } else { (0, 0) };
                    assert_eq!(dot, expected, "op[{op_idx}] matrix mismatch at ({i}, {j})");
                }
            }
        }
    }

    #[test]
    fn torus_2x2_redundant_and_signed_stabilizers_and_dense_256_parity() {
        // Unsigned 2x2 torus: 8 qubits, 8 terms, rank 6, 2 logical qubits
        let terms = build_torus_2x2_terms(false);
        let rule = DeltaQRule::from_weighted_terms(8, &terms).unwrap();
        let tab = rule.tableau();

        tab.verify_axioms().unwrap();
        assert_eq!(tab.rank(), 6);
        assert_eq!(tab.n_logical(), 2);
        assert_eq!(rule.epsilon_0(), 2);
        assert_eq!(rule.e_ref(), -12);

        // Redundant relations: prod A_v = +I (term 3), prod B_p = +I (term 7)
        let r3 = &rule.terms()[3];
        assert!(!r3.sign_flip);
        assert_eq!(r3.dep_mask.iter().filter(|&&b| b).count(), 3);
        let r7 = &rule.terms()[7];
        assert!(!r7.sign_flip);
        assert_eq!(r7.dep_mask.iter().filter(|&&b| b).count(), 3);

        // Dynamic DeltaQ on operators touching redundant stabilizers:
        // Z_{h_{0,1}} (site 2) flips A_{0,1} and redundant A_{1,1}, each cost 2 -> {-4, 0, 4}
        let z_h01 = PauliWord::single(2, PauliAxis::Z);
        let mut dq_zh01 = BTreeSet::new();
        // X_{h_{1,1}} (site 3) flips B_{1,0} and redundant B_{1,1}, each cost 1 -> {-2, 0, 2}
        let x_h11 = PauliWord::single(3, PauliAxis::X);
        let mut dq_xh11 = BTreeSet::new();
        for s_idx in 0..(1usize << 6) {
            let st = StabilizerState {
                syndrome: (0..6).map(|b| ((s_idx >> b) & 1) != 0).collect(),
                logical: vec![false, false],
            };
            dq_zh01.insert(rule.step(&st, &z_h01).2);
            dq_xh11.insert(rule.step(&st, &x_h11).2);
        }
        assert_eq!(dq_zh01, [-4, 0, 4].into_iter().collect());
        assert_eq!(dq_xh11, [-2, 0, 2].into_iter().collect());

        // Logical operators preserve Q (DeltaQ == 0)
        let st0 = rule.zero_state();
        for (xbar, zbar) in tab.logicals() {
            assert_eq!(rule.step_phased(&st0, xbar.0, &xbar.1).2, 0);
            assert_eq!(rule.step_phased(&st0, zbar.0, &zbar.1).2, 0);
        }

        verify_torus_dense_256_matrix_parity(&rule, &terms);

        // Signed redundant stabilizer: replace A_{1,1} with -A_{1,1}
        let signed_terms = build_torus_2x2_terms(true);
        let signed_rule = DeltaQRule::from_weighted_terms(8, &signed_terms).unwrap();
        signed_rule.tableau().verify_axioms().unwrap();
        assert!(signed_rule.terms()[3].sign_flip);
        assert_eq!(signed_rule.energy_q(&signed_rule.zero_state()), 2);
        verify_torus_dense_256_matrix_parity(&signed_rule, &signed_terms);
    }

    #[test]
    fn non_commuting_and_non_hermitian_generators_rejected() {
        let x0 = PauliWord::single(0, PauliAxis::X);
        let z0 = PauliWord::single(0, PauliAxis::Z);
        assert!(
            StabilizerTableau::from_generators(1, &[(Phase::One, x0.clone()), (Phase::One, z0)])
                .is_err()
        );
        assert!(StabilizerTableau::from_generators(1, &[(Phase::I, x0)]).is_err());
    }
}
