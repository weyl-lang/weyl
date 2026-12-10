//! The vacuum block evaluated by KIR operators alone.
//!
//! [`vacuum_energy_by_kir`] computes the same per-cell vacuum energy as
//! [`super::vacuum_energy_series`], with none of its search machinery: the perturbation is
//! loaded as an operator stream in stabilizer coordinates, and `T(m)` is applied to the
//! vacuum one factor at a time as `Apply` followed by `Project` onto the `Q` the factor
//! must produce. No reachability pruning, no compacted coordinates, no residue
//! accumulators: every intermediate state vector is a normalized term stream. It shares
//! the model (`Dynamics`) and the coefficient trie with the search, and nothing else, so
//! agreement between the two is a differential test of both. It
//! is exponentially slower and meant for low orders.

use weyl_cas::{
    CasError, KirMachine, KirOp, KirStats, KirValue, Layout, MemBudget, QTerm, Sector, Source,
    SourceRef, SpillDir, StreamId, TermSink, VecTermSink,
};
use weyl_num::{Fp, PRIMES_63, PrimeId};

use super::*;

/// [`SourceRef::template_index`] of the whole perturbation on the strip.
const ALL_OPERATORS: usize = 0;
/// [`SourceRef::template_index`] of the perturbation operators anchored in cell 0.
const CELL_ZERO_OPERATORS: usize = 1;

fn le_bytes(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The perturbation of a strip as KIR operator terms.
struct StripSource<'a> {
    dyn_: &'a Dynamics,
    layout: &'a Layout,
    primes: &'a [PrimeId],
}

impl Source for StripSource<'_> {
    fn load(&self, src: &SourceRef, sink: &mut dyn TermSink<Fp>) -> Result<(), CasError> {
        let state_words = self.dyn_.words - 1;
        for op in &self.dyn_.ops {
            match src.template_index {
                ALL_OPERATORS => {}
                CELL_ZERO_OPERATORS if op.cell == 0 => {}
                CELL_ZERO_OPERATORS => continue,
                other => return Err(CasError::Source(format!("no operator set {other}"))),
            }
            let mut exponents = vec![0u8; self.layout.vars.len()];
            if !exponents.is_empty() {
                let var = (op.exponent.trailing_zeros() - EXP_SHIFT) / EXP_BITS;
                exponents[var as usize] = 1;
            }
            // i^phase: the odd part is the imaginary flag, the rest a sign.
            let negate = op.phase & 2 != 0;
            let coeff: Vec<Fp> = self
                .primes
                .iter()
                .map(|&p| {
                    let c = Fp::new(residue_i128(op.num, p.modulus()), p);
                    if negate { -c } else { c }
                })
                .collect();
            let mono = self.layout.operator_mono(
                &exponents,
                &le_bytes(&op.flip[..state_words]),
                &le_bytes(&op.sign[..state_words]),
            );
            sink.push_flagged(&coeff, &mono, op.phase & 1 != 0);
        }
        Ok(())
    }
}

/// The per-cell vacuum energy from KIR operators, and the work it took.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KirVacuum {
    pub vars: Vec<SmolStr>,
    /// Nonzero coefficients by monomial, orders `1..=reached`.
    pub terms: BTreeMap<Vec<u32>, Rational>,
    pub reached: u32,
    pub stats: KirStats,
}

struct Walk<'a, 'm> {
    machine: KirMachine<'m>,
    trie: &'a [TrieNode],
    primes: &'a [PrimeId],
    monomials: &'a [Vec<u32>],
    all: StreamId,
    first: StreamId,
    zero_state: Vec<u8>,
    /// `[monomial · n_primes + prime]`, real and imaginary.
    re: Vec<Fp>,
    im: Vec<Fp>,
}

impl Walk<'_, '_> {
    fn exponent_bytes(&self, mono: &[u32]) -> Vec<u8> {
        if self.machine.layout().vars.is_empty() {
            Vec::new()
        } else {
            mono.iter().map(|&e| e as u8).collect()
        }
    }

    /// `states` is `T_{m_j} ⋯ T_{m_1}|0⟩` for the trie path to `node`, all of it at `q`.
    fn visit(&mut self, node: usize, depth: u32, states: StreamId, q: i64) -> Result<(), CasError> {
        let np = self.primes.len();
        if let Some(leaf) = &self.trie[node].leaf {
            for (mi, mono) in self.monomials.iter().enumerate() {
                let (re, im) = self.machine.amplitude(
                    states,
                    &self.exponent_bytes(mono),
                    &self.zero_state,
                    self.primes,
                )?;
                for i in 0..np {
                    let weight = Fp::new(leaf[i], self.primes[i]);
                    self.re[mi * np + i] = self.re[mi * np + i] + weight * re[i];
                    self.im[mi * np + i] = self.im[mi * np + i] + weight * im[i];
                }
            }
        }
        let children = self.trie[node].children.clone();
        if children.is_empty() {
            return Ok(());
        }
        // Translation invariance: the first operator is pinned to cell 0.
        let operators = if depth == 0 { self.first } else { self.all };
        let applied = self.machine.run(&KirOp::Apply(operators, states))?;
        for (n, child) in children {
            let target = q + i64::from(n);
            let Ok(target_q) = u32::try_from(target) else {
                continue;
            };
            // T_n: the part of the result whose Q changed by n.
            let projected = self.machine.run(&KirOp::Project(
                applied,
                Sector {
                    label: format!("Q = {target}"),
                    quasiparticle_number: Some(target_q),
                },
            ))?;
            if !self.machine.stream(projected)?.is_empty() {
                self.visit(child, depth + 1, projected, target)?;
            }
            self.machine.release(projected);
        }
        self.machine.release(applied);
        Ok(())
    }
}

/// Evaluate the per-cell vacuum energy through `max_order` with KIR operators only.
pub fn vacuum_energy_by_kir(
    sir: &SirModel,
    lattice: &Lattice,
    roles: &ParamRoles,
    max_order: u32,
    tables: &PcutExpansion,
    opts: &EvalOpts,
) -> Result<KirVacuum, ClusterError> {
    let stream_err = |e: CasError| ClusterError::Stream(e.to_string());
    let max_order = max_order.min(tables.max_order());
    let size = StripSize::for_order(sir, roles, max_order);
    let prep = prepare(sir, lattice, roles, size, max_order)?;
    let dyn_ = &prep.models[0].1;
    let state_words = dyn_.words - 1;
    let layout = Layout {
        vars: if roles.vars.len() > 1 {
            roles.vars.clone()
        } else {
            Vec::new()
        },
        state_bytes: state_words * 8,
    };
    let q_terms: Vec<QTerm> = dyn_
        .terms
        .iter()
        .map(|t| QTerm {
            dep: le_bytes(&t.dep[..state_words]),
            sign_flip: t.sign_flip,
            cost: t.cost,
        })
        .collect();
    let budget = MemBudget {
        max_bytes: opts.mem_bytes.map_or(MemBudget::default().max_bytes, |b| {
            b.min(usize::MAX as u64) as usize
        }),
    };
    let spill = SpillDir {
        path: opts.spill.clone(),
    };

    let mut terms = BTreeMap::new();
    let mut stats = KirStats::default();
    let mut reached = 0;
    for k in 1..=max_order {
        if opts.deadline.is_some_and(|d| Instant::now() > d) {
            break;
        }
        let plan = OrderPlan::new(&prep, tables, k, opts)?;
        let primes: Vec<PrimeId> = plan
            .moduli
            .iter()
            .map(|m| {
                PRIMES_63
                    .iter()
                    .position(|p| p == m)
                    .map(|i| PrimeId(i as u16))
                    .ok_or_else(|| ClusterError::Overflow("a prime outside the table".to_string()))
            })
            .collect::<Result<_, _>>()?;
        let np = primes.len();
        let source = StripSource {
            dyn_,
            layout: &layout,
            primes: &primes,
        };
        let mut machine = KirMachine::new(
            layout.clone(),
            q_terms.clone(),
            &source,
            np,
            budget,
            spill.clone(),
        )
        .with_threads(opts.workers());
        let load = |index: usize| {
            KirOp::Load(SourceRef {
                model_name: sir.name.clone(),
                template_index: index,
            })
        };
        let all = machine.run(&load(ALL_OPERATORS)).map_err(stream_err)?;
        let first = machine
            .run(&load(CELL_ZERO_OPERATORS))
            .map_err(stream_err)?;
        let zero_state = vec![0u8; layout.state_bytes];
        let mut root = VecTermSink::new(np);
        let one: Vec<Fp> = primes.iter().map(|&p| Fp::one_in(p)).collect();
        root.push(
            &one,
            &layout.state_mono(&vec![0u8; layout.vars.len()], &zero_state),
        );
        let root = machine.insert(root.finish()).map_err(stream_err)?;

        let zeros: Vec<Fp> = plan
            .monomials
            .iter()
            .flat_map(|_| primes.iter().map(|&p| Fp::zero_in(p)))
            .collect();
        let mut walk = Walk {
            machine,
            trie: &plan.trie,
            primes: &primes,
            monomials: &plan.monomials,
            all,
            first,
            zero_state,
            re: zeros.clone(),
            im: zeros,
        };
        walk.visit(0, 0, root, 0).map_err(stream_err)?;

        // The amplitudes carry a factor denominator^k: residues of D_k · value follow
        // after dividing it out. They go back through the machine as one last stream.
        let unscale: Vec<Fp> = primes
            .iter()
            .map(|&p| {
                let d = Fp::new(residue_i128(dyn_.denominator, p.modulus()), p);
                let inv = weyl_num::Field::inv(d).ok_or_else(|| {
                    ClusterError::Overflow(format!(
                        "the coefficient denominator {} vanishes modulo the prime {}",
                        dyn_.denominator,
                        p.modulus()
                    ))
                })?;
                Ok((0..k).fold(Fp::one_in(p), |acc, _| acc * inv))
            })
            .collect::<Result<_, ClusterError>>()?;
        let mut result = VecTermSink::new(np);
        for (mi, mono) in plan.monomials.iter().enumerate() {
            let scaled = |v: &[Fp]| -> Vec<Fp> {
                v[mi * np..(mi + 1) * np]
                    .iter()
                    .zip(&unscale)
                    .map(|(x, u)| *x * *u)
                    .collect()
            };
            let exponents = walk.exponent_bytes(mono);
            result.push_flagged(&scaled(&walk.re), &exponents, false);
            result.push_flagged(&scaled(&walk.im), &exponents, true);
        }
        let mut machine = walk.machine;
        machine.set_denominator(plan.bound.denominator.clone());
        let result = machine.insert(result.finish()).map_err(stream_err)?;
        let KirValue::Table(table) = machine
            .exec(&KirOp::Reconstruct(result))
            .map_err(stream_err)?
        else {
            return Err(ClusterError::Stream(
                "reconstruction returned a stream".to_string(),
            ));
        };
        for term in table {
            if term.imaginary {
                return Err(ClusterError::Stabilizer(format!(
                    "the order-{k} vacuum energy has imaginary part {}; the perturbation is not Hermitian",
                    term.value
                )));
            }
            let mono: Vec<u32> = if layout.vars.is_empty() {
                vec![k]
            } else {
                term.mono.iter().map(|&e| u32::from(e)).collect()
            };
            terms.insert(mono, term.value);
        }
        let s = machine.stats();
        stats.ops += s.ops;
        stats.terms_peak = stats.terms_peak.max(s.terms_peak);
        stats.terms_total += s.terms_total;
        stats.spill_bytes += s.spill_bytes;
        stats.normalize_ms += s.normalize_ms;
        reached = k;
    }
    Ok(KirVacuum {
        vars: roles.vars.clone(),
        terms,
        reached,
        stats,
    })
}
