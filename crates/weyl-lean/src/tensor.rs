//! Closed tensor-network obligations in addition to individual contractions.
//! Only mathematical inputs and witnesses cross the Rust/Lean boundary.
use crate::lean::{LeanProject, decide};
use crate::modular::{category_source, double_source, entry, twist_table};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};
use weyl_group::FinGroup;
use weyl_num::{Cyclotomic, cyclotomic_polynomial};
use weyl_topo::{
    Cocycle, GroupCohomology, NCocycle, QuantumDouble, StringNetPeps, condensation::ModularCategory,
};

const TENSOR: &str = include_str!("../../../lean/TensorCheck.lean");
const TWIST: &str = include_str!("../../../lean/TwistCheck.lean");

#[derive(Clone, Debug)]
struct Boundary {
    left: Vec<u32>,
    right: Vec<u32>,
    full: bool,
    expected: usize,
}

type File = (String, Vec<String>);

#[derive(Clone, Debug, Default)]
pub struct Obligations {
    proofs: Vec<File>,
    pub open: Vec<String>,
    boundaries: BTreeMap<Vec<u32>, (FinGroup, Vec<Boundary>)>,
}

fn exponent(x: &Cyclotomic) -> Result<u32, String> {
    (0..x.order())
        .find(|&k| Cyclotomic::root(x.order(), i64::from(k)) == *x)
        .ok_or_else(|| "tensor coefficient is not a power of the given root".into())
}

impl Obligations {
    pub fn verify(&self) -> Result<(), String> {
        let project = LeanProject::discover();
        for file in self.files() {
            let (source, names) = file?;
            project.certify(&source, &names)?;
        }
        Ok(())
    }

    pub fn files(&self) -> impl Iterator<Item = Result<File, String>> + '_ {
        self.proofs.iter().cloned().map(Ok).chain(
            self.boundaries
                .values()
                .map(|(g, claims)| boundary_source(g, claims)),
        )
    }

    pub fn boundary(
        &mut self,
        g: &FinGroup,
        left: &[u32],
        right: &[u32],
        full: bool,
        expected: usize,
    ) {
        self.boundaries
            .entry(g.mul.clone())
            .or_insert_with(|| (g.clone(), vec![]))
            .1
            .push(Boundary {
                left: left.to_vec(),
                right: right.to_vec(),
                full,
                expected,
            });
    }

    pub fn circuit(
        &mut self,
        circuit: &weyl_topo::LuCircuit,
        summary: &weyl_topo::LuCircuitSummary,
    ) {
        let layers: Vec<Vec<_>> = circuit
            .layers
            .iter()
            .map(|layer| {
                layer
                    .gates
                    .iter()
                    .map(|gate| (&gate.sites, gate.op.sites(), gate.op.order(), gate.op.dim()))
                    .collect()
            })
            .collect();
        let mut source = include_str!("../../../lean/CircuitCheck.lean").to_owned();
        let mut names = vec![];
        decide(
            &mut source,
            &mut names,
            "circuitLayout".into(),
            &format!(
                "circuitShape {layers:?} {} {}",
                summary.depth, summary.max_support
            ),
        );
        self.proofs.push((source, names));
    }

    pub fn associator(
        &mut self,
        peps: &StringNetPeps,
        h3: &GroupCohomology,
        omega: &NCocycle,
        class: &[u32],
    ) -> Result<(), String> {
        let g = h3.group();
        let n = peps.data.n;
        if omega.den != n || omega.degree != 3 || peps.mpos.len() != g.order as usize {
            return Err("inconsistent MPO field, degree or group order".into());
        }
        let mut source = format!(
            "{}\n{TWIST}\n{TENSOR}\n{}\nopen ModularCheck\nset_option maxHeartbeats 8000000\nset_option maxRecDepth 16384\n",
            include_str!("../../../lean/ModularCheck.lean"),
            include_str!("../../../lean/AnomalyCheck.lean")
        );
        let mut names = vec![];
        let rep =
            crate::anomaly::representative(h3, class, "representative", &mut source, &mut names)?;
        let primitive = h3
            .equivalence_witness(omega, &rep)?
            .ok_or("missing MPO cohomology witness")?;
        let p = cyclotomic_polynomial(n);
        let mut cells = vec![];
        for (a, mpo) in peps.mpos.iter().enumerate() {
            for (key, x) in &mpo.entries {
                if key.first() != Some(&a) {
                    return Err("incorrect MPO label".into());
                }
                cells.push(format!("⟨{key:?}, {}, {}⟩", entry(n, x)?, exponent(x)?));
            }
        }
        writeln!(
            source,
            "def mpo : PointedMPO := ⟨{}, {:?}, #{:?}, #[{}]⟩",
            twist_table(g, omega),
            &p[..p.len() - 1],
            g.inv,
            cells.join(",")
        )
        .unwrap();
        decide(
            &mut source,
            &mut names,
            "associatorValid".into(),
            "mpo.valid",
        );
        decide(
            &mut source,
            &mut names,
            "associatorClass".into(),
            &format!(
                "mpo.w.equivalent representative {} 3",
                twist_table(g, &primitive)
            ),
        );
        self.proofs.push((source, names));
        Ok(())
    }

    /// Compare multiplicities in a common phase lattice, without choosing a
    /// labelling of anyons or a common coefficient-field implementation.
    pub fn separate(
        &mut self,
        left: &ModularCategory,
        right: &ModularCategory,
    ) -> Result<(), String> {
        let mut source = String::from("import Std\n");
        let mut names = Vec::new();
        for (scope, phase) in [("PhaseA", left), ("PhaseB", right)] {
            let (proof, goals) = category_source(phase, &[]).map_err(|e| format!("{e:?}"))?;
            writeln!(
                source,
                "namespace {scope}\n{}",
                proof.trim_start_matches("import Std")
            )
            .unwrap();
            writeln!(source, "end {scope}").unwrap();
            names.extend(goals.into_iter().map(|s| format!("{scope}.{s}")));
        }
        let equality = if left.t.len() != right.t.len() {
            "PhaseA.table.d.size = PhaseB.table.d.size"
        } else {
            source.push_str(include_str!("../../../lean/PhaseCheck.lean"));
            for (label, table, values) in [
                ("left", "PhaseA.table", &left.t),
                ("right", "PhaseB.table", &right.t),
            ] {
                let exps = values.iter().map(exponent).collect::<Result<Vec<_>, _>>()?;
                writeln!(source, "def {label}Spins : List Nat := {exps:?}").unwrap();
                decide(
                    &mut source,
                    &mut names,
                    format!("{label}Spectrum"),
                    &format!("rootExponents {table}.n {table}.p {table}.t {label}Spins"),
                );
            }
            "(leftSpins.map (· * PhaseB.table.n)).Perm (rightSpins.map (· * PhaseA.table.n))"
        };
        writeln!(
            source,
            "theorem separated : ¬ ({equality}) := by decide +kernel
#print axioms separated
-- Open: physical local-unitary equivalence must preserve the compared invariant."
        )
        .unwrap();
        names.push("separated".into());
        self.open.push(format!("LU preservation of {equality}"));
        self.proofs.push((source, names));
        Ok(())
    }
}

fn boundary_source(g: &FinGroup, claims: &[Boundary]) -> Result<File, String> {
    let groups: Vec<_> = claims
        .iter()
        .filter(|c| c.full)
        .flat_map(|c| [c.left.clone(), c.right.clone()])
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut vectors = Vec::new();
    let (mut source, mut names) = if groups.is_empty() {
        // The trivial-holonomy projector does not require D(G). In particular,
        // large abelian G need not construct the |G|² by |G|² modular matrix.
        let source = format!(
            "{}\n{TWIST}\nopen ModularCheck\nset_option maxHeartbeats 8000000\nset_option maxRecDepth 16384\ndef groupData : DoubleTable := ⟨#{:?}, #{:?}, #[]⟩\n",
            include_str!("../../../lean/ModularCheck.lean"),
            g.mul,
            g.inv
        );
        (source, vec![])
    } else {
        let double = QuantumDouble::new(g.clone())?;
        for k in &groups {
            vectors.push(double.multiplicities(k, &Cocycle::trivial(k.len() as u32))?);
        }
        double_source(&double, &groups, &vectors)?
    };
    writeln!(source, "{TENSOR}").unwrap();
    if groups.is_empty() {
        decide(
            &mut source,
            &mut names,
            "groupValid".into(),
            "(let g := groupData; let t : Twist := ⟨g.inv.size, g.prod, 1, #[]⟩; t.group && (List.range t.n).all fun x => g.inv[x]! < t.n && t.mul x g.inv[x]! == 0)",
        );
    }
    for (i, c) in claims.iter().enumerate() {
        decide(
            &mut source,
            &mut names,
            format!("boundaryRank{i}"),
            &format!(
                "groupData.rank {:?} {:?} {} {}",
                c.left, c.right, c.full, c.expected
            ),
        );
        if c.full {
            let v = &vectors[groups.binary_search(&c.left).unwrap()];
            let w = &vectors[groups.binary_search(&c.right).unwrap()];
            decide(
                &mut source,
                &mut names,
                format!("cylinderDegeneracy{i}"),
                &format!("((List.zipWith Nat.mul {v:?} {w:?}).sum == {})", c.expected),
            );
        }
    }
    Ok((source, names))
}
