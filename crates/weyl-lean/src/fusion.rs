use crate::lean::{LeanProject, decide};
use crate::ribbon::value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use weyl_num::Cyclotomic;
use weyl_topo::double_fusion::FusionWitness;
use weyl_topo::fusion::coordinates::{Coordinates, Rows, Sum};
use weyl_topo::{ExactTensor, GInjectivePeps, LuCircuit, MatrixUnitOp};

type Column = BTreeMap<usize, (Sum, Sum)>;

fn verify(cert: &Coordinates, n: u32) -> Result<(), String> {
    let mut source = String::from(
        "import WeylLib.RibbonCheck\nopen RibbonCheck\nset_option maxHeartbeats 8000000\nset_option maxRecDepth 8192\n",
    );
    let phi = weyl_num::cyclotomic_polynomial(n);
    let unit = cert
        .constants()
        .keys()
        .flat_map(|z| z.coeffs())
        .fold(weyl_num::Rational::one(), |g, q| g.gcd(q));
    let denominator = unit.inv().map_err(|e| e.to_string())?;
    writeln!(
        source,
        "def phi : List Int := {:?}\ndef denominator : Int := {denominator}",
        &phi[..phi.len() - 1]
    )
    .unwrap();
    for (z, i) in cert.constants() {
        let mut entries = Vec::new();
        for q in z.coeffs() {
            let scaled = q * &denominator;
            if !scaled.is_integer() {
                return Err("non-integral scaled contraction coefficient".into());
            }
            entries.push(scaled.to_string());
        }
        writeln!(source, "def c{i} : List Int := [{}]", entries.join(",")).unwrap();
    }
    let terms = cert
        .equations()
        .iter()
        .flat_map(|(l, r)| l.iter().chain(r))
        .collect::<BTreeSet<_>>();
    let degree = terms.iter().map(|t| t.len()).max().unwrap_or(0);
    let mut products = BTreeMap::new();
    for (i, term) in terms.into_iter().enumerate() {
        let Some((first, rest)) = term.split_first() else {
            return Err("empty contraction term".into());
        };
        let mut expr = format!("c{first}");
        for j in rest {
            expr = format!("(mul phi {expr} c{j})");
        }
        if term.len() < degree {
            expr = format!("{expr}.map (· * denominator ^ {})", degree - term.len());
        }
        writeln!(source, "def p{i} : List Int := {expr}").unwrap();
        products.insert(term, format!("p{i}"));
    }
    let side = |terms: &Sum| {
        terms
            .iter()
            .map(|t| products[t].as_str())
            .collect::<Vec<_>>()
            .join(",")
    };
    let mut names = Vec::new();
    let rows = cert.equations().iter().collect::<Vec<_>>();
    for (i, batch) in rows.chunks(128).enumerate() {
        let batch = batch
            .iter()
            .map(|(l, r)| format!("([{}],[{}])", side(l), side(r)))
            .collect::<Vec<_>>();
        writeln!(
            source,
            "def rows{i} : List Contraction := [{}]",
            batch.join(",")
        )
        .unwrap();
        decide(
            &mut source,
            &mut names,
            format!("contractions{i}"),
            &format!("contractions phi.length rows{i}"),
        );
    }
    LeanProject::discover().certify(&source, &names)
}

fn representations(group: &weyl_group::FinGroup, w: &FusionWitness) -> Result<(), String> {
    let n = w.data.n;
    let size = group.order;
    let phi = weyl_num::cyclotomic_polynomial(n);
    let mut source = format!(
        r#"import WeylLib.DoubleSymbols
import Mathlib.Algebra.Group.MinimalAxioms
open WeylLib.Topo.DoubleRep RibbonCheck
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 8192
attribute [local instance high] CyclotomicField.algebra
abbrev K := CyclotomicField {n} ℚ
def z : K := IsCyclotomicExtension.zeta {n} ℚ K
def phi : Value := {:?}
theorem relation : Scalar.eval z phi + z ^ phi.length = 0 := by
  have h : IsPrimitiveRoot z {n} := IsCyclotomicExtension.zeta_spec {n} ℚ K
"#,
        &phi[..phi.len() - 1]
    );
    let mut nonzero = "(one_ne_zero : (1 : K) ≠ 0)".to_string();
    let mut product = "(1 : K)".to_string();
    let polynomial = |d| {
        weyl_num::cyclotomic_polynomial(d)
            .iter()
            .rev()
            .fold("0".to_owned(), |s, c| format!("({c} + z * {s})"))
    };
    for d in (1..n).filter(|d| n.is_multiple_of(*d)) {
        let poly = polynomial(d);
        writeln!(source,"  have nz{d} : ({poly} : K) ≠ 0 := by\n    intro bad\n    apply (show ¬ {n} ∣ {d} by decide)\n    rw [← h.pow_eq_one_iff_dvd]\n    linear_combination ({} : K) * bad", (1..d).filter(|e| d.is_multiple_of(*e)).map(polynomial).fold("1".to_string(),|x,y|format!("{x} * {y}"))).unwrap();
        nonzero = format!("(mul_ne_zero {nonzero} nz{d})");
        product = format!("({product} * {poly})");
    }
    writeln!(source,r#"  apply (mul_eq_zero.mp (show (Scalar.eval z phi + z ^ phi.length) * {product} = 0 from ?_)).resolve_right {nonzero}
  simp only [phi, Scalar.eval, List.length_cons, List.length_nil, Rat.cast_neg, Rat.cast_zero, Rat.cast_one, Rat.cast_ofNat]
  linear_combination h.pow_eq_one
abbrev Label := Fin {size}
def op : Label → Label → Label := fun x y => (#{:?} : Array Label)[x.val * {size} + y.val]!
def rev : Label → Label := fun x => (#{:?} : Array Label)[x.val]!
local instance : Group Label := @Group.ofLeftAxioms Label ⟨op⟩ ⟨rev⟩ ⟨0⟩
  (by decide +kernel) (by decide +kernel) (by decide +kernel)
"#, group.mul,group.inv).unwrap();
    let mut names = Vec::new();
    for (i, module) in w.modules.iter().enumerate() {
        let d = module.dim;
        let mut cells = Vec::new();
        for g in &module.action {
            for col in g {
                let mut dense = vec![value(&Cyclotomic::zero(n)); d];
                for (row, x) in col {
                    dense[*row] = value(x);
                }
                cells.extend(dense);
            }
        }
        writeln!(
            source,
            r#"def entries{i} : Array Value := #[{}]
def cell{i} (g : Label) (j k : Fin {d}) := entries{i}[(g.val * {d} + k.val) * {d} + j.val]!
def action{i} : GradedAction Label K (Fin {d}) :=
  GradedAction.ofTable z phi relation (by decide +kernel)
    (fun j => (#{:?} : Array Label)[j.val]!)
    cell{i}
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
def chart{i} : Coordinates.Chart z phi (action{i}.coordinates (cyclotomicEmbedding {n})) :=
  ⟨cell{i},by decide +kernel,by intros; rfl⟩
#print axioms chart{i}"#,
            cells.join(","),
            module.flux
        )
        .unwrap();
        names.push(format!("chart{i}"));
    }
    for (a, x) in w.modules.iter().enumerate() {
        for (b, y) in w.modules.iter().enumerate() {
            let proj = w.projection(a, b).ok_or("singular fusion decomposition")?;
            let mut offset = 0;
            let (dx, dy) = (x.dim, y.dim);
            writeln!(
                source,
                "def tensor{a}_{b} := chart{a}.tensor chart{b} relation (by decide)"
            )
            .unwrap();
            for (c, z) in w.modules.iter().enumerate() {
                let vertices = &w.vertices[a][b][c];
                let m = vertices.len();
                if m != w.data.multiplicity(a, b, c) {
                    return Err("inconsistent fusion multiplicity".into());
                }
                let dz = z.dim;
                let mut cells = Vec::new();
                let mut dual = Vec::new();
                for v in vertices {
                    dual.extend(proj[offset].iter().map(value));
                    offset += dz;
                    for col in v {
                        let mut dense = vec![value(&Cyclotomic::zero(n)); dx * dy];
                        for (row, t) in col {
                            dense[*row] = value(t);
                        }
                        cells.extend(dense);
                    }
                }
                let id = format!("{a}_{b}_{c}");
                let args = format!(
                    "chart{c} tensor{a}_{b} (Equiv.refl _) finProdFinEquiv.symm (Equiv.refl _) col{id} dual{id} 0"
                );
                writeln!(
                    source,
                    r#"def col{id} (l : Fin {m}) (p : Fin {dx} × Fin {dy}) (i : Fin {dz}) : Value :=
  (#[{}] : Array Value)[((l.val * {dz} + i.val) * {dx} + p.1.val) * {dy} + p.2.val]!
def dual{id} (l : Fin {m}) (p : Fin {dx} × Fin {dy}) : Value :=
  (#[{}] : Array Value)[(l.val * {dx} + p.1.val) * {dy} + p.2.val]!
theorem cert{id} : Coordinates.Chart.Certificate {args} := by
  constructor <;> decide +kernel
#print axioms cert{id}"#,
                    cells.join(","),
                    dual.join(",")
                )
                .unwrap();
                names.push(format!("cert{id}"));
            }
        }
    }
    for (a, pairs) in w.vertices.iter().enumerate() {
        for (b, channels) in pairs.iter().enumerate() {
            for (c, src) in channels.iter().enumerate() {
                let m = src.len();
                let k = w.vertices[b][a][c].len();
                if k != m {
                    return Err("braiding has unequal channel dimensions".into());
                }
                if m == 0 {
                    continue;
                }
                let mut matrix = Vec::new();
                for alpha in 0..m {
                    for beta in 0..m {
                        matrix.push(value(
                            &w.data.r(a, b, c, alpha, beta).map_err(|e| e.to_string())?,
                        ));
                    }
                }
                let id = format!("{a}_{b}_{c}");
                let rev = format!("{b}_{a}_{c}");
                writeln!(
                    source,
                    r#"def table{id} (i j : Fin {m}) : Value :=
  (#[{}] : Array Value)[i.val * {m} + j.val]!
def braid{id} := Coordinates.Chart.braid relation (by decide) chart{a} chart{b}
  (Equiv.refl _) (Equiv.refl _) (Equiv.refl _) chart{c} (Equiv.refl _) 0
  col{id} col{rev} dual{id} dual{rev} cert{id} cert{rev} table{id} (by decide +kernel)
#print axioms braid{id}"#,
                    matrix.join(",")
                )
                .unwrap();
                names.push(format!("braid{id}"));
            }
        }
    }
    LeanProject::discover().certify(&source, &names)
}

pub fn check(group: &weyl_group::FinGroup, w: &FusionWitness) -> Result<(), String> {
    representations(group, w)?;
    let mut cert = Coordinates::default();
    let data = &w.data;
    let dim = |a: usize| w.modules[a].dim;
    let v = &w.vertices;
    for a in 0..data.simples() {
        for b in 0..data.simples() {
            for c in 0..data.simples() {
                for d in 0..data.simples() {
                    let (left, right) = data.channels(a, b, c, d);
                    for l @ (e, alpha, beta) in left {
                        for i in 0..dim(d) {
                            let mut eq = Column::new();
                            for (j, z) in &v[e][c][d][beta][i] {
                                for (k, t) in &v[a][b][e][alpha][j / dim(c)] {
                                    eq.entry(k * dim(c) + j % dim(c))
                                        .or_default()
                                        .0
                                        .push(vec![cert.symbol(z), cert.symbol(t)]);
                                }
                            }
                            for &r @ (x, mu, nu) in &right {
                                let f = data.f(a, b, c, d, l, r);
                                if f.is_zero() {
                                    continue;
                                }
                                for (j, z) in &v[a][x][d][nu][i] {
                                    for (k, t) in &v[b][c][x][mu][j % dim(x)] {
                                        eq.entry(j / dim(x) * dim(b) * dim(c) + k)
                                            .or_default()
                                            .1
                                            .push(vec![
                                                cert.symbol(&f),
                                                cert.symbol(z),
                                                cert.symbol(t),
                                            ]);
                                    }
                                }
                            }
                            cert.record(eq);
                        }
                    }
                }
            }
        }
    }
    verify(&cert, data.n)
}

pub fn coherence(data: &weyl_topo::FusionData) -> Result<(), String> {
    verify(data.coherence(), data.n)
}

#[derive(Default, Clone, Debug)]
pub struct Contractions(BTreeMap<u32, Coordinates>);

impl Contractions {
    pub fn verify(&self) -> Result<(), String> {
        for (&n, cert) in &self.0 {
            if !cert.equations().is_empty() {
                verify(cert, n)?;
            }
        }
        Ok(())
    }

    pub fn multiplication(&mut self, a: &MatrixUnitOp, b: &MatrixUnitOp, rhs: &[&MatrixUnitOp]) {
        let sites = [a, b]
            .into_iter()
            .chain(rhs.iter().copied())
            .flat_map(MatrixUnitOp::sites)
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let cert = self.0.entry(a.order()).or_default();
        let left = cert.entries(a, &sites);
        let right = cert.entries(b, &sites);
        let sum = rhs
            .iter()
            .map(|op| cert.entries(op, &sites))
            .collect::<Vec<_>>();
        cert.product(&left, &right, &sum);
    }

    pub fn group_action(&mut self, group: &weyl_group::FinGroup, family: &[MatrixUnitOp]) {
        use weyl_canonical::OperatorAlgebra;
        for (g, u) in family.iter().enumerate() {
            self.multiplication(u, &u.adjoint(), &[&u.identity_like()]);
            for (h, v) in family.iter().enumerate() {
                let gh = group.multiply(g as u32, h as u32) as usize;
                self.multiplication(u, v, &[&family[gh]]);
            }
        }
    }

    pub fn spt(&mut self, model: &weyl_topo::SptModel) {
        use weyl_canonical::OperatorAlgebra;
        self.group_action(&model.group, &model.symmetries);
        let n = model.omega.den;
        let id = MatrixUnitOp::identity(n, model.group.order);
        let mut ground = id.clone();
        for (i, p) in model.projectors.iter().enumerate() {
            self.multiplication(&id, p, &[&p.adjoint()]);
            self.multiplication(p, p, &[p]);
            for q in model.projectors[..i].iter().chain(&model.symmetries) {
                let pq = p.mul(q);
                self.multiplication(p, q, &[&pq]);
                self.multiplication(q, p, &[&pq]);
            }
            let next = ground.mul(p);
            self.multiplication(&ground, p, &[&next]);
            ground = next;
        }
        let sites = (0..model.sites as u32).collect::<Vec<_>>();
        let mut record = self.record_steps(n);
        use weyl_topo::string_net::ContractionStep;
        for (indices, value) in ground.entries_on(&sites) {
            if indices.iter().all(|(i, j)| i == j) {
                record(ContractionStep::Diagonal(&value));
            }
        }
        record(ContractionStep::Trace(&Cyclotomic::one(n)));
    }

    pub fn record_steps(
        &mut self,
        n: u32,
    ) -> impl FnMut(weyl_topo::string_net::ContractionStep<'_>) + '_ {
        use weyl_topo::string_net::ContractionStep;
        let mut rows = BTreeMap::<Vec<u32>, (Sum, Sum)>::new();
        let mut diagonal = BTreeMap::<usize, i64>::new();
        move |step| match step {
            ContractionStep::Projectors(blocks) => {
                for p in blocks.sectors.values() {
                    self.multiplication(p, p, &[p]);
                }
            }
            ContractionStep::Product(key, a, b) => {
                let cert = self.0.entry(n).or_default();
                rows.entry(key.to_vec())
                    .or_default()
                    .0
                    .push(vec![cert.symbol(a), cert.symbol(b)]);
            }
            ContractionStep::Column(values) => {
                let cert = self.0.entry(n).or_default();
                for (key, v) in values {
                    rows.entry(key.clone())
                        .or_default()
                        .1
                        .push(vec![cert.symbol(v)]);
                }
                cert.record(std::mem::take(&mut rows));
            }
            ContractionStep::Diagonal(c) => {
                *diagonal
                    .entry(self.0.entry(n).or_default().symbol(c))
                    .or_default() += 1;
            }
            ContractionStep::Trace(c) => {
                let cert = self.0.entry(n).or_default();
                let lhs = diagonal
                    .iter()
                    .map(|(&v, &k)| vec![v, cert.symbol(&Cyclotomic::from_i64(n, k))])
                    .collect();
                let rhs = vec![vec![cert.symbol(c)]];
                cert.record(BTreeMap::from([((), (lhs, rhs))]));
            }
        }
    }

    pub fn unitaries(&mut self, circuit: &LuCircuit) {
        use weyl_canonical::OperatorAlgebra;
        for gate in circuit.layers.iter().flat_map(|l| &l.gates) {
            let u = &gate.op;
            let adj = u.adjoint();
            let id = MatrixUnitOp::identity(u.order(), u.dim());
            self.multiplication(u, &adj, &[&id]);
            self.multiplication(&adj, u, &[&id]);
        }
    }

    pub fn injective(&mut self, p: &GInjectivePeps) {
        let cert = self.0.entry(p.a.n).or_default();
        let a: Rows =
            p.a.entries
                .iter()
                .map(|(k, z)| ((k[..1].to_vec(), k[1..].to_vec()), cert.symbol(z)))
                .collect();
        let transpose: Rows = a
            .iter()
            .map(|((i, j), &v)| ((j.clone(), i.clone()), v))
            .collect();
        let proj: Rows = p
            .projector
            .entries
            .iter()
            .map(|(k, z)| ((k[..3].to_vec(), k[3..].to_vec()), cert.symbol(z)))
            .collect();
        cert.product(&a, &proj, std::slice::from_ref(&a));
        cert.product(
            &transpose,
            &a,
            std::iter::repeat_n(&proj, p.group.order as usize),
        );
    }

    pub fn pulling(&mut self, a: &ExactTensor, m: &ExactTensor) {
        let cert = self.0.entry(a.n).or_default();
        let mut rows = BTreeMap::<_, (Sum, Sum)>::new();
        let mut left = BTreeMap::<_, Vec<_>>::new();
        let mut right = BTreeMap::<_, Vec<_>>::new();
        for (k, z) in &a.entries {
            let v = cert.symbol(z);
            left.entry((k[0], k[3], k[5])).or_default().push((k, v));
            right
                .entry((k[0], k[1], k[2], k[3], k[4]))
                .or_default()
                .push((k[5], v));
        }
        let mut second = BTreeMap::<_, Vec<_>>::new();
        for (k, z) in &m.entries {
            let v = cert.symbol(z);
            second.entry((k[0], k[1], k[4])).or_default().push((k, v));
            for &(l, w) in left.get(&(k[4], k[3], k[2])).into_iter().flatten() {
                let key = [k[0], k[1], l[1], l[2], k[3], k[4], l[4], k[2], k[5]];
                rows.entry(key).or_default().0.push(vec![v, w]);
            }
        }
        for (k, z) in &m.entries {
            let v = cert.symbol(z);
            for &(l, w) in second.get(&(k[0], k[5], k[3])).into_iter().flatten() {
                for &(s, u) in right
                    .get(&(k[1], k[2], l[2], l[5], k[5]))
                    .into_iter()
                    .flatten()
                {
                    let key = [k[0], k[1], k[2], l[2], l[3], k[4], k[3], s, l[5]];
                    rows.entry(key).or_default().1.push(vec![v, w, u]);
                }
            }
        }
        cert.record(rows);
    }
}
