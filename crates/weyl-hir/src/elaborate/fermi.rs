//! Fermion normal forms of HIR expressions.
//!
//! CAR has no pure-phase exchange law, so the bicharacter rules cannot decide whether
//! `c†_i c_j + c†_j c_i` is Hermitian or whether `[n_i, c†_i]` vanishes. For expressions
//! built from fermion modes the elaborator therefore computes the exact normal-ordered
//! polynomial, with the symbolic real couplings kept as commuting indeterminates, and
//! lets it refine the operator type and decide commutator claims.
//!
//! Symbolic sites with different labels are different modes. A sum `Σ_i f(i)` is
//! represented by its summand times a formal tag for the summation domain: the sum is
//! Hermitian if the summand is, sums over the same domain add, and nothing is concluded
//! from a product involving a sum.

use smol_str::SmolStr;
use weyl_canonical::{
    BoseWord, CRational, FermiWord, Monomial, OperatorAlgebra, ParamWord, Poly, Tensor,
};
use weyl_types::{ScalarTy, Ty};

use super::Elaborator;
use crate::hir::{Expr, ExprId, ScalarExpr, SiteExpr};

/// A word of the graded tensor product CAR ⊗ CCR: fermion modes anticommute among
/// themselves and commute with boson modes. A Majorana field is `γ = c + c†` on a
/// fermion mode of its own.
pub(super) type FieldWord = Tensor<FermiWord, BoseWord>;
pub(super) type SymFermi = Poly<Tensor<ParamWord, FieldWord>>;

/// A normal form together with what it may be used for.
#[derive(Debug, Clone)]
pub(super) struct FermiNf {
    pub poly: SymFermi,
    /// Carries a summation tag: sound for sums and adjoints, not for products.
    pub summed: bool,
    /// Whether a fermion mode occurs (otherwise the expression is a plain scalar).
    pub fermionic: bool,
}

/// Numbering of the symbolic modes and parameters met while normalizing.
#[derive(Debug, Default)]
pub(super) struct ModeTable {
    labels: Vec<(SmolStr, SmolStr)>,
    pub(super) params: Vec<SmolStr>,
}

impl ModeTable {
    fn mode(&mut self, field: &SmolStr, site: &SiteExpr) -> Option<u32> {
        let (delta, label) = match site {
            SiteExpr::Indexed { prefix, delta, .. } => (*delta, prefix.clone()),
            SiteExpr::Var(v) => (0, v.clone()),
            SiteExpr::Raw(r) => (0, r.clone()),
        };
        let key = (label, field.clone());
        let id = match self.labels.iter().position(|k| *k == key) {
            Some(at) => at,
            None => {
                self.labels.push(key);
                self.labels.len() - 1
            }
        };
        let shifted = u32::try_from(delta.checked_add(1 << 10)?).ok()?;
        (shifted < (1 << 11) && id < (1 << 20)).then_some(shifted << 20 | id as u32)
    }

    fn param(&mut self, name: &str) -> u32 {
        match self.params.iter().position(|p| p == name) {
            Some(at) => at as u32,
            None => {
                self.params.push(SmolStr::new(name));
                self.params.len() as u32 - 1
            }
        }
    }
}

fn scalar(value: CRational) -> SymFermi {
    SymFermi::scalar(value)
}

fn fermi(word: FermiWord) -> SymFermi {
    let word = Tensor(word, BoseWord::identity());
    SymFermi::monomial(Tensor(ParamWord::identity(), word), CRational::one())
}

fn bose(word: BoseWord) -> SymFermi {
    let word = Tensor(FermiWord::identity(), word);
    SymFermi::monomial(Tensor(ParamWord::identity(), word), CRational::one())
}

impl Elaborator {
    /// A real indeterminate for the named scalar, unless it is declared complex.
    fn param_nf(&self, name: &SmolStr, table: &mut ModeTable) -> Option<SymFermi> {
        if name == "i" {
            return Some(scalar(CRational::i()));
        }
        if let Some(typed) = self.module.types.named_types.get(name)
            && !matches!(
                typed.ty,
                Ty::Scalar(ScalarTy::Real | ScalarTy::Int | ScalarTy::Nat)
            )
        {
            return None;
        }
        let var = ParamWord::var(table.param(name));
        Some(SymFermi::monomial(
            Tensor(var, FieldWord::identity()),
            CRational::one(),
        ))
    }

    fn scalar_nf(&self, s: &ScalarExpr, table: &mut ModeTable, depth: u32) -> Option<SymFermi> {
        match s {
            ScalarExpr::Int(n) => Some(scalar(CRational::from_i64(*n))),
            ScalarExpr::ImagUnit => Some(scalar(CRational::i())),
            ScalarExpr::Var(name) => self.param_nf(name, table),
            ScalarExpr::Neg(inner) => Some(self.scalar_nf(inner, table, depth)?.neg()),
            ScalarExpr::Expr(id) => {
                let nf = self.fermion_nf(*id, table, depth + 1)?;
                (!nf.fermionic && !nf.summed).then_some(nf.poly)
            }
        }
    }

    /// The normal form of expression `id`, or `None` if it is not a polynomial in
    /// fermion modes with real symbolic couplings.
    pub(super) fn fermion_nf(
        &self,
        id: ExprId,
        table: &mut ModeTable,
        depth: u32,
    ) -> Option<FermiNf> {
        if depth > 96 {
            return None;
        }
        let plain = |poly: SymFermi| FermiNf {
            poly,
            summed: false,
            fermionic: false,
        };
        let d = depth + 1;
        Some(match &self.module.exprs[id] {
            Expr::Gen {
                generator, site, ..
            } => {
                let is = |fields: &[SmolStr]| fields.iter().any(|f| f == generator);
                let mode = table.mode(generator, site)?;
                let poly = if is(&self.fermion_fields) {
                    fermi(FermiWord::annihilate(mode))
                } else if is(&self.majorana_fields) {
                    // γ = c + c†: Hermitian, γ² = 1, distinct modes anticommute.
                    fermi(FermiWord::annihilate(mode)).add(&fermi(FermiWord::create(mode)))
                } else if is(&self.boson_fields) {
                    bose(BoseWord::power(mode, 0, 1))
                } else {
                    return None;
                };
                FermiNf {
                    poly,
                    summed: false,
                    fermionic: true,
                }
            }
            Expr::Number(n) => plain(scalar(CRational::from_i64(*n))),
            Expr::ScalarRef(name) => plain(self.param_nf(name, table)?),
            Expr::Adjoint(inner) => {
                let x = self.fermion_nf(*inner, table, d)?;
                FermiNf {
                    poly: x.poly.adjoint(),
                    ..x
                }
            }
            Expr::Neg(inner) => {
                let x = self.fermion_nf(*inner, table, d)?;
                FermiNf {
                    poly: x.poly.neg(),
                    ..x
                }
            }
            Expr::Add(a, b) | Expr::Sub(a, b) => {
                let (x, y) = (
                    self.fermion_nf(*a, table, d)?,
                    self.fermion_nf(*b, table, d)?,
                );
                let poly = if matches!(self.module.exprs[id], Expr::Add(..)) {
                    x.poly.add(&y.poly)
                } else {
                    x.poly.sub(&y.poly)
                };
                FermiNf {
                    poly,
                    summed: x.summed || y.summed,
                    fermionic: x.fermionic || y.fermionic,
                }
            }
            Expr::Mul(a, b) => {
                let (x, y) = (
                    self.fermion_nf(*a, table, d)?,
                    self.fermion_nf(*b, table, d)?,
                );
                // A scalar may multiply a sum; two operators may not if either is one.
                if (x.summed && y.fermionic) || (y.summed && x.fermionic) || (x.summed && y.summed)
                {
                    return None;
                }
                FermiNf {
                    poly: x.poly.mul(&y.poly),
                    summed: x.summed || y.summed,
                    fermionic: x.fermionic || y.fermionic,
                }
            }
            Expr::Div(a, b) => {
                // Division by a nonzero number only.
                let denom = self.fermion_nf(*b, table, d)?.poly;
                let inv = (denom == SymFermi::scalar(denom.constant()))
                    .then(|| denom.constant().inv())
                    .flatten()?;
                let x = self.fermion_nf(*a, table, d)?;
                FermiNf {
                    poly: x.poly.scale(&inv),
                    ..x
                }
            }
            Expr::Scale(s, inner) => {
                let x = self.fermion_nf(*inner, table, d)?;
                let c = self.scalar_nf(s, table, d)?;
                FermiNf {
                    poly: c.mul(&x.poly),
                    ..x
                }
            }
            Expr::Comm { lhs, rhs, anti } => {
                let (x, y) = (
                    self.fermion_nf(*lhs, table, d)?,
                    self.fermion_nf(*rhs, table, d)?,
                );
                if x.summed || y.summed {
                    return None;
                }
                FermiNf {
                    poly: if *anti {
                        x.poly.anticommutator(&y.poly)
                    } else {
                        x.poly.commutator(&y.poly)
                    },
                    summed: false,
                    fermionic: x.fermionic || y.fermionic,
                }
            }
            Expr::Pow { base, exp } => {
                let x = self.fermion_nf(*base, table, d)?;
                if x.summed || !(0..=16).contains(exp) {
                    return None;
                }
                FermiNf {
                    poly: x.poly.pow(*exp as u32),
                    ..x
                }
            }
            Expr::Sum { domain, body, .. } => {
                let x = self.fermion_nf(*body, table, d)?;
                if x.summed {
                    return None;
                }
                let tag = ParamWord::var(table.param(&format!("Σ⟨{domain:?}⟩")));
                let tag = SymFermi::monomial(Tensor(tag, FieldWord::identity()), CRational::one());
                FermiNf {
                    poly: tag.mul(&x.poly),
                    summed: true,
                    fermionic: x.fermionic,
                }
            }
            Expr::Ref { name, indices, .. } if indices.is_empty() => {
                let body = *self.define_exprs.get(name)?;
                if body == id {
                    return None;
                }
                self.fermion_nf(body, table, d)?
            }
            _ => return None,
        })
    }

    /// The exact verdict on `[a, b] = 0` (or `[a, b]₊ = 0`) for fermion expressions:
    /// `Some(true)` if the bracket vanishes identically, `Some(false)` if it does not.
    pub(super) fn fermion_bracket_vanishes(
        &self,
        a: ExprId,
        b: ExprId,
        anti: bool,
    ) -> Option<bool> {
        let mut table = ModeTable::default();
        let x = self.fermion_nf(a, &mut table, 0)?;
        let y = self.fermion_nf(b, &mut table, 0)?;
        if x.summed || y.summed || !(x.fermionic || y.fermionic) {
            return None;
        }
        let bracket = if anti {
            x.poly.anticommutator(&y.poly)
        } else {
            x.poly.commutator(&y.poly)
        };
        Some(bracket.is_zero())
    }

    /// The exact normal form of the bracket expression `id` (an `Expr::Comm`) when it is
    /// built from modes and neither operand is a sum. `None` means the normal form cannot
    /// decide it, and the conservative operator type stands.
    pub(super) fn mode_bracket_nf(&self, id: ExprId) -> Option<SymFermi> {
        let nf = self.fermion_nf(id, &mut ModeTable::default(), 0)?;
        (!nf.summed && nf.fermionic).then_some(nf.poly)
    }

    /// The exact verdict on `[a, b] = n` (or `[a, b]₊ = n`) for a number `n`.
    pub(super) fn mode_bracket_equals(
        &self,
        a: ExprId,
        b: ExprId,
        anti: bool,
        n: i64,
    ) -> Option<bool> {
        let mut table = ModeTable::default();
        let x = self.fermion_nf(a, &mut table, 0)?;
        let y = self.fermion_nf(b, &mut table, 0)?;
        if x.summed || y.summed || !(x.fermionic || y.fermionic) {
            return None;
        }
        let bracket = if anti {
            x.poly.anticommutator(&y.poly)
        } else {
            x.poly.commutator(&y.poly)
        };
        Some(bracket == SymFermi::scalar(CRational::from_i64(n)))
    }
}

// ---------------------------------------------------------------------------------------
// Concrete clusters: the fermion model handed to a Schrieffer–Wolff expansion
// ---------------------------------------------------------------------------------------

/// A finite chain on which sums and site shifts are evaluated.
struct Cluster {
    n_sites: i64,
    periodic: bool,
    species: Vec<SmolStr>,
}

impl Cluster {
    /// `open chain of 4 sites`, `ring of 6 sites`, `dimer`, ….
    fn from_description(desc: &str, species: &[SmolStr]) -> Option<Self> {
        let lower = desc.to_lowercase();
        let words: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric()).collect();
        let counted = words
            .windows(2)
            .find(|w| w[1] == "sites" || w[1] == "site")
            .and_then(|w| w[0].parse::<i64>().ok());
        let named = [("dimer", 2), ("trimer", 3), ("tetramer", 4)]
            .into_iter()
            .find(|(word, _)| words.contains(word))
            .map(|(_, n)| n);
        let n_sites = counted.or(named).filter(|n| *n >= 1)?;
        Some(Self {
            n_sites,
            periodic: words.contains(&"ring") || words.contains(&"periodic"),
            species: species.to_vec(),
        })
    }

    /// The mode of `species` at the 1-based site `site`; `None` outside an open chain.
    fn mode(&self, species: &SmolStr, site: i64) -> Option<u32> {
        let s = self.species.iter().position(|x| x == species)? as i64;
        let site0 = if self.periodic {
            ((i128::from(site) - 1).rem_euclid(i128::from(self.n_sites))) as i64
        } else if (1..=self.n_sites).contains(&site) {
            site - 1
        } else {
            return None;
        };
        Some((site0 * self.species.len() as i64 + s) as u32)
    }

    fn mode_names(&self) -> Vec<SmolStr> {
        (1..=self.n_sites)
            .flat_map(|site| {
                self.species
                    .iter()
                    .map(move |s| SmolStr::new(format!("{s}_{site}")))
            })
            .collect()
    }
}

fn terms_of(poly: &SymFermi) -> Vec<crate::sir::FermiTerm> {
    poly.terms()
        .map(|(Tensor(_, Tensor(word, _)), c)| crate::sir::FermiTerm {
            re: c.re.clone(),
            im: c.im.clone(),
            create: word.creators().to_vec(),
            annihilate: word.annihilators().to_vec(),
        })
        .collect()
}

impl Elaborator {
    fn cluster_scalar(
        &self,
        s: &ScalarExpr,
        env: &mut Vec<(SmolStr, i64)>,
        cluster: &Cluster,
        table: &mut ModeTable,
        depth: u32,
    ) -> Result<SymFermi, String> {
        match s {
            ScalarExpr::Int(n) => Ok(scalar(CRational::from_i64(*n))),
            ScalarExpr::ImagUnit => Ok(scalar(CRational::i())),
            ScalarExpr::Var(name) => self.cluster_param(name, table),
            ScalarExpr::Neg(inner) => Ok(self
                .cluster_scalar(inner, env, cluster, table, depth)?
                .neg()),
            ScalarExpr::Expr(id) => self.cluster_nf(*id, env, cluster, table, depth + 1),
        }
    }

    /// A named scalar on the cluster: one for a quantity chosen as the unit, otherwise a
    /// real indeterminate.
    fn cluster_param(&self, name: &SmolStr, table: &mut ModeTable) -> Result<SymFermi, String> {
        if self.units.declared_units.iter().any(|u| u == name) {
            return Ok(scalar(CRational::one()));
        }
        self.param_nf(name, table)
            .ok_or_else(|| format!("`{name}` is not a real parameter"))
    }

    fn cluster_site(&self, site: &SiteExpr, env: &[(SmolStr, i64)]) -> Result<i64, String> {
        let lookup = |v: &SmolStr| {
            env.iter()
                .rev()
                .find(|(name, _)| name == v)
                .map(|(_, at)| *at)
                .or_else(|| v.parse::<i64>().ok())
                .ok_or_else(|| {
                    format!("the site index `{v}` is neither bound by a sum nor a number")
                })
        };
        match site {
            SiteExpr::Indexed { prefix, var, delta } if prefix == var => lookup(var)?
                .checked_add(i64::from(*delta))
                .ok_or_else(|| format!("site index `{var}` + {delta} overflows i64")),
            SiteExpr::Indexed { prefix, .. } => {
                Err(format!("`{prefix}_…` is not a site of the chain"))
            }
            SiteExpr::Var(v) | SiteExpr::Raw(v) => lookup(v),
        }
    }

    /// The expression `id` on a concrete cluster, with every sum carried out.
    fn cluster_nf(
        &self,
        id: ExprId,
        env: &mut Vec<(SmolStr, i64)>,
        cluster: &Cluster,
        table: &mut ModeTable,
        depth: u32,
    ) -> Result<SymFermi, String> {
        if depth > 96 {
            return Err("the expression is nested too deeply".into());
        }
        let d = depth + 1;
        Ok(match &self.module.exprs[id] {
            Expr::Gen {
                generator, site, ..
            } => {
                if !cluster.species.contains(generator) {
                    return Err(format!("`{generator}` is not a fermion field"));
                }
                match cluster.mode(generator, self.cluster_site(site, env)?) {
                    Some(mode) => fermi(FermiWord::annihilate(mode)),
                    // Beyond the end of an open chain there is no mode: the term is absent.
                    None => SymFermi::zero(),
                }
            }
            Expr::Number(n) => scalar(CRational::from_i64(*n)),
            Expr::ScalarRef(name) => self.cluster_param(name, table)?,
            Expr::Adjoint(inner) => self.cluster_nf(*inner, env, cluster, table, d)?.adjoint(),
            Expr::Neg(inner) => self.cluster_nf(*inner, env, cluster, table, d)?.neg(),
            Expr::Add(a, b) => self
                .cluster_nf(*a, env, cluster, table, d)?
                .add(&self.cluster_nf(*b, env, cluster, table, d)?),
            Expr::Sub(a, b) => self
                .cluster_nf(*a, env, cluster, table, d)?
                .sub(&self.cluster_nf(*b, env, cluster, table, d)?),
            Expr::Mul(a, b) => self
                .cluster_nf(*a, env, cluster, table, d)?
                .mul(&self.cluster_nf(*b, env, cluster, table, d)?),
            Expr::Div(a, b) => {
                let denom = self.cluster_nf(*b, env, cluster, table, d)?;
                let inv = (denom == SymFermi::scalar(denom.constant()))
                    .then(|| denom.constant().inv())
                    .flatten()
                    .ok_or("only division by a nonzero number is supported")?;
                self.cluster_nf(*a, env, cluster, table, d)?.scale(&inv)
            }
            Expr::Scale(s, inner) => self
                .cluster_scalar(s, env, cluster, table, d)?
                .mul(&self.cluster_nf(*inner, env, cluster, table, d)?),
            Expr::Pow { base, exp } if (0..=16).contains(exp) => self
                .cluster_nf(*base, env, cluster, table, d)?
                .pow(*exp as u32),
            Expr::Comm { lhs, rhs, anti } => {
                let x = self.cluster_nf(*lhs, env, cluster, table, d)?;
                let y = self.cluster_nf(*rhs, env, cluster, table, d)?;
                if *anti {
                    x.anticommutator(&y)
                } else {
                    x.commutator(&y)
                }
            }
            Expr::Sum {
                binder,
                domain,
                body,
            } => {
                let sites: Vec<i64> = match domain {
                    crate::DomainExpr::Named(name)
                        if name == binder
                            || super::site_lattice(name) == self.geom.name.as_str() =>
                    {
                        (1..=cluster.n_sites).collect()
                    }
                    crate::DomainExpr::Named(name) => {
                        let trimmed = name
                            .trim()
                            .trim_start_matches('{')
                            .trim_end_matches('}')
                            .trim();
                        if let Some((a, b)) = trimmed
                            .split_once("..=")
                            .or_else(|| trimmed.split_once(".."))
                        {
                            let inclusive = trimmed.contains("..=");
                            let start = a.trim().parse::<i64>().map_err(|_| {
                                format!("unsupported sum domain `{name}` on finite cluster")
                            })?;
                            let end = b.trim().parse::<i64>().map_err(|_| {
                                format!("unsupported sum domain `{name}` on finite cluster")
                            })?;
                            if inclusive {
                                (start..=end).collect()
                            } else {
                                (start..end).collect()
                            }
                        } else if let Ok(k) = trimmed.parse::<i64>() {
                            vec![k]
                        } else {
                            let parts: Result<Vec<i64>, _> = trimmed
                                .split(',')
                                .map(|p| p.trim().parse::<i64>())
                                .collect();
                            parts.map_err(|_| {
                                format!("unsupported sum domain `{name}` on finite cluster")
                            })?
                        }
                    }
                    _ => {
                        return Err(format!(
                            "unsupported sum domain `{domain:?}` on finite cluster"
                        ));
                    }
                };
                let mut total = SymFermi::zero();
                for site in sites {
                    env.push((binder.clone(), site));
                    let term = self.cluster_nf(*body, env, cluster, table, d);
                    env.pop();
                    total = total.add(&term?);
                }
                total
            }
            Expr::Ref { name, indices, .. } if indices.is_empty() => {
                let body = *self
                    .define_exprs
                    .get(name)
                    .ok_or_else(|| format!("`{name}` is not defined"))?;
                self.cluster_nf(body, env, cluster, table, d)?
            }
            other => {
                return Err(format!(
                    "this construction is not a polynomial in fermion modes: {other:?}"
                ));
            }
        })
    }

    /// `expand X ≔ SW of H around H₀ to O(…)`: check the premises of the expansion
    /// (`T-SW`) and build the cluster model it runs on.
    ///
    /// Premises: the lattice is a finite chain; `H₀` and `H − H₀` are Hermitian and of
    /// even fermion parity; the couplings of `H₀` are numbers (after `units`), so that
    /// the energy denominators are rational; every term of `H − H₀` is linear in exactly
    /// one real parameter.
    pub(super) fn build_sw_model(
        &mut self,
        name: &SmolStr,
        target: ExprId,
        around: ExprId,
        trunc: &weyl_types::Trunc,
        span: weyl_syntax::Span,
    ) {
        use weyl_syntax::{DiagCode, Diagnostic};
        let fail = |code: DiagCode, message: String, label: &str, help: &str| {
            let mut d = Diagnostic::error(code, message).with_primary_label(span, label);
            if !help.is_empty() {
                d = d.with_help(help);
            }
            d
        };
        let Some(cluster) = self.cluster() else {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                "a Schrieffer–Wolff expansion runs on a finite cluster, and the lattice declares none".into(),
                "no cluster to expand on",
                "declare one, e.g. `given Λ : open chain of 2 sites` or `given Λ : ring of 4 sites`",
            ));
            return;
        };
        let n_modes = cluster.n_sites as usize * cluster.species.len();
        if cluster.species.is_empty() || n_modes > 16 {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!("the cluster has {n_modes} fermion modes; the expansion supports 1 to 16"),
                "cluster size out of range",
                "",
            ));
            return;
        }

        let mut table = ModeTable::default();
        let eval = |id: ExprId, table: &mut ModeTable| {
            self.cluster_nf(id, &mut Vec::new(), &cluster, table, 0)
        };
        let (h0, h) = match (eval(around, &mut table), eval(target, &mut table)) {
            (Ok(h0), Ok(h)) => (h0, h),
            (Err(msg), _) | (_, Err(msg)) => {
                self.diagnostics.push(fail(
                    DiagCode::E0412,
                    format!("the Hamiltonian cannot be written on the cluster: {msg}"),
                    "not a fermion polynomial",
                    "",
                ));
                return;
            }
        };
        let v = h.sub(&h0);

        for (label, op) in [
            ("the unperturbed Hamiltonian", &h0),
            ("the perturbation", &v),
        ] {
            if !op.is_hermitian() || op.grade() != Some(weyl_canonical::Grade::Even) {
                self.diagnostics.push(fail(
                    DiagCode::E0301,
                    format!("{label} of `{name}` is not a Hermitian, parity-even operator on the cluster"),
                    "Schrieffer–Wolff needs Hermitian H₀ and V",
                    "",
                ));
                return;
            }
        }
        // H₀ must be numeric: its level spacings are the energy denominators.
        let symbolic: Vec<&str> = h0
            .terms()
            .flat_map(|(Tensor(p, _), _)| {
                p.powers()
                    .iter()
                    .map(|(v, _)| table.params[*v as usize].as_str())
            })
            .collect();
        if let Some(first) = symbolic.first() {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!("the unperturbed Hamiltonian depends on the symbolic parameter `{first}`; its level spacings must be rational numbers"),
                "symbolic energy denominator",
                &format!("choose it as the unit of energy (`units {first} = 1`) or write a number"),
            ));
            return;
        }
        // V = Σ_j x_j V_j, each term linear in one parameter.
        let mut perturbations: Vec<(SmolStr, SymFermi)> = Vec::new();
        for (Tensor(params, word), coeff) in v.terms() {
            let [(var, 1)] = params.powers() else {
                self.diagnostics.push(fail(
                    DiagCode::E0412,
                    "every term of the perturbation must be linear in exactly one small parameter".into(),
                    "not linear in a small parameter",
                    "terms without a parameter belong to H₀; products of parameters are generated by the expansion, not written in V",
                ));
                return;
            };
            let var_name = table.params[*var as usize].clone();
            let term =
                SymFermi::monomial(Tensor(ParamWord::identity(), word.clone()), coeff.clone());
            match perturbations.iter_mut().find(|(n, _)| *n == var_name) {
                Some((_, op)) => *op = op.add(&term),
                None => perturbations.push((var_name, term)),
            }
        }
        if perturbations.is_empty() {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!("`{name}`: the Hamiltonian equals its unperturbed part, there is nothing to expand in"),
                "no perturbation",
                "",
            ));
            return;
        }
        if !trunc.vars.is_empty() {
            let missing: Vec<&str> = perturbations
                .iter()
                .map(|(n, _)| n.as_str())
                .filter(|n| trunc.vars.index_of(n).is_none())
                .collect();
            let extra: Vec<&str> = trunc
                .vars
                .vars
                .iter()
                .map(SmolStr::as_str)
                .filter(|v| !perturbations.iter().any(|(n, _)| n.as_str() == *v))
                .collect();
            if !missing.is_empty() || !extra.is_empty() {
                let mut detail = Vec::new();
                if !missing.is_empty() {
                    detail.push(format!(
                        "perturbation parameter(s) {} are not bounded by the truncation ideal",
                        missing.join(", ")
                    ));
                }
                if !extra.is_empty() {
                    detail.push(format!(
                        "truncation parameter(s) {} do not appear in the perturbation",
                        extra.join(", ")
                    ));
                }
                self.diagnostics.push(fail(
                    DiagCode::E0412,
                    format!("`{name}`: {}", detail.join("; ")),
                    "mismatched expansion parameter",
                    "expand to a remainder ideal over the same small parameters that appear in V",
                ));
                return;
            }
        }
        let min_rem_degree = trunc
            .generators
            .iter()
            .map(|g| g.total_degree())
            .min()
            .unwrap_or(3);
        if min_rem_degree <= 1 {
            self.diagnostics.push(fail(
                DiagCode::E0412,
                format!(
                    "`{name}`: Schrieffer–Wolff expansion requires a truncation remainder of order at least 2 (got {min_rem_degree})"
                ),
                "truncation order too low",
                "specify a remainder of order at least 2, such as `to O(t²)`",
            ));
            return;
        }
        let order = min_rem_degree - 1;
        // A declared symmetry of H₀ under which every V_j transforms by a one-dimensional
        // representation χ_j grades the expansion: the order-e term transforms by Π χ_j^{e_j},
        // so H_eff can be reduced onto the operators of those characters.
        let mut symmetry = None;
        let mut broken = Vec::new();
        for raw in self.symmetry_actions.clone() {
            let (group, data) = match self.resolve_action(&raw, &cluster) {
                Ok(x) => x,
                Err(_) => continue, // reported by the invariance claim, if any
            };
            let h0_invariant = split_by_params(&h0)
                .is_some_and(|ps| ps.iter().all(|p| weyl_rep::is_invariant(&group, p)));
            let covariant = perturbations.iter().all(|(_, op)| {
                let Some(pieces) = split_by_params(op) else {
                    return false;
                };
                let mut chars = pieces
                    .iter()
                    .filter(|p| !p.is_zero())
                    .map(|p| weyl_rep::character_of(&group, p));
                match chars.next() {
                    Some(Some(first)) => chars.all(|c| c.as_ref() == Some(&first)),
                    _ => false,
                }
            });
            if h0_invariant && covariant {
                symmetry = Some(data);
                break;
            }
            broken.push(raw.group.clone());
        }
        if symmetry.is_none() && !broken.is_empty() {
            self.diagnostics.push(
                Diagnostic::warning(
                    DiagCode::E0520,
                    format!(
                        "`{name}`: H₀ is not invariant, or a perturbation does not transform by a one-dimensional representation, under {}; H_eff is left unreduced",
                        broken.iter().map(|g| format!("`{g}`")).collect::<Vec<_>>().join(", ")
                    ),
                )
                .with_primary_label(span, "no symmetry to reduce by"),
            );
        }
        // Spin rotations commuting with H₀ and every V_j bound the couplings on P₀ further.
        let mut spin = None;
        for (group, _, _) in self.spin_rotations.clone() {
            let Some(Ok(doublets)) = self.spin_doublets(&group, &cluster) else {
                continue;
            };
            let all = std::iter::once(&h0)
                .chain(perturbations.iter().map(|(_, op)| op))
                .map(split_by_params)
                .collect::<Option<Vec<_>>>();
            if all.is_some_and(|ps| ps.iter().flatten().all(|p| doublets.commutes(p))) {
                spin = Some(crate::sir::SpinRotations {
                    group,
                    doublets: doublets.0,
                });
                break;
            }
        }
        self.module.sw_models.push(crate::sir::FermiSwModel {
            symmetry,
            spin,
            name: name.clone(),
            modes: cluster.mode_names(),
            h0: terms_of(&h0),
            perturbations: perturbations
                .into_iter()
                .map(|(n, op)| (n, terms_of(&op)))
                .collect(),
            order,
        });
    }

    /// The finite cluster the lattice declares, if it is one.
    fn cluster(&self) -> Option<Cluster> {
        let description = self.module.items.iter().find_map(|(_, item)| match item {
            crate::hir::Item::Given(g) => match &g.identity {
                crate::hir::GivenIdentity::Lattice { description } => Some(description.clone()),
                _ => None,
            },
            _ => None,
        })?;
        Cluster::from_description(&description, &self.fermion_fields)
    }

    /// A declared action put on the cluster: the group it generates, and the same data
    /// for the SIR.
    fn resolve_action(
        &self,
        raw: &super::action::RawAction,
        cluster: &Cluster,
    ) -> Result<
        (
            weyl_rep::SymmetryGroup<FermiWord>,
            crate::sir::ClusterSymmetry,
        ),
        String,
    > {
        let (group, gens) = raw.on_cluster(&self.fermion_fields, cluster.n_sites, |f, site| {
            cluster.mode(f, site)
        })?;
        let data = crate::sir::ClusterSymmetry {
            group: raw.group.clone(),
            generators: gens
                .into_iter()
                .map(|(name, antilinear, images)| crate::sir::SymmetryGenerator {
                    name,
                    antilinear,
                    images: images
                        .into_iter()
                        .map(|(m, img)| (m, crate::sir::fermi_terms(&img)))
                        .collect(),
                })
                .collect(),
        };
        Ok((group, data))
    }

    /// The spin doublets `(c↑_i, c↓_i)` of a declared `spin rotations of (c↑, c↓)` on the
    /// cluster.
    fn spin_doublets(
        &self,
        name: &str,
        cluster: &Cluster,
    ) -> Option<Result<weyl_rep::spin::Doublets, String>> {
        let (_, up, down) = self.spin_rotations.iter().find(|(n, _, _)| n == name)?;
        let pairs: Option<Vec<(u32, u32)>> = (1..=cluster.n_sites)
            .map(|site| Some((cluster.mode(up, site)?, cluster.mode(down, site)?)))
            .collect();
        Some(match pairs {
            Some(p) => {
                let d = weyl_rep::spin::Doublets(p);
                d.check().map(|()| d)
            }
            None => Err(format!(
                "`{up}` and `{down}` must both be fermion fields on the cluster"
            )),
        })
    }

    /// `claim H : invariant under 𝒮` for spin rotations: `H` commutes with `S⁺`, `S⁻` and
    /// `S^z`, i.e. it is a rank-0 spherical tensor.
    pub(super) fn exact_spin_invariance(
        &mut self,
        target: ExprId,
        sym_name: &str,
        span: weyl_syntax::Span,
    ) -> Option<bool> {
        use weyl_syntax::{DiagCode, Diagnostic};
        let cluster = self.cluster()?;
        let doublets = match self.spin_doublets(sym_name, &cluster)? {
            Ok(d) => d,
            Err(err) => {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0520,
                        format!("`{sym_name}` cannot act on the cluster: {err}"),
                    )
                    .with_primary_label(span, "invalid spin rotations"),
                );
                return Some(false);
            }
        };
        let mut table = ModeTable::default();
        let op = self
            .cluster_nf(target, &mut Vec::new(), &cluster, &mut table, 0)
            .ok()?;
        let pieces = split_by_params(&op)?;
        for (piece, params) in pieces.iter().zip(param_labels(&op, &table)) {
            if doublets.commutes(piece) {
                continue;
            }
            let coupling = if params.is_empty() {
                String::new()
            } else {
                format!(" (the part multiplying {params})")
            };
            let fmt_half = |twice: i64| -> String {
                if twice % 2 == 0 {
                    format!("{}", twice / 2)
                } else {
                    format!("{twice}/2")
                }
            };
            let ranks = weyl_rep::spin::tensor_ranks_doubled(&doublets, piece);
            let parts: Vec<String> = ranks
                .iter()
                .filter(|(_, k2)| **k2 > 0)
                .map(|(q2, k2)| {
                    format!(
                        "rank ≤ {} with ΔS^z = {}",
                        fmt_half(i64::from(*k2)),
                        fmt_half(*q2)
                    )
                })
                .collect();
            let names = cluster.mode_names();
            let commutator = doublets
                .s_plus()
                .mul(piece)
                .sub(&piece.mul(&doublets.s_plus()));
            let commutator = if commutator.is_zero() {
                doublets.s_z().mul(piece).sub(&piece.mul(&doublets.s_z()))
            } else {
                commutator
            };
            self.diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0520,
                    format!(
                        "the operator is not invariant under the spin rotations `{sym_name}`{coupling}: it has a spherical-tensor component of {}",
                        parts.join(", ")
                    ),
                )
                .with_primary_label(
                    span,
                    format!(
                        "[S, H] = {}",
                        crate::sir::format_fermi_terms(&crate::sir::fermi_terms(&commutator), &names)
                    ),
                )
                .with_reasoning(
                    "T-Select",
                    Some(span),
                    "an SU(2)-invariant operator lies in Hom(1, ρ); every rank k ≥ 1 component must vanish".to_string(),
                ),
            );
            return Some(false);
        }
        Some(true)
    }

    /// `claim H : invariant under 𝒢` decided exactly, when `𝒢` acts on the modes of a
    /// finite cluster: `Some(holds)` after reporting, `None` when the claim cannot be
    /// decided this way (no action, no cluster, or `H` not a fermion polynomial on it).
    pub(super) fn exact_invariance(
        &mut self,
        target: ExprId,
        sym_name: &str,
        span: weyl_syntax::Span,
    ) -> Option<bool> {
        use weyl_syntax::{DiagCode, Diagnostic};
        let raw = self
            .symmetry_actions
            .iter()
            .find(|a| a.group == sym_name)?
            .clone();
        let cluster = self.cluster()?;
        let (group, _) = match self.resolve_action(&raw, &cluster) {
            Ok(x) => x,
            Err(err) => {
                self.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0520,
                        format!("`{sym_name}` cannot act on the cluster: {err}"),
                    )
                    .with_primary_label(span, "invalid symmetry action"),
                );
                return Some(false);
            }
        };
        let mut table = ModeTable::default();
        let op = self
            .cluster_nf(target, &mut Vec::new(), &cluster, &mut table, 0)
            .ok()?;
        let pieces = split_by_params(&op)?;
        let names = cluster.mode_names();
        let show =
            |p: &FermiPoly| crate::sir::format_fermi_terms(&crate::sir::fermi_terms(p), &names);
        for (piece, params) in pieces.iter().zip(param_labels(&op, &table)) {
            let Some(v) = weyl_rep::violation(&group, piece) else {
                continue;
            };
            let coupling = if params.is_empty() {
                String::new()
            } else {
                format!(" (the part multiplying {params})")
            };
            let mut d = Diagnostic::error(
                DiagCode::E0520,
                format!(
                    "the operator is not invariant under `{sym_name}`{coupling}: {} move{} it",
                    v.moved_by
                        .iter()
                        .map(|g| format!("`{g}`"))
                        .collect::<Vec<_>>()
                        .join(", "),
                    if v.moved_by.len() == 1 { "s" } else { "" },
                ),
            )
            .with_primary_label(
                span,
                format!("symmetry-breaking part: {}", show(&v.breaking)),
            );
            if !v.components.is_empty() {
                let parts: Vec<String> = v
                    .components
                    .iter()
                    .map(|c| format!("{} in {}", show(&c.part), c.label))
                    .collect();
                d = d.with_help(format!(
                    "the breaking part transforms as {}; only the trivial component can appear",
                    parts.join("; ")
                ));
            }
            self.diagnostics.push(d);
            return Some(false);
        }
        Some(true)
    }
}

type FermiPoly = Poly<FermiWord>;

/// An operator split by its monomials in the couplings: one fermion polynomial per
/// distinct parameter word. `None` if a boson mode occurs.
fn split_by_params(op: &SymFermi) -> Option<Vec<FermiPoly>> {
    let mut keys: Vec<ParamWord> = Vec::new();
    let mut parts: Vec<FermiPoly> = Vec::new();
    for (Tensor(params, Tensor(word, bose)), c) in op.terms() {
        if *bose != BoseWord::identity() {
            return None;
        }
        let term = FermiPoly::monomial(word.clone(), c.clone());
        match keys.iter().position(|k| k == params) {
            Some(i) => parts[i] = parts[i].add(&term),
            None => {
                keys.push(params.clone());
                parts.push(term);
            }
        }
    }
    Some(parts)
}

/// The parameter words of [`split_by_params`], in the same order, as text.
fn param_labels(op: &SymFermi, table: &ModeTable) -> Vec<String> {
    let mut keys: Vec<ParamWord> = Vec::new();
    for (Tensor(params, _), _) in op.terms() {
        if !keys.contains(params) {
            keys.push(params.clone());
        }
    }
    keys.iter()
        .map(|k| {
            k.powers()
                .iter()
                .map(|(v, e)| {
                    let n = table.params[*v as usize].as_str();
                    if *e == 1 {
                        n.to_string()
                    } else {
                        format!("{n}^{e}")
                    }
                })
                .collect::<Vec<_>>()
                .join("·")
        })
        .collect()
}
