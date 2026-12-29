//! Exact canonical rational functions with factored linear denominators over `ℚ(i)(s₁, …, s_r)`.
//!
//! Every nonzero linear form `L(s) = Σ_a c_a s_a` is normalized to be monic in its first
//! nonzero variable `s_k` (`c_k = 1`). Distinct monic linear forms are pairwise coprime
//! irreducibles in `ℚ(i)[s₁, …, s_r]`, so cancelling every linear denominator factor out of
//! the numerator by exact synthetic division in `s_k` yields a unique canonical lowest-terms
//! representation.
//!
//! Exponent and coefficient vectors carry no trailing zeros, so an element does not depend
//! on how many parameters the program declares.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use weyl_num::Rational;

use crate::opalg::{Coefficient, Monomial, OperatorAlgebra, Poly};
use crate::scalar::CRational;

/// Monic linear form `s_k + Σ_{j > k} c_j s_j` with `c_k = 1` and `c_j = 0` for `j < k`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LinearForm {
    pub coeffs: Vec<Rational>,
}

/// Lexicographic in the coefficients, an absent one being zero.
impl Ord for LinearForm {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let zero = Rational::zero();
        let n = self.coeffs.len().max(other.coeffs.len());
        (0..n)
            .map(|i| {
                let at = |form: &Self| form.coeffs.get(i).unwrap_or(&zero).clone();
                at(self).cmp(&at(other))
            })
            .find(|o| o.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    }
}

impl PartialOrd for LinearForm {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl LinearForm {
    /// Normalize `Σ_a raw[a] s_a` into `(leading_scale, monic_form)`. Returns `None` if zero.
    pub fn normalize(raw: &[Rational]) -> Option<(Rational, Self)> {
        let lead_idx = raw.iter().position(|c| !c.is_zero())?;
        let lead = raw[lead_idx].clone();
        let used = raw.iter().rposition(|c| !c.is_zero())? + 1;
        let coeffs = raw[..used].iter().map(|c| c / &lead).collect();
        Some((lead, Self { coeffs }))
    }

    /// The linear form `s_var`.
    pub fn unit(var: usize) -> Self {
        let mut coeffs = vec![Rational::zero(); var];
        coeffs.push(Rational::one());
        Self { coeffs }
    }

    pub fn lead_var(&self) -> usize {
        self.coeffs
            .iter()
            .position(|c| !c.is_zero())
            .expect("monic LinearForm has a leading variable")
    }

    pub fn eval(&self, values: &[Rational]) -> Rational {
        let mut acc = Rational::zero();
        for (c, v) in self.coeffs.iter().zip(values) {
            if !c.is_zero() {
                acc = &acc + &(c * v);
            }
        }
        acc
    }

    pub fn to_poly(&self) -> MultiPoly {
        let n = self.coeffs.len();
        let mut out = MultiPoly::zero();
        for (i, c) in self.coeffs.iter().enumerate() {
            if !c.is_zero() {
                let mut exp = vec![0u16; n];
                exp[i] = 1;
                out.add_term(exp, CRational::real(c.clone()));
            }
        }
        out
    }

    pub fn format_with_vars(&self, vars: &[impl AsRef<str>]) -> String {
        let mut out = String::new();
        for (i, c) in self.coeffs.iter().enumerate() {
            if c.is_zero() {
                continue;
            }
            let name = vars.get(i).map_or("?", AsRef::as_ref);
            let neg = *c < Rational::zero();
            let mag = if neg { -c.clone() } else { c.clone() };
            if out.is_empty() {
                if neg {
                    out.push('-');
                }
            } else if neg {
                out.push_str(" - ");
            } else {
                out.push_str(" + ");
            }
            if mag == Rational::one() {
                out.push_str(name);
            } else {
                out.push_str(&format!("{mag}*{name}"));
            }
        }
        if out.is_empty() { "0".into() } else { out }
    }
}

mod btree_entries {
    use std::collections::BTreeMap;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<K, V, S>(map: &BTreeMap<K, V>, serializer: S) -> Result<S::Ok, S::Error>
    where
        K: Serialize,
        V: Serialize,
        S: Serializer,
    {
        let entries: Vec<(&K, &V)> = map.iter().collect();
        entries.serialize(serializer)
    }

    pub fn deserialize<'de, K, V, D>(deserializer: D) -> Result<BTreeMap<K, V>, D::Error>
    where
        K: Deserialize<'de> + Ord,
        V: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        let entries = Vec::<(K, V)>::deserialize(deserializer)?;
        Ok(entries.into_iter().collect())
    }
}

/// Multivariate polynomial over `ℚ(i)` keyed by exponent vector `Vec<u16>`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MultiPoly {
    #[serde(with = "btree_entries")]
    pub terms: BTreeMap<Vec<u16>, CRational>,
}

impl MultiPoly {
    pub fn zero() -> Self {
        Self {
            terms: BTreeMap::new(),
        }
    }

    pub fn constant(c: CRational) -> Self {
        Self::monomial(Vec::new(), c)
    }

    pub fn monomial(exp: Vec<u16>, c: CRational) -> Self {
        let mut out = Self::zero();
        out.add_term(exp, c);
        out
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn add_term(&mut self, mut exp: Vec<u16>, c: CRational) {
        if c.is_zero() {
            return;
        }
        while exp.last() == Some(&0) {
            exp.pop();
        }
        use std::collections::btree_map::Entry;
        match self.terms.entry(exp) {
            Entry::Vacant(v) => {
                v.insert(c);
            }
            Entry::Occupied(mut o) => {
                let sum = o.get() + &c;
                if sum.is_zero() {
                    o.remove();
                } else {
                    o.insert(sum);
                }
            }
        }
    }

    pub fn add(&self, rhs: &Self) -> Self {
        let mut out = self.clone();
        for (e, c) in &rhs.terms {
            out.add_term(e.clone(), c.clone());
        }
        out
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        let mut out = self.clone();
        for (e, c) in &rhs.terms {
            out.add_term(e.clone(), -c);
        }
        out
    }

    pub fn neg(&self) -> Self {
        Self {
            terms: self.terms.iter().map(|(e, c)| (e.clone(), -c)).collect(),
        }
    }

    pub fn scale(&self, factor: &CRational) -> Self {
        if factor.is_zero() {
            return Self::zero();
        }
        Self {
            terms: self
                .terms
                .iter()
                .map(|(e, c)| (e.clone(), c * factor))
                .collect(),
        }
    }

    pub fn conj(&self) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|(e, c)| (e.clone(), c.conj()))
                .collect(),
        }
    }

    /// Maximum total degree across all terms (0 for zero or constant polynomials).
    pub fn max_degree(&self) -> u32 {
        self.terms
            .keys()
            .map(|e| {
                e.iter()
                    .copied()
                    .fold(0u32, |acc, d| acc.saturating_add(u32::from(d)))
            })
            .max()
            .unwrap_or(0)
    }

    pub fn checked_mul(&self, rhs: &Self) -> Option<Self> {
        if self.is_zero() || rhs.is_zero() {
            return Some(Self::zero());
        }
        let mut out = Self::zero();
        for (ea, ca) in &self.terms {
            for (eb, cb) in &rhs.terms {
                let (long, short) = if ea.len() < eb.len() {
                    (eb, ea)
                } else {
                    (ea, eb)
                };
                let mut exp = long.clone();
                for (slot, b) in exp.iter_mut().zip(short) {
                    *slot = slot.checked_add(*b)?;
                }
                out.add_term(exp, ca * cb);
            }
        }
        Some(out)
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        self.checked_mul(rhs)
            .expect("symbolic polynomial exponent overflow")
    }

    pub fn checked_pow(&self, exp: u32) -> Option<Self> {
        if exp == 0 {
            return Some(Self::constant(CRational::one()));
        }
        let mut base = self.clone();
        let mut acc = Self::constant(CRational::one());
        let mut e = exp;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.checked_mul(&base)?;
            }
            e >>= 1;
            if e > 0 {
                base = base.checked_mul(&base)?;
            }
        }
        Some(acc)
    }

    pub fn pow(&self, exp: u32) -> Self {
        self.checked_pow(exp)
            .expect("symbolic polynomial exponent overflow")
    }

    /// Exact synthetic division by a monic linear form `s_k + R(s_{>k})`.
    /// Returns `Some(quotient)` iff `form` divides `self` with zero remainder.
    pub fn div_exact_linear(&self, form: &LinearForm) -> Option<Self> {
        if self.is_zero() {
            return Some(Self::zero());
        }
        let k = form.lead_var();
        let max_deg = self
            .terms
            .keys()
            .map(|e| usize::from(e.get(k).copied().unwrap_or(0)))
            .max()
            .unwrap_or(0);
        if max_deg == 0 {
            return None;
        }
        let n_vars = form.coeffs.len();
        let mut rest = MultiPoly::zero();
        for (j, c) in form.coeffs.iter().enumerate() {
            if j != k && !c.is_zero() {
                let mut exp = vec![0u16; n_vars];
                exp[j] = 1;
                rest.add_term(exp, CRational::real(c.clone()));
            }
        }

        let mut slices = vec![MultiPoly::zero(); max_deg + 1];
        for (exp, c) in &self.terms {
            let d = usize::from(exp.get(k).copied().unwrap_or(0));
            let mut stripped = exp.clone();
            if d > 0 {
                stripped[k] = 0;
            }
            slices[d].add_term(stripped, c.clone());
        }

        let mut q_slices = vec![MultiPoly::zero(); max_deg];
        q_slices[max_deg - 1] = slices[max_deg].clone();
        for d in (1..max_deg).rev() {
            let prod = rest.checked_mul(&q_slices[d])?;
            q_slices[d - 1] = slices[d].sub(&prod);
        }
        let rem = slices[0].sub(&rest.checked_mul(&q_slices[0])?);
        if !rem.is_zero() {
            return None;
        }

        let mut quotient = MultiPoly::zero();
        for (d, slice) in q_slices.into_iter().enumerate() {
            for (mut exp, c) in slice.terms {
                if d > 0 {
                    exp.resize(exp.len().max(k + 1), 0);
                    exp[k] = d as u16;
                }
                quotient.add_term(exp, c);
            }
        }
        Some(quotient)
    }

    pub fn eval(&self, values: &[Rational]) -> CRational {
        let mut acc = CRational::zero();
        for (exp, c) in &self.terms {
            let mut term = c.clone();
            for (&e, v) in exp.iter().zip(values) {
                if e == 0 {
                    continue;
                }
                let mut p = Rational::one();
                for _ in 0..e {
                    p = &p * v;
                }
                term = term.scale(&p);
            }
            acc = &acc + &term;
        }
        acc
    }

    pub fn format_with_vars(&self, vars: &[impl AsRef<str>]) -> String {
        if self.is_zero() {
            return "0".into();
        }
        let mut parts = Vec::with_capacity(self.terms.len());
        for (exp, c) in &self.terms {
            let mut factors = Vec::new();
            for (i, &e) in exp.iter().enumerate() {
                if e == 0 {
                    continue;
                }
                let name = vars.get(i).map_or("?", AsRef::as_ref);
                if e == 1 {
                    factors.push(name.to_string());
                } else {
                    factors.push(format!("{name}^{e}"));
                }
            }
            let mono = factors.join("*");
            if mono.is_empty() {
                parts.push(c.to_string());
            } else if *c == CRational::one() {
                parts.push(mono);
            } else if *c == CRational::from_i64(-1) {
                parts.push(format!("-{mono}"));
            } else {
                parts.push(format!("{c}*{mono}"));
            }
        }
        parts.join(" + ")
    }
}

/// Canonical rational function `num(s) / Π_ℓ L_ℓ(s)^{e_ℓ}` over `ℚ(i)(s₁, …, s_r)`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SymRatFunc {
    pub num: MultiPoly,
    #[serde(with = "btree_entries")]
    pub den: BTreeMap<LinearForm, u32>,
}

impl SymRatFunc {
    pub fn zero() -> Self {
        Self {
            num: MultiPoly::zero(),
            den: BTreeMap::new(),
        }
    }

    pub fn constant(c: CRational) -> Self {
        Self {
            num: MultiPoly::constant(c),
            den: BTreeMap::new(),
        }
    }

    pub fn monomial(exp: Vec<u16>, c: CRational) -> Self {
        Self {
            num: MultiPoly::monomial(exp, c),
            den: BTreeMap::new(),
        }
    }

    /// The parameter `s_idx`.
    pub fn var(idx: usize) -> Self {
        let mut exp = vec![0u16; idx + 1];
        exp[idx] = 1;
        Self::monomial(exp, CRational::one())
    }

    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    pub fn is_real(&self) -> bool {
        self.num.terms.values().all(CRational::is_real)
    }

    pub fn conj(&self) -> Self {
        Self {
            num: self.num.conj(),
            den: self.den.clone(),
        }
    }

    pub fn neg(&self) -> Self {
        Self {
            num: self.num.neg(),
            den: self.den.clone(),
        }
    }

    pub fn scale(&self, factor: &CRational) -> Self {
        if factor.is_zero() {
            return Self::zero();
        }
        Self {
            num: self.num.scale(factor),
            den: self.den.clone(),
        }
    }

    fn canonicalize(&mut self) {
        if self.num.is_zero() {
            self.den.clear();
            return;
        }
        let forms: Vec<LinearForm> = self.den.keys().cloned().collect();
        for form in forms {
            while let Some(&e) = self.den.get(&form)
                && e > 0
                && let Some(q) = self.num.div_exact_linear(&form)
            {
                self.num = q;
                if e == 1 {
                    self.den.remove(&form);
                } else {
                    self.den.insert(form.clone(), e - 1);
                }
            }
        }
        self.den.retain(|_, e| *e > 0);
    }

    /// Sum of denominator multiplicities.
    pub fn den_degree(&self) -> u32 {
        self.den.values().copied().fold(0u32, u32::saturating_add)
    }

    /// Maximum total degree of the numerator or denominator.
    pub fn max_degree(&self) -> u32 {
        self.num.max_degree().max(self.den_degree())
    }

    pub fn checked_add(&self, rhs: &Self) -> Option<Self> {
        if self.is_zero() {
            return Some(rhs.clone());
        }
        if rhs.is_zero() {
            return Some(self.clone());
        }
        let mut lcm = self.den.clone();
        for (f, &e) in &rhs.den {
            lcm.entry(f.clone())
                .and_modify(|cur| *cur = (*cur).max(e))
                .or_insert(e);
        }
        let mut lhs_num = self.num.clone();
        let mut rhs_num = rhs.num.clone();
        for (f, &target) in &lcm {
            let dl = target - self.den.get(f).copied().unwrap_or(0);
            if dl > 0 {
                lhs_num = lhs_num.checked_mul(&f.to_poly().checked_pow(dl)?)?;
            }
            let dr = target - rhs.den.get(f).copied().unwrap_or(0);
            if dr > 0 {
                rhs_num = rhs_num.checked_mul(&f.to_poly().checked_pow(dr)?)?;
            }
        }
        let mut out = Self {
            num: lhs_num.add(&rhs_num),
            den: lcm,
        };
        out.canonicalize();
        Some(out)
    }

    pub fn add(&self, rhs: &Self) -> Self {
        self.checked_add(rhs)
            .expect("symbolic rational exponent overflow")
    }

    pub fn checked_sub(&self, rhs: &Self) -> Option<Self> {
        self.checked_add(&rhs.neg())
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        self.add(&rhs.neg())
    }

    pub fn checked_mul(&self, rhs: &Self) -> Option<Self> {
        if self.is_zero() || rhs.is_zero() {
            return Some(Self::zero());
        }
        let mut den = self.den.clone();
        for (f, &e) in &rhs.den {
            let slot = den.entry(f.clone()).or_insert(0);
            *slot = slot.checked_add(e)?;
        }
        let mut out = Self {
            num: self.num.checked_mul(&rhs.num)?,
            den,
        };
        out.canonicalize();
        Some(out)
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        self.checked_mul(rhs)
            .expect("symbolic rational exponent overflow")
    }

    pub fn checked_pow(&self, exp: u32) -> Option<Self> {
        if exp == 0 {
            return Some(Self::constant(CRational::one()));
        }
        let mut base = self.clone();
        let mut acc = Self::constant(CRational::one());
        let mut e = exp;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.checked_mul(&base)?;
            }
            e >>= 1;
            if e > 0 {
                base = base.checked_mul(&base)?;
            }
        }
        Some(acc)
    }

    /// Divide by the nonzero linear form `Σ_a coeffs[a] s_a`.
    pub fn div_linear(&self, coeffs: &[Rational]) -> Option<Self> {
        let (lead, monic) = LinearForm::normalize(coeffs)?;
        if self.is_zero() {
            return Some(Self::zero());
        }
        let inv = CRational::real(lead).inv()?;
        let mut out = Self {
            num: self.num.scale(&inv),
            den: self.den.clone(),
        };
        let multiplicity = out.den.entry(monic).or_default();
        *multiplicity = multiplicity.checked_add(1)?;
        out.canonicalize();
        Some(out)
    }

    /// Divide by a factored-monomial rational function `c · (Π s_a^{e_a}) / (Π L_ℓ^{d_ℓ})`.
    pub fn div_monomial_ratfunc(&self, rhs: &Self) -> Option<Self> {
        if rhs.num.terms.len() != 1 {
            return None;
        }
        if self.is_zero() {
            return Some(Self::zero());
        }
        let (exp, coeff) = rhs.num.terms.iter().next()?;
        let inv_coeff = coeff.inv()?;
        let mut num = self.num.scale(&inv_coeff);
        for (f, &d) in &rhs.den {
            if d > 0 {
                num = num.checked_mul(&f.to_poly().checked_pow(d)?)?;
            }
        }
        let mut den = self.den.clone();
        for (i, &e) in exp.iter().enumerate() {
            if e > 0 {
                let slot = den.entry(LinearForm::unit(i)).or_insert(0);
                *slot = slot.checked_add(u32::from(e))?;
            }
        }
        let mut out = Self { num, den };
        out.canonicalize();
        Some(out)
    }

    /// The number of leading variables the value depends on.
    fn arity(&self) -> usize {
        let last = |nonzero: Option<usize>| nonzero.map_or(0, |i| i + 1);
        let num = self.num.terms.keys();
        let num = num.map(|e| last(e.iter().rposition(|&k| k != 0)));
        let den = self.den.keys();
        let den = den.map(|f| last(f.coeffs.iter().rposition(|c| !c.is_zero())));
        num.chain(den).max().unwrap_or(0)
    }

    /// The value at `values`; `None` at a pole, or where a variable has no value.
    pub fn eval(&self, values: &[Rational]) -> Option<CRational> {
        if self.arity() > values.len() {
            return None;
        }
        if self.is_zero() {
            return Some(CRational::zero());
        }
        let mut den_val = Rational::one();
        for (f, &e) in &self.den {
            let fv = f.eval(values);
            if fv.is_zero() {
                return None;
            }
            for _ in 0..e {
                den_val = &den_val * &fv;
            }
        }
        let inv = CRational::real(den_val).inv()?;
        Some(&self.num.eval(values) * &inv)
    }

    pub fn format_with_vars(&self, vars: &[impl AsRef<str>]) -> String {
        if self.is_zero() {
            return "0".into();
        }
        let num_str = self.num.format_with_vars(vars);
        if self.den.is_empty() {
            return num_str;
        }
        let num_wrapped = if self.num.terms.len() > 1 {
            format!("({num_str})")
        } else {
            num_str
        };
        let den_parts: Vec<String> = self
            .den
            .iter()
            .map(|(f, &e)| {
                let s = f.format_with_vars(vars);
                let multi = f.coeffs.iter().filter(|c| !c.is_zero()).count() > 1;
                let base = if multi { format!("({s})") } else { s };
                if e == 1 { base } else { format!("{base}^{e}") }
            })
            .collect();
        let den_str = if den_parts.len() == 1 {
            den_parts[0].clone()
        } else {
            format!("({})", den_parts.join("*"))
        };
        format!("{num_wrapped}/{den_str}")
    }
}

impl Coefficient for SymRatFunc {
    fn zero() -> Self {
        Self::zero()
    }
    fn from_scalar(c: CRational) -> Self {
        Self::constant(c)
    }
    fn as_scalar(&self) -> Option<CRational> {
        if self.is_zero() {
            return Some(CRational::zero());
        }
        let constant = self.num.terms.get(&Vec::new())?;
        (self.den.is_empty() && self.num.terms.len() == 1).then(|| constant.clone())
    }
    fn is_zero(&self) -> bool {
        self.is_zero()
    }
    fn plus(&self, rhs: &Self) -> Self {
        self.add(rhs)
    }
    fn times(&self, rhs: &Self) -> Self {
        self.mul(rhs)
    }
    fn times_scalar(&self, by: &CRational) -> Self {
        self.scale(by)
    }
    fn negated(&self) -> Self {
        self.neg()
    }
    fn conjugate(&self) -> Self {
        self.conj()
    }

    fn scalar_ratio(&self, by: &Self) -> Option<CRational> {
        let (power, coefficient) = by.num.terms.first_key_value()?;
        if self.is_zero() {
            return Some(CRational::zero());
        }
        // A nonzero scalar preserves the reduced denominator and monomial support.
        // Compare the whole numerator without constructing a reciprocal of it.
        if self.den != by.den {
            return None;
        }
        let ratio = self.num.terms.get(power)?.checked_div(coefficient)?;
        (self.num == by.num.scale(&ratio)).then_some(ratio)
    }

    /// Defined where the numerator of `by` is one monomial or a real linear form: the
    /// denominators of this field are products of linear forms.
    fn checked_div(&self, by: &Self) -> Option<Self> {
        if let Some(quotient) = self.div_monomial_ratfunc(by) {
            return Some(quotient);
        }
        let mut linear = Vec::new();
        for (exp, c) in &by.num.terms {
            let var = exp.len().checked_sub(1)?;
            if exp[var] != 1 || exp[..var].iter().any(|e| *e > 0) || !c.is_real() {
                return None;
            }
            linear.resize(linear.len().max(var + 1), Rational::zero());
            linear[var] = c.re.clone();
        }
        let num = by.den.iter().try_fold(self.num.clone(), |n, (f, d)| {
            n.checked_mul(&f.to_poly().checked_pow(*d)?)
        })?;
        Self {
            num,
            den: self.den.clone(),
        }
        .div_linear(&linear)
    }

    fn split<W: Monomial>(op: &Poly<W, Self>) -> Vec<(Self, Poly<W>)> {
        type Key = (std::cmp::Reverse<Vec<u16>>, BTreeMap<LinearForm, u32>);
        let mut parts: BTreeMap<Key, (Self, Poly<W>)> = BTreeMap::new();
        for (word, coeff) in op.terms() {
            for (exp, c) in &coeff.num.terms {
                let mut scale = Self {
                    num: MultiPoly::monomial(exp.clone(), CRational::one()),
                    den: coeff.den.clone(),
                };
                scale.canonicalize();
                let exp = scale.num.terms.keys().next().cloned().unwrap_or_default();
                parts
                    .entry((std::cmp::Reverse(exp), scale.den.clone()))
                    .or_insert_with(|| (scale, Poly::zero()))
                    .1
                    .add_term(word.clone(), c);
            }
        }
        parts
            .into_values()
            .filter(|(_, p)| p.n_terms() > 0)
            .collect()
    }

    fn render<N: AsRef<str>>(&self, params: &[N]) -> String {
        self.format_with_vars(params)
    }

    fn denominator_forms(&self) -> Vec<LinearForm> {
        self.den.keys().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64, d: i64) -> Rational {
        Rational::new_i64(n, d).unwrap()
    }

    #[test]
    fn a_variable_without_a_value_leaves_no_value() {
        let (u, j) = (SymRatFunc::var(0), SymRatFunc::var(1));
        let inverse = SymRatFunc::one().checked_div(&u.add(&j)).unwrap();
        for f in [&j, &inverse] {
            assert_eq!(f.eval(&[q(4, 1)]), None);
            assert!(f.eval(&[q(4, 1), q(1, 1)]).is_some());
        }
        assert_eq!(u.eval(&[q(4, 1)]), Some(CRational::ratio(4, 1)));
    }

    #[test]
    fn checked_arithmetic_rejects_u16_exponent_overflow() {
        let u = SymRatFunc::var(0);
        let u32 = u.checked_pow(32).unwrap();
        let u1024 = u32.checked_pow(32).unwrap();
        let u32768 = u1024.checked_pow(32).unwrap();
        assert_eq!(u32768.max_degree(), 32768);
        assert!(u32768.checked_pow(2).is_none());
        assert!(u32768.checked_mul(&u32768).is_none());
    }

    #[test]
    fn linear_division_checks_synthetic_products_and_multiplicities() {
        // Substitution of u = -j would push j past the exponent limit.
        // This rules out exact division, leaving the fraction unreduced.
        for power in [1, 2] {
            let numerator = SymRatFunc::monomial(vec![power, u16::MAX], CRational::one());
            let fraction = numerator.div_linear(&[q(1, 1), q(1, 1)]).unwrap();
            assert_eq!(fraction.num, numerator.num);
            assert_eq!(fraction.den_degree(), 1);
        }
        let mut fraction = SymRatFunc::one();
        fraction.den.insert(LinearForm::unit(0), u32::MAX);
        assert!(fraction.div_linear(&[q(1, 1)]).is_none());
    }

    #[test]
    fn cancels_linear_factors_into_canonical_lowest_terms() {
        let u = SymRatFunc::var(0);
        let d = SymRatFunc::var(1);
        let sum = u.add(&d);
        let diff = u.sub(&d);
        let prod = sum.mul(&diff);
        let reduced = prod.div_linear(&[q(1, 1), q(-1, 1)]).unwrap();
        assert_eq!(reduced, sum);
        assert!(reduced.den.is_empty());

        let frac = SymRatFunc::constant(CRational::from_i64(2))
            .div_linear(&[q(2, 1), q(-2, 1)])
            .unwrap();
        let back = frac.mul(&diff);
        assert_eq!(back, SymRatFunc::constant(CRational::one()));
        assert_eq!(frac.eval(&[q(5, 1), q(2, 1)]), Some(CRational::ratio(1, 3)));
    }

    #[test]
    fn div_monomial_ratfunc_inverts_multiscale_factors() {
        let t = SymRatFunc::var(0);
        let t2_over_u = t.mul(&t).div_linear(&[q(0, 1), q(1, 1)]).unwrap();
        let inv = SymRatFunc::constant(CRational::one())
            .div_monomial_ratfunc(&t2_over_u)
            .unwrap();
        let check = inv.mul(&t2_over_u);
        assert_eq!(check, SymRatFunc::constant(CRational::one()));
    }

    #[test]
    fn json_round_trip_preserves_multivariate_sym_rat_func() {
        let u = SymRatFunc::var(0);
        let d = SymRatFunc::var(1);
        let expr = u
            .add(&d)
            .div_linear(&[q(1, 1), q(-1, 1)])
            .unwrap()
            .div_linear(&[q(1, 1), q(0, 1)])
            .unwrap();
        let val = serde_json::to_value(&expr).expect("SymRatFunc must serialize to JSON");
        let back: SymRatFunc =
            serde_json::from_value(val).expect("SymRatFunc must deserialize from JSON");
        assert_eq!(back, expr);
    }

    #[test]
    fn elements_do_not_depend_on_the_number_of_declared_parameters() {
        let (u, j) = (SymRatFunc::var(0), SymRatFunc::var(1));
        // J leaves no trace once it cancels.
        assert_eq!(u.add(&j).sub(&j), u);
        assert_eq!(u.add(&j).sub(&u.add(&j)), SymRatFunc::zero());
        assert_eq!(
            LinearForm::normalize(&[q(2, 1), q(0, 1)]),
            LinearForm::normalize(&[q(2, 1)])
        );
        assert_eq!(
            SymRatFunc::constant(CRational::one()).as_scalar(),
            Some(CRational::one())
        );
        assert_eq!(u.as_scalar(), None);
    }

    #[test]
    fn division_covers_monomials_and_linear_forms_and_refuses_the_rest() {
        let (u, j) = (SymRatFunc::var(0), SymRatFunc::var(1));
        let one = SymRatFunc::constant(CRational::one());
        for by in [u.clone(), u.sub(&j), u.add(&j).checked_div(&u).unwrap()] {
            assert_eq!(one.checked_div(&by).unwrap().mul(&by), one);
        }
        assert_eq!(one.checked_div(&SymRatFunc::zero()), None);
        assert_eq!(one.checked_div(&u.add(&one)), None);
        assert_eq!(one.checked_div(&u.mul(&u).add(&j)), None);
    }
}
