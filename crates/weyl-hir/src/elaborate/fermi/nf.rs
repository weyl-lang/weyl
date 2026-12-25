use super::*;

impl Elaborator {
    /// Whether scalar reference `id` is the imaginary unit: an `i` the elaborator typed
    /// complex, not a summation index `i`.
    pub(super) fn is_imaginary_ref(&self, id: ExprId) -> bool {
        matches!(&self.module.exprs[id], Expr::ScalarRef(name) if name == "i")
            && self.module.symbols.get("i").is_none()
            && self
                .module
                .types
                .get_expr(id)
                .is_some_and(|t| t.ty == Ty::Scalar(ScalarTy::Complex))
    }

    /// Whether a sum or product over an index named `i` has `i` as a scalar factor, where
    /// it stands for the site and not for the imaginary unit.
    pub(super) fn index_i_is_a_factor(&self, id: ExprId, bound: bool, depth: usize) -> bool {
        if depth > 96 {
            return false;
        }
        let go = |id| self.index_i_is_a_factor(id, bound, depth + 1);
        match &self.module.exprs[id] {
            Expr::ScalarRef(name) if name == "i" => bound,
            Expr::Ref { name, .. } | Expr::ScalarRef(name) => {
                self.module.define_body(name).is_some_and(go)
            }
            Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) => {
                go(*a) || go(*b)
            }
            Expr::Sum { binder, body, .. } | Expr::Prod { binder, body, .. } => {
                self.index_i_is_a_factor(*body, bound || binder == "i", depth + 1)
            }
            Expr::Neg(a) | Expr::Adjoint(a) | Expr::Pow { base: a, .. } => go(*a),
            Expr::Scale(s, a) => {
                go(*a)
                    || match s {
                        ScalarExpr::Var(name) if name == "i" => bound,
                        ScalarExpr::Expr(e) => go(*e),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// A real indeterminate for the named scalar, unless it is declared complex; an
    /// undeclared `i` is the imaginary unit.
    pub(super) fn param_nf(&self, name: &SmolStr, table: &mut ModeTable) -> Option<SymFermi> {
        if name == "i" && self.module.symbols.get(name).is_none() {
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
            // A summation index (`Σ_i i Sᶻ_i`) is the site it stands for, never the
            // imaginary unit, which the elaborator keeps as `ImagUnit`.
            ScalarExpr::Var(name) if table.bound.contains(name) => {
                Some(scalar(CRational::from_i64(table.bound_number(name)?)))
            }
            ScalarExpr::Var(name) => self.param_nf(name, table),
            ScalarExpr::Neg(inner) => Some(self.scalar_nf(inner, table, depth)?.neg()),
            ScalarExpr::Expr(id) => {
                let nf = self.fermion_nf(*id, table, depth + 1)?;
                (!nf.operator && !nf.summed).then_some(nf.poly)
            }
        }
    }

    /// The normal form of expression `id`, or `None` if it is not a polynomial in
    /// fermion modes with real symbolic couplings.
    pub(in crate::elaborate) fn fermion_nf(
        &self,
        id: ExprId,
        table: &mut ModeTable,
        depth: u32,
    ) -> Option<FermiNf> {
        if depth > MAX_NF_DEPTH {
            table.depth_cut = true;
            return None;
        }
        let plain = |poly: SymFermi| FermiNf {
            poly,
            summed: false,
            fermionic: false,
            operator: false,
        };
        let d = depth + 1;
        Some(match &self.module.exprs[id] {
            // A Pauli operator is twice a spin-½ component.
            Expr::Gen {
                generator,
                comp: crate::hir::CompIdx::Pauli(axis),
                site,
            } if self.species_of(generator).is_none() => {
                let component = match axis {
                    weyl_canonical::PauliAxis::X => SpinComponent::X,
                    weyl_canonical::PauliAxis::Y => SpinComponent::Y,
                    weyl_canonical::PauliAxis::Z => SpinComponent::Z,
                };
                // A site the ring's period reduces is invisible to the bicharacter of
                // the reference strip, so the claim needs this normal form.
                let folded = table.folds(generator, site);
                FermiNf {
                    poly: scalar(CRational::from_i64(2)).mul(&spin(&SpinPoly::spin(
                        table.mode(generator, site)?,
                        1,
                        component,
                    ))),
                    summed: false,
                    fermionic: folded,
                    operator: true,
                }
            }
            Expr::Gen {
                generator,
                comp,
                site,
            } => {
                let species = self.species_of(generator)?;
                let mode = match species {
                    Species::Parafermion(_) => {
                        let field = self.mode_fields.iter().position(|(f, _)| f == generator)?;
                        table.para_mode(field, generator, site)?
                    }
                    _ => table.mode(generator, site)?,
                };
                let poly = match species {
                    Species::Finite => {
                        let CompIdx::Named(c) = comp else { return None };
                        self.symbolic_matrix(generator, c, site, mode, table)?
                    }
                    Species::Fermion => fermi(FermiWord::annihilate(mode)),
                    // γ = c + c†: Hermitian, γ² = 1, distinct modes anticommute.
                    Species::Majorana => {
                        fermi(FermiWord::annihilate(mode)).add(&fermi(FermiWord::create(mode)))
                    }
                    Species::Boson => {
                        let cap = self
                            .module
                            .items
                            .iter()
                            .find_map(|(_, item)| {
                                if let crate::hir::Item::Given(g) = item
                                    && g.names.iter().any(|n| n == generator)
                                    && let crate::hir::GivenIdentity::BosonField {
                                        max_occupation,
                                        ..
                                    } = &g.identity
                                {
                                    Some(max_occupation.unwrap_or(0))
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(0);
                        bose(BoseWord::power_truncated(mode, 0, 1, cap))
                    }
                    Species::Parafermion(n) => para(ParaWord::generator(n, mode)),
                    Species::Spin(two_s) => {
                        let crate::hir::CompIdx::Named(c) = comp else {
                            return None;
                        };
                        spin(&SpinPoly::spin(mode, two_s, SpinComponent::parse(c)?))
                    }
                };
                FermiNf {
                    poly,
                    summed: false,
                    fermionic: true,
                    operator: true,
                }
            }
            Expr::Number(n) => plain(scalar(CRational::from_i64(*n))),
            // A summation index used as a weight (`Σ_j j Sᶻ_j`) is the site it stands for
            // while the sum is written out; a symbolic site has no polynomial weight.
            // The elaborator types the imaginary unit complex and a bound `i` real.
            Expr::ScalarRef(name) if self.is_imaginary_ref(id) => plain(scalar(CRational::i())),
            Expr::ScalarRef(name) if table.bound.contains(name) => {
                plain(scalar(CRational::from_i64(table.bound_number(name)?)))
            }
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
                let poly = within_nf(if matches!(self.module.exprs[id], Expr::Add(..)) {
                    x.poly.add(&y.poly)
                } else {
                    x.poly.sub(&y.poly)
                })?;
                FermiNf {
                    poly,
                    summed: x.summed || y.summed,
                    fermionic: x.fermionic || y.fermionic,
                    operator: x.operator || y.operator,
                }
            }
            Expr::Mul(a, b) => {
                let (x, y) = (
                    self.fermion_nf(*a, table, d)?,
                    self.fermion_nf(*b, table, d)?,
                );
                // A scalar may multiply a sum; two operators may not if either is one.
                if (x.summed && y.operator)
                    || (y.summed && x.operator)
                    || (x.summed && y.summed)
                    || table.coincident(&x.poly, &y.poly, false)
                {
                    return None;
                }
                FermiNf {
                    poly: bounded_mul(&x.poly, &y.poly)?,
                    summed: x.summed || y.summed,
                    fermionic: x.fermionic || y.fermionic,
                    operator: x.operator || y.operator,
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
                    poly: within_nf(x.poly.scale(&inv))?,
                    ..x
                }
            }
            Expr::Scale(s, inner) => {
                let x = self.fermion_nf(*inner, table, d)?;
                let c = self.scalar_nf(s, table, d)?;
                FermiNf {
                    poly: bounded_mul(&c, &x.poly)?,
                    ..x
                }
            }
            Expr::Comm { lhs, rhs, anti } => {
                let (x, y) = (
                    self.fermion_nf(*lhs, table, d)?,
                    self.fermion_nf(*rhs, table, d)?,
                );
                if x.summed || y.summed || table.coincident(&x.poly, &y.poly, true) {
                    return None;
                }
                FermiNf {
                    poly: bounded_bracket(&x.poly, &y.poly, *anti)?,
                    summed: false,
                    fermionic: x.fermionic || y.fermionic,
                    operator: x.operator || y.operator,
                }
            }
            Expr::Pow { base, exp } => {
                let x = self.fermion_nf(*base, table, d)?;
                // A parafermion monomial's power stays one term, so it reaches every
                // reduced exponent; any other power may grow, and is cut off sooner.
                let mut terms = x.poly.terms();
                let para_monomial = matches!(
                    (terms.next(), terms.next()),
                    (Some((Tensor(_, Tensor(f, Tensor(b, Tensor(s, _)))), _)), None)
                        if *f == FermiWord::identity()
                            && *b == BoseWord::identity()
                            && *s == SpinWord::identity()
                );
                let limit = if para_monomial {
                    weyl_canonical::MAX_PARAFERMION_ORDER as i32
                } else {
                    16
                };
                if x.summed
                    || !(0..=limit).contains(exp)
                    || (*exp > 1 && table.coincident(&x.poly, &x.poly, false))
                {
                    return None;
                }
                FermiNf {
                    poly: bounded_pow(&x.poly, *exp as u32)?,
                    ..x
                }
            }
            Expr::Sum {
                binder,
                domain,
                body,
            } if table.expands(binder, domain, self.geom.name.as_str()) => {
                let n = table.expand?;
                let mut out = plain(SymFermi::zero());
                for at in 1..=n {
                    table.expand_budget = table.expand_budget.checked_sub(1)?;
                    let x = table.binding_at(
                        binder,
                        Some((0, SmolStr::new(at.to_string()))),
                        |table| self.fermion_nf(*body, table, d),
                    )?;
                    if x.summed {
                        return None;
                    }
                    out.poly += x.poly;
                    out.poly = within_nf(std::mem::take(&mut out.poly))?;
                    out.fermionic |= x.fermionic;
                    out.operator |= x.operator;
                }
                out
            }
            Expr::Sum {
                binder,
                domain,
                body,
            } => {
                let x = table.binding(binder, |table| {
                    if let DomainExpr::Bonds { partner } = domain {
                        table.binding(partner, |table| {
                            table
                                .distinct
                                .push((table.index_site(binder).1, table.index_site(partner).1));
                            let result = self.fermion_nf(*body, table, d);
                            table.distinct.pop();
                            result
                        })
                    } else {
                        self.fermion_nf(*body, table, d)
                    }
                })?;
                if x.summed {
                    return None;
                }
                let tag = ParamWord::var(table.sum_tag(binder, domain));
                let tag = SymFermi::monomial(Tensor(tag, FieldWord::identity()), CRational::one());
                FermiNf {
                    poly: bounded_mul(&tag, &x.poly)?,
                    summed: true,
                    fermionic: x.fermionic,
                    operator: x.operator,
                }
            }
            Expr::Ref { name, indices, .. } if indices.is_empty() => {
                let body = *self.define_exprs.get(name)?;
                if body == id {
                    return None;
                }
                let key = (body, table.bound.len(), None);
                if let Some(nf) = table.defined.get(&key) {
                    return nf.clone();
                }
                let (nf, cut) = table.tracking_cut(|table| {
                    table.in_definition(|table| self.fermion_nf(body, table, d))
                });
                if !cut {
                    table.defined.insert(key, nf.clone());
                }
                nf?
            }
            // A family member `A_1`, `A_{i+1}`: the body with its index bound to the site
            // read where the member is referenced.
            Expr::Ref { name, indices, .. } if indices.len() == 1 => {
                let body = *self.define_exprs.get(name)?;
                let symbol = self.module.symbols.get(name)?;
                let crate::hir::Item::Define(def) = &self.module.items[symbol.item] else {
                    return None;
                };
                let param = def.index_param.clone().filter(|_| !def.is_function)?;
                if body == id {
                    return None;
                }
                let at = table.site_key(&indices[0]);
                let key = (body, table.bound.len(), Some(at.clone()));
                if let Some(nf) = table.defined.get(&key) {
                    return nf.clone();
                }
                let (nf, cut) = table.tracking_cut(|table| {
                    table.in_definition(|table| {
                        table.binding_at(&param, Some(at), |table| self.fermion_nf(body, table, d))
                    })
                });
                if !cut {
                    table.defined.insert(key, nf.clone());
                }
                nf?
            }
            _ => return None,
        })
    }

    pub(super) fn exchange_orders(&self, id: ExprId) -> std::collections::BTreeSet<u32> {
        self.module
            .spaces
            .iter()
            .filter(|(field, s)| {
                s.statistics > 1
                    && self.mentions(id, &|g, _| g == field.as_str(), &mut HashMap::new(), 0)
            })
            .map(|(_, s)| s.statistics)
            .collect()
    }

    pub(super) fn coefficient_order(&self) -> Option<u32> {
        let conductor = self.mode_fields.iter().find_map(|(_, s)| {
            if let Species::Parafermion(n) = s {
                Some(*n)
            } else {
                None
            }
        });
        if let Some(n) = conductor {
            return Some(n);
        }
        if let Some(n) = self
            .module
            .spaces
            .values()
            .map(|s| s.statistics)
            .find(|n| *n > 2)
        {
            return Some(n);
        }
        (1..=weyl_canonical::MAX_PARAFERMION_ORDER).find(|n| {
            self.module.spaces.values().all(|space| {
                n.is_multiple_of(space.statistics)
                    && space.matrices.values().all(|m| n.is_multiple_of(m.order))
            })
        })
    }

    pub(in crate::elaborate) fn pcut_identity(&self, a: ExprId, b: Option<ExprId>) -> Option<bool> {
        let wrap = self.sites_wrap();
        let evaluate = |expand: Option<i64>| {
            under_every_site_order(wrap.clone(), |table| {
                if let Some(n) = expand {
                    table.expand_over(n)
                }
                let x = self.fermion_nf(a, table, 0)?;
                if x.summed {
                    return None;
                }
                let ok = if let Some(rhs) = b {
                    let y = self.fermion_nf(rhs, table, 0)?;
                    if y.summed {
                        return None;
                    }
                    table.equal(
                        &bounded_bracket(&x.poly, &y.poly, false)?,
                        &SymFermi::zero(),
                    )?
                } else {
                    table.equal(&x.poly, &x.poly.adjoint())?
                        && table.equal(&bounded_mul(&x.poly, &x.poly)?, &SymFermi::identity())?
                };
                (!table.unexpanded).then_some(ok)
            })
        };
        let orders = evaluate(None).or_else(|| evaluate(Some(wrap.sites()?)))?;
        if orders.values.iter().all(|v| *v) {
            Some(true)
        } else if orders.approximate {
            None
        } else {
            Some(false)
        }
    }

    pub(in crate::elaborate) fn bracket_class(
        &self,
        id: ExprId,
    ) -> Option<(NfClass, crate::elaborate::BracketValue)> {
        let wrap = self.sites_wrap();
        let evaluate = |expand: Option<i64>| {
            under_every_site_order(wrap.clone(), |table| {
                table.bound = self.big_op_binders.clone();
                table.bound_at = vec![None; table.bound.len()];
                if let Some(n) = expand {
                    table.expand_over(n);
                }
                let nf = self.fermion_nf(id, table, 0)?;
                if nf.summed || table.unexpanded {
                    return None;
                }
                let poly = table.restrict(nf.poly.clone())?;
                let constant = poly.constant();
                let scalar = table
                    .equal(&nf.poly, &SymFermi::scalar(constant.clone()))?
                    .then_some(constant);
                Some((
                    NfClass {
                        zero: poly.is_zero(),
                        herm: weyl_types::herm_of(&poly),
                        grade: poly.grade(),
                    },
                    scalar,
                ))
            })
        };
        let orders = evaluate(None).or_else(|| evaluate(Some(wrap.sites()?)))?;
        let (classes, values): (Vec<_>, Vec<_>) = orders.values.into_iter().unzip();
        Some((
            NfClass::common(&classes)?,
            crate::elaborate::BracketValue::Exact {
                values,
                approximate: orders.approximate,
            },
        ))
    }

    /// What the exact normal form of expression `id` shows in every relative order of the
    /// parafermion sites, when it is built from modes (and, unless `summed`, is no sum).
    /// `None` means the normal form cannot decide it, and the conservative type stands.
    /// `binders` are the sum binders enclosing `id`, outermost first: bound indices,
    /// which may coincide with any site.
    pub(in crate::elaborate) fn mode_class(
        &self,
        id: ExprId,
        summed: bool,
        binders: &[SmolStr],
    ) -> Option<NfClass> {
        // Without a mode there is nothing to classify: skip expanding Pauli words, unless
        // they sit on a ring of known period, which may fold two sites into one.
        let wrap = self.sites_wrap();
        let wanted = |g: &str, comp: Option<&CompIdx>| {
            self.species_of(g).is_some()
                || (matches!(comp, Some(CompIdx::Pauli(_))) && wrap.period(g).is_some())
        };
        if !self.mentions(id, &wanted, &mut HashMap::new(), 0) {
            return None;
        }
        let classes = |expand: Option<i64>| {
            under_every_site_order(wrap.clone(), |table| {
                table.bound = binders.to_vec();
                table.bound_at = vec![None; binders.len()];
                if let Some(sites) = expand {
                    table.expand_over(sites);
                }
                let nf = self.fermion_nf(id, table, 0)?;
                (nf.fermionic && !table.unexpanded && (summed || !nf.summed)).then(|| NfClass {
                    zero: nf.poly.is_zero(),
                    herm: weyl_types::herm_of(&nf.poly),
                    grade: nf.poly.grade(),
                })
            })
            .map(|verdicts| verdicts.values)
        };
        let mut all = classes(None);
        // A definition whose symbolic sums hide a cancellation (`Σ_j χ_1 − 4 χ_1` on four
        // sites) is written out site by site on one lattice of known length.
        if summed
            && binders.is_empty()
            && all.as_ref().is_none_or(|all| {
                all.iter()
                    .any(|c| c.herm == weyl_types::Herm::Gen || c.grade.is_none())
            })
            && let Some(expanded) = wrap.sites().and_then(|sites| classes(Some(sites)))
        {
            all = Some(expanded);
        }
        NfClass::common(&all?)
    }

    /// The ℤ_N charge (N > 2) of expression `id` over every relative order of the
    /// parafermion sites. Pauli factors enter as exact spin-½ words, so a neutral factor
    /// cannot hide a charged term; a ℤ₂ charge is fermion parity, which the operator type
    /// carries.
    pub(in crate::elaborate) fn mode_charge(&self, id: ExprId) -> ModeCharge {
        let Some(n) = self.mode_fields.iter().find_map(|(field, s)| match s {
            Species::Parafermion(n) if *n > 2 => Some(*n),
            _ => self
                .module
                .spaces
                .get(field)
                .map(|s| s.statistics)
                .filter(|n| *n > 2),
        }) else {
            return ModeCharge::Neutral;
        };
        let wrap = self.sites_wrap();
        match self.mode_charge_with(id, n, &wrap, None) {
            ModeCharge::Neutral => ModeCharge::Neutral,
            // Sums kept symbolic do not cancel against their written-out terms
            // (`Σ_j χ_1 − 4 χ_1` on four sites): on one lattice of known length the sums
            // are written out site by site, which decides what the tags hide.
            symbolic => match wrap.sites() {
                Some(sites) => match self.mode_charge_with(id, n, &wrap, Some(sites)) {
                    ModeCharge::Undecided(_) => symbolic,
                    expanded => expanded,
                },
                None => symbolic,
            },
        }
    }

    /// [`Self::mode_charge`] of a ℤ_`n` program, with sums written out over `expand`
    /// sites when given.
    fn mode_charge_with(&self, id: ExprId, n: u32, wrap: &Wrap, expand: Option<i64>) -> ModeCharge {
        let mut mentions = HashMap::new();
        let mut verdict = |table: &mut ModeTable| {
            if let Some(sites) = expand {
                table.expand_over(sites);
            }
            let part = self.mode_part(id, table, &mut HashMap::new(), &mut mentions, 0);
            if table.unexpanded {
                return ModeCharge::Undecided(n);
            }
            match part {
                // A charged term outside every sum is a charge. Charged sums alone are
                // not: on a periodic domain `Σ_i χ_{i+1} − Σ_i χ_i` vanishes, though the
                // shifted index keeps the two terms apart in the normal form.
                ModePart::Exact { poly, .. } => {
                    let mut charged = poly
                        .terms()
                        .filter(|(Tensor(_, Tensor(_, Tensor(_, Tensor(_, para)))), _)| {
                            para.charge() != 0
                        })
                        .map(|(Tensor(params, _), _)| {
                            params
                                .powers()
                                .iter()
                                .any(|&(v, _)| table.params[v as usize].starts_with("Σ⟨"))
                        })
                        .peekable();
                    if charged.peek().is_none() {
                        ModeCharge::Neutral
                    } else if charged.any(|summed| !summed) {
                        ModeCharge::Charged(n)
                    } else {
                        ModeCharge::Undecided(n)
                    }
                }
                ModePart::Unknown => ModeCharge::Undecided(n),
            }
        };
        let mut first = ModeTable {
            wrap: wrap.clone(),
            ..ModeTable::default()
        };
        let at_first = verdict(&mut first);
        if !first.ambiguous {
            // One relative order, but a charge of a term no placement realizes is not shown.
            return match at_first {
                ModeCharge::Charged(n) if !first.bounds_feasible() => ModeCharge::Undecided(n),
                other => other,
            };
        }
        // A charge seen only in orders the lattice may not realize is not shown.
        let realized = |charge: ModeCharge| match charge {
            ModeCharge::Charged(n) if first.approximate => ModeCharge::Undecided(n),
            other => other,
        };
        let scenario = |offsets| ModeTable {
            offsets: Some(offsets),
            wrap: wrap.clone(),
            ..ModeTable::default()
        };
        match first.site_orders() {
            Some(orders) => orders
                .into_iter()
                .map(|offsets| realized(verdict(&mut scenario(offsets))))
                .fold(ModeCharge::Neutral, ModeCharge::join),
            // Too many orders to enumerate: a charge seen in one of them is a charge.
            None => match first
                .spread_order()
                .map(|offsets| realized(verdict(&mut scenario(offsets))))
            {
                Some(ModeCharge::Charged(n)) => ModeCharge::Charged(n),
                _ => ModeCharge::Undecided(n),
            },
        }
    }

    /// The mode polynomial of `id`, memoized by expression so that shared definitions are
    /// normalized once.
    fn mode_part(
        &self,
        id: ExprId,
        table: &mut ModeTable,
        memo: &mut HashMap<(ExprId, usize), ModePart>,
        mentions: &mut HashMap<ExprId, bool>,
        depth: u32,
    ) -> ModePart {
        let key = (id, table.bound.len());
        if let Some(part) = memo.get(&key) {
            return part.clone();
        }
        if depth > MAX_NF_DEPTH {
            table.depth_cut = true;
            return ModePart::Unknown;
        }
        let d = depth + 1;
        let (part, cut) = table.tracking_cut(|table| match &self.module.exprs[id] {
            Expr::Add(a, b) | Expr::Sub(a, b) => {
                let x = self.mode_part(*a, table, memo, mentions, d);
                let y = self.mode_part(*b, table, memo, mentions, d);
                let sub = matches!(self.module.exprs[id], Expr::Sub(..));
                match (x, y) {
                    (
                        ModePart::Exact { poly: x, rest: rx },
                        ModePart::Exact { poly: y, rest: ry },
                    ) => within_nf(if sub { x.sub(&y) } else { x.add(&y) }).map_or(
                        ModePart::Unknown,
                        |poly| ModePart::Exact {
                            poly: Rc::new(poly),
                            rest: rx || ry,
                        },
                    ),
                    _ => ModePart::Unknown,
                }
            }
            Expr::Mul(a, b) => {
                let x = self.mode_part(*a, table, memo, mentions, d);
                let y = self.mode_part(*b, table, memo, mentions, d);
                match (x, y) {
                    // An opaque neutral remainder times a charged polynomial may vanish
                    // or not, so the charge of the product is out of reach.
                    (
                        ModePart::Exact { poly: x, rest: rx },
                        ModePart::Exact { poly: y, rest: ry },
                    ) if !(rx && para_charged(&y).is_some())
                        && !(ry && para_charged(&x).is_some())
                        && !(table.summed(&x) && table.summed(&y))
                        && !table.coincident(&x, &y, false) =>
                    {
                        bounded_mul(&x, &y).map_or(ModePart::Unknown, |poly| ModePart::Exact {
                            poly: Rc::new(poly),
                            rest: rx || ry,
                        })
                    }
                    _ => ModePart::Unknown,
                }
            }
            Expr::Neg(inner) => self
                .mode_part(*inner, table, memo, mentions, d)
                .map(|x| x.neg()),
            // Division by a nonzero number scales every term.
            Expr::Div(a, b) => {
                let inv = self
                    .fermion_nf(*b, table, d)
                    .filter(|x| x.poly == SymFermi::scalar(x.poly.constant()))
                    .and_then(|x| x.poly.constant().inv());
                match inv {
                    Some(inv) => self
                        .mode_part(*a, table, memo, mentions, d)
                        .and_then(|x| within_nf(x.scale(&inv))),
                    None => self.opaque_part(id, mentions),
                }
            }
            Expr::Adjoint(inner) => self
                .mode_part(*inner, table, memo, mentions, d)
                .map(|x| x.adjoint()),
            Expr::Scale(c, inner) => {
                let part = self.mode_part(*inner, table, memo, mentions, d);
                let c = self
                    .scalar_nf(c, table, d)
                    .or_else(|| complex_scalar_nf(c, table));
                match (c, part) {
                    (Some(c), part) => part.and_then(|x| bounded_mul(&c, x)),
                    (None, ModePart::Exact { poly, .. }) if para_charged(&poly).is_none() => {
                        ModePart::neutral()
                    }
                    (None, _) => ModePart::Unknown,
                }
            }
            // While sums are written out, the normal form expands this one.
            Expr::Sum { binder, domain, .. }
                if table.expands(binder, domain, self.geom.name.as_str()) =>
            {
                self.leaf_part(id, table, d).unwrap_or(ModePart::Unknown)
            }
            // A sum is tagged by its domain, as in the normal form: `Σ_i A − A` stays
            // charged when `A` is.
            Expr::Sum {
                binder,
                domain,
                body,
            } => {
                let part = table.binding(binder, |table| {
                    self.mode_part(*body, table, memo, mentions, d)
                });
                let tag = ParamWord::var(table.sum_tag(binder, domain));
                let tag = SymFermi::monomial(Tensor(tag, FieldWord::identity()), CRational::one());
                part.and_then(|x| bounded_mul(&tag, x))
            }
            Expr::Pow { base, exp } => match self.leaf_part(id, table, d) {
                Some(part) => part,
                None => match self.mode_part(*base, table, memo, mentions, d) {
                    part if *exp == 1 => part,
                    ModePart::Exact { poly, rest }
                        if (0..=16).contains(exp)
                            && !(rest && para_charged(&poly).is_some())
                            && !(*exp > 1
                                && (table.summed(&poly)
                                    || table.coincident(&poly, &poly, false))) =>
                    {
                        bounded_pow(&poly, *exp as u32).map_or(ModePart::Unknown, |x| {
                            ModePart::Exact {
                                poly: Rc::new(x),
                                rest: rest && *exp > 0,
                            }
                        })
                    }
                    _ => ModePart::Unknown,
                },
            },
            Expr::Ref { name, indices, .. } if indices.is_empty() => {
                match self.define_exprs.get(name) {
                    Some(&body) if body != id => {
                        table.in_definition(|table| self.mode_part(body, table, memo, mentions, d))
                    }
                    _ => self.opaque_part(id, mentions),
                }
            }
            _ => self
                .leaf_part(id, table, d)
                .unwrap_or_else(|| self.opaque_part(id, mentions)),
        });
        // Whatever cut the polynomial off, a part free of parafermions is neutral.
        let part = match part {
            ModePart::Unknown if !self.mentions_parafermion(id, mentions, 0) => ModePart::neutral(),
            part => part,
        };
        if !cut {
            memo.insert(key, part.clone());
        }
        part
    }

    fn leaf_part(&self, id: ExprId, table: &mut ModeTable, depth: u32) -> Option<ModePart> {
        self.fermion_nf(id, table, depth)
            .map(|nf| ModePart::exact(nf.poly))
    }

    /// An expression outside the normal form: neutral unless a parafermion occurs in it.
    fn opaque_part(&self, id: ExprId, mentions: &mut HashMap<ExprId, bool>) -> ModePart {
        if self.mentions_parafermion(id, mentions, 0) {
            ModePart::Unknown
        } else {
            ModePart::neutral()
        }
    }

    /// Whether a parafermion generator occurs in `id`, through definitions included.
    fn mentions_parafermion(
        &self,
        id: ExprId,
        memo: &mut HashMap<ExprId, bool>,
        depth: u32,
    ) -> bool {
        let wanted = |g: &str, _: Option<&CompIdx>| {
            matches!(self.species_of(g), Some(Species::Parafermion(_)))
                || self.module.spaces.get(g).is_some_and(|s| s.statistics > 2)
        };
        self.mentions(id, &wanted, memo, depth)
    }

    /// Whether `id` mentions a Cartesian component (`Sˣ_i`, `σᶻ_i`) of a field declared
    /// as a polar or axial vector: one component of a vector, whose rotation the strict
    /// indices of a term (parity characters, no axis) cannot follow.
    pub(in crate::elaborate) fn mentions_vector_component(&self, id: ExprId) -> bool {
        let vector = |g: &str, _: Option<&CompIdx>| {
            self.module.types.named_strict.get(g).is_some_and(|s| {
                matches!(
                    s.vector_kind,
                    weyl_types::VectorKind::Axial | weyl_types::VectorKind::Polar
                )
            })
        };
        self.mentions(id, &vector, &mut HashMap::new(), 0)
    }

    pub(in crate::elaborate) fn spin_orbit(
        &self,
        id: ExprId,
        group: &weyl_types::SpinGroup,
    ) -> Option<(bool, bool)> {
        if group.spin_rotation_order.is_some() || !self.mentions_vector_component(id) {
            return None;
        }
        let cluster = self.cluster(&[id]).ok()?;
        cluster.check_modes().ok()?;
        if !cluster.species.is_empty()
            || !cluster.bosons.is_empty()
            || cluster
                .spins
                .iter()
                .any(|(f, ..)| self.module.spaces.contains_key(f))
        {
            return None;
        }
        let mut table = ModeTable::default();
        let original = self
            .cluster_nf(id, &mut Vec::new(), &cluster, &mut table, 0)
            .ok()?;
        if !table.params.is_empty() {
            return None;
        }
        let mut fixed = true;
        let mut sum = SymFermi::zero();
        for element in &group.elements {
            let m = group.cartesian_spin(element);
            if m.iter().flatten().any(|(r, root)| *root && !r.is_zero()) {
                return None;
            }
            let sites = if element.space == weyl_types::SpinGroupElem::IDENTITY.space {
                (1..=cluster.n_sites).collect()
            } else {
                let points = if cluster.chain {
                    (1..=cluster.n_sites).map(|i| [i, 0, 0]).collect::<Vec<_>>()
                } else {
                    let crate::hir::Item::Given(decl)=self.module.items.values().find(|item|matches!(item,crate::hir::Item::Given(d) if d.names.contains(&cluster.host)))? else{return None};
                    let crate::hir::GivenIdentity::Lattice(spec) = &decl.identity else {
                        return None;
                    };
                    spec.coordinates()?
                };
                if points.len() != cluster.n_sites as usize {
                    return None;
                }
                weyl_rep::crystal::site_action(&points, &cluster.bonds, element.space)?
            };
            table.spin_image = Some(SpinImage {
                sites,
                matrix: m.map(|row| row.map(|(r, _)| r)),
                anti: element.antilinear,
            });
            let image = self
                .cluster_nf(id, &mut Vec::new(), &cluster, &mut table, 0)
                .ok()?;
            fixed &= image == original;
            sum = within_nf(sum.add(&if element.antilinear {
                image.adjoint()
            } else {
                image
            }))?;
        }
        Some((fixed, sum.is_zero()))
    }

    /// The Cartesian axes of `id` when it is a number times a product of single components
    /// (`Sˣ_i`, `σᶻ_j`) of fields that rotate with the spin fiber, in the order written,
    /// possibly summed over sites.
    pub(in crate::elaborate) fn spin_component_monomial(&self, id: ExprId) -> Option<Vec<u8>> {
        self.spin_axes(id, 0)
    }

    fn spin_axes(&self, id: ExprId, depth: u32) -> Option<Vec<u8>> {
        if depth > MAX_NF_DEPTH {
            return None;
        }
        match &self.module.exprs[id] {
            Expr::Number(_) | Expr::ScalarRef(_) => Some(Vec::new()),
            Expr::Neg(x) | Expr::Scale(_, x) | Expr::Sum { body: x, .. } => {
                self.spin_axes(*x, depth + 1)
            }
            Expr::Mul(a, b) => {
                let mut axes = self.spin_axes(*a, depth + 1)?;
                axes.extend(self.spin_axes(*b, depth + 1)?);
                Some(axes)
            }
            Expr::Ref { name, .. } => self.spin_axes(*self.define_exprs.get(name)?, depth + 1),
            Expr::Gen {
                generator, comp, ..
            } => {
                let kind = self.module.types.named_strict.get(generator)?.vector_kind;
                let spin = matches!(self.species_of(generator), Some(Species::Spin(_)))
                    || matches!(comp, CompIdx::Pauli(_));
                if !spin
                    || !matches!(
                        kind,
                        weyl_types::VectorKind::Axial | weyl_types::VectorKind::Polar
                    )
                {
                    return None;
                }
                match comp {
                    CompIdx::Pauli(weyl_canonical::PauliAxis::X) => Some(vec![0]),
                    CompIdx::Pauli(weyl_canonical::PauliAxis::Y) => Some(vec![1]),
                    CompIdx::Pauli(weyl_canonical::PauliAxis::Z) => Some(vec![2]),
                    CompIdx::Named(c) => match SpinComponent::parse(c)? {
                        SpinComponent::X => Some(vec![0]),
                        SpinComponent::Y => Some(vec![1]),
                        SpinComponent::Z => Some(vec![2]),
                        SpinComponent::Plus | SpinComponent::Minus => None,
                    },
                }
            }
            _ => None,
        }
    }

    /// Whether every element of `group` fixes each Cartesian component of a vector field
    /// that `id` mentions: then every such generator, and so the term, maps to itself.
    /// Spins and Pauli operators rotate with the spin fiber, other vectors with space;
    /// a ladder component needs both in-plane axes, and a whole vector field all three.
    /// When time reversal is known to fix the operator, an antilinear element is judged
    /// by its unitary part.
    pub(in crate::elaborate) fn vector_components_fixed(
        &self,
        id: ExprId,
        group: &weyl_types::SpinGroup,
        time_reversal_fixed: bool,
    ) -> bool {
        use weyl_types::Slot;
        let fixed = std::cell::Cell::new(true);
        let check = |g: &str, comp: Option<&CompIdx>| {
            let Some(kind) = self.module.types.named_strict.get(g).map(|s| s.vector_kind) else {
                return false;
            };
            let slot = match (self.species_of(g), comp, kind) {
                (Some(Species::Spin(_)), ..) | (_, Some(CompIdx::Pauli(_)), _) => Slot::Spin,
                (_, _, weyl_types::VectorKind::Polar) => Slot::Polar,
                (_, _, weyl_types::VectorKind::Axial) => Slot::Axial,
                (_, _, weyl_types::VectorKind::PseudoScalar) => {
                    if !group.fixes_pseudoscalar(time_reversal_fixed) {
                        fixed.set(false);
                    }
                    return false;
                }
                // A scalar is fixed by every unitary element; an antilinear one fixes it
                // only when time reversal fixes the whole operator.
                (_, _, weyl_types::VectorKind::Scalar) => {
                    if group.has_antilinear() && !time_reversal_fixed {
                        fixed.set(false);
                    }
                    return false;
                }
            };
            let axes: &[u8] = match comp {
                Some(CompIdx::Pauli(weyl_canonical::PauliAxis::X)) => &[0],
                Some(CompIdx::Pauli(weyl_canonical::PauliAxis::Y)) => &[1],
                Some(CompIdx::Pauli(weyl_canonical::PauliAxis::Z)) => &[2],
                Some(CompIdx::Named(c)) => match SpinComponent::parse(c) {
                    Some(SpinComponent::X) => &[0],
                    Some(SpinComponent::Y) => &[1],
                    Some(SpinComponent::Z) => &[2],
                    Some(SpinComponent::Plus | SpinComponent::Minus) => &[0, 1],
                    None => &[0, 1, 2],
                },
                None => &[0, 1, 2],
            };
            if !axes
                .iter()
                .all(|&a| group.fixes_axis(slot, a, time_reversal_fixed))
            {
                fixed.set(false);
            }
            // Never a "mention": the walk visits every generator.
            false
        };
        // A walk cut short at the depth limit reads as a mention: undecided.
        !self.mentions(id, &check, &mut HashMap::new(), 0) && fixed.get()
    }

    /// Whether `id` mentions a spin ladder component `S⁺_i` or `S⁻_i`. Time reversal maps
    /// it to `−S∓_i`, another operator, so the strict indices of a term carry no
    /// 𝒯 parity for it.
    pub(in crate::elaborate) fn mentions_spin_ladder(&self, id: ExprId) -> bool {
        let ladder = |g: &str, comp: Option<&CompIdx>| {
            matches!(self.species_of(g), Some(Species::Spin(_)))
                && matches!(comp, Some(CompIdx::Named(c))
                    if matches!(SpinComponent::parse(c), Some(SpinComponent::Plus | SpinComponent::Minus)))
        };
        self.mentions(id, &ladder, &mut HashMap::new(), 0)
    }

    /// Whether `id` is invariant under the antiunitary time reversal `Θ Sᵃ Θ⁻¹ = −Sᵃ`, by
    /// comparing its exact normal form with its image in every relative order of the
    /// parafermion sites. Decided only for polynomials in spins (Pauli operators
    /// included) with real couplings; a sum whose image differs is undecided, since a
    /// shift of the bound index may still match it.
    pub(in crate::elaborate) fn time_reversal_invariant(&self, id: ExprId) -> Option<bool> {
        let verdicts = under_every_site_order(self.sites_wrap(), |table| {
            let nf = self.fermion_nf(id, table, 0)?;
            let t_parity = |name: &str| {
                self.module
                    .types
                    .named_strict
                    .get(name)
                    .and_then(|s| s.t_parity)
            };
            let image = time_reversed(&nf.poly, &table.params, &t_parity)?;
            Some((image == nf.poly, nf.summed))
        })?;
        let (verdicts, approximate) = (verdicts.values, verdicts.approximate);
        if verdicts.iter().all(|&(holds, _)| holds) {
            Some(true)
        } else if !approximate && verdicts.iter().any(|&(holds, summed)| !holds && !summed) {
            Some(false)
        } else {
            None
        }
    }

    /// Whether a generator that `wanted` accepts occurs in `id`, through definitions
    /// included.
    pub(super) fn site_reach(
        &self,
        id: ExprId,
        memo: &mut HashMap<ExprId, i64>,
        depth: u32,
    ) -> i64 {
        if let Some(&seen) = memo.get(&id) {
            return seen;
        }
        if depth > MAX_NF_DEPTH {
            return 0;
        }
        memo.insert(id, 0);
        let d = depth + 1;
        let shift = |site: &SiteExpr| match site {
            SiteExpr::Indexed { delta, .. } => i64::from(delta.unsigned_abs()),
            _ => 0,
        };
        let mut most = |ids: &[ExprId]| {
            ids.iter()
                .map(|&e| self.site_reach(e, memo, d))
                .max()
                .unwrap_or(0)
        };
        let reach = match &self.module.exprs[id] {
            Expr::Sum { body, .. } | Expr::Prod { body, .. } => most(&[*body]),
            Expr::Mul(a, b) | Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Div(a, b) => {
                most(&[*a, *b])
            }
            Expr::Comm { lhs, rhs, .. } => most(&[*lhs, *rhs]),
            Expr::Neg(x) | Expr::Scale(_, x) | Expr::Adjoint(x) | Expr::Pow { base: x, .. } => {
                most(&[*x])
            }
            Expr::Act { on, .. } => most(&[*on]),
            Expr::Call { args, .. } => most(args),
            Expr::Braket { op, .. } => op.map_or(0, |op| most(&[op])),
            Expr::Gen { site, .. } => shift(site),
            Expr::Ref { name, indices, .. } => {
                let own = indices.iter().map(shift).max().unwrap_or(0);
                own + match (self.define_exprs.get(name), self.expansion_roots(name)) {
                    (Some(&body), _) => most(&[body]),
                    (None, Some((target, around))) => most(&[target, around]),
                    (None, None) => 0,
                }
            }
            Expr::Number(_)
            | Expr::ScalarRef(_)
            | Expr::State(_)
            | Expr::Morphism(_)
            | Expr::Written(_) => 0,
        };
        memo.insert(id, reach);
        reach
    }

    pub(super) fn mentions(
        &self,
        id: ExprId,
        wanted: &dyn Fn(&str, Option<&CompIdx>) -> bool,
        memo: &mut HashMap<ExprId, bool>,
        depth: u32,
    ) -> bool {
        if let Some(&seen) = memo.get(&id) {
            return seen;
        }
        if depth > MAX_NF_DEPTH {
            return true;
        }
        // A cycle through definitions reads as a mention until it is resolved.
        memo.insert(id, true);
        let d = depth + 1;
        let mut any = |ids: &[ExprId]| ids.iter().any(|&e| self.mentions(e, wanted, memo, d));
        let seen = match &self.module.exprs[id] {
            Expr::Sum { body, .. } | Expr::Prod { body, .. } => any(&[*body]),
            Expr::Mul(a, b) | Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Div(a, b) => any(&[*a, *b]),
            Expr::Comm { lhs, rhs, .. } => any(&[*lhs, *rhs]),
            Expr::Neg(x) | Expr::Scale(_, x) | Expr::Adjoint(x) | Expr::Pow { base: x, .. } => {
                any(&[*x])
            }
            Expr::Act { on, .. } => any(&[*on]),
            Expr::Call { args, .. } => any(args),
            Expr::Braket { op, .. } => op.is_some_and(|op| any(&[op])),
            Expr::Gen {
                generator, comp, ..
            } => wanted(generator, Some(comp)),
            Expr::Ref { name, .. } => {
                let mut root = name;
                let mut hops = 0usize;
                while let Some((inner, _)) = self.projected_defs.get(root) {
                    root = inner;
                    hops += 1;
                    if hops > 64 {
                        break;
                    }
                }
                if let Some((_, exp)) = self.dressed_defs.get(root) {
                    root = exp;
                }
                if root != name {
                    if let Some(&(target, around)) = self.expansion_roots.get(root) {
                        any(&[target, around])
                    } else if let Some(&body) = self.define_exprs.get(root) {
                        any(&[body])
                    } else {
                        wanted(root, None)
                    }
                } else {
                    match self.define_exprs.get(name) {
                        Some(&body) => any(&[body]),
                        None => {
                            wanted(name, None)
                                || self
                                    .expansion_roots(name)
                                    .is_some_and(|(target, around)| any(&[target, around]))
                        }
                    }
                }
            }
            Expr::Number(_)
            | Expr::ScalarRef(_)
            | Expr::State(_)
            | Expr::Morphism(_)
            | Expr::Written(_) => false,
        };
        memo.insert(id, seen);
        seen
    }
}

/// The mode content of an expression: an exact mode polynomial plus, if `rest`, an
/// opaque ℤ_N-neutral remainder outside the normal form's reach; or out of reach
/// altogether.
#[derive(Debug, Clone)]
enum ModePart {
    Exact { poly: Rc<SymFermi>, rest: bool },
    Unknown,
}

impl ModePart {
    fn exact(poly: SymFermi) -> Self {
        Self::Exact {
            poly: Rc::new(poly),
            rest: false,
        }
    }

    /// An opaque neutral operator.
    fn neutral() -> Self {
        Self::Exact {
            poly: Rc::new(SymFermi::zero()),
            rest: true,
        }
    }

    /// `f` of the exact polynomial; out of reach where `f` gives up.
    fn and_then(self, f: impl FnOnce(&SymFermi) -> Option<SymFermi>) -> Self {
        match self {
            Self::Exact { poly, rest } => f(&poly).map_or(Self::Unknown, |poly| Self::Exact {
                poly: Rc::new(poly),
                rest,
            }),
            Self::Unknown => Self::Unknown,
        }
    }

    fn map(self, f: impl FnOnce(&SymFermi) -> SymFermi) -> Self {
        match self {
            Self::Exact { poly, rest } => Self::Exact {
                poly: Rc::new(f(&poly)),
                rest,
            },
            Self::Unknown => Self::Unknown,
        }
    }
}

/// The ℤ_N charge an operator shows over every relative order of the parafermion sites.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::elaborate) enum ModeCharge {
    /// A term of nonzero ℤ_N charge in some order.
    Charged(u32),
    /// Neutral in every order.
    Neutral,
    /// No charged term found, but neutrality is out of the normal form's reach.
    Undecided(u32),
}

impl ModeCharge {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Charged(n), _) | (_, Self::Charged(n)) => Self::Charged(n),
            (Self::Undecided(n), _) | (_, Self::Undecided(n)) => Self::Undecided(n),
            _ => Self::Neutral,
        }
    }
}

/// What a mode normal form shows in every relative order of the parafermion sites:
/// zero in all of them, the Hermiticity class they share (else general), and their grade.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::elaborate) struct NfClass {
    pub zero: bool,
    pub herm: weyl_types::Herm,
    pub grade: Option<weyl_canonical::Grade>,
}

impl NfClass {
    fn common(all: &[Self]) -> Option<Self> {
        let first = *all.first()?;
        Some(Self {
            zero: all.iter().all(|c| c.zero),
            herm: if all.iter().all(|c| c.herm == first.herm) {
                first.herm
            } else {
                weyl_types::Herm::Gen
            },
            grade: first
                .grade
                .filter(|g| all.iter().all(|c| c.grade == Some(*g))),
        })
    }
}

/// A coupling declared complex as `Re c + i Im c`, two real indeterminates: enough to
/// track charges, under which `c` and `c̄` stay distinct.
fn complex_scalar_nf(s: &ScalarExpr, table: &mut ModeTable) -> Option<SymFermi> {
    match s {
        // A summation index is no coupling: `Σ_z z χ` and `Σ_k z χ` differ.
        ScalarExpr::Var(name) if table.bound.iter().any(|b| b == name) => None,
        ScalarExpr::Var(name) => {
            let mut part = |tag: &str| {
                let var = ParamWord::var(table.param(&format!("{tag} {name}")));
                SymFermi::monomial(Tensor(var, FieldWord::identity()), CRational::one())
            };
            let re = part("Re");
            Some(re.add(&scalar(CRational::i()).mul(&part("Im"))))
        }
        ScalarExpr::Neg(inner) => Some(complex_scalar_nf(inner, table)?.neg()),
        _ => None,
    }
}

/// The `N` of a term of `poly` with nonzero ℤ_N charge (a parafermion analogue of odd
/// fermion parity), if there is one.
fn para_charged(poly: &SymFermi) -> Option<u32> {
    poly.terms()
        .find_map(|(Tensor(_, Tensor(_, Tensor(_, Tensor(_, para)))), _)| {
            (para.charge() != 0).then(|| para.order())
        })
}
