//! Bidirectional formatter rendering Core Weyl in unambiguous ASCII Core or Unicode math sugar.

use smol_str::SmolStr;

use crate::ir::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatStyle {
    Ascii,
    Unicode,
}

pub fn format_coeff(c: &Coeff, style: FormatStyle) -> String {
    match c {
        Coeff::CRat(q) => {
            let re = q.re.to_string();
            let im = q.im.to_string();
            let unit = match style {
                FormatStyle::Ascii => "im",
                FormatStyle::Unicode => "i",
            };
            if q.im.is_zero() {
                re
            } else if q.re.is_zero() {
                if q.im == weyl_num::Rational::one() {
                    unit.to_string()
                } else if q.im == weyl_num::Rational::from_i64(-1) {
                    format!("-{unit}")
                } else {
                    format!("{im}*{unit}")
                }
            } else {
                format!("({re} + {im}*{unit})")
            }
        }
        Coeff::Sym(s) => s.to_string(),
        Coeff::ScaledSym { factor, sym } => {
            if *factor == weyl_canonical::CRational::from_i64(-1) {
                format!("-{sym}")
            } else {
                format!(
                    "{}*{sym}",
                    format_coeff(&Coeff::CRat(factor.clone()), style)
                )
            }
        }
    }
}

pub fn format_obj(obj: &Obj, style: FormatStyle) -> String {
    let (otimes, oplus, arrow) = match style {
        FormatStyle::Ascii => ("*", "+", "->"),
        FormatStyle::Unicode => ("⊗", "⊕", "→"),
    };
    match obj {
        Obj::Unit => "I".to_string(),
        Obj::Scalar(f) => format!("Scalar({f:?})"),
        Obj::Index(d) => format!("Index({d})"),
        Obj::Named(n) => n.to_string(),
        Obj::Tensor(a, b) => format!(
            "({} {otimes} {})",
            format_obj(a, style),
            format_obj(b, style)
        ),
        Obj::DirectSum(a, b) => format!(
            "({} {oplus} {})",
            format_obj(a, style),
            format_obj(b, style)
        ),
        Obj::Dual(a) => match style {
            FormatStyle::Ascii => format!("dual({})", format_obj(a, style)),
            FormatStyle::Unicode => format!("{}*", format_obj(a, style)),
        },
        Obj::Hom(a, b) => format!(
            "({} {arrow} {})",
            format_obj(a, style),
            format_obj(b, style)
        ),
        Obj::Forall { var, domain, body } => match style {
            FormatStyle::Ascii => {
                format!("forall {var} in {domain}. {}", format_obj(body, style))
            }
            FormatStyle::Unicode => {
                format!("∀{var} ∈ {domain}. {}", format_obj(body, style))
            }
        },
        Obj::Theory(name) => format!("Theory({name})"),
    }
}

pub fn format_term(term: &CoreTerm, style: FormatStyle) -> String {
    let (comp, tensor) = match style {
        FormatStyle::Ascii => (";", "*"),
        FormatStyle::Unicode => ("⨟", "⊗"),
    };
    match term {
        CoreTerm::Var(v) => v.to_string(),
        CoreTerm::Lam {
            param,
            param_ty,
            body,
        } => match style {
            FormatStyle::Ascii => format!(
                "(fn ({param} : {}) => {})",
                format_obj(param_ty, style),
                format_term(body, style)
            ),
            FormatStyle::Unicode => format!(
                "(λ({param} : {}). {})",
                format_obj(param_ty, style),
                format_term(body, style)
            ),
        },
        CoreTerm::App { func, arg } => {
            format!("{}({})", format_term(func, style), format_term(arg, style))
        }
        CoreTerm::Id(o) => format!("id({})", format_obj(o, style)),
        CoreTerm::Comp(a, b) => format!(
            "({} {comp} {})",
            format_term(a, style),
            format_term(b, style)
        ),
        CoreTerm::Tensor(a, b) => format!(
            "({} {tensor} {})",
            format_term(a, style),
            format_term(b, style)
        ),
        CoreTerm::Zero { dom, cod } => format!(
            "zero({}, {})",
            format_obj(dom, style),
            format_obj(cod, style)
        ),
        CoreTerm::Scalar(c) => format_coeff(c, style),
        CoreTerm::Scale { coeff, body } => match style {
            FormatStyle::Ascii => format!(
                "scale({}, {})",
                format_coeff(coeff, style),
                format_term(body, style)
            ),
            FormatStyle::Unicode => format!(
                "({} · {})",
                format_coeff(coeff, style),
                format_term(body, style)
            ),
        },
        CoreTerm::Add(a, b) => format!("({} + {})", format_term(a, style), format_term(b, style)),
        CoreTerm::Adj(body) => match style {
            FormatStyle::Ascii => format!("adj({})", format_term(body, style)),
            FormatStyle::Unicode => format!("{}†", format_term(body, style)),
        },
        CoreTerm::Braid {
            left,
            right,
            inverse,
        } => {
            let tag = if *inverse { "braid_inv" } else { "braid" };
            format!(
                "{tag}({}, {})",
                format_obj(left, style),
                format_obj(right, style)
            )
        }
        CoreTerm::Eval(o) => format!("eval({})", format_obj(o, style)),
        CoreTerm::Coeval(o) => format!("coeval({})", format_obj(o, style)),
        CoreTerm::Trace { traced, body } => format!(
            "trace({}, {})",
            format_obj(traced, style),
            format_term(body, style)
        ),
        CoreTerm::Gen { name, indices } => {
            if indices.is_empty() {
                name.to_string()
            } else {
                let args: Vec<String> = indices
                    .iter()
                    .map(|idx| match idx {
                        IndexArg::Name(n) => n.to_string(),
                        IndexArg::Int(k) => k.to_string(),
                        IndexArg::Shift { base, delta } => {
                            if *delta >= 0 {
                                format!("{base}+{delta}")
                            } else {
                                format!("{base}{delta}")
                            }
                        }
                    })
                    .collect();
                format!("{name}[{}]", args.join(", "))
            }
        }
        CoreTerm::Sum {
            binder,
            domain,
            body,
        } => {
            let dom = match domain {
                IndexDomain::Named(n) => n.to_string(),
                IndexDomain::Range { start, end } => format!("{start}..={end}"),
                IndexDomain::Elements(els) => format!("{{{}}}", els.len()),
            };
            match style {
                FormatStyle::Ascii => {
                    format!("sum({binder} in {dom}) {}", format_term(body, style))
                }
                FormatStyle::Unicode => {
                    format!("Σ_{{{binder} ∈ {dom}}} {}", format_term(body, style))
                }
            }
        }
        CoreTerm::Prod {
            binder,
            domain,
            body,
        } => {
            let dom = match domain {
                IndexDomain::Named(n) => n.to_string(),
                IndexDomain::Range { start, end } => format!("{start}..={end}"),
                IndexDomain::Elements(els) => format!("{{{}}}", els.len()),
            };
            match style {
                FormatStyle::Ascii => {
                    format!("prod({binder} in {dom}) {}", format_term(body, style))
                }
                FormatStyle::Unicode => {
                    format!("∏_{{{binder} ∈ {dom}}} {}", format_term(body, style))
                }
            }
        }
    }
}

pub fn format_rule(rule: &CoreRule, style: FormatStyle) -> String {
    let arrow = match (style, rule.bidirectional) {
        (FormatStyle::Ascii, false) => "~>",
        (FormatStyle::Ascii, true) => "<~>",
        (FormatStyle::Unicode, false) => "⇝",
        (FormatStyle::Unicode, true) => "↭",
    };
    let params = if rule.params.is_empty() {
        String::new()
    } else {
        let list: Vec<String> = rule
            .params
            .iter()
            .map(|(p, t)| format!("{p} : {}", format_obj(t, style)))
            .collect();
        format!("({})", list.join(", "))
    };
    format!(
        "rule {}{params} : {} {arrow} {}",
        rule.name,
        format_term(&rule.lhs, style),
        format_term(&rule.rhs, style)
    )
}

pub fn format_theory(theory: &CoreTheory, style: FormatStyle) -> String {
    let def_eq = match style {
        FormatStyle::Ascii => ":=",
        FormatStyle::Unicode => "≔",
    };
    let arrow = match style {
        FormatStyle::Ascii => "->",
        FormatStyle::Unicode => "→",
    };
    let mut out = format!("theory {} {{\n", theory.name);
    if !theory.objects.is_empty() {
        let objs: Vec<&str> = theory.objects.iter().map(SmolStr::as_str).collect();
        out.push_str(&format!("  obj {}\n", objs.join(", ")));
    }
    for gen_decl in theory.generators.values() {
        out.push_str(&format!(
            "  gen {} : {} {arrow} {}\n",
            gen_decl.name,
            format_obj(&gen_decl.dom, style),
            format_obj(&gen_decl.cod, style)
        ));
    }
    for (name, body) in &theory.defs {
        out.push_str(&format!(
            "  def {name} {def_eq} {}\n",
            format_term(body, style)
        ));
    }
    for rule in &theory.rules {
        out.push_str(&format!("  {}\n", format_rule(rule, style)));
    }
    out.push('}');
    out
}
