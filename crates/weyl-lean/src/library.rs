//! The theorems Weyl ships with (milestones L1 and L2) and the named
//! groups `falsify` clauses refer to.

use weyl_group::FinGroup;

use crate::ir::{Claim, GroupTerm, Kind, Param, ProofSource, Prop, Term, Theorem};

/// A finite group by its name in a `falsify` clause. Subscripts may be written as ASCII
/// or Unicode digits (`S3`, `S₃`), products with `x` or `×`.
pub fn instance(name: &str) -> Option<FinGroup> {
    FinGroup::named(name)
}

fn group_param() -> Param {
    Param {
        name: "G".to_string(),
        kind: Kind::FiniteGroup,
    }
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

fn st_cubed_claim(name: &str, with_hypothesis: bool) -> Claim {
    let (g, h) = (GroupTerm::var("g"), GroupTerm::var("h"));
    let f = Term::label(g.clone(), h.clone());
    let st = |t: Term| t.t().s();
    Claim {
        name: name.to_string(),
        elements: names(&["g", "h"]),
        hypotheses: if with_hypothesis {
            vec![Prop::GroupEq(g.clone().times(h.clone()), h.times(g))]
        } else {
            Vec::new()
        },
        conclusion: Prop::Eq(st(st(st(f.clone()))), f.s().s()),
    }
}

/// L1: `S⁴ = 1`, and `(ST)³ = S²` on commuting labels, the hypothesis explicit.
pub fn modular_relations() -> Theorem {
    let f = Term::label(GroupTerm::var("g"), GroupTerm::var("h"));
    Theorem {
        name: "modular_relations".to_string(),
        params: vec![group_param()],
        claims: vec![
            Claim {
                name: "s_fourth".to_string(),
                elements: names(&["g", "h"]),
                hypotheses: Vec::new(),
                conclusion: Prop::Eq(f.clone().s().s().s().s(), f),
            },
            st_cubed_claim("st_cubed", true),
        ],
        proof: ProofSource::Auto { minutes: 10 },
        falsify: names(&["Z₂", "S₃", "D₄", "Q₈"]),
    }
}

/// A false conjecture: `(ST)³ = S²` on all labels. `falsify` refutes it on `S₃`.
pub fn modular_relations_everywhere() -> Theorem {
    Theorem {
        name: "modular_relations_everywhere".to_string(),
        params: vec![group_param()],
        claims: vec![st_cubed_claim("st_cubed", false)],
        proof: ProofSource::Auto { minutes: 10 },
        falsify: names(&["Z₂", "S₃"]),
    }
}

/// L2, first half. Theorem V.5 of
/// Li–Yang–Dong, Phys. Rev. B 113, 035150 (2026) (arXiv:2504.19512).
pub fn ssb_boundary() -> Theorem {
    let a = || Term::boundary("H");
    let claim = |name: &str, lhs: Term, rhs: Term| Claim {
        name: name.to_string(),
        elements: Vec::new(),
        hypotheses: Vec::new(),
        conclusion: Prop::Eq(lhs, rhs),
    };
    Theorem {
        name: "ssb_boundary".to_string(),
        params: vec![
            group_param(),
            Param {
                name: "H".to_string(),
                kind: Kind::SubgroupOf("G".to_string()),
            },
        ],
        claims: vec![
            claim("idempotent", a().times(a()), a()),
            claim("vacuum", a().times(Term::Vacuum), Term::Vacuum),
            claim("s_invariant", a().s(), a()),
            claim("t_invariant", a().t(), a()),
        ],
        proof: ProofSource::Auto { minutes: 120 },
        falsify: names(&["S₃", "D₄", "Q₈", "A₄"]),
    }
}

/// Milestone L2, second half: the sufficiency direction of Theorem V.7 of
/// Li–Yang–Dong, Phys. Rev. B 113, 035150 (2026) (arXiv:2504.19512).
/// For an abelian subgroup `H` and a 2-cocycle `μ` on it,
/// `A_H^μ = 1/|H| Σ alt_μ(h₁, h₂) F[h₁, h₂]` satisfies the four consistency conditions.
pub fn twisted_boundary() -> Theorem {
    let var = |v: &str| crate::ir::GroupTerm::var(v);
    let a = || {
        Term::Sum(Box::new(crate::ir::SumTerm {
            inv_card: Some("H".to_string()),
            binders: vec![
                ("h₁".to_string(), "H".to_string()),
                ("h₂".to_string(), "H".to_string()),
            ],
            alt: Some(("μ".to_string(), var("h₁"), var("h₂"))),
            g: var("h₁"),
            h: var("h₂"),
        }))
    };
    let claim = |name: &str, lhs: Term, rhs: Term| Claim {
        name: name.to_string(),
        elements: Vec::new(),
        hypotheses: Vec::new(),
        conclusion: Prop::Eq(lhs, rhs),
    };
    Theorem {
        name: "twisted_boundary".to_string(),
        params: vec![
            group_param(),
            Param {
                name: "H".to_string(),
                kind: Kind::AbelianSubgroupOf("G".to_string()),
            },
            Param {
                name: "μ".to_string(),
                kind: Kind::Cocycle("H".to_string()),
            },
        ],
        claims: vec![
            claim("idempotent", a().times(a()), a()),
            claim("vacuum", a().times(Term::Vacuum), Term::Vacuum),
            claim("s_invariant", a().s(), a()),
            claim("t_invariant", a().t(), a()),
        ],
        proof: ProofSource::Auto { minutes: 120 },
        falsify: names(&["ℤ₂×ℤ₂", "D₄", "A₄", "ℤ₃×ℤ₃"]),
    }
}

/// A false conjecture about boundaries: `A_H` absorbs under `T` applied to the vacuum.
/// Used to exercise refutation at the algebra level.
pub fn boundary_is_the_vacuum() -> Theorem {
    let mut theorem = ssb_boundary();
    theorem.name = "boundary_is_the_vacuum".to_string();
    theorem.claims = vec![Claim {
        name: "equal".to_string(),
        elements: Vec::new(),
        hypotheses: Vec::new(),
        conclusion: Prop::Eq(Term::boundary("H"), Term::Vacuum),
    }];
    theorem.falsify = names(&["Z₂", "S₃"]);
    theorem
}

/// The recorded proof of each claim of the shipped theorems: the tactic scripts that
/// proof search is expected to find, replayed through the sandbox like any other.
pub fn recorded_tactics(theorem: &str, claim: &str) -> Option<Vec<String>> {
    let script: &[&str] = match (theorem, claim) {
        ("modular_relations", "s_fourth") => &["simp"],
        ("modular_relations", "st_cubed") => &["exact WeylLib.label_ST_cubed g h hyp0"],
        ("ssb_boundary", "idempotent") => &["exact WeylLib.Ribbon.boundary_idempotent H"],
        ("ssb_boundary", "vacuum") => &["exact WeylLib.Ribbon.boundary_vacuum H"],
        ("ssb_boundary", "s_invariant") => &["exact WeylLib.Ribbon.boundary_S H"],
        ("ssb_boundary", "t_invariant") => &["exact WeylLib.Ribbon.boundary_T H"],
        ("twisted_boundary", "idempotent") => &[
            "exact WeylLib.Ribbon.twisted_idempotent H (WeylLib.Ribbon.altBichar_of_cocycle H μ commH cocycleμ)",
        ],
        ("twisted_boundary", "vacuum") => &[
            "exact WeylLib.Ribbon.twisted_vacuum H (WeylLib.Ribbon.altBichar_of_cocycle H μ commH cocycleμ)",
        ],
        ("twisted_boundary", "s_invariant") => &[
            "exact WeylLib.Ribbon.twisted_S H (WeylLib.Ribbon.altBichar_of_cocycle H μ commH cocycleμ)",
        ],
        ("twisted_boundary", "t_invariant") => &[
            "exact WeylLib.Ribbon.twisted_T H (WeylLib.Ribbon.altBichar_of_cocycle H μ commH cocycleμ)",
        ],
        _ => return None,
    };
    Some(script.iter().map(|s| s.to_string()).collect())
}

/// The recorded proof of a translated statement, whatever the theorem it came from is
/// called: statements are matched by their Lean text.
pub fn recorded_for(statement: &crate::translate::LeanStatement) -> Option<Vec<String>> {
    for (known, proof) in cohomology_statements() {
        if known.binders == statement.binders && known.prop == statement.prop {
            return Some(proof);
        }
    }
    for theorem in all() {
        for claim in &theorem.claims {
            let Ok(known) = crate::translate::translate_claim(&theorem, claim) else {
                continue;
            };
            if known.statement.binders == statement.binders
                && known.statement.prop == statement.prop
            {
                return recorded_tactics(&theorem.name, &claim.name);
            }
        }
    }
    None
}

/// Every shipped theorem.
pub fn all() -> Vec<Theorem> {
    vec![
        modular_relations(),
        modular_relations_everywhere(),
        ssb_boundary(),
        twisted_boundary(),
        boundary_is_the_vacuum(),
    ]
}

pub fn find(name: &str) -> Option<Theorem> {
    all().into_iter().find(|t| t.name == name)
}

/// General H³ identities shared with the exact cocycle kernel.
pub const COHOMOLOGY_LEMMAS: [&str; 2] = [
    "WeylLib.Cohomology.slant_cocycle",
    "WeylLib.Cohomology.boundary_coboundary_shift",
];

/// General cocycle statements are available directly to the Lean sandbox; the
/// surface theorem IR currently describes ribbon 2-cocycles, not arbitrary H³.
pub fn cohomology_statements() -> Vec<(crate::translate::LeanStatement, Vec<String>)> {
    use crate::translate::LeanStatement;
    vec![
        (LeanStatement {
            name: "weyl_slant_cocycle".into(),
            binders: "{G A : Type*} [Group G] [CommGroup A] (ω : G → G → G → A) (hω : Cohomology.IsThreeCocycle ω) (g x y z : G) (hx : Commute g x) (hy : Commute g y) (hz : Commute g z)".into(),
            prop: "Cohomology.slant ω g x y * Cohomology.slant ω g (x * y) z = Cohomology.slant ω g y z * Cohomology.slant ω g x (y * z)".into(),
        }, vec!["exact Cohomology.slant_cocycle ω hω g x y z hx hy hz".into()]),
        (LeanStatement {
            name: "weyl_boundary_coboundary_shift".into(),
            binders: "{G A : Type*} [Group G] [CommGroup A] (K : Subgroup G) (ω : G → G → G → A) (ψ : K → K → A) (η : G → G → A) (h : ∀ a b c : K, ω a b c = Cohomology.coboundary ψ a b c)".into(),
            prop: "∀ a b c : K, ω a b c * Cohomology.coboundary η a b c = Cohomology.coboundary (fun x y : K => ψ x y * η x y) a b c".into(),
        }, vec!["exact Cohomology.boundary_coboundary_shift K ω ψ η h".into()]),
    ]
}
