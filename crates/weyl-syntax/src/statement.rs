//! Productions of the derivation statements: what follows `units`, `expand`, `estimate`,
//! `compare`, `require`, `solve` and `check`, and the clauses of a `theorem`.

use crate::cst::SyntaxKind;
use crate::given::{group_expr, index_binding};
use crate::phrase::{Phrase, Production};
use crate::token::TokenKind;

pub static UNITS: &[Production] = &[Production {
    kind: SyntaxKind::UnitList,
    form: "ℏ = 1 | ℏ = k_B = 1 | U = 1, ω = 1 | U = 1 eV | J = 1 meV",
    parse: unit_list,
}];

pub static EXPAND: &[Production] = &[
    Production {
        kind: SyntaxKind::Expansion,
        form: "H_eff ≔ pCUT|SW of H around H₀ [to O(x¹⁵) [at κ₁ = 1/100]] [[,] to total order 4 in (t, δ) [otherwise]] [in the sector Low | in the sector where every conserved A, B equals +1] [starting at order N]",
        parse: expansion_by_prefix,
    },
    Production {
        kind: SyntaxKind::Expansion,
        form: "H_eff ≔ H around H₀ [to O(t⁵)] [in sector Low] [starting at order N] by pCUT|SW",
        parse: expansion_by_suffix,
    },
];

pub static ESTIMATE: &[Production] = &[
    Production {
        kind: SyntaxKind::Estimation,
        form: "(x_c, zν) from Δ [at J = 1, κ₁ = 1/100] by dlog-Padé [in x]",
        parse: estimation,
    },
    Production {
        kind: SyntaxKind::Inference,
        form: "(J, h) from Δ [through [total] order N] [plus offset] with gap of D [at g = 1/2] [using J estimated with E of K [through [total] order M], …] [within 2σ] by least squares [backend python_gls seed S samples M]",
        parse: inference,
    },
];

pub static COMPARE: &[Production] = &[
    Production {
        kind: SyntaxKind::SpectrumComparison,
        form: "H_eff [through [total] order N] with exact spectrum",
        parse: spectrum_comparison,
    },
    Production {
        kind: SyntaxKind::DiagonalizationComparison,
        form: "H_eff [through [total] order N] with exact diagonalization [at t = 1/20] [on L = 12, W = 2] [by vacuum sector (k = 0, W_e^top = +1) and one-particle sector (k, W_e^top = −1)] [using f64|double-double arithmetic [, residual protocol of section 6.7]]",
        parse: diagonalization_comparison,
    },
    Production {
        kind: SyntaxKind::FreeFermionComparison,
        form: "H_eff [through [total] order N] with free fermions [at κ₁ = κ₂ = 0]",
        parse: free_fermion_comparison,
    },
    Production {
        kind: SyntaxKind::DataComparison,
        form: "Δ [through [total] order N] with gap of D [at h = 1] [using J estimated with E of K [through [total] order M], …] [within 2σ]",
        parse: data_comparison,
    },
    Production {
        kind: SyntaxKind::ModelComparison,
        form: "Δ [through [total] order N] (against Δ' [through [total] order M])+ with gap of D [at h = 1] [using J estimated with E of K [through [total] order M], …] [within 2σ]",
        parse: model_comparison,
    },
    Production {
        kind: SyntaxKind::MethodComparison,
        form: "H_eff [through [total] order N] with METHOD [at β = 20]",
        parse: method_comparison,
    },
];

pub static REQUIRE: &[Production] = &[
    Production {
        kind: SyntaxKind::KnownGate,
        form: "Δ known to O(x¹¹) | Δ known to total order 4 in (t, δ)",
        parse: known_gate,
    },
    Production {
        kind: SyntaxKind::UncertaintyGate,
        form: "uncertainty of x_c [at J = 1, κ₁ = 1/100] < 10⁻³ [eV/atom] [otherwise expand to higher order | switch to the exact solver | NAME]",
        parse: uncertainty_gate,
    },
];

pub static SOLVE: &[Production] = &[Production {
    kind: SyntaxKind::EquationSystem,
    form: "for a such that a a = a, S[a] = a [and T[a] = a] [modulo G | modulo ⟨K, a ↦ −S[a]⟩] [for G = S₃ | for G ∈ {ℤ₂, S₃}]",
    parse: equation_system,
}];

pub static CHECK: &[Production] = &[Production {
    kind: SyntaxKind::ClaimCheck,
    form: "all claims [for G = S₃ | for G ∈ {ℤ₂, S₃}] [, K ∈ subgroups(S₃)]",
    parse: claim_check,
}];

pub static DEFINE: &[Production] = &[
    Production {
        kind: SyntaxKind::ProjectorDefinition,
        form: "B_p ≔ projector onto holonomy(∂p) = 1 [for p ∈ plaquettes(Λ)]",
        parse: projector_definition,
    },
    Production {
        kind: SyntaxKind::DispersionDefinition,
        form: "ε(k) ≔ one-particle dispersion of H_eff",
        parse: dispersion_definition,
    },
    Production {
        kind: SyntaxKind::WeightDefinition,
        form: "I(k) ≔ one-particle weight of M [with N] in H_eff",
        parse: weight_definition,
    },
    Production {
        kind: SyntaxKind::StructureFactorDefinition,
        form: "S(q) ≔ structure factor of M in H_eff | S(q) ≔ structure factor of (M₁, M₂, …) in H_eff",
        parse: structure_factor_definition,
    },
    Production {
        kind: SyntaxKind::ProjectDefinition,
        form: "H_p ≔ project H to S_z = M | H_p ≔ project H to no double occupancy",
        parse: project_definition,
    },
    Production {
        kind: SyntaxKind::DressDefinition,
        form: "D_eff ≔ dress D in H_eff",
        parse: dress_definition,
    },
    Production {
        kind: SyntaxKind::CocycleDefinition,
        form: "ω ≔ generator 1 of H³(G, U(1)) | ω ≔ 0 of H³(G, U(1))",
        parse: cocycle_definition,
    },
    Production {
        kind: SyntaxKind::TrivializationDefinition,
        form: "μ ≔ trivialization of ω on K",
        parse: trivialization_definition,
    },
    Production {
        kind: SyntaxKind::CircuitDefinition,
        form: "U ≔ LUCircuit([H(0), H(1)]; [CNOT(0, 1)])",
        parse: circuit_definition,
    },
    Production {
        kind: SyntaxKind::Definition,
        form: "A_v [, O] ≔ EXPR [for v ∈ vertices(Λ)] | S ≔ static_structure_factor(O₁_eff, …, Oₙ_eff, H_eff, p, m)",
        parse: definition,
    },
];

pub static CLAIM: &[Production] = &[
    Production {
        kind: SyntaxKind::CommutationClaim,
        form: "all terms of H commute [under H]",
        parse: commutation_claim,
    },
    Production {
        kind: SyntaxKind::GroundSpaceClaim,
        form: "dim ground space of H = 4",
        parse: ground_space_claim,
    },
    Production {
        kind: SyntaxKind::CylinderSpaceClaim,
        form: "dim ground space on a cylinder with boundaries K, K′ = Σ_a n_a(K) n_a(K′) [under H]",
        parse: cylinder_space_claim,
    },
    Production {
        kind: SyntaxKind::AdmissibilityClaim,
        form: "boundary K admissible for D^ω(ℤ₂)",
        parse: admissibility_claim,
    },
    Production {
        kind: SyntaxKind::ClassClaim,
        form: "class of MPO(𝒞) in H³(G, U(1)) = [1]",
        parse: class_claim,
    },
    Production {
        kind: SyntaxKind::DegeneracyClaim,
        form: "cylinder degeneracy of A with boundaries K, K′ = 3",
        parse: degeneracy_claim,
    },
    Production {
        kind: SyntaxKind::CosetRankClaim,
        form: "double coset rank of A with boundaries K, K′ = 1",
        parse: coset_rank_claim,
    },
    Production {
        kind: SyntaxKind::MembershipClaim,
        form: "ρ ∈ K",
        parse: |p| p.name() && p.eat(TokenKind::ElemOf) && p.name(),
    },
    Production {
        kind: SyntaxKind::GroundStateClaim,
        form: "PEPS(𝒞) is ground state of LevinWen(𝒞, Λ)",
        parse: ground_state_claim,
    },
    Production {
        kind: SyntaxKind::PullThroughClaim,
        form: "O[τ] pulls through A",
        parse: pull_through_claim,
    },
    Production {
        kind: SyntaxKind::InequivalenceClaim,
        form: "D(ℤ₂) ≁_LU D^ω(ℤ₂)",
        parse: inequivalence_claim,
    },
    Production {
        kind: SyntaxKind::RepresentationClaim,
        form: "g ↦ A_v^g : representation of G",
        parse: representation_claim,
    },
    Production {
        kind: SyntaxKind::CondensationClaim,
        form: "∂Λ condenses {1, e} [: Lagrangian algebra of 𝒞] [at x = 0, κ₁ = 0 [in K] | at fixed point of K] [under H]",
        parse: condensation_claim,
    },
    Production {
        kind: SyntaxKind::ConservationClaim,
        form: "K conserves A_v, B_p and P_j",
        parse: conservation_claim,
    },
    Production {
        kind: SyntaxKind::IrrepClaim,
        form: "Δ : B₁g [at M | at (½, ½, 0)] of 4/mmm",
        parse: irrep_claim,
    },
    Production {
        kind: SyntaxKind::PropertyClaim,
        form: "A_v, B_p : Hermitian, local, invariant under 𝒢, conserves N and Sᶻ, depth 2 unitary",
        parse: property_claim,
    },
    Production {
        kind: SyntaxKind::NodeClaim,
        form: "Δ(k) = 0 on k_x = 0 | k_x = [±|+|−] k_y | k_z = [±|+|−] π[/c]",
        parse: node_claim,
    },
    Production {
        kind: SyntaxKind::RelationClaim,
        form: "LHS = RHS | LHS ≈ RHS [within 3σ] | LHS ~ RHS",
        parse: relation_claim,
    },
];

pub static THEOREM: &[Production] = &[
    Production {
        kind: SyntaxKind::Quantifier,
        form: "for all G : finite group [, H : [abelian] subgroup of G] [, μ : 2-cocycle on H valued in U(1)] [, F : fusion category] [, C : Topo | modular tensor category] [, A : LagAlg in C | Lagrangian algebra in C]",
        parse: quantifier,
    },
    Production {
        kind: SyntaxKind::QuantifiedStatement,
        form: "for all G, K : LHS = RHS [falsify on G ∈ {ℤ₂, S₃}]",
        parse: quantified_statement,
    },
    Production {
        kind: SyntaxKind::TheoremDefinition,
        form: "define A ≔ 1/|H| Σ_{h₁, h₂ ∈ H} F[h₁, h₂]",
        parse: theorem_definition,
    },
    Production {
        kind: SyntaxKind::TheoremClaim,
        form: "claim [for all g, h ∈ G [with g h = h g [and …]] :] LHS = RHS [and LHS = RHS]",
        parse: theorem_claim,
    },
    Production {
        kind: SyntaxKind::AutomaticProof,
        form: "prove automatically [within 2 h | within 30 min]",
        parse: automatic_proof,
    },
    Production {
        kind: SyntaxKind::AxiomProof,
        form: "by axiom cite(\"REFERENCE\")",
        parse: axiom_proof,
    },
    Production {
        kind: SyntaxKind::LeanProof,
        form: "by lean \"path/Proof.lean\"",
        parse: lean_proof,
    },
    Production {
        kind: SyntaxKind::FalsifyClause,
        form: "falsify on G ∈ {S₃, D₄}",
        parse: falsify_clause,
    },
];

/// The words a theorem clause begins with at the start of a line.
pub(crate) fn begins_theorem_clause(first: &str, second: &str) -> bool {
    matches!(first, "define" | "claim" | "prove" | "by" | "falsify")
        || (first == "for" && second == "all")
}

fn comma_list(p: &mut Phrase<'_, '_>, item: fn(&mut Phrase<'_, '_>) -> bool) -> bool {
    if !item(p) {
        return false;
    }
    while p.attempt(|p| p.eat(TokenKind::Comma) && item(p)) {}
    true
}

/// `NAME [= NAME]… = VALUE`.
pub(crate) fn assignment(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::Assignment, |p| {
        if !(p.variable() && p.eat(TokenKind::Eq)) {
            return false;
        }
        while p.attempt(|p| p.variable() && p.eat(TokenKind::Eq)) {}
        p.value()
    })
}

/// `at J = 1, κ₁ = 1/100`.
pub(crate) fn point(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::AtClause, |p| {
        p.word("at") && comma_list(p, assignment)
    })
}

fn unit_list(p: &mut Phrase<'_, '_>) -> bool {
    comma_list(p, |p| {
        p.node(SyntaxKind::Assignment, |p| {
            if !(p.variable() && p.eat(TokenKind::Eq)) {
                return false;
            }
            while p.attempt(|p| p.variable() && p.eat(TokenKind::Eq)) {}
            if !p.value() {
                return false;
            }
            p.optional(|p| p.node(SyntaxKind::Unit, crate::given::unit_expr));
            true
        })
    })
}

/// A power attached to its base: `¹⁵`, `⁻³`, `^15`, `^-3`.
fn power(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::Power, |p| {
        if p.adjacent() && p.eat(TokenKind::Superscript) {
            return true;
        }
        p.eat(TokenKind::Caret) && {
            let _ = p.eat(TokenKind::Minus) || p.eat(TokenKind::Plus);
            p.eat(TokenKind::Number)
        }
    })
}

/// `O(x¹⁵)`.
fn order_bound(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::OrderBound, |p| {
        p.text() == "O"
            && p.nth_kind(1) == Some(TokenKind::LParen)
            && p.word("O")
            && p.eat(TokenKind::LParen)
            && p.variable()
            && {
                p.optional(power);
                p.eat(TokenKind::RParen)
            }
    })
}

/// `total order 4 in (t, δ)`.
fn total_order(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::TotalOrder, |p| {
        p.words(&["total", "order"])
            && p.integer()
            && p.word("in")
            && p.eat(TokenKind::LParen)
            && comma_list(p, |p| p.variable())
            && p.eat(TokenKind::RParen)
    })
}

pub(crate) fn truncation(p: &mut Phrase<'_, '_>) -> bool {
    order_bound(p) || total_order(p)
}

fn expansion_method(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::Method, |p| {
        p.one_of(&["pCUT", "SW"])
            || p.attempt(|p| {
                p.word("Schrieffer")
                    && (p.eat(TokenKind::Minus) || (p.text() == "–" && p.eat(TokenKind::Unknown)))
                    && p.word("Wolff")
            })
    })
}

fn expand_spec(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::ExpandSpec, |p| {
        p.word("to") && truncation(p) && {
            p.optional(point);
            true
        }
    })
}

fn sector_clause(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::SectorClause, |p| {
        if !p.word("in") {
            return false;
        }
        let _ = p.word("the");
        if !p.word("sector") {
            return false;
        }
        if p.words(&["where", "every", "conserved"]) {
            comma_list(p, |p| p.name()) && p.word("equals") && p.value()
        } else {
            p.name()
        }
    })
}

fn expand_clauses(p: &mut Phrase<'_, '_>) -> bool {
    let mut sector = false;
    loop {
        if expand_spec(p) {
            p.optional(|p| p.eat(TokenKind::Comma) && expand_spec(p) && p.word("otherwise"));
            continue;
        }
        if !sector && sector_clause(p) {
            sector = true;
            continue;
        }
        p.optional(|p| {
            p.node(SyntaxKind::ThroughClause, |p| {
                p.words(&["starting", "at", "order"]) && p.integer()
            })
        });
        return true;
    }
}

fn at_expand_clause(p: &Phrase<'_, '_>) -> bool {
    matches!(
        p.kind(),
        Some(TokenKind::KwTo | TokenKind::KwIn | TokenKind::KwBy)
    )
}

fn expansion_by_prefix(p: &mut Phrase<'_, '_>) -> bool {
    p.name()
        && p.eat(TokenKind::ColonEq)
        && expansion_method(p)
        && p.word("of")
        && p.expr_before(&[TokenKind::KwAround])
        && p.word("around")
        && p.expr_until(at_expand_clause)
        && expand_clauses(p)
}

fn expansion_by_suffix(p: &mut Phrase<'_, '_>) -> bool {
    p.name()
        && p.eat(TokenKind::ColonEq)
        && p.expr_before(&[TokenKind::KwAround])
        && p.word("around")
        && p.expr_until(at_expand_clause)
        && expand_clauses(p)
        && p.word("by")
        && expansion_method(p)
}

fn target_list(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::TargetList, |p| {
        if p.eat(TokenKind::LParen) {
            comma_list(p, |p| p.name()) && p.eat(TokenKind::RParen)
        } else {
            p.name()
        }
    })
}

fn estimate_method(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::Method, |p| {
        p.word("dlog") && p.eat(TokenKind::Minus) && p.word("Padé")
    })
}

fn estimation(p: &mut Phrase<'_, '_>) -> bool {
    target_list(p)
        && p.word("from")
        && p.name()
        && {
            p.optional(point);
            p.word("by")
        }
        && estimate_method(p)
        && {
            p.optional(|p| p.word("in") && p.variable());
            true
        }
}

/// `H_eff [through [total] order N] with`.
fn truncated(p: &mut Phrase<'_, '_>) -> bool {
    p.name() && {
        p.optional(through);
        true
    }
}

/// `through [total] order N`.
fn through(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::ThroughClause, |p| {
        p.word("through") && {
            let _ = p.word("total");
            p.word("order") && p.integer()
        }
    })
}

fn compared(p: &mut Phrase<'_, '_>) -> bool {
    truncated(p) && p.word("with")
}

fn spectrum_comparison(p: &mut Phrase<'_, '_>) -> bool {
    compared(p) && p.words(&["exact", "spectrum"])
}

/// `k`, `k = 0`, `k = π` or `W_e^top = +1`.
fn sector_entry(p: &mut Phrase<'_, '_>) -> bool {
    fn stated(p: &mut Phrase<'_, '_>) -> bool {
        p.eat(TokenKind::Eq) && (p.one_of(&["π", "pi"]) || p.value())
    }
    p.attempt(|p| {
        p.node(SyntaxKind::MomentumEntry, |p| {
            p.word("k") && {
                p.optional(stated);
                true
            }
        }) && matches!(p.kind(), Some(TokenKind::Comma | TokenKind::RParen))
    }) || p.node(SyntaxKind::SectorEntry, |p| p.name() && stated(p))
}

fn compared_sector(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::ComparedSector, |p| {
        (p.word("vacuum")
            || p.attempt(|p| p.word("one") && p.eat(TokenKind::Minus) && p.word("particle")))
            && p.word("sector")
            && p.eat(TokenKind::LParen)
            && comma_list(p, sector_entry)
            && p.eat(TokenKind::RParen)
    })
}

fn precision_clause(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::PrecisionClause, |p| {
        p.word("using")
            && (p.word("f64")
                || p.attempt(|p| p.word("double") && p.eat(TokenKind::Minus) && p.word("double")))
            && p.word("arithmetic")
            && {
                p.optional(|p| {
                    p.eat(TokenKind::Comma)
                        && p.words(&["residual", "protocol", "of", "section"])
                        && p.eat(TokenKind::Number)
                });
                true
            }
    })
}

fn diagonalization_comparison(p: &mut Phrase<'_, '_>) -> bool {
    if !(compared(p) && p.words(&["exact", "diagonalization"])) {
        return false;
    }
    p.optional(point);
    p.optional(|p| {
        p.node(SyntaxKind::SizeClause, |p| {
            p.word("on") && comma_list(p, assignment)
        })
    });
    p.optional(|p| {
        p.word("by") && compared_sector(p) && {
            while p.attempt(|p| p.word("and") && compared_sector(p)) {}
            true
        }
    });
    p.optional(precision_clause);
    true
}

fn free_fermion_comparison(p: &mut Phrase<'_, '_>) -> bool {
    compared(p) && p.word("free") && p.one_of(&["fermions", "fermion"]) && {
        p.optional(point);
        true
    }
}

fn data_column(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::DataRef, |p| {
        p.name() && p.word("of") && p.name()
    })
}

fn tolerance(p: &mut Phrase<'_, '_>) -> bool {
    !p.is_word("within")
        || p.node(SyntaxKind::Tolerance, |p| {
            p.word("within") && p.integer() && p.word("σ")
        })
}

/// `gap of D [at J = 1/2] [within 2σ]`.
/// `J estimated with E of K [through [total] order N]`.
fn estimated_value(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::EstimatedValue, |p| {
        p.name() && p.words(&["estimated", "with"]) && data_column(p) && {
            p.optional(through);
            true
        }
    })
}

/// `gap of D [at h = 1] [using J estimated with E of K] [within 2σ]`.
fn tested_reference(p: &mut Phrase<'_, '_>) -> bool {
    data_column(p) && {
        p.optional(point);
        (!p.is_word("using")
            || p.node(SyntaxKind::EstimatedClause, |p| {
                p.word("using") && comma_list(p, estimated_value)
            }))
            && tolerance(p)
    }
}

fn data_comparison(p: &mut Phrase<'_, '_>) -> bool {
    compared(p) && tested_reference(p)
}

fn model_comparison(p: &mut Phrase<'_, '_>) -> bool {
    truncated(p)
        && {
            let rival = |p: &mut Phrase<'_, '_>| {
                p.node(SyntaxKind::Rival, |p| p.word("against") && truncated(p))
            };
            if !rival(p) {
                return false;
            }
            while p.attempt(rival) {}
            true
        }
        && p.word("with")
        && tested_reference(p)
}

fn inference(p: &mut Phrase<'_, '_>) -> bool {
    target_list(p)
        && p.word("from")
        && truncated(p)
        && {
            p.optional(|p| p.words(&["plus", "offset"]));
            true
        }
        && p.word("with")
        && tested_reference(p)
        && p.word("by")
        && p.node(SyntaxKind::Method, |p| {
            p.words(&["least", "squares"]) && {
                p.optional(|p| {
                    p.word("backend")
                        && p.name()
                        && p.word("seed")
                        && p.integer()
                        && p.word("samples")
                        && p.integer()
                });
                true
            }
        })
}

fn method_comparison(p: &mut Phrase<'_, '_>) -> bool {
    compared(p)
        && p.node(SyntaxKind::Method, |p| {
            if !p.eat(TokenKind::Ident) {
                return false;
            }
            while p.eat(TokenKind::Ident) {}
            true
        })
        && {
            p.optional(point);
            true
        }
}

fn known_gate(p: &mut Phrase<'_, '_>) -> bool {
    p.name() && p.words(&["known", "to"]) && truncation(p)
}

/// `10⁻³`, `2.5 × 10⁻⁴`, `5·10⁻⁴`, `1e-3`, `0.001`.
fn threshold(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::Threshold, |p| {
        if !p.is(TokenKind::Number) {
            return false;
        }
        let power_of_ten = |p: &Phrase<'_, '_>| {
            p.text() == "10"
                && (p.nth_kind(1) == Some(TokenKind::Caret)
                    || (p.nth_kind(1) == Some(TokenKind::Superscript) && p.nth_adjacent(1)))
        };
        if power_of_ten(p) {
            p.bump();
            return power(p);
        }
        p.bump();
        if p.adjacent() && p.is(TokenKind::Ident) {
            let marker = p.text();
            let digits = marker.strip_prefix(['e', 'E']);
            return match digits {
                Some("") => {
                    p.bump();
                    let _ = p.eat(TokenKind::Minus) || p.eat(TokenKind::Plus);
                    p.adjacent() && p.eat(TokenKind::Number)
                }
                Some(digits) if digits.bytes().all(|b| b.is_ascii_digit()) => {
                    p.bump();
                    true
                }
                _ => false,
            };
        }
        if matches!(p.kind(), Some(TokenKind::Cross | TokenKind::Cdot)) {
            p.bump();
            return power_of_ten(p) && {
                p.bump();
                power(p)
            };
        }
        true
    })
}

fn unit(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::Unit, |p| {
        p.eat(TokenKind::Ident) && {
            while p.attempt(|p| p.eat(TokenKind::Slash) && p.eat(TokenKind::Ident)) {}
            true
        }
    })
}

fn fallback(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::Fallback, |p| {
        p.words(&["expand", "to", "higher", "order"])
            || p.words(&["switch", "to", "the", "exact", "solver"])
            || p.name()
    })
}

fn uncertainty_gate(p: &mut Phrase<'_, '_>) -> bool {
    p.words(&["uncertainty", "of"])
        && p.name()
        && {
            p.optional(point);
            p.eat(TokenKind::Lt)
        }
        && threshold(p)
        && {
            p.optional(unit);
            p.optional(|p| p.word("otherwise") && fallback(p));
            true
        }
}

/// `LHS = RHS`, the right side running to where `stop` holds.
fn equation(p: &mut Phrase<'_, '_>, stop: fn(&Phrase<'_, '_>) -> bool) -> bool {
    p.node(SyntaxKind::Equation, |p| {
        p.expr_until(|p| p.is(TokenKind::Eq) || stop(p))
            && p.eat(TokenKind::Eq)
            && p.expr_until(stop)
    })
}

/// `LHS = RHS and LHS = RHS`.
fn conjunction(p: &mut Phrase<'_, '_>, stop: fn(&Phrase<'_, '_>) -> bool) -> bool {
    if !equation(p, stop) {
        return false;
    }
    while p.attempt(|p| p.word("and") && equation(p, stop)) {}
    true
}

fn subgroups_of(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::SubgroupsOf, |p| {
        p.word("subgroups") && p.eat(TokenKind::LParen) && group_expr(p) && p.eat(TokenKind::RParen)
    })
}

/// `G = S₃`, `G ∈ {ℤ₂, S₃}`, `K ∈ subgroups(S₃)`.
fn binding(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::Binding, |p| {
        if !p.name() {
            return false;
        }
        if p.eat(TokenKind::Eq) {
            return group_expr(p);
        }
        if !p.eat(TokenKind::ElemOf) {
            return false;
        }
        if p.is_word("subgroups") {
            return subgroups_of(p);
        }
        p.eat(TokenKind::LBrace) && comma_list(p, group_expr) && p.eat(TokenKind::RBrace)
    })
}

fn instance_clause(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::InstanceClause, |p| {
        p.word("for") && comma_list(p, binding)
    })
}

fn generator(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::Generator, |p| {
        p.name()
            && (!p.is(TokenKind::Mapsto)
                || (p.eat(TokenKind::Mapsto)
                    && p.expr_before(&[TokenKind::Comma, TokenKind::RAngle])))
    })
}

fn modulo_clause(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::ModuloClause, |p| {
        if !p.word("modulo") {
            return false;
        }
        if p.eat(TokenKind::LAngle) {
            comma_list(p, generator) && p.eat(TokenKind::RAngle)
        } else {
            generator(p)
        }
    })
}

fn ends_solve_equation(p: &Phrase<'_, '_>) -> bool {
    p.is(TokenKind::Comma) || p.is_word("and") || p.is_word("modulo") || p.is_word("for")
}

fn equation_system(p: &mut Phrase<'_, '_>) -> bool {
    if !(p.word("for") && p.name() && p.words(&["such", "that"])) {
        return false;
    }
    if !equation(p, ends_solve_equation) {
        return false;
    }
    while p
        .attempt(|p| (p.eat(TokenKind::Comma) || p.word("and")) && equation(p, ends_solve_equation))
    {
    }
    p.optional(modulo_clause);
    p.optional(instance_clause);
    true
}

fn claim_check(p: &mut Phrase<'_, '_>) -> bool {
    if !p.words(&["all", "claims"]) {
        return false;
    }
    p.optional(instance_clause);
    true
}

fn parameter_kind(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::ParameterKind, |p| {
        p.words(&["finite", "group"])
            || p.words(&["fusion", "category"])
            || p.words(&["modular", "tensor", "category"])
            || p.word("Topo")
            || (p.words(&["subgroup", "of"]) && p.name())
            || (p.words(&["abelian", "subgroup", "of"]) && p.name())
            || ((p.words(&["LagAlg", "in"]) || p.words(&["Lagrangian", "algebra", "in"]))
                && p.name())
            || p.attempt(|p| {
                p.is(TokenKind::Number)
                    && p.text() == "2"
                    && p.eat(TokenKind::Number)
                    && p.eat(TokenKind::Minus)
                    && p.words(&["cocycle", "on"])
                    && p.name()
                    && p.words(&["valued", "in", "U"])
                    && p.eat(TokenKind::LParen)
                    && p.text() == "1"
                    && p.eat(TokenKind::Number)
                    && p.eat(TokenKind::RParen)
            })
    })
}

fn kinded_parameter(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::Parameter, |p| {
        p.name() && p.eat(TokenKind::Colon) && parameter_kind(p)
    })
}

fn bare_parameter(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::Parameter, Phrase::name)
}

fn quantifier(p: &mut Phrase<'_, '_>) -> bool {
    p.words(&["for", "all"]) && comma_list(p, kinded_parameter)
}

fn at_falsify(p: &Phrase<'_, '_>) -> bool {
    p.is_word("falsify")
}

fn quantified_statement(p: &mut Phrase<'_, '_>) -> bool {
    if !(p.words(&["for", "all"])
        && comma_list(p, bare_parameter)
        && p.eat(TokenKind::Colon)
        && equation(p, at_falsify))
    {
        return false;
    }
    p.optional(|p| p.node(SyntaxKind::FalsifyClause, falsify_clause));
    true
}

fn theorem_definition(p: &mut Phrase<'_, '_>) -> bool {
    p.word("define") && p.name() && p.eat(TokenKind::ColonEq) && p.expr_until(|_| false)
}

fn ends_claim_equation(p: &Phrase<'_, '_>) -> bool {
    p.is_word("and")
}

fn ends_hypothesis(p: &Phrase<'_, '_>) -> bool {
    p.is_word("and") || p.is(TokenKind::Colon)
}

fn element_quantifier(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::ElementQuantifier, |p| {
        p.words(&["for", "all"])
            && comma_list(p, |p| p.name())
            && p.eat(TokenKind::ElemOf)
            && p.name()
    })
}

fn theorem_claim(p: &mut Phrase<'_, '_>) -> bool {
    if !p.word("claim") {
        return false;
    }
    if p.is_word("for") {
        if !element_quantifier(p) {
            return false;
        }
        if p.is_word("with")
            && !p.node(SyntaxKind::Hypotheses, |p| {
                p.word("with") && conjunction(p, ends_hypothesis)
            })
        {
            return false;
        }
        if !p.eat(TokenKind::Colon) {
            return false;
        }
    }
    conjunction(p, ends_claim_equation)
}

/// `A_v, O ≔`: the names being defined, each an expression of its own.
fn definition_head(p: &mut Phrase<'_, '_>) -> bool {
    comma_list(p, |p| {
        p.expr_until(|p| p.is(TokenKind::Comma) || p.is(TokenKind::ColonEq))
    }) && p.eat(TokenKind::ColonEq)
}

/// `for v ∈ vertices(Λ)`.
fn family(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::ForClause, |p| p.word("for") && index_binding(p))
}

fn optional_family(p: &mut Phrase<'_, '_>) -> bool {
    !p.is_word("for") || family(p)
}

fn definition(p: &mut Phrase<'_, '_>) -> bool {
    definition_head(p) && p.expr_until(|p| p.is_word("for")) && optional_family(p)
}

fn projector_definition(p: &mut Phrase<'_, '_>) -> bool {
    definition_head(p)
        && p.words(&["projector", "onto"])
        && p.expr_before(&[TokenKind::Eq])
        && p.eat(TokenKind::Eq)
        && p.expr_until(|p| p.is_word("for"))
        && optional_family(p)
}

fn dispersion_definition(p: &mut Phrase<'_, '_>) -> bool {
    definition_head(p)
        && p.word("one")
        && p.eat(TokenKind::Minus)
        && p.words(&["particle", "dispersion", "of"])
        && p.name()
}

fn weight_definition(p: &mut Phrase<'_, '_>) -> bool {
    definition_head(p)
        && p.word("one")
        && p.eat(TokenKind::Minus)
        && p.words(&["particle", "weight", "of"])
        && p.name()
        && (!p.word("with") || p.name())
        && p.word("in")
        && p.name()
}

fn structure_factor_definition(p: &mut Phrase<'_, '_>) -> bool {
    if !(definition_head(p) && p.words(&["structure", "factor", "of"])) {
        return false;
    }
    if p.eat(TokenKind::LParen) {
        if !p.name() {
            return false;
        }
        while p.eat(TokenKind::Comma) {
            if !p.name() {
                return false;
            }
        }
        if !p.eat(TokenKind::RParen) {
            return false;
        }
    } else if !p.name() {
        return false;
    }
    p.word("in") && p.name()
}

fn project_definition(p: &mut Phrase<'_, '_>) -> bool {
    if !(definition_head(p) && p.word("project") && p.name() && p.word("to")) {
        return false;
    }
    if p.words(&["no", "double", "occupancy"]) {
        return true;
    }
    p.expr_before(&[TokenKind::Eq]) && p.eat(TokenKind::Eq) && p.expr_until(|_| false)
}

fn dress_definition(p: &mut Phrase<'_, '_>) -> bool {
    definition_head(p) && p.word("dress") && p.name() && p.word("in") && p.name()
}

/// `H³(G, U(1))`.
fn cohomology_group(p: &mut Phrase<'_, '_>) -> bool {
    p.word("H")
        && p.adjacent()
        && p.node(SyntaxKind::Power, |p| {
            p.eat(TokenKind::Superscript) || (p.eat(TokenKind::Caret) && p.eat(TokenKind::Number))
        })
        && p.eat(TokenKind::LParen)
        && group_expr(p)
        && p.eat(TokenKind::Comma)
        && p.word("U")
        && p.eat(TokenKind::LParen)
        && p.eat(TokenKind::Number)
        && p.eat(TokenKind::RParen)
        && p.eat(TokenKind::RParen)
}

fn cocycle_definition(p: &mut Phrase<'_, '_>) -> bool {
    definition_head(p)
        && (p.attempt(|p| p.word("generator") && p.integer()) || (p.text() == "0" && p.integer()))
        && p.word("of")
        && cohomology_group(p)
}

fn trivialization_definition(p: &mut Phrase<'_, '_>) -> bool {
    definition_head(p) && p.words(&["trivialization", "of"]) && p.name() && p.word("on") && p.name()
}

fn circuit_layer(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::CircuitLayer, |p| {
        if !p.eat(TokenKind::LBracket) {
            return false;
        }
        if p.eat(TokenKind::RBracket) {
            return true;
        }
        comma_list(p, |p| {
            p.expr_before(&[TokenKind::Comma, TokenKind::RBracket])
        }) && p.eat(TokenKind::RBracket)
    })
}

fn circuit_definition(p: &mut Phrase<'_, '_>) -> bool {
    if !(definition_head(p) && p.word("LUCircuit") && p.eat(TokenKind::LParen)) {
        return false;
    }
    if p.eat(TokenKind::RParen) {
        return true;
    }
    if !circuit_layer(p) {
        return false;
    }
    while p.attempt(|p| p.eat(TokenKind::Semicolon) && circuit_layer(p)) {}
    p.eat(TokenKind::RParen)
}

/// An expression of a claim: up to where `stop` holds or the clause ends.
fn operand(p: &mut Phrase<'_, '_>, stop: fn(&Phrase<'_, '_>) -> bool) -> bool {
    p.expr_until(|p| p.at_clause_end() || stop(p))
}

fn to_clause_end(_: &Phrase<'_, '_>) -> bool {
    false
}

fn at_equals(p: &Phrase<'_, '_>) -> bool {
    p.is(TokenKind::Eq)
}

/// `under H`, `in K`.
fn scope(p: &mut Phrase<'_, '_>, word: &str) -> bool {
    p.node(SyntaxKind::Scope, |p| p.word(word) && p.name())
}

fn optional_scope(p: &mut Phrase<'_, '_>, word: &str) -> bool {
    !p.is_word(word) || scope(p, word)
}

fn commutation_claim(p: &mut Phrase<'_, '_>) -> bool {
    p.words(&["all", "terms", "of"]) && p.name() && p.word("commute") && optional_scope(p, "under")
}

fn ground_space_claim(p: &mut Phrase<'_, '_>) -> bool {
    p.words(&["dim", "ground", "space", "of"])
        && p.name()
        && p.eat(TokenKind::Eq)
        && operand(p, to_clause_end)
}

/// `with boundaries K, K′`.
fn boundaries(p: &mut Phrase<'_, '_>) -> bool {
    p.words(&["with", "boundaries"]) && p.name() && p.eat(TokenKind::Comma) && p.name()
}

fn cylinder_space_claim(p: &mut Phrase<'_, '_>) -> bool {
    p.words(&["dim", "ground", "space", "on", "a", "cylinder"])
        && boundaries(p)
        && p.eat(TokenKind::Eq)
        && operand(p, |p| p.is_word("under"))
        && optional_scope(p, "under")
}

fn admissibility_claim(p: &mut Phrase<'_, '_>) -> bool {
    p.word("boundary") && p.name() && p.words(&["admissible", "for"]) && operand(p, to_clause_end)
}

fn class_claim(p: &mut Phrase<'_, '_>) -> bool {
    p.words(&["class", "of"])
        && operand(p, |p| p.is_word("in"))
        && p.word("in")
        && cohomology_group(p)
        && p.eat(TokenKind::Eq)
        && p.eat(TokenKind::LBracket)
        && comma_list(p, |p| p.integer())
        && p.eat(TokenKind::RBracket)
}

fn boundary_rank(p: &mut Phrase<'_, '_>) -> bool {
    p.word("of") && p.name() && boundaries(p) && p.eat(TokenKind::Eq) && p.integer()
}

fn degeneracy_claim(p: &mut Phrase<'_, '_>) -> bool {
    p.words(&["cylinder", "degeneracy"]) && boundary_rank(p)
}

fn coset_rank_claim(p: &mut Phrase<'_, '_>) -> bool {
    p.words(&["double", "coset", "rank"]) && boundary_rank(p)
}

fn ground_state_claim(p: &mut Phrase<'_, '_>) -> bool {
    operand(p, |p| p.is_word("is"))
        && p.words(&["is", "ground", "state", "of"])
        && operand(p, to_clause_end)
}

fn pull_through_claim(p: &mut Phrase<'_, '_>) -> bool {
    operand(p, |p| p.is_word("pulls")) && p.words(&["pulls", "through"]) && p.name()
}

fn inequivalence_claim(p: &mut Phrase<'_, '_>) -> bool {
    operand(p, |p| p.is(TokenKind::NotSimilar))
        && p.eat(TokenKind::NotSimilar)
        && p.adjacent()
        && p.eat(TokenKind::Underscore)
        && p.word("LU")
        && operand(p, to_clause_end)
}

fn representation_claim(p: &mut Phrase<'_, '_>) -> bool {
    p.name()
        && p.eat(TokenKind::Mapsto)
        && operand(p, |p| p.is(TokenKind::Colon))
        && p.eat(TokenKind::Colon)
        && p.words(&["representation", "of"])
        && group_expr(p)
}

fn condensation_claim(p: &mut Phrase<'_, '_>) -> bool {
    if !(operand(p, |p| p.is_word("condenses") || p.is(TokenKind::Colon))
        && p.word("condenses")
        && operand(p, |p| {
            p.is(TokenKind::Colon) || p.is_word("at") || p.is_word("under")
        }))
    {
        return false;
    }
    if p.eat(TokenKind::Colon) && !(p.words(&["Lagrangian", "algebra", "of"]) && p.name()) {
        return false;
    }
    if p.is_word("at") {
        let fixed = p.node(SyntaxKind::Scope, |p| {
            p.words(&["at", "fixed", "point", "of"]) && p.name()
        });
        if !fixed && !(point(p) && optional_scope(p, "in")) {
            return false;
        }
    }
    optional_scope(p, "under")
}

/// `conserves N, Sᶻ and Q`: an `and` continues the list only before a bare charge.
fn conserves(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::ConservesClause, |p| {
        if !(p.word("conserves") && p.name()) {
            return false;
        }
        while p.attempt(|p| {
            (p.clause_comma() || p.eat(TokenKind::KwAnd))
                && p.name()
                && (p.at_clause_end() || p.is(TokenKind::Comma))
        }) {}
        true
    })
}

fn conservation_claim(p: &mut Phrase<'_, '_>) -> bool {
    operand(p, |p| p.is_word("conserves") || p.is(TokenKind::Colon)) && conserves(p)
}

/// Tokens written without a gap: `B₁g`, `4/mmm`.
fn unbroken(p: &mut Phrase<'_, '_>) -> bool {
    if p.at_clause_end() {
        return false;
    }
    p.bump();
    while !p.at_clause_end() && p.adjacent() {
        p.bump();
    }
    true
}

fn irrep_claim(p: &mut Phrase<'_, '_>) -> bool {
    operand(p, |p| p.is(TokenKind::Colon))
        && p.eat(TokenKind::Colon)
        && p.node(SyntaxKind::IrrepLabel, unbroken)
        && (!p.is_word("at") || (p.word("at") && operand(p, |p| p.is_word("of"))))
        && p.word("of")
        && p.node(SyntaxKind::PointGroupName, |p| p.rest_of_clause())
}

fn property(p: &mut Phrase<'_, '_>) -> bool {
    p.node(SyntaxKind::Property, |p| {
        if p.is_word("conserves") {
            return conserves(p);
        }
        if p.words(&["invariant", "under"]) {
            return p.name();
        }
        if p.word("depth") {
            return p.integer() && p.word("unitary");
        }
        if !p.eat(TokenKind::Ident) {
            return false;
        }
        p.optional(|p| {
            p.adjacent() && p.eat(TokenKind::Minus) && p.adjacent() && p.eat(TokenKind::Ident)
        });
        true
    })
}

fn property_claim(p: &mut Phrase<'_, '_>) -> bool {
    if !(comma_list(p, |p| {
        operand(p, |p| p.is(TokenKind::Comma) || p.is(TokenKind::Colon))
    }) && p.eat(TokenKind::Colon)
        && property(p))
    {
        return false;
    }
    while p.attempt(|p| p.clause_comma() && property(p)) {}
    true
}

fn node_claim(p: &mut Phrase<'_, '_>) -> bool {
    operand(p, at_equals)
        && p.eat(TokenKind::Eq)
        && operand(p, |p| p.is_word("on"))
        && p.word("on")
        && p.node(SyntaxKind::Locus, |p| {
            if !(p.name() && p.eat(TokenKind::Eq)) {
                return false;
            }
            let _ = p.eat(TokenKind::Minus) || p.eat(TokenKind::Plus);
            if p.integer() {
                return true;
            }
            if !p.name() {
                return false;
            }
            if p.is(TokenKind::Ident) {
                p.name();
            }
            p.optional(|p| p.eat(TokenKind::Slash) && (p.integer() || p.name()));
            true
        })
}

fn relation_claim(p: &mut Phrase<'_, '_>) -> bool {
    let relation = |p: &Phrase<'_, '_>| {
        matches!(
            p.kind(),
            Some(TokenKind::Eq | TokenKind::Approx | TokenKind::Cohomologous)
        )
    };
    operand(p, relation) && relation(p) && {
        let approximate = p.is(TokenKind::Approx);
        p.bump();
        operand(p, |p| p.is_word("within"))
            && (!p.is_word("within")
                || (approximate
                    && p.node(SyntaxKind::Tolerance, |p| {
                        p.word("within") && p.integer() && p.word("σ")
                    })))
    }
}

fn automatic_proof(p: &mut Phrase<'_, '_>) -> bool {
    if !p.words(&["prove", "automatically"]) {
        return false;
    }
    if p.is_word("within") {
        return p.node(SyntaxKind::Budget, |p| {
            p.word("within")
                && p.integer()
                && p.node(SyntaxKind::Unit, |p| {
                    p.one_of(&["h", "hour", "hours", "min", "minute", "minutes"])
                })
        });
    }
    true
}

pub(crate) fn string(p: &mut Phrase<'_, '_>) -> bool {
    p.is(TokenKind::StringLit) && p.node(SyntaxKind::StringLit, |p| p.eat(TokenKind::StringLit))
}

fn axiom_proof(p: &mut Phrase<'_, '_>) -> bool {
    p.words(&["by", "axiom", "cite"])
        && p.eat(TokenKind::LParen)
        && string(p)
        && p.eat(TokenKind::RParen)
}

fn lean_proof(p: &mut Phrase<'_, '_>) -> bool {
    p.words(&["by", "lean"]) && string(p)
}

fn falsify_clause(p: &mut Phrase<'_, '_>) -> bool {
    p.words(&["falsify", "on"]) && binding(p)
}

#[cfg(test)]
mod tests {
    use crate::ast::statement::{
        Arithmetic, EstimateMethod, ExpansionMethod, Fallback, Gate, Reference, SectorChoice,
        SectorValue, Truncation, comparison, estimation, expansion, gate, inference, units,
    };
    use crate::cst::{SyntaxKind, SyntaxNode};
    use crate::span::FileId;

    fn statement(source: &str) -> Result<SyntaxNode, String> {
        let source = format!("{source}\n");
        let parsed = crate::parse(&source, FileId(0));
        assert_eq!(parsed.syntax().text(), source);
        if let Some(diagnostic) = parsed.diagnostics.first() {
            return Err(format!("{}: {:?}", diagnostic.message, diagnostic.help));
        }
        Ok(parsed.syntax().children().remove(0))
    }

    fn production(source: &str) -> Result<SyntaxKind, String> {
        let statement = statement(source)?;
        statement
            .children()
            .first()
            .map(SyntaxNode::kind)
            .ok_or_else(|| "no production node".to_string())
    }

    #[test]
    fn every_statement_form_has_one_production() {
        use SyntaxKind::*;
        let forms: &[(&str, SyntaxKind)] = &[
            ("units ℏ = 1", UnitList),
            ("units ℏ = k_B = 1", UnitList),
            ("units U = 1, ω = 1", UnitList),
            ("expand H_eff ≔ pCUT of H around H₀", Expansion),
            ("expand H_eff ≔ pCUT of H around H₀ to O(x¹⁵)", Expansion),
            (
                "expand H_eff ≔ pCUT of H around H₀ to O(x¹⁵) at κ₁ = κ₂ = 0, to total order 10 in (x, κ₁, κ₂) otherwise",
                Expansion,
            ),
            (
                "expand H_eff ≔ SW of H around H₀ to total order 4 in (t, δ) in the sector Low",
                Expansion,
            ),
            (
                "expand H_eff ≔ pCUT of H around H₀ to O(x⁸) in the sector where every conserved A, B equals +1",
                Expansion,
            ),
            (
                "expand H_eff ≔ H around H₀ to O(t⁵) in sector Low by SW",
                Expansion,
            ),
            ("estimate (x_c, zν) from Δ by dlog-Padé", Estimation),
            (
                "estimate (x_c, zν) from Δ at J = 1, κ₁ = 1/100 by dlog-Padé in x",
                Estimation,
            ),
            (
                "estimate J from Δ with gap of D by least squares",
                Inference,
            ),
            (
                "estimate (J, h) from ω through order 4 with E of D at g = 1/2 within 3σ by least squares",
                Inference,
            ),
            ("compare H_eff with exact spectrum", SpectrumComparison),
            (
                "compare H_eff through order 4 with exact spectrum",
                SpectrumComparison,
            ),
            (
                "compare H_eff with exact diagonalization",
                DiagonalizationComparison,
            ),
            (
                "compare H_eff through total order 4 with exact diagonalization at t = 1/20 on L = 12, W = 2 by vacuum sector (k = 0, W_e^top = +1) and one-particle sector (k, W_e^top = −1) using double-double arithmetic",
                DiagonalizationComparison,
            ),
            (
                "compare H_eff with free fermions at κ₁ = κ₂ = 0",
                FreeFermionComparison,
            ),
            (
                "compare H_eff with quantum Monte Carlo at β = 20",
                MethodComparison,
            ),
            ("compare Δ with gap of D", DataComparison),
            ("compare ω with E of D at J = 1/2 within 3σ", DataComparison),
            (
                "compare Δ with gap of D at h = 1 using J estimated with E of K within 3σ",
                DataComparison,
            ),
            (
                "compare Δ with gap of D using J estimated with E of K through order 4, g estimated with E of K",
                DataComparison,
            ),
            ("compare Δ against Γ with gap of D", ModelComparison),
            (
                "compare Δ through order 4 against Δ through total order 8 with gap of D at J = 1/2 within 3σ",
                ModelComparison,
            ),
            ("require Δ known to O(x¹¹)", KnownGate),
            ("require Δ known to total order 4 in (t, δ)", KnownGate),
            ("require uncertainty of x_c < 10⁻³", UncertaintyGate),
            (
                "require uncertainty of x_c at J = 1 < 5·10⁻⁴ otherwise expand to higher order",
                UncertaintyGate,
            ),
            (
                "require uncertainty of E < 1e-3 eV/atom otherwise fallback_dft",
                UncertaintyGate,
            ),
            (
                "require uncertainty of x_c < 0 otherwise switch to the exact solver",
                UncertaintyGate,
            ),
        ];
        for (source, kind) in forms {
            assert_eq!(production(source), Ok(*kind), "{source}");
        }
    }

    #[test]
    fn a_statement_outside_the_table_names_the_closest_production() {
        let cases = [
            ("expand H_eff ≔ Borel of H around H₀", "`expand`", "pCUT|SW"),
            ("expand H_eff ≔ H around H₀", "`expand`", "pCUT|SW"),
            (
                "estimate (x_c, zν) from Δ by Borel resummation",
                "`estimate`",
                "dlog-Padé",
            ),
            ("compare H_eff against exact spectrum", "`compare`", "with"),
            ("require uncertainty of x_c < small", "`require`", "10⁻³"),
            ("require Δ is small", "`require`", "known to"),
            ("units ℏ", "`units`", "ℏ = 1"),
        ];
        for (source, what, form) in cases {
            let error = production(source).unwrap_err();
            assert!(error.contains(what), "{source}: {error}");
            assert!(error.contains(form), "{source}: {error}");
        }
    }

    #[test]
    fn units_read_every_name_set() {
        let list = units(&statement("units ℏ = k_B = 1, ω = 2").unwrap()).unwrap();
        let names: Vec<Vec<&str>> = list
            .iter()
            .map(|a| a.names.iter().map(|n| n.as_str()).collect())
            .collect();
        assert_eq!(names, [vec!["ℏ", "k_B"], vec!["ω"]]);
        assert_eq!(list[1].value.numerator, "2");
    }

    #[test]
    fn an_expansion_reads_its_method_orders_and_sector() {
        let read = expansion(
            &statement(
                "expand H_eff ≔ pCUT of H around H₀ to O(x¹⁵) at κ₁ = κ₂ = 0, to total order 10 in (x, κ₁, κ₂) otherwise in the sector where every conserved A, B equals +1",
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(read.name, "H_eff");
        assert_eq!(read.method, ExpansionMethod::Pcut);
        assert!(read.target.is_some() && read.around.is_some());
        assert_eq!(read.specs.len(), 2);
        assert_eq!(
            read.specs[0].truncation,
            Truncation::Remainder {
                variable: "x".into(),
                order: Some(15)
            }
        );
        let point = read.specs[0].point.as_ref().unwrap();
        assert_eq!(point[0].names, ["κ₁", "κ₂"]);
        assert_eq!(
            read.specs[1].truncation,
            Truncation::Total {
                variables: vec!["x".into(), "κ₁".into(), "κ₂".into()],
                order: Some(10)
            }
        );
        assert!(read.specs[1].point.is_none());
        let Some(SectorChoice::Conserved { charges, value }) = read.sector else {
            panic!()
        };
        assert_eq!(charges, ["A", "B"]);
        assert!(!value.negative);

        let suffix =
            expansion(&statement("expand K ≔ H around H₀ to O(t⁵) in sector Low by SW").unwrap())
                .unwrap();
        assert_eq!(suffix.method, ExpansionMethod::SchriefferWolff);
        assert_eq!(suffix.sector, Some(SectorChoice::Named("Low".into())));
    }

    #[test]
    fn an_inference_reads_targets_source_data_and_level() {
        let read = inference(
            &statement(
                "estimate (J, h) from ω through order 4 with E of D at g = 1/2 within 3σ by least squares",
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(read.targets, ["J", "h"]);
        assert_eq!(read.source, "ω");
        assert_eq!(read.order.as_deref(), Some("4"));
        assert_eq!((read.column.as_str(), read.dataset.as_str()), ("E", "D"));
        assert_eq!(read.point.unwrap().len(), 1);
        assert_eq!(read.tolerance.as_deref(), Some("3"));
        assert!(
            estimation(&statement("estimate J from Δ with gap of D by least squares").unwrap())
                .is_none()
        );
    }

    #[test]
    fn an_estimate_reads_targets_source_point_and_variable() {
        let read = estimation(
            &statement("estimate (x_c, zν) from Δ at J = 1, κ₁ = 1/100 by dlog-Padé in x").unwrap(),
        )
        .unwrap();
        assert_eq!(read.targets, ["x_c", "zν"]);
        assert_eq!(read.source, "Δ");
        assert_eq!(read.method, EstimateMethod::DlogPade);
        assert_eq!(read.variable.as_deref(), Some("x"));
        let point = read.point.unwrap();
        assert_eq!(point.len(), 2);
        assert_eq!(point[1].value.denominator.as_deref(), Some("100"));
    }

    #[test]
    fn a_comparison_reads_its_reference() {
        let read = comparison(
            &statement(
                "compare H_eff through total order 4 with exact diagonalization at t = 1/20 on L = 12, W = 2 by vacuum sector (k = 0, W_e^top = +1) and one-particle sector (k, k = π, W_e^top = −1) using f64 arithmetic",
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(read.target, "H_eff");
        assert_eq!(read.order.as_deref(), Some("4"));
        let Reference::ExactDiagonalization {
            point,
            sizes,
            sectors,
            precision,
        } = read.reference
        else {
            panic!()
        };
        assert_eq!(point.unwrap()[0].names, ["t"]);
        assert_eq!(sizes.len(), 2);
        assert_eq!(sizes[1].names, ["W"]);
        assert_eq!(precision, Some(Arithmetic::F64));
        assert_eq!(sectors.len(), 2);
        assert!(!sectors[0].particle && sectors[1].particle);
        assert_eq!(sectors[0].momenta.len(), 1);
        assert_eq!(sectors[1].momenta, [None, Some(SectorValue::Pi)]);
        let (name, SectorValue::Number(sign)) = &sectors[1].symmetries[0] else {
            panic!()
        };
        assert_eq!(name, "W_e^top");
        assert!(sign.negative);

        let free =
            comparison(&statement("compare H_eff with free fermions at κ₁ = κ₂ = 0").unwrap())
                .unwrap();
        let Reference::FreeFermions { point } = free.reference else {
            panic!()
        };
        assert_eq!(point.unwrap()[0].names, ["κ₁", "κ₂"]);

        let other =
            comparison(&statement("compare H_eff with quantum Monte Carlo at β = 20").unwrap())
                .unwrap();
        let Reference::Method { words, point } = other.reference else {
            panic!()
        };
        assert_eq!(words, ["quantum", "Monte", "Carlo"]);
        assert!(point.is_some());

        let data =
            comparison(&statement("compare ω with E of D at J = 1/2 within 3σ").unwrap()).unwrap();
        assert_eq!(data.target, "ω");
        let Reference::Data {
            column,
            dataset,
            point,
            tolerance,
            rival,
            extra: _,
            estimated,
        } = data.reference
        else {
            panic!()
        };
        assert_eq!((column.as_str(), dataset.as_str()), ("E", "D"));
        assert_eq!(point.unwrap()[0].names, ["J"]);
        assert_eq!(tolerance.unwrap(), "3");
        assert!(rival.is_none());
        assert!(estimated.is_empty());

        let given = comparison(
            &statement(
                "compare Δ through order 6 with gap of D at h = 1 using J estimated with E of K through order 4, g estimated with F of K within 3σ",
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            (given.target.as_str(), given.order.as_deref()),
            ("Δ", Some("6"))
        );
        let Reference::Data {
            column,
            dataset,
            estimated,
            tolerance,
            ..
        } = given.reference
        else {
            panic!()
        };
        assert_eq!((column.as_str(), dataset.as_str()), ("gap", "D"));
        assert_eq!(tolerance.unwrap(), "3");
        let read: Vec<_> = estimated
            .iter()
            .map(|e| {
                (
                    e.parameter.as_str(),
                    e.column.as_str(),
                    e.dataset.as_str(),
                    e.order.as_deref(),
                )
            })
            .collect();
        assert_eq!(read, [("J", "E", "K", Some("4")), ("g", "F", "K", None)]);

        let models = comparison(
            &statement("compare Δ through order 4 against Γ through order 8 with gap of D")
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            (models.target.as_str(), models.order.as_deref()),
            ("Δ", Some("4"))
        );
        let Reference::Data {
            column,
            dataset,
            rival,
            ..
        } = models.reference
        else {
            panic!()
        };
        assert_eq!((column.as_str(), dataset.as_str()), ("gap", "D"));
        assert_eq!(rival.unwrap(), ("Γ".into(), Some("8".into())));
        let plain = comparison(&statement("compare Δ against Γ with gap of D").unwrap()).unwrap();
        let Reference::Data { rival, .. } = plain.reference else {
            panic!()
        };
        assert_eq!((plain.order, rival.unwrap()), (None, ("Γ".into(), None)));
    }

    #[test]
    fn a_gate_reads_its_threshold_in_every_spelling() {
        let threshold = |written: &str| {
            let source = format!("require uncertainty of x_c < {written}");
            let Some(Gate::Uncertainty { threshold, .. }) = gate(&statement(&source).unwrap())
            else {
                panic!("{written}")
            };
            (
                threshold.mantissa.map(|m| m.to_string()),
                threshold.exponent,
                threshold.unit.map(|u| u.to_string()),
            )
        };
        assert_eq!(threshold("10⁻³"), (None, Some(-3), None));
        assert_eq!(threshold("10^-3"), (None, Some(-3), None));
        assert_eq!(threshold("1e-3"), (Some("1".into()), Some(-3), None));
        assert_eq!(threshold("0.001"), (Some("0.001".into()), Some(0), None));
        assert_eq!(threshold("5·10⁻⁴"), (Some("5".into()), Some(-4), None));
        assert_eq!(threshold("2 × 10^2"), (Some("2".into()), Some(2), None));
        assert_eq!(
            threshold("1e-3 eV/atom"),
            (Some("1".into()), Some(-3), Some("eV/atom".into()))
        );
    }

    #[test]
    fn a_gate_reads_its_target_and_fallback() {
        let Some(Gate::Uncertainty {
            target,
            component,
            point,
            fallback,
            ..
        }) = gate(
            &statement("require uncertainty of F_x at J = 1 < 10⁻³ otherwise fallback_dft")
                .unwrap(),
        )
        else {
            panic!()
        };
        assert_eq!(target, "F_x");
        assert_eq!(component, Some(("F".into(), 0)));
        assert_eq!(point.unwrap().len(), 1);
        assert_eq!(fallback, Some(Fallback::Named("fallback_dft".into())));

        for (clause, expected) in [
            ("expand to higher order", Fallback::ExpandHigherOrder),
            ("switch to the exact solver", Fallback::ExactSolver),
        ] {
            let source = format!("require uncertainty of x_c < 10⁻³ otherwise {clause}");
            let Some(Gate::Uncertainty { fallback, .. }) = gate(&statement(&source).unwrap())
            else {
                panic!()
            };
            assert_eq!(fallback, Some(expected));
        }

        let Some(Gate::Known { target, truncation }) =
            gate(&statement("require Δ known to O(x¹¹)").unwrap())
        else {
            panic!()
        };
        assert_eq!(target, "Δ");
        assert_eq!(
            truncation,
            Truncation::Remainder {
                variable: "x".into(),
                order: Some(11)
            }
        );
    }

    #[test]
    fn solve_check_and_theorem_forms() {
        use SyntaxKind::*;
        let forms: &[(&str, SyntaxKind)] = &[
            (
                "solve for a such that a a = a, a Ω = Ω, S[a] = a, T[a] = a modulo G for G ∈ {ℤ₂, S₃}",
                EquationSystem,
            ),
            (
                "solve for p such that p = (Σ_{x,y ∈ G} F[x,y]) A[K] for G = S₃",
                EquationSystem,
            ),
            (
                "solve for a such that a a = a modulo ⟨K, a ↦ −S[a]⟩",
                EquationSystem,
            ),
            ("check all claims", ClaimCheck),
            ("check all claims for G = S₃, K ∈ subgroups(S₃)", ClaimCheck),
            ("check all claims for G ∈ {ℤ₂ × ℤ₂, S₃}", ClaimCheck),
            (
                "theorem for all G, K :  [A_v^K, T_l^K] = 0\n        falsify on G ∈ {ℤ₂, S₃, D₄}",
                QuantifiedStatement,
            ),
            (
                "theorem t:\n  for all G : finite group, H : abelian subgroup of G, μ : 2-cocycle on H valued in U(1)\n  claim for all g, h ∈ G with g h = h g : S[F[g, h]] = F[g, h] and T[F[g, h]] = F[g, h]\n  by axiom cite(\"Kitaev 2003\")",
                NameRef,
            ),
        ];
        for (source, kind) in forms {
            assert_eq!(production(source).as_ref(), Ok(kind), "`{source}`");
        }
        for (source, expected) in [
            ("solve a a = a", "not a known `solve` statement"),
            ("solve for a such that a a", "not a known `solve` statement"),
            ("check some claims", "not a known `check` statement"),
            ("check all claims for G", "not a known `check` statement"),
            (
                "theorem t:\n  for all G = S₃\n  claim A = A",
                "not a known `theorem` clause",
            ),
            (
                "theorem t:\n  for all G : finite group\n  prove automatically within 2 parsecs",
                "not a known `theorem` clause",
            ),
        ] {
            let error = statement(source).expect_err(source);
            assert!(error.contains(expected), "`{source}`: {error}");
        }
    }

    #[test]
    fn solve_and_check_say_what_they_bind() {
        use crate::ast::statement::{ModuloGenerator, Range, claim_check, equation_system};
        let system = equation_system(
            &statement("solve for a such that a a = a, S[a] = a modulo ⟨K, a ↦ −S[a]⟩ for G ∈ {ℤ₂ × ℤ₂, S₃}")
                .unwrap(),
        )
        .unwrap();
        assert_eq!(system.unknown, "a");
        let written: Vec<&str> = system.equations.iter().map(|e| e.text.as_str()).collect();
        assert_eq!(written, ["a a = a", "S[a] = a"]);
        let modulo = system.modulo.unwrap();
        assert_eq!(
            (modulo.text.as_str(), modulo.bare),
            ("⟨K, a ↦ −S[a]⟩", false)
        );
        let [
            ModuloGenerator::Named(subgroup),
            ModuloGenerator::Map { variable, text, .. },
        ] = modulo.generators.as_slice()
        else {
            panic!("{:?}", modulo.generators);
        };
        assert_eq!(text, "a ↦ −S[a]");
        assert_eq!((subgroup.as_str(), variable.as_str()), ("K", "a"));
        let [binding] = system.instances.as_slice() else {
            panic!("{:?}", system.instances);
        };
        let Range::AnyOf(groups) = &binding.range else {
            panic!("{:?}", binding.range);
        };
        let groups: Vec<String> = groups.iter().map(|g| g.spelled()).collect();
        assert_eq!(groups, ["ℤ₂×ℤ₂", "S₃"]);

        let bindings =
            claim_check(&statement("check all claims for G = S₃, K ∈ subgroups(S₃)").unwrap())
                .unwrap();
        assert!(matches!(&bindings[0].range, Range::One(g) if g.spelled() == "S₃"));
        assert!(matches!(&bindings[1].range, Range::SubgroupsOf(g) if g.spelled() == "S₃"));
    }

    #[test]
    fn theorem_clauses_are_read_in_order() {
        use crate::ast::statement::{Clause, ParamKind, Proof, Range, theorem};
        let source = "theorem ssb_boundary:
  for all G : finite group,  H : subgroup of G
  define A ≔ 1/|H| Σ_{h₁, h₂ ∈ H} F[h₁, h₂]        -- the basis of Ribbon(G)
  define Ω ≔ 1/|G| Σ_{h ∈ G} F[1, h]
  claim  A A = A
  claim  S[A] = A   and   T[A] = A
  prove automatically within 2 h
  falsify on G ∈ {S₃, D₄, Q₈, A₄}";
        let theorem = theorem(&statement(source).unwrap()).unwrap();
        assert_eq!(theorem.name.as_deref(), Some("ssb_boundary"));
        let [
            Clause::Quantifier(parameters),
            Clause::Definition { name: first, .. },
            Clause::Definition { name: second, .. },
            Clause::Claim(idempotent),
            Clause::Claim(modular),
            Clause::Proof(Proof::Automatic { minutes: Some(120) }),
            Clause::Falsify(falsify),
        ] = theorem.clauses.as_slice()
        else {
            panic!("{:?}", theorem.clauses);
        };
        assert_eq!(parameters[0].kind, Some(ParamKind::FiniteGroup));
        assert_eq!(parameters[1].kind, Some(ParamKind::SubgroupOf("G".into())));
        assert_eq!((first.as_str(), second.as_str()), ("A", "Ω"));
        assert_eq!(idempotent.conclusions.len(), 1);
        assert_eq!(modular.conclusions.len(), 2);
        assert!(matches!(&falsify.range, Range::AnyOf(groups) if groups.len() == 4));

        let inline = crate::ast::statement::theorem(
            &statement(
                "theorem for all G, K :  [A_v^K, T_l^K] = 0\n        falsify on G ∈ {ℤ₂, S₃, D₄}",
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(inline.name, None);
        assert!(matches!(
            inline.clauses.as_slice(),
            [Clause::Quantifier(parameters), Clause::Claim(_), Clause::Falsify(_)]
                if parameters.iter().all(|p| p.kind.is_none())
        ));
    }
}
