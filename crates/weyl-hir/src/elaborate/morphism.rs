//! Elaborate theory maps and their premises. Grade contracts live on `TheoryMorphism`.
use super::Elaborator;
use super::states::{Part, one_word, operand_text};
use crate::hir::{
    ExpandDecl, Expr, ExprId, FourierDirection, GivenDecl, GivenIdentity, Item, Operand,
    OperandShape, Term, TheoryMorphism,
};
use smol_str::SmolStr;
use weyl_models::cohomology_model::construction;
use weyl_syntax::{Span, SyntaxNode};
use weyl_types::{Err, ErrLattice, TheoryTy, Ty, Typed};

pub(crate) struct ParsedModelMorphism {
    pub map: TheoryMorphism,
    /// Compound operands and explicit flux terms require the microscopic expansion.
    pub requires_expansion: bool,
}

fn spaced(text: &str) -> SmolStr {
    text.split_whitespace().collect::<Vec<_>>().join(" ").into()
}

/// Read the outer map only. A map nested in a sum or a claim has no binding of its own.
pub(crate) fn model_morphism(term: &Term, written: &Operand) -> Option<ParsedModelMorphism> {
    let (term, written) = (term.unparenthesized(), written.unparenthesized());
    if !matches!(written.shape, OperandShape::Construction { .. }) {
        return None;
    }
    let (map, model, has_flux) = if let Some([_, word, _, flux @ ..]) = construction(term, "gauge")
        && word.is_word("in")
        && let [group, model, ..] = written.parts.as_slice()
    {
        (
            TheoryMorphism::Gauge {
                group: spaced(&group.text),
                model: spaced(&model.text),
            },
            model,
            !flux.is_empty(),
        )
    } else if let Some([of, _, under, _]) = construction(term, "dual")
        && of.is_word("of")
        && under.is_word("under")
        && let [model, duality] = written.parts.as_slice()
    {
        (
            TheoryMorphism::Dual {
                model: spaced(&model.text),
                duality: spaced(&duality.text),
            },
            model,
            false,
        )
    } else {
        return None;
    };
    Some(ParsedModelMorphism {
        map,
        requires_expansion: has_flux || model.shape != OperandShape::Name,
    })
}

impl Elaborator {
    pub(super) fn record_definition_morphism(
        &mut self,
        name: &SmolStr,
        body: ExprId,
        stmt_start: u32,
        typed: &mut Typed,
    ) {
        let map = match &self.module.exprs[body] {
            Expr::Morphism(map) => map,
            _ => {
                let Some(map) = self.expanded_morphisms.get(&stmt_start) else {
                    return;
                };
                if let Some(src) = map.source_name()
                    && let Some(input) = self.module.types.named_types.get(src)
                {
                    // Core terms can also carry errors from an explicit flux coefficient.
                    typed.err = typed.err.join(&map.error_contract(&input.err, false));
                    self.module.types.set_expr(body, typed.clone());
                }
                map
            }
        };
        self.module.morphisms.insert(name.clone(), map.clone());
    }

    pub(super) fn elaborate_model_morphism(&mut self, node: &SyntaxNode) -> ExprId {
        let span = node.span(self.file);
        if let Some(ParsedModelMorphism {
            map,
            requires_expansion: false,
        }) = model_morphism(
            &weyl_syntax::ast::term::term(node),
            &super::statement::operand(node, self.file),
        ) && let Some(model) = map.source_name()
        {
            if let Some(input) = self.module.types.named_types.get(model)
                && input.ty == Ty::Theory(TheoryTy::Lattice)
            {
                let typed = Typed::new(
                    Ty::Theory(TheoryTy::Lattice),
                    map.error_contract(&input.err, false),
                );
                let id = self.alloc_expr(Expr::Morphism(map), span);
                self.module.types.set_expr(id, typed);
                return id;
            }
            self.construction_error(
                format!("expected a declared lattice model, got `{model}`"),
                span,
            );
        } else {
            self.construction_error("expected a gauge or dual model construction".into(), span);
        }
        self.alloc_expr(Expr::Written(weyl_syntax::ast::term::term(node)), span)
    }

    pub(super) fn elaborate_sw_morphism(
        &mut self,
        decl: &ExpandDecl,
        input_err: &Err,
        span: Span,
    ) -> Err {
        // The solver emits complete total orders. Stop before the first unknown
        // input coefficient, including when this model is read by a later SW.
        // If a previous effective Hamiltonian becomes H₀, its parameters
        // enter the new energy denominators. The second perturbation is a
        // series at fixed scales, conditional on that truncated H₀.
        let mut input = input_err.clone();
        if self.reads_expansion(decl.around).is_some()
            && let Some(around) = self.module.types.get_expr(decl.around)
        {
            for scale in &around.err.trunc.vars.vars {
                if decl.primary_trunc.vars.index_of(scale).is_none() {
                    let order = input
                        .trunc
                        .order_of(scale)
                        .or_else(|| input.trunc.minimum_degree())
                        .unwrap_or_default();
                    input.trunc = input.trunc.extrapolate_var(scale);
                    input.epi = input.epi.join(&weyl_types::EpiKind::from_source(
                        weyl_types::EpiSource::TruncationAt {
                            var: scale.clone(),
                            order,
                        },
                        weyl_types::EpiMethod::ConservativeBound,
                    ));
                }
            }
        }
        let model_trunc = decl.primary_trunc.join(&input.trunc);
        self.build_sw_model(&decl.name, decl.target, decl.around, &model_trunc, span);
        let sector = match &decl.sector {
            Some(crate::hir::ExpansionSector::Named(name)) => Some(name.clone()),
            _ => None,
        };
        let map = TheoryMorphism::SchriefferWolff {
            target: decl.target,
            around: decl.around,
            trunc: decl.primary_trunc.clone(),
            alt_trunc: decl.alt_trunc.clone(),
            sector,
        };
        let mut err = map.error_contract(&input, false);
        if let Some(cluster) = self.sw_clusters.get(&decl.name) {
            for (field, max_occupation) in cluster.occupation_cutoffs() {
                err.epi = err.epi.join(&weyl_types::EpiKind::from_source(
                    weyl_types::EpiSource::BosonTruncation {
                        field: field.to_string(),
                        max_occupation,
                    },
                    weyl_types::EpiMethod::ConservativeBound,
                ));
            }
        }
        self.module.morphisms.insert(decl.name.clone(), map);
        err
    }

    /// `fourier of H` / `inverse_fourier of H`: the exact unitary change of basis between
    /// the hoppings of a translation-invariant quadratic operator and its Bloch matrix,
    /// so the image keeps the type and grade of its source.
    pub(super) fn fourier_morphism(
        &mut self,
        name: &SmolStr,
        source: &str,
        direction: FourierDirection,
    ) -> Result<(TheoryMorphism, Typed), String> {
        let invalid = || {
            format!(
                "expected a translation-invariant quadratic fermion operator in the source space, got `{source}`"
            )
        };
        let typed = self
            .module
            .types
            .named_types
            .get(source)
            .filter(|t| t.ty.is_op())
            .cloned()
            .ok_or_else(invalid)?;
        // For an effective Hamiltonian the pass computes the one-particle
        // hoppings order by order. The basis change is exact at each order.
        let expansion = if let Some((root, previous)) = self.module.expansion_fourier.get(source) {
            if *previous == direction {
                return Err(format!(
                    "`{source}` is already in the requested Fourier basis"
                ));
            }
            Some(root.clone())
        } else if direction == FourierDirection::ToMomentum
            && self.expansion_roots.contains_key(source)
            && !self.geom.open_chain()
            && self.geom.bulk_orbit()
            && (self
                .module
                .operator_model(source)
                .is_some_and(|m| m.lattice().is_some())
                || self.module.items.iter().any(|(_, item)| {
                    matches!(item, Item::Expand(e)
                    if e.name == source && e.method == crate::hir::ExpansionMethod::Pcut
                    && !self.module.operator_pcuts.contains(source))
                }))
        {
            Some(source.into())
        } else {
            None
        };
        if let Some(root) = expansion {
            self.module
                .expansion_fourier
                .insert(name.clone(), (root, direction));
        } else {
            match direction {
                FourierDirection::ToMomentum => {
                    let hops = self
                        .module
                        .real_space_hoppings
                        .get(source)
                        .ok_or_else(invalid)?;
                    self.module
                        .band_structures
                        .insert(name.clone(), hops.to_momentum());
                }
                FourierDirection::ToReal => {
                    let bands = self
                        .module
                        .band_structures
                        .get(source)
                        .ok_or_else(invalid)?;
                    self.module
                        .real_space_hoppings
                        .insert(name.clone(), bands.to_real());
                }
            }
        }
        let map = TheoryMorphism::Fourier {
            source: source.into(),
            direction,
        };
        let image = Typed::new(typed.ty, map.error_contract(&typed.err, false));
        Ok((map, image))
    }

    /// `scaling_limit of M [by theorem T]`: lattice critical point → continuum CFT data.
    pub(super) fn scaling_limit_morphism(
        &mut self,
        model: &str,
        rest: &[Part<'_>],
    ) -> Result<(TheoryMorphism, Typed), String> {
        let theorem = match rest {
            [] => None,
            [Part::Word("by"), Part::Word("theorem"), Part::Operand(t)] => Some(
                one_word(t)
                    .then(|| operand_text(t))
                    .ok_or("a theorem is named by a Lean name")?,
            ),
            _ => return Err("expected `scaling_limit of M [by theorem T]`".into()),
        };
        let map = TheoryMorphism::ScalingLimit {
            model: model.into(),
            theorem: theorem.as_deref().map(SmolStr::new),
        };
        let symbol = self.module.symbols.get(model);
        let external = symbol.and_then(|s| match &self.module.items[s.item] {
            Item::Given(GivenDecl {
                identity: GivenIdentity::LatticeModel { family },
                ..
            }) => Some(family.as_deref().unwrap_or(model)),
            _ => None,
        });
        let input = self.module.types.named_types.get(model);
        if external.is_none()
            && !input
                .is_some_and(|t| t.ty.as_model().is_some() || t.ty == Ty::Theory(TheoryTy::Lattice))
            && !self.expanded_models.iter().any(|name| name == model)
        {
            return Err(format!(
                "scaling_limit requires a lattice model or critical point, got `{model}`"
            ));
        }
        let verified = theorem
            .as_deref()
            .zip(external)
            .zip(self.host.verify_scaling)
            .is_some_and(|((proof, data), check)| match check(data, proof) {
                crate::KernelOutcome::Proved => true,
                crate::KernelOutcome::Refuted(reason) => {
                    self.artifacts.refuted_scaling.push((proof.into(), reason));
                    false
                }
                crate::KernelOutcome::NotRun(reason) => {
                    self.artifacts
                        .open_lean_obligations
                        .push((proof.into(), reason));
                    false
                }
            });
        let input_err = input.map_or_else(Err::exact, |t| t.err.clone());
        let typed = Typed::new(
            Ty::Theory(TheoryTy::Conformal),
            map.error_contract(&input_err, verified),
        );
        Ok((map, typed))
    }
}

#[cfg(test)]
mod tests {
    use crate::hir::{Expr, Item, TheoryMorphism};
    use crate::{ElaborateResult, Host, elaborate_with_host};
    use weyl_syntax::{DiagCode, FileId, parse};
    use weyl_types::{EpiSource, TheoryTy, Ty};

    fn check(src: &str) -> ElaborateResult {
        let parsed = parse(src, FileId(0));
        assert!(parsed.is_ok(), "{:?}", parsed.diagnostics);
        // Model the verifier boundary. Only this particular proposition is proven.
        elaborate_with_host(
            &parsed.syntax(),
            FileId(0),
            Host {
                verify_scaling: Some(|data, theorem| {
                    if data == "Critical.Ising" && theorem == "IsingLimit" {
                        crate::KernelOutcome::Proved
                    } else {
                        crate::KernelOutcome::Refuted("wrong citation".into())
                    }
                }),
                ..Host::default()
            },
        )
    }

    fn morphism_of<'a>(result: &'a ElaborateResult, name: &str) -> &'a TheoryMorphism {
        let hir = &result.module;
        let map = crate::query::theory_morphism(hir, name).expect("named theory morphism");
        if let Some(body) = crate::query::define_body(hir, name) {
            assert!(matches!(&hir.exprs[body], Expr::Morphism(expr) if expr == map));
        }
        map
    }

    #[test]
    fn abstract_model_maps_are_typed_expressions() {
        let result = check(
            "given M : lattice model\ndefine Gauged ≔ gauge ℤ₂ in M\ndefine Image ≔ dual of Gauged under KW(∂Λ)",
        );
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        let hir = &result.module;
        let maps: Vec<_> = crate::query::theory_morphisms(hir).collect();
        assert_eq!(maps.len(), 2);
        assert!(
            matches!(morphism_of(&result, "Gauged"), TheoryMorphism::Gauge { model, group } if model == "M" && group == "ℤ₂")
        );
        assert!(
            matches!(morphism_of(&result, "Image"), TheoryMorphism::Dual { model, duality } if model == "Gauged" && duality == "KW(∂Λ)")
        );
        for (name, _) in maps {
            assert_eq!(
                hir.types.named_types[name].ty,
                Ty::Theory(TheoryTy::Lattice)
            );
            assert!(hir.types.named_types[name].err.is_exact());
        }
    }

    #[test]
    fn reading_an_expansion_as_an_operator_asks_the_host_for_it() {
        let result = check(
            "model  Dimers
units  J = 1
given  Λ : open chain of 4 sites
given  σ : spin-1/2 on vertices(Λ)
given  J : energy
given  λ : small parameter
define H₀ ≔ (J/4) (σᶻ_1 σᶻ_2 + σᶻ_3 σᶻ_4)
define V  ≔ (λ/4) (σˣ_2 σˣ_3)
define H  ≔ H₀ + V
expand H_eff ≔ SW of H around H₀ to total order 2 in (λ)
define K ≔ integrate out H₀ in H_eff to O(λ³)
",
        );
        let messages: Vec<&str> = result
            .diagnostics
            .iter()
            .map(|d| d.message.as_str())
            .collect();
        assert_eq!(result.diagnostics.len(), 1, "{messages:?}");
        assert_eq!(result.diagnostics[0].code, DiagCode::E0412);
        assert!(
            messages[0].contains("this host computes no expansions"),
            "{messages:?}"
        );
    }

    #[test]
    fn sw_expansion_and_query_share_the_truncation() {
        use weyl_types::Trunc;
        let example = include_str!("../../../../examples/hubbard_dimer_sw.weyl");
        let order = Trunc::box_trunc(&[("t", 5)]);
        for rhs in [
            "SW of H around H₀ to O(t⁵) to O(t³) in sector Low",
            "H around H₀ to O(t⁵) to O(t³) in sector Low by SW",
        ] {
            let result = check(&example.replace("SW of H around H₀ to O(t⁵)", rhs));
            assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
            let hir = &result.module;
            let map = morphism_of(&result, "H_eff");
            assert!(
                matches!(map, TheoryMorphism::SchriefferWolff { target, around, trunc, alt_trunc: Some(alt), sector: Some(s) }
                if crate::hir::format_expr(*target, hir) == "H"
                    && crate::hir::format_expr(*around, hir) == "H₀"
                    && trunc == &order
                    && alt == &Trunc::box_trunc(&[("t", 3)])
                    && s == "Low")
            );
            assert!(hir.items.iter().any(|(_, item)| matches!(item, Item::Expand(d) if d.name == "H_eff" && d.primary_trunc == order)));
            assert_eq!(hir.sw_models().count(), 1);
            let result_type = &hir.types.named_types["H_eff"];
            let src_op = hir.types.named_types["H"].ty.op_in(&hir.interner).unwrap();
            let eff_op = result_type.ty.op_in(&hir.interner).unwrap();
            assert_eq!(eff_op.alg, src_op.alg);
            assert_eq!(
                eff_op.frame,
                weyl_types::OpFrame::Effective {
                    expansion: "H_eff".into(),
                }
            );
            assert_eq!(src_op.frame, weyl_types::OpFrame::Bare);
            assert_eq!(result_type.err.trunc, order);
        }
    }

    #[test]
    fn contracts_compose_with_the_input_grade() {
        use weyl_types::{EpiKind, EpiMethod, Err, Trunc};
        let model = smol_str::SmolStr::new("Source");
        let input = Err {
            trunc: Trunc::box_trunc(&[("x", 3)]),
            epi: EpiKind::from_source(
                EpiSource::External("measurement".into()),
                EpiMethod::LinearizedDelta,
            ),
        };
        for exact in [
            TheoryMorphism::Fourier {
                source: model.clone(),
                direction: crate::FourierDirection::ToReal,
            },
            TheoryMorphism::Gauge {
                model: model.clone(),
                group: "ℤ₂".into(),
            },
            TheoryMorphism::Dual {
                model: model.clone(),
                duality: "EM(Λ)".into(),
            },
        ] {
            assert_eq!(exact.source_name(), Some(model.as_str()));
            assert_eq!(exact.error_contract(&input, false), input);
        }
        let scaling = TheoryMorphism::ScalingLimit {
            model: model.clone(),
            theorem: Some("Limit".into()),
        };
        assert_eq!(scaling.source_name(), Some(model.as_str()));
        assert_eq!(scaling.error_contract(&input, true), input);
        let estimated = scaling.error_contract(&input, false);
        assert_eq!(estimated.trunc, input.trunc);
        assert!(estimated.epi.sources.contains(&EpiSource::ScalingLimit));
        assert!(estimated.epi.sources.contains(&input.epi.sources[0]));
        let sw = TheoryMorphism::SchriefferWolff {
            target: crate::hir::ExprId::from_raw(0),
            around: crate::hir::ExprId::from_raw(1),
            trunc: Trunc::box_trunc(&[("y", 4)]),
            alt_trunc: None,
            sector: None,
        };
        assert_eq!(sw.source_name(), None);
        let effective = sw.error_contract(&input, false);
        assert_eq!(effective.epi, input.epi);
        assert_eq!(effective.trunc, Trunc::box_trunc(&[("x", 3), ("y", 4)]));
    }

    #[test]
    fn expand_rejects_missing_method_and_pcut_preserves_input_grade() {
        let example = include_str!("../../../../examples/hubbard_dimer_sw.weyl");
        for bad_rhs in ["H around H₀ to O(t⁵)", "SW around H₀ to O(t⁵)"] {
            let missing = parse(
                &example.replace("SW of H around H₀ to O(t⁵)", bad_rhs),
                FileId(0),
            );
            assert!(
                missing
                    .diagnostics
                    .iter()
                    .any(|d| d.code == DiagCode::E0002 && d.message.contains("`expand`")),
                "expected E0002 for `{bad_rhs}`, got {:?}",
                missing.diagnostics
            );
        }

        let pcut_epi = check(
            "given Λ : square lattice\n\
             given σ : qubit on edges(Λ)\n\
             given x : small parameter\n\
             given p : dimensionless ± σ from instrument\n\
             define H₀ ≔ − Σ_l σᶻ_l\n\
             define V ≔ p Σ_l σˣ_l\n\
             define H ≔ H₀ + x V\n\
             expand H_eff ≔ pCUT of H around H₀ to O(x⁴)",
        );
        assert!(
            pcut_epi.diagnostics.is_empty(),
            "{:?}",
            pcut_epi.diagnostics
        );
        let h_eff = &pcut_epi.module.types.named_types["H_eff"];
        assert_eq!(
            h_eff.err.epi,
            pcut_epi.module.types.named_types["p"].err.epi
        );
        assert!(!h_eff.err.epi.is_exact());
        assert_eq!(h_eff.err.trunc, weyl_types::Trunc::box_trunc(&[("x", 4)]));
    }

    const ALTERMAGNET: &str = include_str!("../../../../examples/altermagnet_selection.weyl");

    fn hopping_model() -> String {
        let mut terms = Vec::new();
        for (axis, sign) in [("east", "+"), ("north", "−")] {
            for step in ["+", "−"] {
                terms.push(format!("(−t {sign} σ t_J) c†_{{rσ}} c_{{r{step}{axis},σ}}"));
            }
        }
        ALTERMAGNET
            .replace(
                "lattice constant a : length)",
                "lattice constant a : length) with basis (east, north)",
            )
            .replace("c_{kσ} : fermion, k ∈", "c_{rσ} : fermion, r ∈ Λ, k ∈")
            .replace(
                "define H ≔ Σ_k Σ_σ (ε(k) + σ J(k)) c†_{kσ} c_{kσ}",
                &format!(
                    "define Local ≔ Σ_r Σ_σ ({})\ndefine H ≔ fourier of Local",
                    terms.join(" + ")
                ),
            )
    }

    #[test]
    fn fourier_derives_the_full_altermagnet_and_respects_renaming() {
        let direct = check(ALTERMAGNET);
        let source = hopping_model();
        let renamed = source
            .replace(", k ∈ BZ(Λ)", "")
            .replace('Λ', "Grid")
            .replace("east", "first")
            .replace("north", "second")
            .replace("c†_", "psi†_")
            .replace("c_{", "psi_{")
            .replace("{r", "{cell")
            .replace(" r ∈", " cell ∈")
            .replace("Σ_r", "Σ_cell")
            .replace('σ', "spin")
            .replace('𝒢', "Group")
            .replace('ρ', "State")
            .replace("Local", "Hops")
            .replace("of H ", "of Bloch ")
            .replace("of H\n", "of Bloch\n")
            .replace(" H ≔", " Bloch ≔")
            .replace(" H :", " Bloch :")
            .replace('k', "wave");
        for (src, name, local) in [(&source, "H", "Local"), (&renamed, "Bloch", "Hops")] {
            let result = check(src);
            assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
            assert!(matches!(morphism_of(&result, name),
                TheoryMorphism::Fourier { source, direction: crate::FourierDirection::ToMomentum } if source == local));
            let bands = &result.module.band_structures[name];
            let expected = &direct.module.band_structures["H"];
            assert_eq!(bands.matrix, expected.matrix);
            assert_eq!(bands.imaginary, expected.imaginary);
            assert_eq!(bands.spin, expected.spin);
            assert!(bands.hermitian() && bands.conserves_spin_z());
            assert!(result.module.types.named_types["Mᶻ"].ty.is_scalar_zero());
            let types = &result.module.types.named_types;
            assert!(types[name].err.is_exact());
            assert_eq!(types[name], types[local]);
        }
    }

    #[test]
    fn transformed_hopping_retains_symmetry_breaking_and_spin_mixing() {
        let src = hopping_model();
        let (model, _) = src.split_once("claim  H").unwrap();
        let broken = format!(
            "{}claim H : invariant under 𝒢",
            model.replace("−t − σ", "−t + σ")
        );
        let mixing = format!(
            "{}claim H : conserves Sᶻ",
            model.replace(
                "\ndefine H ≔",
                " + Σ_r t (c†_{r↑} c_{r↓} + c†_{r↓} c_{r↑})\ndefine H ≔"
            )
        );
        for (source, expected) in [(broken, DiagCode::E0520), (mixing, DiagCode::E0320)] {
            let result = check(&source);
            assert!(
                result.diagnostics.iter().any(|d| d.code == expected),
                "{:?}",
                result.diagnostics
            );
        }
    }

    #[test]
    fn directed_hop_round_trips_with_phase_and_input_grade() {
        use weyl_canonical::CRational;
        use weyl_num::Rational;
        use weyl_types::LatticeHarmonic;
        let result = check(
            "given Grid : square lattice with basis (first, second)\n\
                            given f_{cell} : fermion, cell ∈ Grid\n\
                            given weight : energy ± spread from measurement\n\
                            define Local ≔ Σ_cell weight f†_{cell+first} f_{cell+3first−second}\n\
                            define Band ≔ fourier of Local\n\
                            define Back ≔ inverse_fourier of Band\n\
                            define Again ≔ fourier of Back",
        );
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        let module = &result.module;
        let delta = [2, -1, 0];
        let hops = &module.real_space_hoppings["Local"];
        assert_eq!(hops.matrix[0].len(), 1);
        assert_eq!(hops.matrix[0][&(delta, "weight".into())], CRational::one());
        let band = &module.band_structures["Band"];
        assert_eq!(
            band.matrix[0]["weight"],
            LatticeHarmonic::cos(delta, Rational::one())
        );
        assert_eq!(
            band.imaginary[0]["weight"],
            LatticeHarmonic::sin(delta, Rational::one())
        );
        assert_eq!(module.real_space_hoppings["Back"], *hops);
        assert_eq!(module.band_structures["Again"], *band);
        let types = &module.types.named_types;
        assert!(!types["Local"].err.is_exact());
        for name in ["Band", "Back", "Again"] {
            assert_eq!(types[name], types["Local"]);
        }
    }

    #[test]
    fn inverse_sine_has_opposite_imaginary_hoppings() {
        use weyl_canonical::CRational;
        let result = check(
            "given Grid : square lattice (lattice constant spacing : length) with basis (east, north)\n\
                            given f_{r} : fermion, r ∈ Grid, p ∈ BZ(Grid)\n\
                            define Band ≔ Σ_p sin(p_x spacing) f†_{p} f_{p}\n\
                            define Hops ≔ inverse_fourier of Band\n\
                            define Back ≔ fourier of Hops\n\
                            define Current ≔ Σ_r (i f†_{r} f_{r−east} − i f†_{r} f_{r+east})\n\
                            define Flow ≔ fourier of Current\n\
                            define Local ≔ Σ_r f†_{r} f_{r}\n\
                            define Flat ≔ fourier of Local",
        );
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        let band = &result.module.band_structures;
        let hops = &result.module.real_space_hoppings["Hops"].matrix[0];
        let half_i = &CRational::i() * &CRational::ratio(1, 2);
        assert_eq!(hops[&([-1, 0, 0], String::new())], half_i);
        assert_eq!(hops[&([1, 0, 0], String::new())], -half_i);
        assert_eq!(band["Band"], band["Back"]);
        assert!(band["Flow"].hermitian());
        assert_eq!(
            band["Flow"].matrix[0][""],
            band["Band"].matrix[0][""].scale(&weyl_num::Rational::from_i64(2))
        );
        assert_eq!(
            band["Flat"].matrix[0][""],
            weyl_types::LatticeHarmonic::constant(weyl_num::Rational::one())
        );
    }

    #[test]
    fn fourier_requires_a_translation_invariant_quadratic_fermion_operator() {
        let prefix = "given Grid : square lattice with basis (east, north)\n\
                      given f_{r} : fermion, r ∈ Grid\n\
                      given b : boson on vertices(Grid)\n";
        for body in [
            "r f†_{r} f_{r}",
            "f†_{r} f_{r} f†_{r} f_{r}",
            "f†_{r} f_{other}",
            "b†_r b_r",
        ] {
            let result = check(&format!(
                "{prefix}define Local ≔ Σ_r {body}\ndefine Band ≔ fourier of Local"
            ));
            assert!(
                result.diagnostics.iter().any(|d| d.code == DiagCode::E0101),
                "{body}"
            );
            assert!(!result.module.band_structures.contains_key("Band"));
        }
        for expr in [
            "fourier of Grid",
            "fourier of Unknown",
            "inverse_fourier of Grid",
        ] {
            let result = check(&format!("{prefix}define Band ≔ {expr}"));
            assert!(result.diagnostics.iter().any(|d| d.code == DiagCode::E0101));
        }
    }

    #[test]
    fn scaling_proof_is_specific_to_its_model_and_grade_survives_aliases() {
        let result = check(
            "given M : lattice critical point from Critical.Ising\n\
            given N : lattice model\ndefine C ≔ scaling_limit of M by theorem IsingLimit\n\
            define U ≔ scaling_limit of M\ndefine V ≔ scaling_limit of N by theorem IsingLimit\n\
            define W ≔ scaling_limit of M by theorem Unknown\ndefine Alias ≔ U\n\
            claim Alias : exact",
        );
        let types = &result.module.types.named_types;
        assert_eq!(types["C"].ty, Ty::Theory(TheoryTy::Conformal));
        assert!(
            matches!(morphism_of(&result, "C"), TheoryMorphism::ScalingLimit { model, theorem: Some(t) } if model == "M" && t == "IsingLimit")
        );
        assert!(types["C"].err.is_exact());
        assert_eq!(
            result.artifacts.refuted_scaling,
            vec![
                ("IsingLimit".into(), "wrong citation".into()),
                ("Unknown".into(), "wrong citation".into())
            ]
        );
        for name in ["U", "V", "W", "Alias"] {
            assert_eq!(
                types[name].err.epi.sources.as_slice(),
                &[EpiSource::ScalingLimit]
            );
        }
        assert_eq!(
            result
                .diagnostics
                .iter()
                .map(|d| d.code)
                .collect::<Vec<_>>(),
            [DiagCode::E0330]
        );
        let invalid = check("given a : amplitude\ndefine U ≔ scaling_limit of a");
        assert!(
            invalid
                .diagnostics
                .iter()
                .any(|d| d.code == DiagCode::E0101)
        );
    }
}
