//! Lean translation of the elaborated finite-group lattice model.

pub use weyl_hir::gauge_model::*;
use weyl_topo::{FinGroup, GaugeLattice, group::GroupTerm};

#[derive(Debug, Clone, Default)]
pub struct GaugeProgram(pub std::sync::Arc<weyl_hir::gauge_model::GaugeProgram>);

impl std::ops::Deref for GaugeProgram {
    type Target = weyl_hir::gauge_model::GaugeProgram;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

// ---------------------------------------------------------------------------------------
// Translation to Lean
// ---------------------------------------------------------------------------------------

/// The Lean names an operator expression is written with.
struct LeanNames<'a> {
    group: &'a str,
    field: &'a str,
    lattice: &'a str,
    /// The type of an edge, for the matrix type.
    edges: &'a str,
    vertices: &'a str,
    plaquettes: &'a str,
    subgroup: &'a dyn Fn(&str) -> String,
}

#[derive(Clone, Default)]
struct LeanEnv {
    elems: Vec<(String, String)>,
    cells: Vec<(String, String)>,
    edge: Option<String>,
}

impl GaugeProgram {
    fn lean_group(
        &self,
        t: &GroupTerm,
        env: &LeanEnv,
        names: &LeanNames<'_>,
    ) -> Result<String, String> {
        Ok(match t {
            GroupTerm::One => format!("(1 : {})", names.group),
            GroupTerm::Var(v) => env
                .elems
                .iter()
                .rev()
                .find(|(n, _)| n == v)
                .ok_or_else(|| format!("`{v}` is not a group element in scope"))?
                .1
                .clone(),
            GroupTerm::Mul(a, b) => format!(
                "({} * {})",
                self.lean_group(a, env, names)?,
                self.lean_group(b, env, names)?
            ),
            GroupTerm::Inv(a) => format!("({})⁻¹", self.lean_group(a, env, names)?),
        })
    }

    /// The Lean term of an operator expression: a matrix indexed by configurations.
    /// Definitions are unfolded, and bound variables get fresh names.
    fn lean_expr(
        &self,
        expr: &Expr,
        env: &mut LeanEnv,
        names: &LeanNames<'_>,
        fresh: &mut u32,
    ) -> Result<String, String> {
        let matrix = format!(
            "Matrix ({e} → {g}) ({e} → {g}) {f}",
            e = names.edges,
            g = names.group,
            f = names.field
        );
        let card = |name: &str| {
            if name == self.names.group {
                format!("(Fintype.card {} : {})⁻¹", names.group, names.field)
            } else {
                format!(
                    "(Fintype.card {} : {})⁻¹",
                    (names.subgroup)(name),
                    names.field
                )
            }
        };
        let mut next = |prefix: &str| {
            *fresh += 1;
            format!("{prefix}{fresh}")
        };
        Ok(match expr {
            Expr::Num(k) => format!("(({k} : {}) • (1 : {matrix}))", names.field),
            Expr::InvCard(name) => format!("({} • (1 : {matrix}))", card(name)),
            Expr::KetBra(a, b) => {
                let edge = env
                    .edge
                    .clone()
                    .ok_or("a ket-bra is not applied to an edge")?;
                format!(
                    "Gauge.ketbra (R := {}) {edge} {} {}",
                    names.field,
                    self.lean_group(a, env, names)?,
                    self.lean_group(b, env, names)?
                )
            }
            Expr::Holonomy(p) => {
                let cell = env
                    .cells
                    .iter()
                    .rev()
                    .find(|(n, _)| n == p)
                    .ok_or_else(|| format!("`{p}` is not a plaquette in scope"))?;
                format!(
                    "Gauge.holProj (R := {}) (G := {}) {} {}",
                    names.field, names.group, names.lattice, cell.1
                )
            }
            Expr::Ref { base, sup, sub } => {
                let def = &self.defs[self
                    .find(base, sup)
                    .ok_or_else(|| format!("`{base}` is not defined"))?];
                let mut inner = LeanEnv::default();
                if let (DefSup::Param(p), Some(Sup::Arg(t))) = (&def.sup, sup) {
                    inner
                        .elems
                        .push((p.clone(), self.lean_group(t, env, names)?));
                }
                let cell = sub
                    .as_ref()
                    .map(|var| {
                        env.cells
                            .iter()
                            .rev()
                            .find(|(n, _)| n == var)
                            .map(|(_, lean)| lean.clone())
                            .ok_or_else(|| format!("`{var}` is not a cell in scope"))
                    })
                    .transpose()?;
                match (&def.cell, cell) {
                    (Some((var, _)), Some(c)) => inner.cells.push((var.clone(), c)),
                    (None, Some(c)) => inner.edge = Some(c),
                    (None, None) => inner.edge = env.edge.clone(),
                    (Some(_), None) => return Err(format!("`{}` needs a cell index", def.head())),
                }
                format!("({})", self.lean_expr(&def.body, &mut inner, names, fresh)?)
            }
            Expr::Sum { binders, body } => {
                let (n_elems, n_cells) = (env.elems.len(), env.cells.len());
                let mut open = String::new();
                let mut close: Vec<String> = Vec::new();
                for binder in binders {
                    match binder {
                        Binder::Element { var, domain } => {
                            let x = next("x");
                            if *domain == self.names.group {
                                open.push_str(&format!("(∑ {x} : {}, ", names.group));
                                close.push(")".to_string());
                            } else {
                                open.push_str(&format!(
                                    "(∑ {x} : {}, if {x} ∈ {} then ",
                                    names.group,
                                    (names.subgroup)(domain)
                                ));
                                close.push(" else 0)".to_string());
                            }
                            env.elems.push((var.clone(), x));
                        }
                        Binder::Cell { var, on_boundary } => {
                            let kind = self.cell_kind(var, body).ok_or_else(|| {
                                format!("cannot tell what kind of cell `{var}` is")
                            })?;
                            let (ty, set) = match kind {
                                CellKind::Vertex => (names.vertices, Some("bdyV")),
                                CellKind::Edge => (names.edges, Some("bdyE")),
                                CellKind::Plaquette => (names.plaquettes, None),
                            };
                            let c = next("c");
                            match (on_boundary, set) {
                                (None, _) => {
                                    open.push_str(&format!("(Gauge.sumAll fun {c} : {ty} => "))
                                }
                                (Some(on), Some(set)) => open.push_str(&format!(
                                    "(Gauge.{} {}.{set} fun {c} : {ty} => ",
                                    if *on { "sumOn" } else { "sumOff" },
                                    names.lattice
                                )),
                                (Some(_), None) => {
                                    return Err(
                                        "a plaquette is not on or off the boundary".to_string()
                                    );
                                }
                            }
                            close.push(")".to_string());
                            env.cells.push((var.clone(), c));
                        }
                    }
                }
                let inner = self.lean_expr(body, env, names, fresh);
                env.elems.truncate(n_elems);
                env.cells.truncate(n_cells);
                format!(
                    "{open}{}{}",
                    inner?,
                    close.iter().rev().map(String::as_str).collect::<String>()
                )
            }
            Expr::Prod {
                var,
                outgoing,
                of,
                body,
            } => {
                let vertex = env
                    .cells
                    .iter()
                    .rev()
                    .find(|(n, _)| n == of)
                    .map(|(_, lean)| lean.clone())
                    .ok_or_else(|| format!("`{of}` is not a vertex in scope"))?;
                let e = next("e");
                env.cells.push((var.clone(), e.clone()));
                let inner = self.lean_expr(body, env, names, fresh);
                env.cells.pop();
                format!(
                    "(Gauge.{} {} {vertex} fun {e} => {})",
                    if *outgoing { "prodOut" } else { "prodInto" },
                    names.lattice,
                    inner?
                )
            }
            Expr::Mul(items) => {
                // Scalars in front become a scalar multiple of the product of the rest.
                let mut scalars = Vec::new();
                let mut factors = Vec::new();
                for item in items {
                    match item {
                        Expr::InvCard(name) if factors.is_empty() => scalars.push(card(name)),
                        Expr::Num(k) if factors.is_empty() => {
                            scalars.push(format!("({k} : {})", names.field))
                        }
                        other => factors.push(self.lean_expr(other, env, names, fresh)?),
                    }
                }
                let product = if factors.is_empty() {
                    format!("(1 : {matrix})")
                } else {
                    factors.join(" * ")
                };
                if scalars.is_empty() {
                    format!("({product})")
                } else {
                    format!("(({}) • ({product}))", scalars.join(" * "))
                }
            }
            Expr::Add(items) => {
                let mut out = String::from("(");
                for (i, (negative, item)) in items.iter().enumerate() {
                    let term = self.lean_expr(item, env, names, fresh)?;
                    match (i, negative) {
                        (0, false) => out.push_str(&term),
                        (0, true) => out.push_str(&format!("-{term}")),
                        (_, false) => out.push_str(&format!(" + {term}")),
                        (_, true) => out.push_str(&format!(" - {term}")),
                    }
                }
                out.push(')');
                out
            }
            Expr::Commutator(a, b) => {
                let (a, b) = (
                    self.lean_expr(a, env, names, fresh)?,
                    self.lean_expr(b, env, names, fresh)?,
                );
                format!("({a} * {b} - {b} * {a})")
            }
        })
    }

    /// The Lean hypothesis `Lattice.WellFormed`, computed here: no edge twice at a
    /// vertex, one source and one target per edge, and every plaquette path closed as
    /// seen from every vertex.
    pub fn well_formed(lattice: &GaugeLattice) -> bool {
        let n = lattice.edges.len() as u32;
        // `out`/`into` are derived from `(from, to)`, so they list an edge once and an
        // edge has one source and one target; what remains is the range and the paths.
        if lattice
            .edges
            .iter()
            .any(|(a, b)| *a as usize >= lattice.n_vertices || *b as usize >= lattice.n_vertices)
        {
            return false;
        }
        lattice.plaquettes.iter().all(|path| {
            path.iter().all(|(e, _)| *e < n)
                && (0..path.len()).all(|i| {
                    let (e, forward) = path[i];
                    let (e2, forward2) = path[(i + 1) % path.len()];
                    let end = if forward {
                        lattice.edges[e as usize].1
                    } else {
                        lattice.edges[e as usize].0
                    };
                    let start = if forward2 {
                        lattice.edges[e2 as usize].0
                    } else {
                        lattice.edges[e2 as usize].1
                    };
                    end == start
                })
        })
    }

    /// Whether the Lean statement of a theorem assumes `Lattice.WellFormed`.
    fn assumes_well_formed(&self, theorem: &OpTheorem) -> bool {
        let (cells, elems) = self.free_of(theorem);
        let vertices = cells
            .iter()
            .filter(|(_, kind, _)| *kind == CellKind::Vertex)
            .count();
        let sums = self.has_cell_sum(&theorem.lhs)
            || theorem.rhs.as_ref().is_some_and(|r| self.has_cell_sum(r));
        cells
            .iter()
            .any(|(_, kind, _)| *kind == CellKind::Plaquette)
            || vertices >= 2
            || !elems.is_empty()
            || sums
    }

    /// The Lean statement of an operator theorem, for every group, subgroup and lattice.
    pub fn lean_statement(
        &self,
        theorem: &OpTheorem,
    ) -> Result<weyl_lean::translate::LeanStatement, String> {
        let group = self.names.group.as_str();
        let lattice = self.names.lattice.as_deref().unwrap_or("Λ");
        for reserved in ["R", "V", "E", "P"] {
            if group == reserved
                || lattice == reserved
                || self.names.subgroups.iter().any(|s| s == reserved)
            {
                return Err(format!(
                    "the name `{reserved}` is used by the Lean translation; rename the parameter"
                ));
            }
        }
        let (cells, elems) = self.free_of(theorem);
        let sums = self.has_cell_sum(&theorem.lhs)
            || theorem.rhs.as_ref().is_some_and(|r| self.has_cell_sum(r));
        let well_formed = self.assumes_well_formed(theorem);
        if well_formed && !Self::well_formed(&GaugeLattice::cylinder(WINDOW.0, WINDOW.1)) {
            return Err("the lattice the kernel computes on does not satisfy the hypothesis the Lean statement would assume".to_string());
        }
        let mut subgroups = Vec::new();
        self.subgroups_in(&theorem.lhs, &mut subgroups);
        if let Some(rhs) = &theorem.rhs {
            self.subgroups_in(rhs, &mut subgroups);
        }
        let mut binders = format!(
            "{{{group} : Type*}} [Group {group}] [Fintype {group}] [DecidableEq {group}] {{R : Type*}} [Field R]\n    \
             {{V E P : Type*}} [Fintype E] [DecidableEq E]{} ({lattice} : Gauge.Lattice V E P)",
            if sums { " [Fintype V] [Fintype P]" } else { "" }
        );
        if sums {
            binders.push_str(&format!(
                " [DecidablePred (· ∈ {lattice}.bdyV)] [DecidablePred (· ∈ {lattice}.bdyE)]"
            ));
        }
        if well_formed {
            binders.push_str(&format!(" (h{lattice} : {lattice}.WellFormed)"));
        }
        for k in &subgroups {
            binders.push_str(&format!(
                "\n    ({k} : Subgroup {group}) [DecidablePred (· ∈ {k})]"
            ));
        }
        let mut env = LeanEnv::default();
        for (var, kind, boundary) in &cells {
            let (ty, set) = match kind {
                CellKind::Vertex => ("V", "bdyV"),
                CellKind::Edge => ("E", "bdyE"),
                CellKind::Plaquette => ("P", "bdyE"),
            };
            binders.push_str(&format!(" ({var} : {ty})"));
            if *boundary {
                binders.push_str(&format!(" (_h{var} : {var} ∈ {lattice}.{set})"));
            }
            env.cells.push((var.clone(), var.clone()));
        }
        for var in &elems {
            binders.push_str(&format!(" ({var} : {group})"));
            env.elems.push((var.clone(), var.clone()));
        }
        let subgroup = |name: &str| name.to_string();
        let names = LeanNames {
            group,
            field: "R",
            lattice,
            edges: "E",
            vertices: "V",
            plaquettes: "P",
            subgroup: &subgroup,
        };
        let mut fresh = 0;
        let lhs = self.lean_expr(&theorem.lhs, &mut env, &names, &mut fresh)?;
        let prop = match &theorem.rhs {
            None => format!("{lhs} = 0"),
            Some(rhs) => format!(
                "{lhs} = {}",
                self.lean_expr(rhs, &mut env, &names, &mut fresh)?
            ),
        };
        let name: String = theorem
            .name
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        Ok(weyl_lean::translate::LeanStatement {
            name,
            binders,
            prop,
        })
    }

    /// The lattices small enough for Lean to evaluate a statement on by `decide`: the
    /// smallest cylinder for a group of order 2, one vertex with a loop up to order 8.
    fn decidable_lattice(group: &FinGroup) -> Option<GaugeLattice> {
        match group.order {
            0..=2 => Some(GaugeLattice::cylinder(1, 1)),
            3..=8 => Some(GaugeLattice {
                n_vertices: 1,
                edges: vec![(0, 0)],
                plaquettes: vec![vec![(0, true)]],
                vertex_boundary: vec![Some(0)],
                edge_boundary: vec![Some(0)],
            }),
            _ => None,
        }
    }

    /// A Lean file that decides the translated statement of a theorem on a small lattice
    /// over `group`, one theorem per case, each asserting what the Weyl kernel found
    /// there. Returns the source with the names of its theorems, or `None` if the group
    /// is too large for Lean to evaluate the statement.
    pub fn lean_instance_source(
        &self,
        theorem: &OpTheorem,
        group: &FinGroup,
    ) -> Result<Option<(String, Vec<String>)>, String> {
        let Some(lattice) = Self::decidable_lattice(group) else {
            return Ok(None);
        };
        let cases = self.theorem_cases(theorem, group, &lattice)?;
        let (n_vertices, n_edges, n_plaquettes) = (
            lattice.n_vertices,
            lattice.edges.len(),
            lattice.plaquettes.len(),
        );
        let bools = |flags: &[Option<usize>]| {
            flags
                .iter()
                .map(|b| if b.is_some() { "true" } else { "false" })
                .collect::<Vec<_>>()
                .join(", ")
        };
        let paths: Vec<String> = lattice
            .plaquettes
            .iter()
            .map(|path| {
                format!(
                    "[{}]",
                    path.iter()
                        .map(|(e, f)| format!("(({e} : Fin {n_edges}), {f})"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
            .collect();
        let list = |pick: &dyn Fn(&(u32, u32)) -> u32| -> String {
            let per_vertex: Vec<String> = (0..n_vertices as u32)
                .map(|v| {
                    let edges: Vec<String> = lattice
                        .edges
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| pick(e) == v)
                        .map(|(i, _)| i.to_string())
                        .collect();
                    format!("[{}]", edges.join(", "))
                })
                .collect();
            format!("![{}]", per_vertex.join(", "))
        };
        let mut out = String::from("namespace WeylInstance\n\n");
        out.push_str(&weyl_lean::translate::group_source(group));
        out.push_str(&format!(
            "\ndef bdyVTab : Fin {n_vertices} → Bool := ![{}]\n\ndef bdyETab : Fin {n_edges} → Bool := ![{}]\n\
             \n/-- The lattice the two sides are compared on. -/\n\
             def lat : Gauge.Lattice (Fin {n_vertices}) (Fin {n_edges}) (Fin {n_plaquettes}) where\n  out := {}\n  into := {}\n  \
             bdy := ![{}]\n  bdyV := {{v | bdyVTab v = true}}\n  bdyE := {{e | bdyETab e = true}}\n\n\
             instance : DecidablePred (· ∈ lat.bdyV) := fun v => inferInstanceAs (Decidable (bdyVTab v = true))\n\n\
             instance : DecidablePred (· ∈ lat.bdyE) := fun e => inferInstanceAs (Decidable (bdyETab e = true))\n\n\
             /-- The lattice satisfies what the general statement assumes. -/\n\
             theorem lat_wf : lat.WellFormed := ⟨by decide +kernel, by decide +kernel, by decide +kernel⟩\n",
            bools(&lattice.vertex_boundary),
            bools(&lattice.edge_boundary),
            list(&|e| e.0),
            list(&|e| e.1),
            paths.join(", "),
        ));
        if !Self::well_formed(&lattice) {
            return Err("the comparison lattice is not well formed".to_string());
        }
        let mut defined: Vec<Vec<u32>> = Vec::new();
        for case in &cases {
            for (_, elements) in &case.assignment {
                if defined.contains(elements) {
                    continue;
                }
                let i = defined.len();
                let order = group.order;
                let table: Vec<&str> = (0..order)
                    .map(|g| {
                        if elements.binary_search(&g).is_ok() {
                            "true"
                        } else {
                            "false"
                        }
                    })
                    .collect();
                out.push_str(&format!(
                    "\n/-- The subgroup with elements {elements:?}. -/\n\
                     def inSub{i} : Fin {order} → Bool := ![{table}]\n\n\
                     def sub{i} : Subgroup Elem where\n  carrier := {{x | inSub{i} x.val = true}}\n  \
                     mul_mem' := by decide +kernel\n  one_mem' := by decide +kernel\n  inv_mem' := by decide +kernel\n\n\
                     instance : DecidablePred (· ∈ sub{i}) :=\n  fun x => inferInstanceAs (Decidable (inSub{i} x.val = true))\n",
                    table = table.join(", "),
                ));
                defined.push(elements.clone());
            }
        }
        let edges = format!("Fin {n_edges}");
        let vertices = format!("Fin {n_vertices}");
        let plaquettes = format!("Fin {n_plaquettes}");
        let mut names_out = Vec::new();
        for (i, case) in cases.iter().enumerate() {
            let subgroup = |name: &str| {
                let elements = &case
                    .assignment
                    .iter()
                    .find(|(n, _)| n == name)
                    .expect("assigned")
                    .1;
                format!(
                    "sub{}",
                    defined
                        .iter()
                        .position(|d| d == elements)
                        .expect("defined above")
                )
            };
            let names = LeanNames {
                group: "Elem",
                field: "ℚ",
                lattice: "lat",
                edges: &edges,
                vertices: &vertices,
                plaquettes: &plaquettes,
                subgroup: &subgroup,
            };
            let mut env = LeanEnv::default();
            for (var, cell) in &case.cells {
                let literal = match cell {
                    Cell::Vertex(v) => format!("({v} : Fin {n_vertices})"),
                    Cell::Edge(e) => format!("({e} : Fin {n_edges})"),
                    Cell::Plaquette(p) => format!("({p} : Fin {n_plaquettes})"),
                };
                env.cells.push((var.clone(), literal));
            }
            for (var, x) in &case.elems {
                env.elems.push((var.clone(), format!("(⟨{x}⟩ : Elem)")));
            }
            let mut fresh = 0;
            let lhs = self.lean_expr(&theorem.lhs, &mut env, &names, &mut fresh)?;
            let rhs = match &theorem.rhs {
                None => format!("(0 : Matrix ({edges} → Elem) ({edges} → Elem) ℚ)"),
                Some(rhs) => self.lean_expr(rhs, &mut env, &names, &mut fresh)?,
            };
            let statement = format!("∀ c c' : {edges} → Elem, {lhs} c' c = {rhs} c' c");
            let asserted = if case.holds {
                statement
            } else {
                format!("¬ ({statement})")
            };
            let name = format!("case{i}");
            out.push_str(&format!(
                "\ntheorem {name} :\n    {asserted} := by\n  decide +kernel\n"
            ));
            names_out.push(format!("WeylInstance.{name}"));
        }
        out.push_str("\nend WeylInstance\n");
        Ok(Some((weyl_lean::translate::header(&out) + &out, names_out)))
    }

    /// How a term of the Hamiltonian is built, for choosing a proof to propose.
    fn term_shape(&self, expr: &Expr) -> Option<TermShape> {
        let Expr::Ref {
            base,
            sup,
            sub: Some(cell),
        } = expr
        else {
            return None;
        };
        let def = &self.defs[self.find(base, sup)?];
        let kind = def.cell.as_ref().map_or(CellKind::Edge, |(_, kind)| *kind);
        Some(match (kind, sup) {
            (CellKind::Plaquette, None) => TermShape::Holonomy(cell.clone()),
            (CellKind::Vertex, None) => TermShape::Vertex(cell.clone(), None),
            (CellKind::Vertex, Some(Sup::Label(k))) => {
                TermShape::Vertex(cell.clone(), Some(k.clone()))
            }
            (CellKind::Edge, Some(Sup::Label(k))) => TermShape::Diagonal(cell.clone(), k.clone()),
            _ => return None,
        })
    }

    /// Proofs to try before a general search. A recorded proof is a proposal like any
    /// other: Lean's kernel decides whether it proves the statement.
    pub fn recorded_proofs(&self, theorem: &OpTheorem) -> Vec<Vec<String>> {
        let mut out = Vec::new();
        let lattice = self.names.lattice.as_deref().unwrap_or("Λ");
        // [boundary vertex term, boundary edge term] = 0: the gauge transformations of
        // a subgroup preserve "the label of the edge is in the subgroup".
        if let (Expr::Commutator(a, b), None) = (&theorem.lhs, &theorem.rhs)
            && let (
                Expr::Ref {
                    sup: Some(Sup::Label(k)),
                    sub: Some(v),
                    ..
                },
                Expr::Ref { sub: Some(l), .. },
            ) = (a.as_ref(), b.as_ref())
        {
            out.push(vec![
                "rw [sub_eq_zero]".to_string(),
                "refine Commute.smul_left (Commute.sum_left _ _ _ fun x _ => ?_) _".to_string(),
                format!("by_cases hx : x ∈ {k} <;> simp only [hx, ↓reduceIte]"),
                format!(
                    "exact (Gauge.commute_prodOut {lattice} {v} _ _ fun e => Gauge.left_commute_diag {k} hx e {l}).mul_left (Gauge.commute_prodInto {lattice} {v} _ _ fun e => Gauge.right_commute_diag {k} hx e {l})"
                ),
                "exact Commute.zero_left _".to_string(),
            ]);
        }
        // Two terms of the Hamiltonian commute: peel the group averages off both sides
        // and close with the lemma for the pair underneath.
        if let (Expr::Commutator(a, b), None) = (&theorem.lhs, &theorem.rhs)
            && let (Some(left), Some(right)) = (self.term_shape(a), self.term_shape(b))
        {
            // The element a vertex term is averaged over, and the proof that it lies in
            // the subgroup when the average is over one.
            let peel_left = |k: &Option<String>, inner: String| match k {
                None => format!("Commute.smul_left (Commute.sum_left _ _ _ fun x _ => {inner}) _"),
                Some(k) => format!(
                    "Commute.smul_left (Gauge.commute_sum_mem_left {k} _ _ fun x hx => {inner}) _"
                ),
            };
            let peel_right = |k: &Option<String>, inner: String| match k {
                None => {
                    format!("Commute.smul_right (Commute.sum_right _ _ _ fun y _ => {inner}) _")
                }
                Some(k) => format!(
                    "Commute.smul_right (Gauge.commute_sum_mem_right {k} _ _ fun y hy => {inner}) _"
                ),
            };
            let wf = format!("h{lattice}");
            let mut steps = vec!["rw [sub_eq_zero]".to_string()];
            let term = match (&left, &right) {
                (TermShape::Holonomy(p), TermShape::Holonomy(q)) => {
                    Some(format!("Gauge.holProj_commute {lattice} {p} {q}"))
                }
                (TermShape::Holonomy(p), TermShape::Diagonal(l, k)) => {
                    Some(format!("Gauge.holProj_commute_diag {lattice} {p} {k} {l}"))
                }
                (TermShape::Diagonal(l, k), TermShape::Holonomy(p)) => Some(format!(
                    "(Gauge.holProj_commute_diag {lattice} {p} {k} {l}).symm"
                )),
                (TermShape::Diagonal(l, k), TermShape::Diagonal(m, k2)) => {
                    Some(format!("Gauge.diag_commute_diag {k} {k2} {l} {m}"))
                }
                (TermShape::Vertex(v, k), TermShape::Holonomy(p)) => Some(peel_left(
                    k,
                    format!(
                        "Gauge.vertexOp_commute_holProj {lattice} ({wf}.simple {v}) ({wf}.closed {v} {p}) x"
                    ),
                )),
                (TermShape::Holonomy(p), TermShape::Vertex(v, k)) => Some(peel_right(
                    k,
                    format!(
                        "(Gauge.vertexOp_commute_holProj {lattice} ({wf}.simple {v}) ({wf}.closed {v} {p}) y).symm"
                    ),
                )),
                (TermShape::Vertex(v, Some(k)), TermShape::Diagonal(l, k2)) if k == k2 => {
                    Some(peel_left(
                        &Some(k.clone()),
                        format!("Gauge.vertexOp_commute_diag_mem {lattice} {k} {v} {l} hx"),
                    ))
                }
                (TermShape::Diagonal(l, k2), TermShape::Vertex(v, Some(k))) if k == k2 => {
                    Some(peel_right(
                        &Some(k.clone()),
                        format!("(Gauge.vertexOp_commute_diag_mem {lattice} {k} {v} {l} hy).symm"),
                    ))
                }
                (TermShape::Vertex(v, k), TermShape::Vertex(w, k2)) if v != w => {
                    // At the same vertex the two terms are the same operator when they
                    // average over the same group; otherwise the vertices are apart.
                    steps.push(format!("by_cases hvw : {v} = {w}"));
                    steps.push("subst hvw".to_string());
                    steps.push("rfl".to_string());
                    Some(peel_left(
                        k,
                        peel_right(
                            k2,
                            format!(
                                "Gauge.vertexOp_commute {lattice} ({wf}.apart {v} {w} hvw) x y"
                            ),
                        ),
                    ))
                }
                _ => None,
            };
            if let Some(term) = term {
                steps.push(format!("exact {term}"));
                out.push(steps);
            }
        }
        // g ↦ A_v^g is multiplicative.
        if let (Expr::Mul(items), Some(Expr::Ref { .. })) = (&theorem.lhs, &theorem.rhs)
            && let [
                Expr::Ref {
                    sup: Some(Sup::Arg(g)),
                    sub: Some(v),
                    ..
                },
                Expr::Ref {
                    sup: Some(Sup::Arg(h)),
                    sub: Some(w),
                    ..
                },
            ] = items.as_slice()
            && v == w
            && let (GroupTerm::Var(g), GroupTerm::Var(h)) = (g, h)
        {
            out.push(vec![format!(
                "exact Gauge.vertexOp_mul {lattice} (h{lattice}.simple {v}) {g} {h}"
            )]);
        }
        out
    }
}

/// The shape of a term of the Hamiltonian: the projector onto trivial holonomy around a
/// plaquette, a vertex term averaged over the group or a subgroup, or "the label of an
/// edge is in a subgroup".
enum TermShape {
    Holonomy(String),
    Vertex(String, Option<String>),
    Diagonal(String, String),
}
