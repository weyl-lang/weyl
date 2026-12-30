//! Compile-time expansion of non-recursive first-order parameterized definitions
//! (`define Heisenberg(J, Λ) ≔ …`).
//!
//! Parameterized templates are expanded hygienically (with capture-avoiding α-renaming of
//! local `Σ`/`∏` binders) at call sites before high-level model constructions and core type
//! checking run, so every expanded instance is checked by the ordinary core rules (DESIGN
//! theorem 6). Direct or mutual recursion, arity mismatches, and excessive expansion work are
//! rejected with `E0101`.

use std::collections::{BTreeMap, BTreeSet};

use smol_str::SmolStr;
use weyl_syntax::{DiagCode, Diagnostic, FileId, LexToken, Span, TokenKind, lex};

use super::{Chunk, Construct};
use crate::hir::{DefineDecl, DefinitionForm, HirModule, Item};

const MAX_EXPANSION_DEPTH: usize = 32;
const MAX_EXPANSION_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone)]
struct MacroDef {
    name: SmolStr,
    head_text: String,
    params: Vec<SmolStr>,
    body: String,
    stmt_span: Span,
}

pub(super) struct MacroExpansion {
    pub root: weyl_syntax::SyntaxNode,
    pub source: String,
    pub chunks: Vec<Chunk>,
    pub constructs: Vec<Construct>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Whether `declared` contains any non-recursive parameterized template definition,
/// duplicate-parameter error, or recursive function definition that needs macro handling.
pub(super) fn has_parameterized_defs(declared: &HirModule) -> bool {
    let (templates, diags, fn_defs) = collect_templates(declared);
    if !templates.is_empty() || !diags.is_empty() {
        return true;
    }
    let mut cycle_diags = Vec::new();
    check_function_cycles(&fn_defs, &mut cycle_diags);
    !cycle_diags.is_empty()
}

/// Collect names/prefixes of `one-particle dispersion` and `one-particle weight` definitions,
/// plus names referenced directly in `claim` statements, so momentum-space functions like
/// `ε(k)` or `Δ(k)` are preserved based on their own binding context.
fn collect_momentum_context(declared: &HirModule) -> (BTreeSet<SmolStr>, BTreeSet<SmolStr>) {
    let mut dispersion_heads = BTreeSet::new();
    let mut claimed_names = BTreeSet::new();
    for (item, _) in declared.statements() {
        match item {
            Item::Define(d)
                if matches!(
                    d.form,
                    DefinitionForm::Dispersion { .. }
                        | DefinitionForm::Weight { .. }
                        | DefinitionForm::StructureFactor { .. }
                ) =>
            {
                dispersion_heads.insert(d.name.clone());
                if let Some(base) = d.name.split('_').next() {
                    dispersion_heads.insert(SmolStr::new(base));
                }
            }
            Item::Claim(c) => {
                for op in &c.operands {
                    for tok in lex(&op.text) {
                        if tok.kind == TokenKind::Ident {
                            claimed_names.insert(SmolStr::new(tok.text));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    (dispersion_heads, claimed_names)
}

fn uses_momentum_components(body: &str, param: &str) -> bool {
    let tokens = lex(body);
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i].kind == TokenKind::Ident && tokens[i].text == param {
            let mut j = i + 1;
            while j < tokens.len() && tokens[j].kind.is_trivia() {
                j += 1;
            }
            if j + 1 < tokens.len()
                && tokens[j].kind == TokenKind::Underscore
                && tokens[j + 1].kind == TokenKind::Ident
                && matches!(tokens[j + 1].text, "x" | "y" | "z")
            {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Whether `body` applies a trigonometric/exponential momentum function (`cos`, `sin`, `exp`)
/// to an expression containing `param`, or calls a dispersion/weight function on `param`.
fn is_momentum_function(
    decl: &DefineDecl,
    body: &str,
    dispersion_heads: &BTreeSet<SmolStr>,
    claimed_names: &BTreeSet<SmolStr>,
) -> bool {
    let [param] = decl.fn_params.as_slice() else {
        return false;
    };
    let has_op_structure = body.contains('Σ')
        || body.contains('∏')
        || body.contains("\\sum")
        || body.contains("\\prod")
        || decl
            .written
            .as_ref()
            .is_some_and(|w| w.body.has_construction());
    if has_op_structure {
        return false;
    }
    if uses_momentum_components(body, param) {
        return true;
    }
    let tokens = lex(body);
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i].kind == TokenKind::Ident {
            let ident = tokens[i].text;
            let is_trig = matches!(ident, "cos" | "sin" | "exp");
            let is_disp = dispersion_heads.contains(ident)
                || ident
                    .split('_')
                    .next()
                    .is_some_and(|base| dispersion_heads.contains(base));
            if is_trig || is_disp {
                let mut j = i + 1;
                while j < tokens.len() && tokens[j].kind.is_trivia() {
                    j += 1;
                }
                if j < tokens.len()
                    && tokens[j].kind == TokenKind::LParen
                    && let Some((_, args)) = parse_call_args(&tokens, j)
                    && args.iter().any(|arg| {
                        arg.iter()
                            .any(|t| t.kind == TokenKind::Ident && t.text == param.as_str())
                    })
                {
                    return true;
                }
            }
        }
        i += 1;
    }
    claimed_names.contains(&decl.name)
}

/// Given `tokens[lparen_idx].kind == LParen`, parse comma-separated arguments until the
/// matching `RParen`, returning `(rparen_idx, args)`.
fn parse_call_args<'a, 'b>(
    tokens: &'a [LexToken<'b>],
    lparen_idx: usize,
) -> Option<(usize, Vec<&'a [LexToken<'b>]>)> {
    let mut depth_paren = 0usize;
    let mut depth_brace = 0usize;
    let mut depth_bracket = 0usize;
    let mut args = Vec::new();
    let mut arg_start = lparen_idx + 1;
    for (idx, tok) in tokens.iter().enumerate().skip(lparen_idx) {
        match tok.kind {
            TokenKind::LParen => depth_paren += 1,
            TokenKind::RParen => {
                depth_paren = depth_paren.checked_sub(1)?;
                if depth_paren == 0 && depth_brace == 0 && depth_bracket == 0 {
                    let slice = trimmed(&tokens[arg_start..idx]);
                    if !slice.is_empty() || !args.is_empty() {
                        args.push(slice);
                    }
                    return Some((idx, args));
                }
            }
            TokenKind::LBrace => depth_brace += 1,
            TokenKind::RBrace => depth_brace = depth_brace.saturating_sub(1),
            TokenKind::LBracket => depth_bracket += 1,
            TokenKind::RBracket => depth_bracket = depth_bracket.saturating_sub(1),
            TokenKind::Comma if depth_paren == 1 && depth_brace == 0 && depth_bracket == 0 => {
                args.push(trimmed(&tokens[arg_start..idx]));
                arg_start = idx + 1;
            }
            _ => {}
        }
    }
    None
}

fn collect_templates(
    declared: &HirModule,
) -> (
    BTreeMap<SmolStr, MacroDef>,
    Vec<Diagnostic>,
    BTreeMap<SmolStr, MacroDef>,
) {
    let (dispersion_heads, claimed_names) = collect_momentum_context(declared);
    let mut templates = BTreeMap::new();
    let mut all_functions = BTreeMap::new();
    let mut diagnostics = Vec::new();
    for (item, span) in declared.statements() {
        let Item::Define(decl) = item else {
            continue;
        };
        if !decl.is_function
            || decl.fn_params.is_empty()
            || decl.domain.is_some()
            || decl.heads.len() != 1
            || !matches!(decl.form, DefinitionForm::Expression(_))
        {
            continue;
        }
        let Some(written) = &decl.written else {
            continue;
        };
        let body = written.body.text.trim();
        if body.starts_with("fourier ") || body.starts_with("fourier\t") {
            continue;
        }
        let mut seen_params = BTreeSet::new();
        if let Some(dup) = decl
            .fn_params
            .iter()
            .find(|p| !seen_params.insert((*p).clone()))
        {
            diagnostics.push(
                Diagnostic::error(
                    DiagCode::E0101,
                    format!(
                        "parameterized definition `{}` declares parameter `{dup}` twice",
                        decl.name
                    ),
                )
                .with_primary_label(span, "duplicate parameter"),
            );
            continue;
        }
        let def = MacroDef {
            name: decl.name.clone(),
            head_text: written.head.to_string(),
            params: decl.fn_params.clone(),
            body: body.to_string(),
            stmt_span: span,
        };
        all_functions.insert(decl.name.clone(), def.clone());
        let is_template = decl.fn_params.len() >= 2
            || !is_momentum_function(decl, body, &dispersion_heads, &claimed_names);
        if is_template {
            templates.insert(decl.name.clone(), def);
        }
    }
    (templates, diagnostics, all_functions)
}

/// A local `Σ` or `∏` binder and the token index range `[scope_start, scope_end)` it binds.
#[derive(Debug, Clone)]
struct BinderScope {
    names: Vec<String>,
    /// Token range covering the binder variables and the summand/product body.
    scope_start: usize,
    scope_end: usize,
}

/// Parse all `Σ`/`∏` binders and their lexical scopes within `tokens`.
fn parse_binder_scopes(tokens: &[LexToken<'_>]) -> Vec<BinderScope> {
    let mut scopes = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if !matches!(tokens[i].kind, TokenKind::Sum | TokenKind::Prod) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < tokens.len() && tokens[j].kind.is_trivia() {
            j += 1;
        }
        if j >= tokens.len() || tokens[j].kind != TokenKind::Underscore {
            i += 1;
            continue;
        }
        j += 1;
        while j < tokens.len() && tokens[j].kind.is_trivia() {
            j += 1;
        }
        let mut names = Vec::new();
        let binder_start = j;
        let mut body_start = j;
        if j < tokens.len() && tokens[j].kind == TokenKind::Ident {
            names.push(tokens[j].text.to_string());
            body_start = j + 1;
        } else if j < tokens.len() && tokens[j].kind == TokenKind::LBrace {
            let mut k = j + 1;
            let mut brace_depth = 1usize;
            let mut paren_depth = 0usize;
            let mut before_in = true;
            while k < tokens.len() && brace_depth > 0 {
                match tokens[k].kind {
                    TokenKind::LBrace => brace_depth += 1,
                    TokenKind::RBrace => {
                        brace_depth -= 1;
                        if brace_depth == 0 {
                            body_start = k + 1;
                            break;
                        }
                    }
                    TokenKind::LParen => paren_depth += 1,
                    TokenKind::RParen => paren_depth = paren_depth.saturating_sub(1),
                    TokenKind::ElemOf | TokenKind::KwIn if brace_depth == 1 && paren_depth == 0 => {
                        before_in = false;
                    }
                    TokenKind::Comma if brace_depth == 1 && paren_depth == 0 => {
                        before_in = true;
                    }
                    TokenKind::Ident if brace_depth == 1 && paren_depth == 0 && before_in => {
                        let next = tokens[k + 1..]
                            .iter()
                            .find(|t| !t.kind.is_trivia())
                            .map(|t| t.kind);
                        if matches!(
                            next,
                            Some(
                                TokenKind::ElemOf
                                    | TokenKind::KwIn
                                    | TokenKind::Comma
                                    | TokenKind::RBrace
                            )
                        ) {
                            names.push(tokens[k].text.to_string());
                        }
                    }
                    _ => {}
                }
                k += 1;
            }
        }
        if names.is_empty() {
            i += 1;
            continue;
        }
        // Scope runs to the end of the summand: stops at top-level `+`/`-`/`=`/`,`/closing
        // delimiter (after at least one significant body token, ignoring a leading unary sign).
        let mut dp = 0usize;
        let mut db = 0usize;
        let mut dk = 0usize;
        let mut seen_sig = false;
        let mut k = body_start;
        while k < tokens.len() {
            match tokens[k].kind {
                TokenKind::LParen => {
                    dp += 1;
                    seen_sig = true;
                }
                TokenKind::RParen => {
                    if dp == 0 && db == 0 && dk == 0 {
                        break;
                    }
                    dp = dp.saturating_sub(1);
                }
                TokenKind::LBrace => {
                    db += 1;
                    seen_sig = true;
                }
                TokenKind::RBrace => {
                    if dp == 0 && db == 0 && dk == 0 {
                        break;
                    }
                    db = db.saturating_sub(1);
                }
                TokenKind::LBracket => {
                    dk += 1;
                    seen_sig = true;
                }
                TokenKind::RBracket => {
                    if dp == 0 && db == 0 && dk == 0 {
                        break;
                    }
                    dk = dk.saturating_sub(1);
                }
                TokenKind::Plus | TokenKind::Minus if dp == 0 && db == 0 && dk == 0 && seen_sig => {
                    break;
                }
                TokenKind::Comma | TokenKind::Eq if dp == 0 && db == 0 && dk == 0 => {
                    break;
                }
                tok if !tok.is_trivia() => {
                    seen_sig = true;
                }
                _ => {}
            }
            k += 1;
        }
        scopes.push(BinderScope {
            names,
            scope_start: binder_start,
            scope_end: k,
        });
        i += 1;
    }
    scopes
}

fn trimmed<'a, 'b>(mut tokens: &'a [LexToken<'b>]) -> &'a [LexToken<'b>] {
    while tokens.first().is_some_and(|t| t.text.trim().is_empty()) {
        tokens = &tokens[1..];
    }
    while tokens.last().is_some_and(|t| t.text.trim().is_empty()) {
        tokens = &tokens[..tokens.len() - 1];
    }
    tokens
}

#[derive(Default)]
struct Tokens(Vec<(TokenKind, weyl_syntax::TokenForm, SmolStr)>);
impl Tokens {
    fn extend(&mut self, tokens: &[LexToken<'_>]) {
        self.0
            .extend(tokens.iter().map(|t| (t.kind, t.form, t.text.into())));
    }
    fn wrapped(&mut self, tokens: &[LexToken<'_>], wrap: bool) {
        if wrap {
            self.0
                .push((TokenKind::LParen, Default::default(), "(".into()));
        }
        self.extend(tokens);
        if wrap {
            self.0
                .push((TokenKind::RParen, Default::default(), ")".into()));
        }
    }
    fn view(&self) -> Vec<LexToken<'_>> {
        let mut cursor = 0;
        self.0
            .iter()
            .map(|(kind, form, text)| {
                let start = cursor;
                cursor += text.len();
                LexToken {
                    kind: *kind,
                    form: *form,
                    start,
                    text,
                }
            })
            .collect()
    }
    fn text(&self) -> String {
        self.0.iter().map(|(_, _, s)| s.as_str()).collect()
    }
    fn len(&self) -> usize {
        self.0.iter().map(|(_, _, s)| s.len()).sum()
    }
}
fn is_atomic_arg(arg: &[LexToken<'_>]) -> bool {
    let sig: Vec<_> = arg.iter().filter(|t| !t.kind.is_trivia()).collect();
    matches!(
        sig.as_slice(),
        [tok] if matches!(tok.kind, TokenKind::Ident | TokenKind::Number)
    )
}

fn collect_idents(tokens: &[LexToken<'_>], out: &mut BTreeSet<String>) {
    for tok in tokens {
        if tok.kind == TokenKind::Ident {
            out.insert(tok.text.to_string());
        }
    }
}

/// Capture-avoiding hygienic substitution of `args` for `def.params` in `def.body`.
/// Returns `None` without materializing an oversized string if `budget` would be exceeded.
fn substitute_body(
    def: &MacroDef,
    args: &[Tokens],
    fresh_counter: &mut usize,
    budget: &mut usize,
) -> Option<Tokens> {
    let tokens = lex(&def.body);
    let scopes = parse_binder_scopes(&tokens);

    let mut arg_idents = BTreeSet::new();
    for a in args {
        collect_idents(&a.view(), &mut arg_idents);
    }
    let mut used = arg_idents.clone();
    collect_idents(&tokens, &mut used);

    // For each scope, decide if any locally bound variable collides with an identifier in `args`
    // and therefore must be α-renamed to avoid capturing caller variables.
    let mut scope_renames: Vec<BTreeMap<String, String>> = Vec::with_capacity(scopes.len());
    for scope in &scopes {
        let mut ren = BTreeMap::new();
        for name in &scope.names {
            if arg_idents.contains(name) {
                let mut candidate = format!("w{fresh_counter}");
                *fresh_counter += 1;
                while used.contains(&candidate) {
                    candidate = format!("w{fresh_counter}");
                    *fresh_counter += 1;
                }
                used.insert(candidate.clone());
                ren.insert(name.clone(), candidate);
            }
        }
        scope_renames.push(ren);
    }

    let param_map: BTreeMap<_, _> = def
        .params
        .iter()
        .zip(args)
        .map(|(p, a)| {
            let arg = a.view();
            let wrap = !is_atomic_arg(&arg);
            (p.as_str(), (arg, wrap, a.len() + 2 * usize::from(wrap)))
        })
        .collect();

    let mut out = Tokens::default();
    let mut prev_sig: Option<TokenKind> = None;
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.kind == TokenKind::Ident && prev_sig != Some(TokenKind::Dot) {
            // Check innermost enclosing binder scope for α-rename or formal shadowing.
            let mut handled = false;
            for (scope, ren) in scopes.iter().zip(&scope_renames).rev() {
                if idx >= scope.scope_start
                    && idx < scope.scope_end
                    && scope.names.iter().any(|n| n == tok.text)
                {
                    let piece = ren.get(tok.text).map_or(tok.text, String::as_str);
                    *budget = budget.checked_sub(piece.len())?;
                    out.0.push((tok.kind, tok.form, piece.into()));
                    handled = true;
                    break;
                }
            }
            if !handled {
                if let Some((replacement, wrap, len)) = param_map.get(tok.text) {
                    *budget = budget.checked_sub(*len)?;
                    out.wrapped(replacement, *wrap);
                    handled = true;
                }
            }
            if !handled {
                *budget = budget.checked_sub(tok.text.len())?;
                out.extend(std::slice::from_ref(tok));
            }
        } else {
            *budget = budget.checked_sub(tok.text.len())?;
            out.extend(std::slice::from_ref(tok));
        }
        if !tok.kind.is_trivia() {
            prev_sig = Some(tok.kind);
        }
    }
    Some(out)
}

struct ExpandState<'a> {
    templates: &'a BTreeMap<SmolStr, MacroDef>,
    visiting: Vec<SmolStr>,
    budget: usize,
    fresh_counter: usize,
    diagnostics: Vec<Diagnostic>,
}

/// Expand all calls to `templates` inside `text`, bounding both recursion depth and
/// cumulative expanded bytes.
fn expand_tokens(
    tokens: &[LexToken<'_>],
    state: &mut ExpandState<'_>,
    depth: usize,
    origin: Span,
    wrap_result: bool,
) -> (Tokens, bool) {
    let mut out = Tokens::default();
    if depth > MAX_EXPANSION_DEPTH || state.visiting.len() > MAX_EXPANSION_DEPTH {
        state.diagnostics.push(
            Diagnostic::error(
                DiagCode::E0101,
                format!(
                    "parameterized definition expansion exceeded depth limit ({MAX_EXPANSION_DEPTH})"
                ),
            )
            .with_primary_label(origin, "expansion too deep"),
        );
        out.extend(tokens);
        return (out, false);
    }
    let mut changed = false;
    let mut i = 0;
    while i < tokens.len() {
        let tok = &tokens[i];
        if tok.kind == TokenKind::Ident
            && let Some(def) = state.templates.get(tok.text)
            && let Some(j) = call_paren(tokens, i)
            && let Some((end_idx, raw_args)) = parse_call_args(tokens, j)
        {
            if state.visiting.contains(&def.name) {
                state.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!(
                            "recursive parameterized definition `{}` is not allowed",
                            def.name
                        ),
                    )
                    .with_primary_label(origin, "recursive expansion"),
                );
                out.extend(&tokens[i..=end_idx]);
                i = end_idx + 1;
                continue;
            }
            if raw_args.len() != def.params.len() {
                state.diagnostics.push(
                    Diagnostic::error(
                        DiagCode::E0101,
                        format!(
                            "parameterized definition `{}` expects {} argument(s), got {}",
                            def.name,
                            def.params.len(),
                            raw_args.len()
                        ),
                    )
                    .with_primary_label(origin, "wrong number of arguments"),
                );
                out.extend(&tokens[i..=end_idx]);
                i = end_idx + 1;
                continue;
            }
            // Expand arguments first, incrementing `depth` so nested calls like
            // `F(F(F(...)))` cannot bypass the depth or work budget.
            let mut expanded_args = Vec::with_capacity(raw_args.len());
            let mut exceeded = false;
            for a in &raw_args {
                let (exp_a, _) = expand_tokens(a, state, depth + 1, origin, true);
                if exp_a.len() > state.budget {
                    exceeded = true;
                    break;
                }
                expanded_args.push(exp_a);
            }
            if exceeded {
                state.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0101,
                                format!(
                                    "parameterized definition expansion exceeded size limit ({MAX_EXPANSION_BYTES} bytes)"
                                ),
                            )
                            .with_primary_label(origin, "expansion too large"),
                        );
                out.extend(&tokens[i..=end_idx]);
                i = end_idx + 1;
                continue;
            }
            let Some(substituted) = substitute_body(
                def,
                &expanded_args,
                &mut state.fresh_counter,
                &mut state.budget,
            ) else {
                state.diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0101,
                                format!(
                                    "parameterized definition expansion exceeded size limit ({MAX_EXPANSION_BYTES} bytes)"
                                ),
                            )
                            .with_primary_label(origin, "expansion too large"),
                        );
                out.extend(&tokens[i..=end_idx]);
                i = end_idx + 1;
                continue;
            };
            state.visiting.push(def.name.clone());
            let (expanded, _) = expand_tokens(&substituted.view(), state, depth + 1, origin, true);
            state.visiting.pop();
            let whole_expr = tokens[..i].iter().all(|t| t.kind.is_trivia())
                && tokens[end_idx + 1..].iter().all(|t| t.kind.is_trivia());
            let parts = expanded.view();
            out.wrapped(
                trimmed(&parts),
                wrap_result && !whole_expr && !is_atomic_arg(&parts),
            );
            changed = true;
            i = end_idx + 1;
            continue;
        }
        out.extend(std::slice::from_ref(tok));
        i += 1;
    }
    (out, changed)
}

/// The `(` of a call whose head is token `i`; a field or subscript name heads no call.
fn call_paren(tokens: &[LexToken<'_>], i: usize) -> Option<usize> {
    let previous = tokens[..i].iter().rev().find(|t| !t.kind.is_trivia());
    if matches!(
        previous.map(|t| t.kind),
        Some(TokenKind::Dot | TokenKind::Underscore)
    ) {
        return None;
    }
    let next = (i + 1..tokens.len()).find(|&j| !tokens[j].kind.is_trivia())?;
    (tokens[next].kind == TokenKind::LParen).then_some(next)
}

/// Collect every function name in `known` called in `text` in a single lexical pass.
fn called_targets(text: &str, known: &BTreeMap<SmolStr, MacroDef>) -> Vec<SmolStr> {
    let tokens = lex(text);
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i].kind == TokenKind::Ident
            && let Some((key, _)) = known.get_key_value(tokens[i].text)
            && call_paren(&tokens, i).is_some()
            && seen.insert(key)
        {
            out.push(key.clone());
        }
        i += 1;
    }
    out
}

/// Detect direct or mutual recursion cycles among all function definitions using a single-pass
/// dependency scan and iterative 3-color DFS (avoiding stack overflow on deep acyclic chains).
fn check_function_cycles(
    functions: &BTreeMap<SmolStr, MacroDef>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let deps: BTreeMap<SmolStr, Vec<SmolStr>> = functions
        .iter()
        .map(|(name, def)| (name.clone(), called_targets(&def.body, functions)))
        .collect();
    // 0 = unvisited, 1 = on active stack, 2 = finished
    let mut color: BTreeMap<SmolStr, u8> = BTreeMap::new();
    for start in functions.keys() {
        if color.get(start).copied().unwrap_or(0) != 0 {
            continue;
        }
        let mut stack: Vec<(SmolStr, usize)> = vec![(start.clone(), 0)];
        color.insert(start.clone(), 1);
        while let Some((node, next_idx)) = stack.last_mut() {
            let children = &deps[node];
            if *next_idx < children.len() {
                let target = children[*next_idx].clone();
                *next_idx += 1;
                match color.get(&target).copied().unwrap_or(0) {
                    0 => {
                        color.insert(target.clone(), 1);
                        stack.push((target, 0));
                    }
                    1 => {
                        let span = functions[node].stmt_span;
                        diagnostics.push(
                            Diagnostic::error(
                                DiagCode::E0101,
                                format!(
                                    "recursive parameterized definition `{target}` is not allowed"
                                ),
                            )
                            .with_primary_label(span, "recursive call"),
                        );
                    }
                    _ => {}
                }
            } else {
                let finished = node.clone();
                color.insert(finished, 2);
                stack.pop();
            }
        }
    }
}

/// Expand all parameterized definitions in `source`, returning the core source, span map,
/// provenance constructs, and any macro diagnostics.
pub(super) fn expand_macros(
    root: &weyl_syntax::SyntaxNode,
    source: &str,
    file: FileId,
    declared: &HirModule,
) -> Option<MacroExpansion> {
    let (templates, mut diagnostics, all_functions) = collect_templates(declared);
    check_function_cycles(&all_functions, &mut diagnostics);
    if templates.is_empty() && diagnostics.is_empty() {
        return None;
    }

    let mut state = ExpandState {
        templates: &templates,
        visiting: Vec::new(),
        budget: MAX_EXPANSION_BYTES,
        fresh_counter: 0,
        diagnostics,
    };

    let mut out = String::with_capacity(source.len());
    let mut chunks = Vec::new();
    let mut constructs = Vec::new();
    let mut cursor = 0usize;
    let mut generated = BTreeMap::new();

    let push_copied =
        |out: &mut String, chunks: &mut Vec<Chunk>, text: &str, from: u32, file: FileId| {
            if text.is_empty() {
                return;
            }
            let start = out.len() as u32;
            out.push_str(text);
            let len = text.len() as u32;
            chunks.push(Chunk {
                out_start: start,
                out_end: start + len,
                copied_from: Some(from),
                origin: Span::new(file, from, from + len),
            });
        };
    let push_generated = |out: &mut String, chunks: &mut Vec<Chunk>, text: &str, origin: Span| {
        if text.is_empty() {
            return;
        }
        let start = out.len() as u32;
        out.push_str(text);
        chunks.push(Chunk {
            out_start: start,
            out_end: out.len() as u32,
            copied_from: None,
            origin,
        });
    };

    for (item, span) in declared.statements() {
        let s = span.start as usize;
        let e = span.end as usize;
        if e <= cursor {
            continue;
        }
        if s > cursor {
            push_copied(
                &mut out,
                &mut chunks,
                &source[cursor..s],
                cursor as u32,
                span.file,
            );
        }
        let stmt_text = &source[s..e];
        let trailing = &stmt_text[stmt_text.trim_end().len()..];
        let body_stmt = stmt_text.trim_end();

        if let Item::Define(decl) = item
            && let Some(def) = templates.get(&decl.name)
            && def.stmt_span == span
        {
            constructs.push(Construct {
                name: def.name.clone(),
                kind: "define".into(),
                source: format!("{} ≔ {}", def.head_text, def.body),
                expansion: "parameterized definition (expanded at call sites)".into(),
                span,
            });
            let mut omitted = Tokens::default();
            omitted.0.push((
                TokenKind::Comment,
                Default::default(),
                format!("-- parameterized definition {}", def.head_text).into(),
            ));
            omitted.extend(&lex(trailing));
            push_generated(&mut out, &mut chunks, &omitted.text(), span);
            generated.insert(span.start, omitted);
            cursor = e;
            continue;
        }

        let (expanded, changed) = if let Item::Define(decl) = item
            && let Some(written) = &decl.written
        {
            let rhs_start = written.body.span.start as usize;
            let rhs_end = written.body.span.end as usize;
            let (exp_rhs, rhs_changed) =
                expand_tokens(&lex(&source[rhs_start..rhs_end]), &mut state, 0, span, true);
            if rhs_changed {
                constructs.push(Construct {
                    name: decl.name.clone(),
                    kind: "define".into(),
                    source: source[rhs_start..rhs_end].trim().to_string(),
                    expansion: exp_rhs.text().trim().to_string(),
                    span,
                });
                let mut rebuilt = Tokens::default();
                rebuilt.extend(&lex(&source[s..rhs_start]));
                rebuilt.0.extend(exp_rhs.0);
                rebuilt.extend(&lex(&source[rhs_end..e]));
                (rebuilt, true)
            } else {
                (Tokens::default(), false)
            }
        } else {
            let (mut exp_body, body_changed) =
                expand_tokens(&lex(body_stmt), &mut state, 0, span, true);
            if body_changed {
                exp_body.extend(&lex(trailing));
                (exp_body, true)
            } else {
                (Tokens::default(), false)
            }
        };

        if changed {
            push_generated(&mut out, &mut chunks, &expanded.text(), span);
            generated.insert(span.start, expanded);
        } else {
            push_copied(&mut out, &mut chunks, stmt_text, s as u32, span.file);
        }
        cursor = e;
    }
    if cursor < source.len() {
        let file = declared
            .statements()
            .next()
            .map_or(FileId(0), |(_, sp)| sp.file);
        push_copied(
            &mut out,
            &mut chunks,
            &source[cursor..],
            cursor as u32,
            file,
        );
    }

    // Reuse the original green subtrees, including Core declarations and
    // trivia. Only generated statements need a new grammar interpretation.
    let replacements: BTreeMap<_, _> = chunks
        .iter()
        .filter(|c| c.copied_from.is_none())
        .map(|c| (c.origin.start, c))
        .collect();
    let mut children = Vec::new();
    let mut offset = 0;
    for child in &root.green().children {
        let start = offset;
        offset += child.text_len();
        let Some(chunk) = replacements.get(&start) else {
            children.push(child.clone());
            continue;
        };
        if chunk.origin.end != offset {
            state.diagnostics.push(
                Diagnostic::error(DiagCode::E0101, "macro crosses a statement boundary")
                    .with_primary_label(chunk.origin, "invalid macro range"),
            );
            children.push(child.clone());
            continue;
        }
        let fragment = weyl_syntax::parser::parse_tokens(generated[&start].view(), file);
        children.extend(fragment.syntax().green().children.iter().cloned());
        for mut d in fragment.diagnostics {
            for label in &mut d.labels {
                label.span = chunk.origin;
            }
            for step in &mut d.reasoning {
                if step.span.is_some() {
                    step.span = Some(chunk.origin);
                }
            }
            state.diagnostics.push(d);
        }
    }
    let green = weyl_syntax::cst::GreenNode::new(root.kind(), children);
    Some(MacroExpansion {
        root: weyl_syntax::SyntaxNode::new_root(green),
        source: out,
        chunks,
        constructs,
        diagnostics: state.diagnostics,
    })
}
