//! Lossless green/red Concrete Syntax Tree (CST).
//!
//! Guarantees the lossless round-trip invariant `root.text() == source` for all inputs.

use std::fmt::Write as _;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;

use crate::span::{FileId, Span};
use crate::token::{TokenForm, TokenKind};

/// Unified node and token kind for the lossless CST.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SyntaxKind {
    // --- Token wrapper ---
    Token(TokenKind),

    // --- Root ---
    SourceFile,

    // --- Top-level statements ---
    ModelStmt,
    UnitsStmt,
    GivenStmt,
    DefineStmt,
    ClaimStmt,
    CheckStmt,
    RequireStmt,
    ExpandStmt,
    SolveStmt,
    EstimateStmt,
    CompareStmt,
    TheoremStmt,
    ErrorStmt,

    // --- Statement clauses ---
    NameList,
    TypeDesc,
    ForClause,
    WithClause,
    AtClause,
    WhereClause,
    SectorClause,
    CondenseClause,
    ConservesClause,
    /// High-level construction (`gauge ℤ₂ in M`, `stack(M₁, M₂)`, …).
    CombinatorExpr,
    /// An explicit bridge between formalisms on a definition RHS.
    BridgeExpr,
    /// One operand of a bridge: an expression, or the Lean name after `theorem`.
    BridgeOperand,
    ExpandSpec,
    Clause,

    // --- Expressions ---
    BinaryExpr,
    UnaryExpr,
    SumExpr,
    ProdExpr,
    CommExpr,
    BraketExpr,
    JuxtaposeExpr,
    PostfixAtom,
    SubscriptArg,
    SuperscriptArg,
    ParenExpr,
    SetLiteral,
    NameRef,
    NumberLit,
    StringLit,
    ErrorNode,
}

impl SyntaxKind {
    pub const fn as_token(self) -> Option<TokenKind> {
        match self {
            Self::Token(tk) => Some(tk),
            _ => None,
        }
    }

    pub const fn is_trivia(self) -> bool {
        matches!(self, Self::Token(tk) if tk.is_trivia())
    }
}

/// Immutable green leaf token.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GreenToken {
    pub kind: TokenKind,
    pub text: SmolStr,
    pub form: TokenForm,
}

impl GreenToken {
    pub fn new(kind: TokenKind, text: impl Into<SmolStr>, form: TokenForm) -> Self {
        Self {
            kind,
            text: text.into(),
            form,
        }
    }

    pub fn text_len(&self) -> u32 {
        self.text.len() as u32
    }
}

/// Child element of a [`GreenNode`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GreenElement {
    Node(Arc<GreenNode>),
    Token(GreenToken),
}

impl GreenElement {
    pub fn text_len(&self) -> u32 {
        match self {
            Self::Node(n) => n.text_len,
            Self::Token(t) => t.text_len(),
        }
    }

    pub fn kind(&self) -> SyntaxKind {
        match self {
            Self::Node(n) => n.kind,
            Self::Token(t) => SyntaxKind::Token(t.kind),
        }
    }
}

/// Immutable, relative-offset lossless syntax node.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GreenNode {
    pub kind: SyntaxKind,
    pub text_len: u32,
    pub children: Vec<GreenElement>,
}

impl Drop for GreenNode {
    fn drop(&mut self) {
        // Iteratively drain unique child subtrees so dropping deep flat operator spines
        // never overflows the native call stack.
        let mut stack = std::mem::take(&mut self.children);
        while let Some(elem) = stack.pop() {
            if let GreenElement::Node(arc) = elem
                && let Ok(mut node) = Arc::try_unwrap(arc)
            {
                stack.extend(std::mem::take(&mut node.children));
            }
        }
    }
}

impl GreenNode {
    pub fn new(kind: SyntaxKind, children: Vec<GreenElement>) -> Arc<Self> {
        let text_len = children.iter().map(GreenElement::text_len).sum();
        Arc::new(Self {
            kind,
            text_len,
            children,
        })
    }

    pub fn write_text(&self, out: &mut String) {
        let mut stack: Vec<&GreenElement> = self.children.iter().rev().collect();
        while let Some(elem) = stack.pop() {
            match elem {
                GreenElement::Node(n) => {
                    stack.extend(n.children.iter().rev());
                }
                GreenElement::Token(t) => out.push_str(&t.text),
            }
        }
    }
}

/// Red-tree cursor over a [`GreenToken`] carrying its absolute byte offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntaxToken {
    green: GreenToken,
    offset: u32,
}

impl SyntaxToken {
    pub fn kind(&self) -> TokenKind {
        self.green.kind
    }

    pub fn form(&self) -> TokenForm {
        self.green.form
    }

    pub fn text(&self) -> &str {
        &self.green.text
    }

    pub fn offset(&self) -> u32 {
        self.offset
    }

    pub fn text_range(&self) -> (u32, u32) {
        (self.offset, self.offset + self.green.text_len())
    }

    pub fn span(&self, file: FileId) -> Span {
        let (start, end) = self.text_range();
        Span::new(file, start, end)
    }
}

/// Red-tree child element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SyntaxElement {
    Node(SyntaxNode),
    Token(SyntaxToken),
}

impl SyntaxElement {
    pub fn kind(&self) -> SyntaxKind {
        match self {
            Self::Node(n) => n.kind(),
            Self::Token(t) => SyntaxKind::Token(t.kind()),
        }
    }

    pub fn is_trivia(&self) -> bool {
        self.kind().is_trivia()
    }

    pub fn as_node(&self) -> Option<&SyntaxNode> {
        match self {
            Self::Node(n) => Some(n),
            Self::Token(_) => None,
        }
    }

    pub fn as_token(&self) -> Option<&SyntaxToken> {
        match self {
            Self::Token(t) => Some(t),
            Self::Node(_) => None,
        }
    }

    pub fn span(&self, file: FileId) -> Span {
        match self {
            Self::Node(n) => n.span(file),
            Self::Token(t) => t.span(file),
        }
    }
}

/// Red-tree cursor over a [`GreenNode`] carrying its absolute byte offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntaxNode {
    green: Arc<GreenNode>,
    offset: u32,
}

impl SyntaxNode {
    pub fn new_root(green: Arc<GreenNode>) -> Self {
        Self { green, offset: 0 }
    }

    pub fn kind(&self) -> SyntaxKind {
        self.green.kind
    }

    pub fn green(&self) -> &Arc<GreenNode> {
        &self.green
    }

    pub fn offset(&self) -> u32 {
        self.offset
    }

    pub fn text_len(&self) -> u32 {
        self.green.text_len
    }

    pub fn text_range(&self) -> (u32, u32) {
        (self.offset, self.offset + self.green.text_len)
    }

    pub fn span(&self, file: FileId) -> Span {
        let (start, end) = self.text_range();
        Span::new(file, start, end)
    }

    /// Reconstruct the exact lossless source text covered by this node.
    pub fn text(&self) -> String {
        let mut out = String::with_capacity(self.green.text_len as usize);
        self.green.write_text(&mut out);
        out
    }

    /// Reconstruct source text trimmed of leading/trailing trivia.
    pub fn trimmed_text(&self) -> String {
        let text = self.text();
        if !text.contains("--") {
            return text.trim().to_owned();
        }
        self.descendants_tokens()
            .iter()
            .filter(|token| token.kind() != TokenKind::Comment)
            .map(|token| token.text())
            .collect::<String>()
            .trim()
            .to_owned()
    }

    /// Iterate over all direct children (both nodes and tokens) with computed byte offsets.
    pub fn children_with_tokens(&self) -> Vec<SyntaxElement> {
        let mut cursor = self.offset;
        let mut out = Vec::with_capacity(self.green.children.len());
        for child in &self.green.children {
            let len = child.text_len();
            match child {
                GreenElement::Node(n) => {
                    out.push(SyntaxElement::Node(SyntaxNode {
                        green: Arc::clone(n),
                        offset: cursor,
                    }));
                }
                GreenElement::Token(t) => {
                    out.push(SyntaxElement::Token(SyntaxToken {
                        green: t.clone(),
                        offset: cursor,
                    }));
                }
            }
            cursor += len;
        }
        out
    }

    /// Iterate over all direct child nodes.
    pub fn children(&self) -> Vec<SyntaxNode> {
        self.children_with_tokens()
            .into_iter()
            .filter_map(|e| match e {
                SyntaxElement::Node(n) => Some(n),
                SyntaxElement::Token(_) => None,
            })
            .collect()
    }

    /// Iterate over direct non-trivia children (nodes and tokens).
    pub fn significant_children(&self) -> Vec<SyntaxElement> {
        self.children_with_tokens()
            .into_iter()
            .filter(|e| !e.is_trivia())
            .collect()
    }

    /// Collect all leaf tokens in pre-order traversal.
    pub fn descendants_tokens(&self) -> Vec<SyntaxToken> {
        let mut out = Vec::new();
        self.collect_tokens(&mut out);
        out
    }

    fn collect_tokens(&self, out: &mut Vec<SyntaxToken>) {
        let mut stack: Vec<SyntaxElement> = self.children_with_tokens().into_iter().rev().collect();
        while let Some(elem) = stack.pop() {
            match elem {
                SyntaxElement::Node(n) => {
                    stack.extend(n.children_with_tokens().into_iter().rev());
                }
                SyntaxElement::Token(t) => out.push(t),
            }
        }
    }

    /// Pretty-print the CST structure (for `weylc dump-ir --emit cst`).
    pub fn dump_tree(&self) -> String {
        let mut out = String::new();
        let mut stack: Vec<(SyntaxElement, usize)> = vec![(SyntaxElement::Node(self.clone()), 0)];
        while let Some((elem, indent)) = stack.pop() {
            match elem {
                SyntaxElement::Node(n) => {
                    let (s, e) = n.text_range();
                    let _ = writeln!(out, "{:indent$}{:?}@{s}..{e}", "", n.kind());
                    for child in n.children_with_tokens().into_iter().rev() {
                        stack.push((child, indent + 2));
                    }
                }
                SyntaxElement::Token(t) => {
                    let (s, e) = t.text_range();
                    let _ = writeln!(out, "{:indent$}{:?}@{s}..{e} {:?}", "", t.kind(), t.text());
                }
            }
        }
        out
    }
}

/// Checkpoint index into [`GreenNodeBuilder`] for retro-active wrapping (e.g. binary/juxtaposition).
#[derive(Debug, Copy, Clone)]
pub struct Checkpoint(usize);

/// Rowan-style builder for constructing lossless [`GreenNode`] trees.
#[derive(Debug, Default)]
pub struct GreenNodeBuilder {
    parents: Vec<(SyntaxKind, usize)>,
    children: Vec<GreenElement>,
}

impl GreenNodeBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint(self.children.len())
    }

    pub fn start_node(&mut self, kind: SyntaxKind) {
        self.parents.push((kind, self.children.len()));
    }

    pub fn start_node_at(&mut self, checkpoint: Checkpoint, kind: SyntaxKind) {
        self.parents.push((kind, checkpoint.0));
    }

    pub fn token(&mut self, kind: TokenKind, text: impl Into<SmolStr>, form: TokenForm) {
        self.children
            .push(GreenElement::Token(GreenToken::new(kind, text, form)));
    }

    pub fn finish_node(&mut self) {
        let (kind, first_child) = self
            .parents
            .pop()
            .expect("GreenNodeBuilder::finish_node called without matching start_node");
        let node_children: Vec<GreenElement> = self.children.drain(first_child..).collect();
        let node = GreenNode::new(kind, node_children);
        self.children.push(GreenElement::Node(node));
    }

    pub fn finish(mut self) -> Arc<GreenNode> {
        assert!(self.parents.is_empty(), "unclosed GreenNodeBuilder nodes");
        assert_eq!(
            self.children.len(),
            1,
            "GreenNodeBuilder must have a single root node"
        );
        match self.children.pop().unwrap() {
            GreenElement::Node(n) => n,
            GreenElement::Token(_) => panic!("root element must be a node"),
        }
    }
}
