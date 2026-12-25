//! Lexical token kinds and canonical vs. ASCII-fallback tracking.

use serde::{Deserialize, Serialize};

/// Whether a lexical token was written in canonical Unicode or an ASCII fallback.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum TokenForm {
    #[default]
    Canonical,
    AsciiFallback,
}

/// Token classification for the lossless Weyl lexer.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TokenKind {
    // --- Trivia (losslessly retained in CST) ---
    Whitespace,
    Newline,
    Comment,

    // --- Statement-leading keywords ---
    KwModel,
    KwUnits,
    KwGiven,
    KwDefine,
    KwClaim,
    KwCheck,
    KwRequire,
    KwExpand,
    KwSolve,
    KwEstimate,
    KwCompare,
    KwTheorem,
    KwTheory,
    KwRule,
    KwTransform,
    KwDerive,
    KwRealize,

    // --- Derivation phrase auxiliaries ---
    KwFor,
    KwIn,
    KwOn,
    KwWith,
    KwAround,
    KwTo,
    KwBy,
    KwAt,
    KwOf,
    KwFrom,
    KwAnd,
    KwOr,
    KwOtherwise,
    KwWhere,
    KwCondenses,
    KwConserves,
    KwUnder,
    KwUsing,
    KwThrough,
    KwWithin,

    // --- Physical operators & delimiters ---
    /// `≔` or `:=`
    ColonEq,
    /// `Σ` or `\sum`
    Sum,
    /// `∏` or `\prod`
    Prod,
    /// `†` or `\dagger`
    Dagger,
    /// `⊗` or `\otimes`
    Tensor,
    /// `⊕` or `\oplus`
    DirectSum,
    /// `⊠` or `\boxtimes`
    BoxTimes,
    /// `▷` or `\triangleright`
    Act,
    /// `⟨`
    LAngle,
    /// `⟩`
    RAngle,
    /// `[`
    LBracket,
    /// `]`
    RBracket,
    /// `]₊` or `]_+`
    RBracketPlus,
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `{`
    LBrace,
    /// `}`
    RBrace,
    /// `|`
    Pipe,
    /// `‖`
    DoublePipe,
    /// `:`
    Colon,
    /// `,`
    Comma,
    /// `;`, separating the layers of an LU circuit or diagrammatic sequential composition.
    Semicolon,
    /// `⨟`, Unicode diagrammatic sequential composition sugar for `;`.
    DiagComp,
    /// `⇝` or `~>` or `\leadsto`, directed rewrite rule arrow.
    RewriteArrow,
    /// `↭` or `<~>`, bidirectional rewrite rule arrow.
    BiRewriteArrow,
    /// `⇒` or `=>` or `\Rightarrow`, lambda/realization mapping arrow.
    FatArrow,
    /// `@`, grade/annotation introducer (`@ exact`, `@ assumed "..."`).
    AtSign,
    /// `.`
    Dot,
    /// `=`
    Eq,
    /// `≈` or `~=`
    Approx,
    /// `~`, equality of cohomology classes.
    Cohomologous,
    /// `≁`, LU inequivalence of phases.
    NotSimilar,
    /// `×`, a direct product of groups.
    Cross,
    /// `+`
    Plus,
    /// `−` (Unicode minus) or `-` (ASCII minus)
    Minus,
    /// `*`
    Star,
    /// `·` or `\cdot`
    Cdot,
    /// `/`
    Slash,
    /// `<`
    Lt,
    /// `>`
    Gt,
    /// `≤` or `<=`
    Le,
    /// `≥` or `>=`
    Ge,
    /// `∈` or `\in`
    ElemOf,
    /// `∉` or `\notin`
    NotElemOf,
    /// `∋` or `\ni`
    Contains,
    /// `↔` or `<->` or `\leftrightarrow`
    BiArrow,
    /// `→` or `->` or `\to`
    Arrow,
    /// `↦` or `|->` or `\mapsto`
    Mapsto,

    // --- Script introducers & Unicode script runs ---
    /// `^`
    Caret,
    /// `_`
    Underscore,
    /// Unicode superscript run (e.g. `ˣ`, `ᶻ`, `¹⁵`, `²`)
    Superscript,
    /// Unicode subscript run (e.g. `₀`, `₁`, `₂`)
    Subscript,

    // --- Atoms ---
    Ident,
    Number,
    StringLit,
    Unknown,
}

impl TokenKind {
    /// True if this token is whitespace, newline, or a comment.
    pub const fn is_trivia(self) -> bool {
        matches!(self, Self::Whitespace | Self::Newline | Self::Comment)
    }

    /// True if this token is one of the statement-leading verbs.
    pub const fn is_stmt_keyword(self) -> bool {
        matches!(
            self,
            Self::KwModel
                | Self::KwUnits
                | Self::KwGiven
                | Self::KwDefine
                | Self::KwClaim
                | Self::KwCheck
                | Self::KwRequire
                | Self::KwExpand
                | Self::KwSolve
                | Self::KwEstimate
                | Self::KwCompare
                | Self::KwTheorem
                | Self::KwTheory
                | Self::KwRule
                | Self::KwTransform
                | Self::KwDerive
                | Self::KwRealize
        )
    }

    /// True if this token is an auxiliary phrase keyword (which can also appear
    /// inside descriptive prose such as `model ...` or `given ... : ...`).
    pub const fn is_aux_keyword(self) -> bool {
        matches!(
            self,
            Self::KwFor
                | Self::KwIn
                | Self::KwOn
                | Self::KwWith
                | Self::KwAround
                | Self::KwTo
                | Self::KwBy
                | Self::KwAt
                | Self::KwOf
                | Self::KwFrom
                | Self::KwAnd
                | Self::KwOr
                | Self::KwOtherwise
                | Self::KwWhere
                | Self::KwCondenses
                | Self::KwConserves
                | Self::KwUnder
                | Self::KwUsing
                | Self::KwThrough
                | Self::KwWithin
        )
    }

    /// Return the canonical Unicode spelling for operator tokens that have ASCII fallbacks.
    pub const fn canonical_symbol(self) -> Option<&'static str> {
        match self {
            Self::ColonEq => Some("≔"),
            Self::Sum => Some("Σ"),
            Self::Prod => Some("∏"),
            Self::Dagger => Some("†"),
            Self::Tensor => Some("⊗"),
            Self::DirectSum => Some("⊕"),
            Self::BoxTimes => Some("⊠"),
            Self::Act => Some("▷"),
            Self::RBracketPlus => Some("]₊"),
            Self::Approx => Some("≈"),
            Self::Cohomologous => Some("~"),
            Self::NotSimilar => Some("≁"),
            Self::Semicolon => Some(";"),
            Self::DiagComp => Some("⨟"),
            Self::RewriteArrow => Some("⇝"),
            Self::BiRewriteArrow => Some("↭"),
            Self::FatArrow => Some("⇒"),
            Self::Cross => Some("×"),
            Self::Cdot => Some("·"),
            Self::Le => Some("≤"),
            Self::Ge => Some("≥"),
            Self::ElemOf => Some("∈"),
            Self::NotElemOf => Some("∉"),
            Self::Contains => Some("∋"),
            Self::BiArrow => Some("↔"),
            Self::Arrow => Some("→"),
            Self::Mapsto => Some("↦"),
            _ => None,
        }
    }

    /// Return the unambiguous ASCII spelling for operator tokens (bidirectional inverse of `canonical_symbol`).
    pub const fn ascii_symbol(self) -> Option<&'static str> {
        match self {
            Self::ColonEq => Some(":="),
            Self::Sum => Some("\\sum"),
            Self::Prod => Some("\\prod"),
            Self::Dagger => Some("\\dagger"),
            Self::Tensor => Some("\\otimes"),
            Self::DirectSum => Some("\\oplus"),
            Self::BoxTimes => Some("\\boxtimes"),
            Self::Act => Some("\\triangleright"),
            Self::RBracketPlus => Some("]_+"),
            Self::Approx => Some("~="),
            Self::Semicolon | Self::DiagComp => Some(";"),
            Self::RewriteArrow => Some("~>"),
            Self::BiRewriteArrow => Some("<~>"),
            Self::FatArrow => Some("=>"),
            Self::Minus => Some("-"),
            Self::Cdot => Some("\\cdot"),
            Self::Le => Some("<="),
            Self::Ge => Some(">="),
            Self::ElemOf => Some("\\in"),
            Self::NotElemOf => Some("\\notin"),
            Self::Contains => Some("\\ni"),
            Self::BiArrow => Some("<->"),
            Self::Arrow => Some("->"),
            Self::Mapsto => Some("|->"),
            _ => None,
        }
    }

    /// Classify an identifier string as a keyword or regular [`TokenKind::Ident`].
    pub fn from_keyword(text: &str) -> Self {
        match text {
            "model" => Self::KwModel,
            "units" => Self::KwUnits,
            "given" => Self::KwGiven,
            "define" => Self::KwDefine,
            "claim" => Self::KwClaim,
            "check" => Self::KwCheck,
            "require" => Self::KwRequire,
            "expand" => Self::KwExpand,
            "solve" => Self::KwSolve,
            "estimate" => Self::KwEstimate,
            "compare" => Self::KwCompare,
            "theorem" => Self::KwTheorem,
            "theory" => Self::KwTheory,
            "rule" => Self::KwRule,
            "transform" => Self::KwTransform,
            "derive" => Self::KwDerive,
            "realize" => Self::KwRealize,
            "for" => Self::KwFor,
            "in" => Self::KwIn,
            "on" => Self::KwOn,
            "with" => Self::KwWith,
            "around" => Self::KwAround,
            "to" => Self::KwTo,
            "by" => Self::KwBy,
            "at" => Self::KwAt,
            "of" => Self::KwOf,
            "from" => Self::KwFrom,
            "and" => Self::KwAnd,
            "or" => Self::KwOr,
            "otherwise" => Self::KwOtherwise,
            "where" => Self::KwWhere,
            "condenses" => Self::KwCondenses,
            "conserves" => Self::KwConserves,
            "under" => Self::KwUnder,
            "using" => Self::KwUsing,
            "through" => Self::KwThrough,
            "within" => Self::KwWithin,
            _ => Self::Ident,
        }
    }
}

/// Convert a Unicode superscript character to its plain ASCII equivalent.
pub fn superscript_char_to_ascii(c: char) -> Option<char> {
    match c {
        '⁰' => Some('0'),
        '¹' => Some('1'),
        '²' => Some('2'),
        '³' => Some('3'),
        '⁴' => Some('4'),
        '⁵' => Some('5'),
        '⁶' => Some('6'),
        '⁷' => Some('7'),
        '⁸' => Some('8'),
        '⁹' => Some('9'),
        '⁺' => Some('+'),
        '⁻' => Some('-'),
        'ᵃ' => Some('a'),
        'ᵇ' => Some('b'),
        'ᶜ' => Some('c'),
        'ᵈ' => Some('d'),
        'ᵉ' => Some('e'),
        'ᶠ' => Some('f'),
        'ᵍ' => Some('g'),
        'ʰ' => Some('h'),
        'ⁱ' => Some('i'),
        'ʲ' => Some('j'),
        'ᵏ' => Some('k'),
        'ˡ' => Some('l'),
        'ᵐ' => Some('m'),
        'ⁿ' => Some('n'),
        'ᵒ' => Some('o'),
        'ᵖ' => Some('p'),
        'ʳ' => Some('r'),
        'ˢ' => Some('s'),
        'ᵗ' => Some('t'),
        'ᵘ' => Some('u'),
        'ᵛ' => Some('v'),
        'ʷ' => Some('w'),
        'ˣ' => Some('x'),
        'ʸ' => Some('y'),
        'ᶻ' => Some('z'),
        _ => None,
    }
}

/// Convert a Unicode subscript character to its plain ASCII equivalent.
pub fn subscript_char_to_ascii(c: char) -> Option<char> {
    match c {
        '₀' => Some('0'),
        '₁' => Some('1'),
        '₂' => Some('2'),
        '₃' => Some('3'),
        '₄' => Some('4'),
        '₅' => Some('5'),
        '₆' => Some('6'),
        '₇' => Some('7'),
        '₈' => Some('8'),
        '₉' => Some('9'),
        '₊' => Some('+'),
        '₋' => Some('-'),
        'ₐ' => Some('a'),
        'ₑ' => Some('e'),
        'ₕ' => Some('h'),
        'ᵢ' => Some('i'),
        'ⱼ' => Some('j'),
        'ₖ' => Some('k'),
        'ₗ' => Some('l'),
        'ₘ' => Some('m'),
        'ₙ' => Some('n'),
        'ₒ' => Some('o'),
        'ₚ' => Some('p'),
        'ᵣ' => Some('r'),
        'ₛ' => Some('s'),
        'ₜ' => Some('t'),
        'ᵤ' => Some('u'),
        'ᵥ' => Some('v'),
        'ₓ' => Some('x'),
        _ => None,
    }
}

/// Decode a Unicode superscript string (e.g., `"¹⁵"` -> `"15"`, `"ˣ"` -> `"x"`).
pub fn decode_superscript(s: &str) -> String {
    s.chars()
        .map(|c| superscript_char_to_ascii(c).unwrap_or(c))
        .collect()
}

/// Decode a Unicode subscript string (e.g., `"₀"` -> `"0"`).
pub fn decode_subscript(s: &str) -> String {
    s.chars()
        .map(|c| subscript_char_to_ascii(c).unwrap_or(c))
        .collect()
}
