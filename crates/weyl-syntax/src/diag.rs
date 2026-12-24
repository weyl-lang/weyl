//! Structured diagnostics with error codes,
//! multi-line terminal renderer, and JSON export for the LLM sandbox.

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::span::{SourceMap, Span};

/// Diagnostic severity level.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Error,
    Warning,
    Note,
}

impl fmt::Display for Severity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Error => write!(f, "error"),
            Self::Warning => write!(f, "warning"),
            Self::Note => write!(f, "note"),
        }
    }
}

/// Canonical diagnostic codes.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DiagCode {
    // Lexer & Parser (E0001–E0009)
    E0001,
    E0002,
    E0003,
    // Kind checking (E0101)
    E0101,
    // Index inference & Einstein convention (E0201–E0210)
    E0201,
    E0210,
    // Physical operator, symmetry, boundary, error lattice & topology rules (E0301–E0376)
    E0301,
    E0302,
    E0303,
    E0305,
    E0306,
    E0311,
    E0320,
    E0330,
    E0331,
    E0340,
    E0341,
    E0342,
    E0343,
    E0350,
    E0360,
    E0370,
    E0371,
    E0372,
    E0373,
    E0374,
    E0375,
    W0376,
    // Expansion preconditions (E0412–E0413)
    E0412,
    E0413,
    // Dimensions, symmetries, polar/axial vectors & selection rules (E0510–E0530)
    E0510,
    E0520,
    E0521,
    E0530,
}

impl DiagCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::E0001 => "E0001",
            Self::E0002 => "E0002",
            Self::E0003 => "E0003",
            Self::E0101 => "E0101",
            Self::E0201 => "E0201",
            Self::E0210 => "E0210",
            Self::E0301 => "E0301",
            Self::E0302 => "E0302",
            Self::E0303 => "E0303",
            Self::E0305 => "E0305",
            Self::E0306 => "E0306",
            Self::E0311 => "E0311",
            Self::E0320 => "E0320",
            Self::E0330 => "E0330",
            Self::E0331 => "E0331",
            Self::E0340 => "E0340",
            Self::E0341 => "E0341",
            Self::E0342 => "E0342",
            Self::E0343 => "E0343",
            Self::E0350 => "E0350",
            Self::E0360 => "E0360",
            Self::E0370 => "E0370",
            Self::E0371 => "E0371",
            Self::E0372 => "E0372",
            Self::E0373 => "E0373",
            Self::E0374 => "E0374",
            Self::E0375 => "E0375",
            Self::W0376 => "W0376",
            Self::E0412 => "E0412",
            Self::E0413 => "E0413",
            Self::E0510 => "E0510",
            Self::E0520 => "E0520",
            Self::E0521 => "E0521",
            Self::E0530 => "E0530",
        }
    }

    pub const fn rule(self) -> &'static str {
        match self {
            Self::E0001 | Self::E0002 | Self::E0003 => "Syntax",
            Self::E0101 => "Kind-Check",
            Self::E0201 | Self::E0210 => "Index-Infer",
            Self::E0301 | Self::E0302 | Self::E0303 | Self::E0305 | Self::E0306 => "T-Ham",
            Self::E0311 => "T-Bdy",
            Self::E0320 => "Conserves",
            Self::E0330 | Self::E0331 => "Err-Lattice",
            Self::E0340 => "T-Braid",
            Self::E0341 => "ClaimEq",
            Self::E0342 | Self::E0343 => "Claim",
            Self::E0350 => "Cocycle",
            Self::E0360 => "Lagrangian",
            Self::E0370 | Self::E0371 | Self::E0372 | Self::E0373 => "NonAbelian-Topo",
            Self::E0374 | Self::E0375 | Self::W0376 => "T-Solve",
            Self::E0412 | Self::E0413 => "T-Pcut",
            Self::E0510 => "T-Dim",
            Self::E0520 | Self::E0521 => "T-Sym",
            Self::E0530 => "T-Select",
        }
    }
}

impl fmt::Display for DiagCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Source span annotation attached to a [`Diagnostic`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagLabel {
    pub span: Span,
    pub message: String,
    pub primary: bool,
}

/// A single step in the type checker's reasoning chain (for terminal & JSON output).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReasoningStep {
    pub rule: String,
    pub span: Option<Span>,
    pub detail: String,
}

pub type ClaimDecision = Result<(), ClaimFailure>;

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimCause {
    ExchangePhase,
    NormalForm,
    SiteOrder,
    SymmetryCoverage,
    ResourceLimit,
    InvalidAction,
    MissingInput,
    Unsupported,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimFailure {
    Refuted(DiagCode),
    Undecided(ClaimCause),
}

impl ClaimFailure {
    fn classification(self) -> (DiagCode, &'static str) {
        match self {
            Self::Refuted(code) => (code, "refuted"),
            Self::Undecided(ClaimCause::Unsupported) => (DiagCode::E0343, "unsupported"),
            Self::Undecided(ClaimCause::InvalidAction) => (DiagCode::E0342, "prerequisite"),
            Self::Undecided(ClaimCause::ResourceLimit) => (DiagCode::E0342, "resource_limit"),
            Self::Undecided(ClaimCause::MissingInput) => (DiagCode::E0342, "missing_input"),
            Self::Undecided(ClaimCause::SymmetryCoverage) => (DiagCode::E0342, "symmetry_coverage"),
            Self::Undecided(
                ClaimCause::NormalForm | ClaimCause::ExchangePhase | ClaimCause::SiteOrder,
            ) => (DiagCode::E0342, "undecided"),
        }
    }

    pub fn diagnostic(self, message: impl Into<String>) -> Diagnostic {
        let mut diagnostic = Diagnostic::error(self.classification().0, message);
        diagnostic.claim = Some(self);
        diagnostic
    }

    pub fn obligation_kind(self) -> &'static str {
        self.classification().1
    }
}

/// Structured compiler diagnostic.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub severity: Severity,
    pub code: DiagCode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub claim: Option<ClaimFailure>,
    pub message: String,
    pub labels: Vec<DiagLabel>,
    pub reasoning: Vec<ReasoningStep>,
    pub notes: Vec<String>,
    pub help: Option<Box<str>>,
}

impl Diagnostic {
    pub fn error(code: DiagCode, message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Error,
            code,
            claim: None,
            message: message.into(),
            labels: Vec::new(),
            reasoning: Vec::new(),
            notes: Vec::new(),
            help: None,
        }
    }

    pub fn warning(code: DiagCode, message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Warning,
            code,
            claim: None,
            message: message.into(),
            labels: Vec::new(),
            reasoning: Vec::new(),
            notes: Vec::new(),
            help: None,
        }
    }

    pub fn with_primary_label(mut self, span: Span, message: impl Into<String>) -> Self {
        self.labels.push(DiagLabel {
            span,
            message: message.into(),
            primary: true,
        });
        self
    }

    pub fn with_secondary_label(mut self, span: Span, message: impl Into<String>) -> Self {
        self.labels.push(DiagLabel {
            span,
            message: message.into(),
            primary: false,
        });
        self
    }

    pub fn with_reasoning(
        mut self,
        rule: impl Into<String>,
        span: Option<Span>,
        detail: impl Into<String>,
    ) -> Self {
        self.reasoning.push(ReasoningStep {
            rule: rule.into(),
            span,
            detail: detail.into(),
        });
        self
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }

    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into().into_boxed_str());
        self
    }

    pub fn is_error(&self) -> bool {
        self.severity == Severity::Error
    }

    /// Render a rustc-style multi-line diagnostic with source highlights.
    pub fn render(&self, sources: &SourceMap) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "{}[{}]: {}\n",
            self.severity, self.code, self.message
        ));

        for label in &self.labels {
            if label.span.is_dummy() {
                continue;
            }
            let Some(file) = sources.get(label.span.file) else {
                continue;
            };
            let start_lc = file.line_col(label.span.start);
            let end_lc = file.line_col(label.span.end);
            let gutter_width = end_lc.line.to_string().len().max(2);

            if label.primary {
                out.push_str(&format!(
                    "{:>width$}--> {}:{}:{}\n",
                    "",
                    file.name,
                    start_lc.line,
                    start_lc.col,
                    width = gutter_width
                ));
            } else {
                out.push_str(&format!(
                    "{:>width$}::: {}:{}:{}\n",
                    "",
                    file.name,
                    start_lc.line,
                    start_lc.col,
                    width = gutter_width
                ));
            }
            out.push_str(&format!("{:>width$} |\n", "", width = gutter_width));

            let marker = if label.primary { '^' } else { '-' };
            for line_no in start_lc.line..=end_lc.line {
                let text = file.line_text(line_no);
                out.push_str(&format!(
                    "{:>width$} | {}\n",
                    line_no,
                    text,
                    width = gutter_width
                ));

                let line_chars = text.chars().count();
                let col_start = if line_no == start_lc.line {
                    start_lc.col.saturating_sub(1) as usize
                } else {
                    0
                };
                let col_end = if line_no == end_lc.line {
                    end_lc.col.saturating_sub(1) as usize
                } else {
                    line_chars
                };
                let underline_len = col_end.saturating_sub(col_start).max(1);
                let pad: String = " ".repeat(col_start);
                let carets: String = std::iter::repeat_n(marker, underline_len).collect();
                if line_no == end_lc.line && !label.message.is_empty() {
                    out.push_str(&format!(
                        "{:>width$} | {}{} {}\n",
                        "",
                        pad,
                        carets,
                        label.message,
                        width = gutter_width
                    ));
                } else {
                    out.push_str(&format!(
                        "{:>width$} | {}{}\n",
                        "",
                        pad,
                        carets,
                        width = gutter_width
                    ));
                }
            }
        }

        for step in &self.reasoning {
            out.push_str(&format!("   | [{}] {}\n", step.rule, step.detail));
        }
        for note in &self.notes {
            out.push_str(&format!("   = note: {note}\n"));
        }
        if let Some(help) = &self.help {
            out.push_str(&format!("   = help: {help}\n"));
        }
        out
    }

    /// Serialize diagnostic (including resolved line/column locations and reasoning chain) to JSON.
    pub fn to_json(&self, sources: &SourceMap) -> serde_json::Value {
        let labels: Vec<serde_json::Value> = self
            .labels
            .iter()
            .map(|l| {
                let location = sources.get(l.span.file).map(|f| {
                    let s = f.line_col(l.span.start);
                    let e = f.line_col(l.span.end);
                    json!({
                        "file": f.name,
                        "start": { "line": s.line, "col": s.col, "byte": l.span.start },
                        "end": { "line": e.line, "col": e.col, "byte": l.span.end },
                    })
                });
                json!({
                    "primary": l.primary,
                    "message": l.message,
                    "location": location,
                })
            })
            .collect();

        let reasoning: Vec<serde_json::Value> = self
            .reasoning
            .iter()
            .map(|r| {
                json!({
                    "rule": r.rule,
                    "detail": r.detail,
                })
            })
            .collect();

        json!({
            "severity": self.severity,
            "code": self.code.as_str(),
            "rule": self.code.rule(),
            "claim": self.claim,
            "message": self.message,
            "labels": labels,
            "reasoning": reasoning,
            "notes": self.notes,
            "help": self.help,
        })
    }

    pub fn to_json_string(&self, sources: &SourceMap) -> String {
        serde_json::to_string_pretty(&self.to_json(sources)).unwrap_or_else(|_| "{}".to_string())
    }
}
