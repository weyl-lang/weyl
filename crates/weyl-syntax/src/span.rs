//! Source file mapping and byte-offset spans with O(log N) line/column lookup.

use std::ops::Range;

use serde::{Deserialize, Serialize};

/// Identifier for a source file stored in a [`SourceMap`].
#[derive(
    Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
pub struct FileId(pub u32);

/// Half-open byte range `[start, end)` inside a source file.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct Span {
    pub file: FileId,
    pub start: u32,
    pub end: u32,
}

impl Span {
    pub const fn new(file: FileId, start: u32, end: u32) -> Self {
        Self { file, start, end }
    }

    pub const fn dummy() -> Self {
        Self {
            file: FileId(u32::MAX),
            start: 0,
            end: 0,
        }
    }

    pub const fn is_dummy(self) -> bool {
        self.file.0 == u32::MAX
    }

    pub const fn len(self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }

    pub const fn range(self) -> Range<usize> {
        (self.start as usize)..(self.end as usize)
    }

    /// Merge two spans in the same file into their convex hull.
    pub fn merge(self, other: Self) -> Self {
        if self.is_dummy() {
            return other;
        }
        if other.is_dummy() {
            return self;
        }
        debug_assert_eq!(self.file, other.file);
        Self {
            file: self.file,
            start: self.start.min(other.start),
            end: self.end.max(other.end),
        }
    }
}

/// 1-based line and column (in Unicode scalar values) inside a source file.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LineCol {
    pub line: u32,
    pub col: u32,
}

/// A single registered source file with precomputed line-start byte offsets.
#[derive(Debug, Clone)]
pub struct SourceFile {
    pub id: FileId,
    pub name: String,
    pub text: String,
    line_starts: Vec<u32>,
}

impl SourceFile {
    pub fn new(id: FileId, name: impl Into<String>, text: impl Into<String>) -> Self {
        let text = text.into();
        let bytes = text.as_bytes();
        let mut line_starts = vec![0u32];
        for (idx, &b) in bytes.iter().enumerate() {
            if b == b'\n' || (b == b'\r' && bytes.get(idx + 1) != Some(&b'\n')) {
                line_starts.push((idx + 1) as u32);
            }
        }
        Self {
            id,
            name: name.into(),
            text,
            line_starts,
        }
    }

    /// Number of lines in the source file (at least 1).
    pub fn line_count(&self) -> usize {
        self.line_starts.len()
    }

    /// Resolve a byte offset to 1-based [`LineCol`] in O(log N) time.
    pub fn line_col(&self, offset: u32) -> LineCol {
        let clamped = (offset as usize).min(self.text.len());
        let line_idx = match self.line_starts.binary_search(&(clamped as u32)) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let line_start = self.line_starts[line_idx] as usize;
        let prefix = self.text.get(line_start..clamped).unwrap_or("");
        let col = prefix.chars().count() as u32 + 1;
        LineCol {
            line: line_idx as u32 + 1,
            col,
        }
    }

    /// Return the text of a 1-based line without its trailing newline.
    pub fn line_text(&self, line_1based: u32) -> &str {
        if line_1based == 0 {
            return "";
        }
        let idx = (line_1based - 1) as usize;
        let Some(&start) = self.line_starts.get(idx) else {
            return "";
        };
        let end = self
            .line_starts
            .get(idx + 1)
            .copied()
            .unwrap_or(self.text.len() as u32) as usize;
        let slice = &self.text[start as usize..end];
        slice.trim_end_matches(&['\r', '\n'][..])
    }

    /// Return the text slice for a span inside this file.
    pub fn slice(&self, span: Span) -> &str {
        let start = (span.start as usize).min(self.text.len());
        let end = (span.end as usize).min(self.text.len()).max(start);
        &self.text[start..end]
    }
}

/// Collection of source files indexed by [`FileId`].
#[derive(Debug, Default, Clone)]
pub struct SourceMap {
    files: Vec<SourceFile>,
}

impl SourceMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_file(&mut self, name: impl Into<String>, text: impl Into<String>) -> FileId {
        let id = FileId(self.files.len() as u32);
        self.files.push(SourceFile::new(id, name, text));
        id
    }

    pub fn get(&self, id: FileId) -> Option<&SourceFile> {
        self.files.get(id.0 as usize)
    }

    pub fn line_col(&self, span: Span) -> Option<(LineCol, LineCol)> {
        let file = self.get(span.file)?;
        Some((file.line_col(span.start), file.line_col(span.end)))
    }
}
