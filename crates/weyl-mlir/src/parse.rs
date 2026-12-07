//! Parser for the generic textual form printed by [`Module::print`](crate::ir::Module::print).
//!
//! Together with the printer this gives a round trip that needs no MLIR installation:
//! `parse(print(m)) == m`. Values are renumbered in order of definition, which is the
//! order the [`Builder`](crate::ir::Builder) numbers them in.

use std::collections::{BTreeMap, HashMap};

use thiserror::Error;

use crate::ir::{Attr, Module, Op, Region, Type, ValueDef, ValueId};

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("MLIR parse error at line {line}, column {col}: {msg}")]
pub struct ParseError {
    pub line: usize,
    pub col: usize,
    pub msg: String,
}

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
    /// Value names in scope, innermost region last.
    scopes: Vec<HashMap<String, ValueId>>,
    types: HashMap<ValueId, Type>,
    next: u32,
}

type PResult<T> = Result<T, ParseError>;

impl<'a> Parser<'a> {
    fn err<T>(&self, msg: impl Into<String>) -> PResult<T> {
        let consumed = &self.src[..self.pos.min(self.src.len())];
        let line = consumed.iter().filter(|&&b| b == b'\n').count() + 1;
        let col = consumed.iter().rev().take_while(|&&b| b != b'\n').count() + 1;
        Err(ParseError {
            line,
            col,
            msg: msg.into(),
        })
    }

    fn skip_ws(&mut self) {
        loop {
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
            if self.src[self.pos..].starts_with(b"//") {
                while self.pos < self.src.len() && self.src[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else {
                return;
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn eat(&mut self, token: &str) -> bool {
        self.skip_ws();
        if self.src[self.pos..].starts_with(token.as_bytes()) {
            self.pos += token.len();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, token: &str) -> PResult<()> {
        if self.eat(token) {
            Ok(())
        } else {
            self.err(format!("expected `{token}`"))
        }
    }

    /// A run of identifier characters (letters, digits, `_`, `.`, `$`).
    fn ident(&mut self) -> PResult<String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.src.len()
            && (self.src[self.pos].is_ascii_alphanumeric() || b"_.$".contains(&self.src[self.pos]))
        {
            self.pos += 1;
        }
        if start == self.pos {
            return self.err("expected an identifier");
        }
        Ok(String::from_utf8_lossy(&self.src[start..self.pos]).into_owned())
    }

    fn string(&mut self) -> PResult<String> {
        self.expect("\"")?;
        let mut bytes = Vec::new();
        loop {
            let Some(&b) = self.src.get(self.pos) else {
                return self.err("unterminated string");
            };
            self.pos += 1;
            match b {
                b'"' => break,
                b'\\' => {
                    let hex = self.src.get(self.pos..self.pos + 2).unwrap_or(&[]);
                    let value = std::str::from_utf8(hex)
                        .ok()
                        .and_then(|h| u8::from_str_radix(h, 16).ok());
                    match value {
                        Some(v) => {
                            bytes.push(v);
                            self.pos += 2;
                        }
                        None => return self.err("bad escape in string"),
                    }
                }
                b => bytes.push(b),
            }
        }
        match String::from_utf8(bytes) {
            Ok(s) => Ok(s),
            Err(_) => self.err("string is not UTF-8"),
        }
    }

    fn decimal(&mut self) -> PResult<u64> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        match std::str::from_utf8(&self.src[start..self.pos])
            .ok()
            .and_then(|s| s.parse().ok())
        {
            Some(v) => Ok(v),
            None => self.err("expected a decimal number"),
        }
    }

    /// A signed decimal or `0x` hexadecimal integer.
    fn integer(&mut self) -> PResult<i128> {
        self.skip_ws();
        let negative = self.eat("-");
        let (mag, err_msg) = if self.src[self.pos..].starts_with(b"0x") {
            self.pos += 2;
            let start = self.pos;
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_hexdigit() {
                self.pos += 1;
            }
            let text = std::str::from_utf8(&self.src[start..self.pos]).unwrap_or("");
            (
                u128::from_str_radix(text, 16).ok(),
                "bad hexadecimal literal",
            )
        } else {
            let start = self.pos;
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            let text = std::str::from_utf8(&self.src[start..self.pos]).unwrap_or("");
            (text.parse::<u128>().ok(), "expected an integer")
        };
        let Some(mag) = mag else {
            return self.err(err_msg);
        };
        let max_pos = i128::MAX as u128;
        if negative {
            if mag == max_pos + 1 {
                Ok(i128::MIN)
            } else if mag <= max_pos {
                Ok(-(mag as i128))
            } else {
                self.err(err_msg)
            }
        } else if mag <= max_pos {
            Ok(mag as i128)
        } else {
            self.err(err_msg)
        }
    }

    fn ty(&mut self) -> PResult<Type> {
        self.skip_ws();
        if self.eat("memref<") {
            let len = if self.eat("?") {
                None
            } else {
                Some(self.decimal()?)
            };
            self.expect("x")?;
            let elem = self.ty()?;
            self.expect(">")?;
            return Ok(Type::MemRef {
                elem: Box::new(elem),
                len,
            });
        }
        let save = self.pos;
        let name = self.ident()?;
        match name.as_str() {
            "f64" => Ok(Type::F64),
            "index" => Ok(Type::Index),
            n if n.starts_with('i') && n[1..].parse::<u32>().is_ok_and(|b| b > 0) => {
                Ok(Type::Int(n[1..].parse().expect("checked above")))
            }
            _ => {
                self.pos = save;
                self.err(format!("unknown type `{name}`"))
            }
        }
    }

    fn type_list(&mut self) -> PResult<Vec<Type>> {
        self.expect("(")?;
        let mut out = Vec::new();
        if !self.eat(")") {
            loop {
                out.push(self.ty()?);
                if self.eat(")") {
                    break;
                }
                self.expect(",")?;
            }
        }
        Ok(out)
    }

    fn func_type(&mut self) -> PResult<(Vec<Type>, Vec<Type>)> {
        let inputs = self.type_list()?;
        self.expect("->")?;
        let results = if self.peek() == Some(b'(') {
            self.type_list()?
        } else {
            vec![self.ty()?]
        };
        Ok((inputs, results))
    }

    fn attr(&mut self) -> PResult<Attr> {
        match self.peek() {
            Some(b'"') => Ok(Attr::Str(self.string()?)),
            Some(b'@') => {
                self.pos += 1;
                if self.src.get(self.pos) == Some(&b'"') {
                    Ok(Attr::SymRef(self.string()?))
                } else {
                    Ok(Attr::SymRef(self.ident()?))
                }
            }
            Some(b'(') => {
                let (inputs, results) = self.func_type()?;
                Ok(Attr::FuncType { inputs, results })
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let value = self.integer()?;
                self.expect(":")?;
                match self.ty()? {
                    Type::F64 => match u64::try_from(value) {
                        Ok(bits) => Ok(Attr::Float(bits)),
                        Err(_) => self.err("float attributes are written as 64-bit patterns"),
                    },
                    ty if ty.is_int_like() => Ok(Attr::Int { value, ty }),
                    ty => self.err(format!("integer attribute of type `{ty}`")),
                }
            }
            _ if self.eat("dense<[") => {
                let mut values = Vec::new();
                if !self.eat("]") {
                    loop {
                        values.push(self.integer()?);
                        if self.eat("]") {
                            break;
                        }
                        self.expect(",")?;
                    }
                }
                self.expect(">")?;
                self.expect(":")?;
                self.expect("tensor<")?;
                let len = self.decimal()?;
                self.expect("x")?;
                let elem = self.ty()?;
                self.expect(">")?;
                if len != values.len() as u64 {
                    return self.err("dense attribute length differs from its tensor type");
                }
                if elem == Type::F64 {
                    let bits: Option<Vec<u64>> =
                        values.iter().map(|&v| u64::try_from(v).ok()).collect();
                    match bits {
                        Some(bits) => Ok(Attr::DenseFloat(bits)),
                        None => self.err("float elements are written as 64-bit patterns"),
                    }
                } else {
                    let ints: Option<Vec<i64>> =
                        values.iter().map(|&v| i64::try_from(v).ok()).collect();
                    match ints {
                        Some(values) => Ok(Attr::DenseInt { values, elem }),
                        None => self.err("dense integer element out of range"),
                    }
                }
            }
            _ if self.eat("array<i32") => {
                let mut values = Vec::new();
                if self.eat(":") {
                    loop {
                        match i32::try_from(self.integer()?) {
                            Ok(v) => values.push(v),
                            Err(_) => return self.err("array element out of range"),
                        }
                        if !self.eat(",") {
                            break;
                        }
                    }
                }
                self.expect(">")?;
                Ok(Attr::ArrayI32(values))
            }
            _ => Ok(Attr::Type(self.ty()?)),
        }
    }

    fn define(&mut self, name: String, ty: Type) -> PResult<ValueDef> {
        if self.scopes.iter().any(|s| s.contains_key(&name)) {
            return self.err(format!("value `%{name}` is defined twice"));
        }
        let id = ValueId(self.next);
        self.next += 1;
        self.scopes
            .last_mut()
            .expect("a scope is open while parsing operations")
            .insert(name, id);
        self.types.insert(id, ty.clone());
        Ok(ValueDef { id, ty })
    }

    fn lookup(&self, name: &str) -> PResult<ValueId> {
        for scope in self.scopes.iter().rev() {
            if let Some(&id) = scope.get(name) {
                return Ok(id);
            }
        }
        self.err(format!("use of undefined value `%{name}`"))
    }

    fn value_name(&mut self) -> PResult<String> {
        self.expect("%")?;
        self.ident()
    }

    fn region(&mut self) -> PResult<Region> {
        self.expect("{")?;
        self.scopes.push(HashMap::new());
        let mut region = Region::default();
        if self.eat("^") {
            self.ident()?;
            self.expect("(")?;
            loop {
                let name = self.value_name()?;
                self.expect(":")?;
                let ty = self.ty()?;
                region.args.push(self.define(name, ty)?);
                if self.eat(")") {
                    break;
                }
                self.expect(",")?;
            }
            self.expect(":")?;
        }
        while self.peek() != Some(b'}') {
            if self.peek().is_none() {
                return self.err("unterminated region");
            }
            if self.peek() == Some(b'^') {
                return self.err("regions with more than one block are not supported");
            }
            region.ops.push(self.op()?);
        }
        self.expect("}")?;
        self.scopes.pop();
        Ok(region)
    }

    fn op(&mut self) -> PResult<Op> {
        let mut result_names = Vec::new();
        if self.peek() == Some(b'%') {
            loop {
                result_names.push(self.value_name()?);
                if !self.eat(",") {
                    break;
                }
            }
            self.expect("=")?;
        }
        let mut op = Op::new(&self.string()?);
        self.expect("(")?;
        if !self.eat(")") {
            loop {
                let name = self.value_name()?;
                op.operands.push(self.lookup(&name)?);
                if self.eat(")") {
                    break;
                }
                self.expect(",")?;
            }
        }
        // Results are numbered before the values inside the regions, as the builder does;
        // they come into scope only after the operation.
        let first_result = self.next;
        self.next += result_names.len() as u32;
        if self.eat("(") {
            loop {
                op.regions.push(self.region()?);
                if self.eat(")") {
                    break;
                }
                self.expect(",")?;
            }
        }
        if self.eat("{") {
            let mut attrs = BTreeMap::new();
            if !self.eat("}") {
                loop {
                    let key = self.ident()?;
                    let value = if self.eat("=") {
                        self.attr()?
                    } else {
                        Attr::Unit
                    };
                    if attrs.insert(key.clone(), value).is_some() {
                        return self.err(format!("attribute `{key}` given twice"));
                    }
                    if self.eat("}") {
                        break;
                    }
                    self.expect(",")?;
                }
            }
            op.attrs = attrs;
        }
        self.expect(":")?;
        let (inputs, results) = self.func_type()?;
        if inputs.len() != op.operands.len() {
            return self.err(format!(
                "`{}` has {} operands but {} operand types",
                op.name,
                op.operands.len(),
                inputs.len()
            ));
        }
        for (v, written) in op.operands.iter().zip(&inputs) {
            if self.types.get(v) != Some(written) {
                return self.err(format!(
                    "`{}` uses {v} at type `{written}`, which is not the type it was defined with",
                    op.name
                ));
            }
        }
        if results.len() != result_names.len() {
            return self.err(format!(
                "`{}` names {} results but its type has {}",
                op.name,
                result_names.len(),
                results.len()
            ));
        }
        for (i, (name, ty)) in result_names.into_iter().zip(results).enumerate() {
            if self.scopes.iter().any(|s| s.contains_key(&name)) {
                return self.err(format!("value `%{name}` is defined twice"));
            }
            let id = ValueId(first_result + i as u32);
            self.scopes
                .last_mut()
                .expect("a scope is open while parsing operations")
                .insert(name, id);
            self.types.insert(id, ty.clone());
            op.results.push(ValueDef { id, ty });
        }
        Ok(op)
    }
}

/// Parse a module printed in MLIR's generic form.
pub fn parse_module(text: &str) -> Result<Module, ParseError> {
    let mut p = Parser {
        src: text.as_bytes(),
        pos: 0,
        scopes: vec![HashMap::new()],
        types: HashMap::new(),
        next: 0,
    };
    let top = p.op()?;
    if p.peek().is_some() {
        return p.err("trailing text after the module");
    }
    if top.name != "builtin.module"
        || !top.operands.is_empty()
        || !top.results.is_empty()
        || top.regions.len() != 1
        || !top.regions[0].args.is_empty()
    {
        return p.err("the top-level operation must be a `builtin.module` with one region");
    }
    let Some(region) = top.regions.into_iter().next() else {
        return p.err("module without a region");
    };
    Ok(Module { ops: region.ops })
}
