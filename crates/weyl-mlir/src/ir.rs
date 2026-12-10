//! The MLIR data model this backend emits, its textual printer and a builder.
//!
//! Only the *generic* operation syntax is printed:
//!
//! ```text
//! %3 = "arith.addf"(%1, %2) : (f64, f64) -> f64
//! ```
//!
//! which every MLIR tool parses without knowing a dialect's custom assembly. The model is
//! the subset of the `builtin`, `func`, `arith`, `math`, `memref` and `scf` dialects the
//! lowerings need: SSA values, operations with attributes, and single-block regions.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};

/// An MLIR type of the supported subset.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Type {
    F64,
    /// `iN`: `i1`, `i64` and `i128` are used.
    Int(u32),
    Index,
    /// A rank-1 `memref`, with a static length or `?`.
    MemRef {
        elem: Box<Type>,
        len: Option<u64>,
    },
}

impl Type {
    pub const I1: Self = Self::Int(1);
    pub const I64: Self = Self::Int(64);
    pub const I128: Self = Self::Int(128);

    /// `memref<?xT>`.
    pub fn dyn_memref(elem: Type) -> Self {
        Self::MemRef {
            elem: Box::new(elem),
            len: None,
        }
    }

    /// `memref<NxT>`.
    pub fn static_memref(elem: Type, len: u64) -> Self {
        Self::MemRef {
            elem: Box::new(elem),
            len: Some(len),
        }
    }

    pub fn is_int_like(&self) -> bool {
        matches!(self, Self::Int(_) | Self::Index)
    }

    /// The element type of a `memref`.
    pub fn elem(&self) -> Option<&Type> {
        match self {
            Self::MemRef { elem, .. } => Some(elem),
            _ => None,
        }
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F64 => write!(f, "f64"),
            Self::Int(bits) => write!(f, "i{bits}"),
            Self::Index => write!(f, "index"),
            Self::MemRef { elem, len: None } => write!(f, "memref<?x{elem}>"),
            Self::MemRef { elem, len: Some(n) } => write!(f, "memref<{n}x{elem}>"),
        }
    }
}

/// An SSA value.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u32);

impl fmt::Display for ValueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.0)
    }
}

/// The definition of an SSA value: an operation result or a block argument.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueDef {
    pub id: ValueId,
    pub ty: Type,
}

/// An attribute value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Attr {
    /// `42 : i64`.
    Int {
        value: i128,
        ty: Type,
    },
    /// An `f64` by its IEEE bit pattern, printed as `0x… : f64` so that it is exact.
    Float(u64),
    Str(String),
    /// `@symbol`.
    SymRef(String),
    Type(Type),
    /// `(inputs) -> (results)`.
    FuncType {
        inputs: Vec<Type>,
        results: Vec<Type>,
    },
    /// `dense<[…]> : tensor<NxiK>`.
    DenseInt {
        values: Vec<i64>,
        elem: Type,
    },
    /// `dense<[…]> : tensor<Nxf64>`, elements by bit pattern.
    DenseFloat(Vec<u64>),
    /// `array<i32: …>` (operand segment sizes).
    ArrayI32(Vec<i32>),
    /// A unit attribute: the key alone.
    Unit,
}

impl Attr {
    pub fn f64(v: f64) -> Self {
        Self::Float(v.to_bits())
    }

    pub fn int(value: i128, ty: Type) -> Self {
        Self::Int { value, ty }
    }

    pub fn str(s: impl Into<String>) -> Self {
        Self::Str(s.into())
    }
}

fn write_escaped(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\22"),
            '\\' => out.push_str("\\5C"),
            '\n' => out.push_str("\\0A"),
            c if c.is_ascii() && !c.is_ascii_control() => out.push(c),
            c => {
                let mut buf = [0u8; 4];
                for b in c.encode_utf8(&mut buf).bytes() {
                    let _ = write!(out, "\\{b:02X}");
                }
            }
        }
    }
    out.push('"');
}

fn write_types(out: &mut String, tys: &[Type]) {
    out.push('(');
    for (i, t) in tys.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{t}");
    }
    out.push(')');
}

impl Attr {
    fn print(&self, out: &mut String) {
        match self {
            Self::Int { value, ty } => {
                let _ = write!(out, "{value} : {ty}");
            }
            Self::Float(bits) => {
                let _ = write!(out, "0x{bits:016X} : f64");
            }
            Self::Str(s) => write_escaped(out, s),
            Self::SymRef(s) => {
                let is_bare = !s.is_empty()
                    && s.bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"_.$".contains(&b));
                if is_bare {
                    let _ = write!(out, "@{s}");
                } else {
                    out.push('@');
                    write_escaped(out, s);
                }
            }
            Self::Type(t) => {
                let _ = write!(out, "{t}");
            }
            Self::FuncType { inputs, results } => {
                write_types(out, inputs);
                out.push_str(" -> ");
                write_types(out, results);
            }
            Self::DenseInt { values, elem } => {
                out.push_str("dense<[");
                for (i, v) in values.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let _ = write!(out, "{v}");
                }
                let _ = write!(out, "]> : tensor<{}x{elem}>", values.len());
            }
            Self::DenseFloat(values) => {
                out.push_str("dense<[");
                for (i, v) in values.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let _ = write!(out, "0x{v:016X}");
                }
                let _ = write!(out, "]> : tensor<{}xf64>", values.len());
            }
            Self::ArrayI32(values) => {
                out.push_str("array<i32");
                for (i, v) in values.iter().enumerate() {
                    out.push_str(if i == 0 { ": " } else { ", " });
                    let _ = write!(out, "{v}");
                }
                out.push('>');
            }
            Self::Unit => {}
        }
    }
}

/// An operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Op {
    /// The full name, `dialect.op`.
    pub name: String,
    pub operands: Vec<ValueId>,
    pub results: Vec<ValueDef>,
    pub attrs: BTreeMap<String, Attr>,
    pub regions: Vec<Region>,
}

impl Op {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            operands: Vec::new(),
            results: Vec::new(),
            attrs: BTreeMap::new(),
            regions: Vec::new(),
        }
    }

    pub fn attr(&self, key: &str) -> Option<&Attr> {
        self.attrs.get(key)
    }

    pub fn str_attr(&self, key: &str) -> Option<&str> {
        match self.attrs.get(key) {
            Some(Attr::Str(s)) => Some(s),
            _ => None,
        }
    }

    /// Equal up to a one-to-one renaming of SSA values: the same operation built at a
    /// different point of a module (value numbers are module-wide) compares equal.
    pub fn same_up_to_values(&self, other: &Op) -> bool {
        #[derive(Default)]
        struct Renaming {
            there: BTreeMap<ValueId, ValueId>,
            back: BTreeMap<ValueId, ValueId>,
        }
        impl Renaming {
            fn pair(&mut self, a: ValueId, b: ValueId) -> bool {
                match (self.there.get(&a), self.back.get(&b)) {
                    (None, None) => {
                        self.there.insert(a, b);
                        self.back.insert(b, a);
                        true
                    }
                    (Some(&x), Some(&y)) => x == b && y == a,
                    _ => false,
                }
            }
            fn defs(&mut self, a: &[ValueDef], b: &[ValueDef]) -> bool {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(x, y)| x.ty == y.ty && self.pair(x.id, y.id))
            }
        }
        fn walk(a: &Op, b: &Op, r: &mut Renaming) -> bool {
            a.name == b.name
                && a.attrs == b.attrs
                && a.operands.len() == b.operands.len()
                && a.operands
                    .iter()
                    .zip(&b.operands)
                    .all(|(x, y)| r.pair(*x, *y))
                && r.defs(&a.results, &b.results)
                && a.regions.len() == b.regions.len()
                && a.regions.iter().zip(&b.regions).all(|(x, y)| {
                    r.defs(&x.args, &y.args)
                        && x.ops.len() == y.ops.len()
                        && x.ops.iter().zip(&y.ops).all(|(p, q)| walk(p, q, r))
                })
        }
        walk(self, other, &mut Renaming::default())
    }
}

/// A region holding one block: its arguments and its operations.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Region {
    pub args: Vec<ValueDef>,
    pub ops: Vec<Op>,
}

/// A `builtin.module`: functions and globals.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Module {
    pub ops: Vec<Op>,
}

impl Module {
    /// The `func.func` named `name`.
    pub fn func(&self, name: &str) -> Option<&Op> {
        self.ops
            .iter()
            .find(|op| op.name == "func.func" && op.str_attr("sym_name") == Some(name))
    }

    /// The `memref.global` named `name`.
    pub fn global(&self, name: &str) -> Option<&Op> {
        self.ops
            .iter()
            .find(|op| op.name == "memref.global" && op.str_attr("sym_name") == Some(name))
    }

    /// Names of the functions, in module order.
    pub fn func_names(&self) -> Vec<&str> {
        self.ops
            .iter()
            .filter(|op| op.name == "func.func")
            .filter_map(|op| op.str_attr("sym_name"))
            .collect()
    }

    /// The number of operations, nested ones included.
    pub fn op_count(&self) -> usize {
        fn count(ops: &[Op]) -> usize {
            ops.iter()
                .map(|op| 1 + op.regions.iter().map(|r| count(&r.ops)).sum::<usize>())
                .sum()
        }
        count(&self.ops)
    }

    /// The module in MLIR's generic textual form.
    pub fn print(&self) -> String {
        let mut p = Printer {
            out: String::new(),
            types: BTreeMap::new(),
        };
        p.out.push_str("\"builtin.module\"() ({\n");
        for op in &self.ops {
            p.op(op, 1);
        }
        p.out.push_str("}) : () -> ()\n");
        p.out
    }
}

impl fmt::Display for Module {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.print())
    }
}

struct Printer {
    out: String,
    types: BTreeMap<ValueId, Type>,
}

impl Printer {
    fn indent(&mut self, depth: usize) {
        for _ in 0..depth {
            self.out.push_str("  ");
        }
    }

    fn region(&mut self, region: &Region, depth: usize) {
        self.out.push_str("{\n");
        for a in &region.args {
            self.types.insert(a.id, a.ty.clone());
        }
        if !region.args.is_empty() {
            self.indent(depth);
            self.out.push_str("^bb0(");
            for (i, a) in region.args.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                let _ = write!(self.out, "{}: {}", a.id, a.ty);
            }
            self.out.push_str("):\n");
        }
        for op in &region.ops {
            self.op(op, depth + 1);
        }
        self.indent(depth);
        self.out.push('}');
    }

    fn op(&mut self, op: &Op, depth: usize) {
        self.indent(depth);
        for (i, r) in op.results.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            let _ = write!(self.out, "{}", r.id);
            self.types.insert(r.id, r.ty.clone());
        }
        if !op.results.is_empty() {
            self.out.push_str(" = ");
        }
        write_escaped(&mut self.out, &op.name);
        self.out.push('(');
        for (i, v) in op.operands.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            let _ = write!(self.out, "{v}");
        }
        self.out.push(')');
        if !op.regions.is_empty() {
            self.out.push_str(" (");
            for (i, r) in op.regions.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                if r.args.is_empty() && r.ops.is_empty() {
                    self.out.push_str("{\n");
                    self.indent(depth);
                    self.out.push('}');
                } else {
                    self.region(r, depth);
                }
            }
            self.out.push(')');
        }
        if !op.attrs.is_empty() {
            self.out.push_str(" {");
            for (i, (k, v)) in op.attrs.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                self.out.push_str(k);
                if *v != Attr::Unit {
                    self.out.push_str(" = ");
                    v.print(&mut self.out);
                }
            }
            self.out.push('}');
        }
        self.out.push_str(" : ");
        let operand_types: Vec<Type> = op
            .operands
            .iter()
            .map(|v| {
                self.types
                    .get(v)
                    .cloned()
                    // An undefined operand is a verifier error; print something parseable.
                    .unwrap_or(Type::Index)
            })
            .collect();
        write_types(&mut self.out, &operand_types);
        self.out.push_str(" -> ");
        if let [single] = op.results.as_slice() {
            let _ = write!(self.out, "{}", single.ty);
        } else {
            let tys: Vec<Type> = op.results.iter().map(|r| r.ty.clone()).collect();
            write_types(&mut self.out, &tys);
        }
        self.out.push('\n');
    }
}

/// Integer comparison predicates of `arith.cmpi`, by their MLIR enumerator values.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(u8)]
pub enum CmpI {
    Eq = 0,
    Ne = 1,
    Slt = 2,
    Sle = 3,
    Sgt = 4,
    Sge = 5,
    Ult = 6,
    Ule = 7,
    Ugt = 8,
    Uge = 9,
}

impl CmpI {
    pub fn from_code(code: i128) -> Option<Self> {
        Some(match code {
            0 => Self::Eq,
            1 => Self::Ne,
            2 => Self::Slt,
            3 => Self::Sle,
            4 => Self::Sgt,
            5 => Self::Sge,
            6 => Self::Ult,
            7 => Self::Ule,
            8 => Self::Ugt,
            9 => Self::Uge,
            _ => return None,
        })
    }
}

/// Builds a [`Module`] in definition order, so that value numbers increase through the
/// text and a printed module parses back to an equal one.
#[derive(Debug, Default)]
pub struct Builder {
    types: Vec<Type>,
    frames: Vec<Vec<Op>>,
    module: Vec<Op>,
    globals: BTreeMap<String, Type>,
}

impl Builder {
    pub fn new() -> Self {
        Self::default()
    }

    fn fresh(&mut self, ty: Type) -> ValueId {
        self.types.push(ty);
        ValueId(self.types.len() as u32 - 1)
    }

    /// The type of a value built so far.
    pub fn ty(&self, v: ValueId) -> &Type {
        &self.types[v.0 as usize]
    }

    fn push(&mut self, op: Op) {
        self.frames
            .last_mut()
            .expect("operations are built inside a function")
            .push(op);
    }

    /// Append an operation with no result.
    pub fn emit(&mut self, name: &str, operands: &[ValueId], attrs: &[(&str, Attr)]) {
        let mut op = Op::new(name);
        op.operands = operands.to_vec();
        op.attrs = attrs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect();
        self.push(op);
    }

    /// Append an operation with one result.
    pub fn value(
        &mut self,
        name: &str,
        operands: &[ValueId],
        ty: Type,
        attrs: &[(&str, Attr)],
    ) -> ValueId {
        let id = self.fresh(ty.clone());
        let mut op = Op::new(name);
        op.operands = operands.to_vec();
        op.results = vec![ValueDef { id, ty }];
        op.attrs = attrs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect();
        self.push(op);
        id
    }

    pub fn index(&mut self, v: i64) -> ValueId {
        self.int(Type::Index, i128::from(v))
    }

    pub fn i64(&mut self, v: i64) -> ValueId {
        self.int(Type::I64, i128::from(v))
    }

    /// An integer constant of type `ty`.
    pub fn int(&mut self, ty: Type, v: i128) -> ValueId {
        let attr = Attr::int(v, ty.clone());
        self.value("arith.constant", &[], ty, &[("value", attr)])
    }

    pub fn f64(&mut self, v: f64) -> ValueId {
        self.value("arith.constant", &[], Type::F64, &[("value", Attr::f64(v))])
    }

    /// A binary operation whose result has the type of its first operand.
    pub fn bin(&mut self, name: &str, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.ty(a).clone();
        self.value(name, &[a, b], ty, &[])
    }

    /// A unary operation whose result has the type of its operand.
    pub fn un(&mut self, name: &str, a: ValueId) -> ValueId {
        let ty = self.ty(a).clone();
        self.value(name, &[a], ty, &[])
    }

    /// A conversion (`arith.index_cast`, `arith.sitofp`, `arith.extui`, `arith.trunci`).
    pub fn cast(&mut self, name: &str, a: ValueId, to: Type) -> ValueId {
        self.value(name, &[a], to, &[])
    }

    pub fn cmpi(&mut self, pred: CmpI, a: ValueId, b: ValueId) -> ValueId {
        let attr = Attr::int(pred as i128, Type::I64);
        self.value("arith.cmpi", &[a, b], Type::I1, &[("predicate", attr)])
    }

    pub fn select(&mut self, cond: ValueId, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.ty(a).clone();
        self.value("arith.select", &[cond, a, b], ty, &[])
    }

    pub fn load(&mut self, mem: ValueId, idx: ValueId) -> ValueId {
        let elem = self.ty(mem).elem().expect("load from a memref").clone();
        self.value("memref.load", &[mem, idx], elem, &[])
    }

    pub fn store(&mut self, v: ValueId, mem: ValueId, idx: ValueId) {
        self.emit("memref.store", &[v, mem, idx], &[]);
    }

    /// The length of a rank-1 memref.
    pub fn dim(&mut self, mem: ValueId) -> ValueId {
        let zero = self.index(0);
        self.value("memref.dim", &[mem, zero], Type::Index, &[])
    }

    /// A heap buffer of `len` elements (`memref.alloc`); pair with [`Self::dealloc`].
    pub fn alloc(&mut self, elem: Type, len: ValueId) -> ValueId {
        let seg = Attr::ArrayI32(vec![1, 0]);
        self.value(
            "memref.alloc",
            &[len],
            Type::dyn_memref(elem),
            &[("operandSegmentSizes", seg)],
        )
    }

    /// A stack cell array of static length (`memref.alloca`).
    pub fn alloca(&mut self, elem: Type, len: u64) -> ValueId {
        let seg = Attr::ArrayI32(vec![0, 0]);
        self.value(
            "memref.alloca",
            &[],
            Type::static_memref(elem, len),
            &[("operandSegmentSizes", seg)],
        )
    }

    pub fn dealloc(&mut self, mem: ValueId) {
        self.emit("memref.dealloc", &[mem], &[]);
    }

    fn region(&mut self, args: Vec<ValueDef>, body: impl FnOnce(&mut Self)) -> Region {
        self.frames.push(Vec::new());
        body(self);
        let ops = self.frames.pop().expect("frame pushed above");
        Region { args, ops }
    }

    /// `scf.for` from `lb` (inclusive) to `ub` (exclusive) in steps of one.
    pub fn for_range(&mut self, lb: ValueId, ub: ValueId, body: impl FnOnce(&mut Self, ValueId)) {
        let step = self.index(1);
        let iv = self.fresh(Type::Index);
        let arg = ValueDef {
            id: iv,
            ty: Type::Index,
        };
        let region = self.region(vec![arg], |b| {
            body(b, iv);
            b.emit("scf.yield", &[], &[]);
        });
        let mut op = Op::new("scf.for");
        op.operands = vec![lb, ub, step];
        op.regions = vec![region];
        self.push(op);
    }

    /// `scf.for` over `0..n` for a constant `n`.
    pub fn for_n(&mut self, n: u64, body: impl FnOnce(&mut Self, ValueId)) {
        let lb = self.index(0);
        let ub = self.index(n as i64);
        self.for_range(lb, ub, body);
    }

    /// `scf.if` without an else branch.
    pub fn if_then(&mut self, cond: ValueId, body: impl FnOnce(&mut Self)) {
        let then = self.region(Vec::new(), |b| {
            body(b);
            b.emit("scf.yield", &[], &[]);
        });
        let mut op = Op::new("scf.if");
        op.operands = vec![cond];
        op.regions = vec![then, Region::default()];
        self.push(op);
    }

    fn global(&mut self, name: &str, ty: Type, init: Attr) {
        assert!(
            self.globals.insert(name.to_string(), ty.clone()).is_none(),
            "global `{name}` defined twice"
        );
        let mut op = Op::new("memref.global");
        op.attrs.insert("sym_name".into(), Attr::str(name));
        op.attrs
            .insert("sym_visibility".into(), Attr::str("private"));
        op.attrs.insert("type".into(), Attr::Type(ty));
        op.attrs.insert("initial_value".into(), init);
        op.attrs.insert("constant".into(), Attr::Unit);
        self.module.push(op);
    }

    /// A private constant table of `i64`.
    pub fn global_i64(&mut self, name: &str, values: Vec<i64>) {
        let ty = Type::static_memref(Type::I64, values.len() as u64);
        let init = Attr::DenseInt {
            values,
            elem: Type::I64,
        };
        self.global(name, ty, init);
    }

    /// A private constant table of `f64`.
    pub fn global_f64(&mut self, name: &str, values: &[f64]) {
        let ty = Type::static_memref(Type::F64, values.len() as u64);
        let init = Attr::DenseFloat(values.iter().map(|v| v.to_bits()).collect());
        self.global(name, ty, init);
    }

    /// The memref of a global defined earlier.
    pub fn get_global(&mut self, name: &str) -> ValueId {
        let ty = self
            .globals
            .get(name)
            .expect("global defined before use")
            .clone();
        self.value(
            "memref.get_global",
            &[],
            ty,
            &[("name", Attr::SymRef(name.to_string()))],
        )
    }

    /// A function. `body` receives the argument values and returns the returned values.
    pub fn func(
        &mut self,
        name: &str,
        args: &[Type],
        results: &[Type],
        attrs: &[(&str, Attr)],
        body: impl FnOnce(&mut Self, &[ValueId]) -> Vec<ValueId>,
    ) {
        let defs: Vec<ValueDef> = args
            .iter()
            .map(|ty| ValueDef {
                id: self.fresh(ty.clone()),
                ty: ty.clone(),
            })
            .collect();
        let ids: Vec<ValueId> = defs.iter().map(|d| d.id).collect();
        let region = self.region(defs, |b| {
            let returned = body(b, &ids);
            b.emit("func.return", &returned, &[]);
        });
        let mut op = Op::new("func.func");
        op.attrs = attrs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect();
        op.attrs.insert("sym_name".into(), Attr::str(name));
        op.attrs.insert(
            "function_type".into(),
            Attr::FuncType {
                inputs: args.to_vec(),
                results: results.to_vec(),
            },
        );
        op.regions = vec![region];
        self.module.push(op);
    }

    pub fn finish(self) -> Module {
        assert!(self.frames.is_empty(), "unfinished region");
        Module { ops: self.module }
    }
}
