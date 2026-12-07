//! Reference interpreter for the emitted MLIR subset.
//!
//! It gives the lowerings an executable meaning that does not depend on LLVM: a lowered
//! kernel is run here and compared with the TIR reference interpreter, and the natively
//! compiled kernel is compared with both. Memory is bounds-checked, heap buffers start
//! out poisoned (`NaN` or a marker pattern) and may not be used after `memref.dealloc`,
//! and constant globals may not be stored to, so that a wrong lowering fails loudly.

use std::collections::{BTreeMap, HashMap};

use thiserror::Error;

use crate::ir::{Attr, CmpI, Module, Op, Region, Type, ValueId};

#[derive(Debug, Clone, PartialEq, Error)]
pub enum InterpError {
    #[error("no function `{0}`")]
    NoSuchFunction(String),
    #[error("`{func}` takes {expected} arguments of types ({types}), got {got}")]
    BadArguments {
        func: String,
        expected: usize,
        types: String,
        got: String,
    },
    #[error("`{op}`: index {index} is outside a buffer of length {len}")]
    OutOfBounds { op: String, index: i128, len: usize },
    #[error("`{op}`: {msg}")]
    Trap { op: String, msg: String },
}

/// A buffer a `memref` points to.
#[derive(Debug, Clone, PartialEq)]
pub enum Buffer {
    F64(Vec<f64>),
    I64(Vec<i64>),
    /// Released by `memref.dealloc`.
    Freed,
}

impl Buffer {
    fn len(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::Freed => 0,
        }
    }
}

/// A runtime value.
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum RtValue {
    F64(f64),
    /// An integer or `index`, as its two's complement bits.
    Int(u128),
    /// A buffer of the interpreter, by handle.
    MemRef(usize),
}

impl RtValue {
    pub fn index(v: usize) -> Self {
        Self::Int(v as u128)
    }

    pub fn as_f64(self) -> Option<f64> {
        match self {
            Self::F64(v) => Some(v),
            _ => None,
        }
    }

    /// The low 64 bits of an integer.
    pub fn as_i64(self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(v as u64 as i64),
            _ => None,
        }
    }
}

fn bits_of(ty: &Type) -> u32 {
    match ty {
        Type::Int(b) => *b,
        _ => 64,
    }
}

fn mask(ty: &Type, v: u128) -> u128 {
    let bits = bits_of(ty);
    if bits >= 128 {
        v
    } else {
        v & ((1u128 << bits) - 1)
    }
}

fn signed(ty: &Type, v: u128) -> i128 {
    let bits = bits_of(ty);
    if bits >= 128 {
        v as i128
    } else {
        let shift = 128 - bits;
        ((v << shift) as i128) >> shift
    }
}

struct BufferSlot {
    buffer: Buffer,
    read_only: bool,
    is_global: bool,
}

/// Runs functions of one module.
pub struct Interpreter<'m> {
    module: &'m Module,
    /// Live buffers keyed by monotonically increasing handles (never reused, preventing
    /// stale-handle aliasing while allowing immediate reclamation on dealloc/cleanup).
    buffers: BTreeMap<usize, BufferSlot>,
    next_handle: usize,
    globals: BTreeMap<&'m str, usize>,
    /// Operations executed so far, a deterministic cost measure.
    pub steps: u64,
}

impl<'m> Interpreter<'m> {
    pub fn new(module: &'m Module) -> Self {
        let mut it = Self {
            module,
            buffers: BTreeMap::new(),
            next_handle: 0,
            globals: BTreeMap::new(),
            steps: 0,
        };
        for op in &module.ops {
            if op.name != "memref.global" {
                continue;
            }
            let buffer = match op.attr("initial_value") {
                Some(Attr::DenseInt { values, .. }) => Buffer::I64(values.clone()),
                Some(Attr::DenseFloat(bits)) => {
                    Buffer::F64(bits.iter().map(|&b| f64::from_bits(b)).collect())
                }
                _ => continue,
            };
            if let Some(name) = op.str_attr("sym_name") {
                let handle = it.next_handle;
                it.next_handle += 1;
                it.globals.insert(name, handle);
                it.buffers.insert(
                    handle,
                    BufferSlot {
                        buffer,
                        read_only: op.attr("constant").is_some(),
                        is_global: true,
                    },
                );
            }
        }
        it
    }

    /// Hand a buffer to the interpreter; the handle goes into [`RtValue::MemRef`].
    pub fn add_buffer(&mut self, buffer: Buffer) -> usize {
        let handle = self.next_handle;
        self.next_handle += 1;
        self.buffers.insert(
            handle,
            BufferSlot {
                buffer,
                read_only: false,
                is_global: false,
            },
        );
        handle
    }

    pub fn buffer(&self, handle: usize) -> &Buffer {
        &self.buffers[&handle].buffer
    }

    /// The contents of an `f64` buffer.
    pub fn f64_buffer(&self, handle: usize) -> &[f64] {
        match self.buffers.get(&handle).map(|s| &s.buffer) {
            Some(Buffer::F64(v)) => v,
            _ => &[],
        }
    }

    /// The contents of an `i64` buffer.
    pub fn i64_buffer(&self, handle: usize) -> &[i64] {
        match self.buffers.get(&handle).map(|s| &s.buffer) {
            Some(Buffer::I64(v)) => v,
            _ => &[],
        }
    }

    /// Call the function `name`.
    pub fn call(&mut self, name: &str, args: &[RtValue]) -> Result<Vec<RtValue>, InterpError> {
        let func = self
            .module
            .func(name)
            .ok_or_else(|| InterpError::NoSuchFunction(name.to_string()))?;
        let body = &func.regions[0];
        let matches_type = |v: &RtValue, ty: &Type| match (v, ty) {
            (RtValue::F64(_), Type::F64) => true,
            (RtValue::Int(_), t) if t.is_int_like() => true,
            (RtValue::MemRef(h), Type::MemRef { elem, len }) => {
                let buf = self.buffers.get(h).map(|s| &s.buffer);
                let elem_ok = matches!(
                    (buf, &**elem),
                    (Some(Buffer::F64(_)), Type::F64) | (Some(Buffer::I64(_)), Type::Int(64))
                );
                elem_ok && len.is_none_or(|n| buf.map(Buffer::len) == Some(n as usize))
            }
            _ => false,
        };
        if args.len() != body.args.len()
            || !args
                .iter()
                .zip(&body.args)
                .all(|(v, a)| matches_type(v, &a.ty))
        {
            return Err(InterpError::BadArguments {
                func: name.to_string(),
                expected: body.args.len(),
                types: body
                    .args
                    .iter()
                    .map(|a| a.ty.to_string())
                    .collect::<Vec<_>>()
                    .join(", "),
                got: format!("{args:?}"),
            });
        }
        let mut env: HashMap<ValueId, RtValue> = HashMap::new();
        let mut types: HashMap<ValueId, Type> = HashMap::new();
        let mut allocas: Vec<usize> = Vec::new();
        let mut call_allocs: Vec<usize> = Vec::new();
        for (a, v) in body.args.iter().zip(args) {
            let v = match v {
                RtValue::Int(i) => RtValue::Int(mask(&a.ty, *i)),
                other => *other,
            };
            env.insert(a.id, v);
            types.insert(a.id, a.ty.clone());
        }
        let result = self.block(body, &mut env, &mut types, &mut allocas, &mut call_allocs);
        // Always reclaim call-local `alloca` slots; if the call trapped, also reclaim
        // heap allocations created during this call since no handles are returned.
        for h in allocas {
            self.buffers.remove(&h);
        }
        if result.is_err() {
            for h in call_allocs {
                self.buffers.remove(&h);
            }
        }
        Ok(result?.unwrap_or_default())
    }

    /// Run a block; `Some` carries the operands of a `func.return`.
    fn block(
        &mut self,
        region: &Region,
        env: &mut HashMap<ValueId, RtValue>,
        types: &mut HashMap<ValueId, Type>,
        allocas: &mut Vec<usize>,
        call_allocs: &mut Vec<usize>,
    ) -> Result<Option<Vec<RtValue>>, InterpError> {
        for op in &region.ops {
            self.steps += 1;
            match op.name.as_str() {
                "func.return" => {
                    return Ok(Some(op.operands.iter().map(|v| env[v]).collect()));
                }
                "scf.yield" => return Ok(None),
                "scf.for" => {
                    let get = |i: usize| match env[&op.operands[i]] {
                        RtValue::Int(v) => v as u64 as i64,
                        _ => 0,
                    };
                    let (lb, ub, step) = (get(0), get(1), get(2));
                    if step <= 0 {
                        return Err(trap(op, "loop step must be positive"));
                    }
                    let body = &op.regions[0];
                    let mut i = lb;
                    while i < ub {
                        env.insert(body.args[0].id, RtValue::Int(i as u64 as u128));
                        types.insert(body.args[0].id, body.args[0].ty.clone());
                        self.block(body, env, types, allocas, call_allocs)?;
                        i += step;
                    }
                }
                "scf.if" => {
                    let taken = matches!(env[&op.operands[0]], RtValue::Int(1));
                    let region = &op.regions[if taken { 0 } else { 1 }];
                    if !region.ops.is_empty() {
                        self.block(region, env, types, allocas, call_allocs)?;
                    }
                }
                _ => {
                    let result = self.scalar(op, env, types, allocas, call_allocs)?;
                    if let (Some(v), Some(def)) = (result, op.results.first()) {
                        env.insert(def.id, v);
                        types.insert(def.id, def.ty.clone());
                    }
                }
            }
        }
        Ok(None)
    }

    fn element(&self, op: &Op, mem: RtValue, idx: RtValue) -> Result<(usize, usize), InterpError> {
        let (RtValue::MemRef(h), RtValue::Int(i)) = (mem, idx) else {
            return Err(trap(op, "ill-typed memory access"));
        };
        let Some(slot) = self.buffers.get(&h) else {
            return Err(trap(op, "use of a buffer after `memref.dealloc`"));
        };
        if matches!(slot.buffer, Buffer::Freed) {
            return Err(trap(op, "use of a buffer after `memref.dealloc`"));
        }
        let len = slot.buffer.len();
        let i = i as u64 as i64;
        if i < 0 || i as usize >= len {
            return Err(InterpError::OutOfBounds {
                op: op.name.clone(),
                index: i128::from(i),
                len,
            });
        }
        Ok((h, i as usize))
    }

    fn scalar(
        &mut self,
        op: &Op,
        env: &HashMap<ValueId, RtValue>,
        types: &HashMap<ValueId, Type>,
        allocas: &mut Vec<usize>,
        call_allocs: &mut Vec<usize>,
    ) -> Result<Option<RtValue>, InterpError> {
        let arg = |i: usize| env[&op.operands[i]];
        let f = |i: usize| match arg(i) {
            RtValue::F64(v) => v,
            _ => f64::NAN,
        };
        let int = |i: usize| match arg(i) {
            RtValue::Int(v) => v,
            _ => 0,
        };
        let out_ty = op.results.first().map(|r| &r.ty);
        let wrap = |v: u128| RtValue::Int(mask(out_ty.unwrap_or(&Type::Index), v));
        let value = match op.name.as_str() {
            "arith.constant" => match op.attr("value") {
                Some(Attr::Float(bits)) => RtValue::F64(f64::from_bits(*bits)),
                Some(Attr::Int { value, .. }) => wrap(*value as u128),
                _ => return Err(trap(op, "constant without a value")),
            },
            "arith.addf" => RtValue::F64(f(0) + f(1)),
            "arith.subf" => RtValue::F64(f(0) - f(1)),
            "arith.mulf" => RtValue::F64(f(0) * f(1)),
            "arith.divf" => RtValue::F64(f(0) / f(1)),
            "arith.negf" => RtValue::F64(-f(0)),
            "math.sqrt" => RtValue::F64(f(0).sqrt()),
            "math.absf" => RtValue::F64(f(0).abs()),
            "math.fma" => RtValue::F64(f(0).mul_add(f(1), f(2))),
            "arith.addi" => wrap(int(0).wrapping_add(int(1))),
            "arith.subi" => wrap(int(0).wrapping_sub(int(1))),
            "arith.muli" => wrap(int(0).wrapping_mul(int(1))),
            "arith.andi" => wrap(int(0) & int(1)),
            "arith.ori" => wrap(int(0) | int(1)),
            "arith.xori" => wrap(int(0) ^ int(1)),
            "arith.shli" | "arith.shrui" => {
                let ty = out_ty.unwrap_or(&Type::Index);
                if int(1) >= u128::from(bits_of(ty)) {
                    return Err(trap(op, "shift by at least the bit width"));
                }
                if op.name == "arith.shli" {
                    wrap(int(0) << int(1))
                } else {
                    wrap(int(0) >> int(1))
                }
            }
            "arith.remui" | "arith.divui" => {
                if int(1) == 0 {
                    return Err(trap(op, "division by zero"));
                }
                if op.name == "arith.remui" {
                    wrap(int(0) % int(1))
                } else {
                    wrap(int(0) / int(1))
                }
            }
            "math.ctpop" => wrap(u128::from(int(0).count_ones())),
            "arith.cmpi" => {
                let Some(Attr::Int { value, .. }) = op.attr("predicate") else {
                    return Err(trap(op, "comparison without a predicate"));
                };
                let pred = CmpI::from_code(*value).ok_or_else(|| trap(op, "unknown predicate"))?;
                let ty = types.get(&op.operands[0]).cloned().unwrap_or(Type::I64);
                let (a, b) = (int(0), int(1));
                let (sa, sb) = (signed(&ty, a), signed(&ty, b));
                RtValue::Int(u128::from(match pred {
                    CmpI::Eq => a == b,
                    CmpI::Ne => a != b,
                    CmpI::Slt => sa < sb,
                    CmpI::Sle => sa <= sb,
                    CmpI::Sgt => sa > sb,
                    CmpI::Sge => sa >= sb,
                    CmpI::Ult => a < b,
                    CmpI::Ule => a <= b,
                    CmpI::Ugt => a > b,
                    CmpI::Uge => a >= b,
                }))
            }
            "arith.select" => {
                if matches!(arg(0), RtValue::Int(1)) {
                    arg(1)
                } else {
                    arg(2)
                }
            }
            "arith.index_cast" => {
                let src_ty = types.get(&op.operands[0]).cloned().unwrap_or(Type::Index);
                wrap(signed(&src_ty, int(0)) as u128)
            }
            "arith.trunci" | "arith.extui" => wrap(int(0)),
            "arith.sitofp" => {
                let ty = types.get(&op.operands[0]).cloned().unwrap_or(Type::I64);
                RtValue::F64(signed(&ty, int(0)) as f64)
            }
            "memref.load" => {
                let (h, i) = self.element(op, arg(0), arg(1))?;
                match &self.buffers[&h].buffer {
                    Buffer::F64(v) => RtValue::F64(v[i]),
                    Buffer::I64(v) => RtValue::Int(v[i] as u64 as u128),
                    Buffer::Freed => return Err(trap(op, "load from a freed buffer")),
                }
            }
            "memref.store" => {
                let (h, i) = self.element(op, arg(1), arg(2))?;
                let slot = self.buffers.get_mut(&h).expect("checked by element");
                if slot.read_only {
                    return Err(trap(op, "store into a constant global"));
                }
                match (&mut slot.buffer, arg(0)) {
                    (Buffer::F64(v), RtValue::F64(x)) => v[i] = x,
                    (Buffer::I64(v), RtValue::Int(x)) => v[i] = x as u64 as i64,
                    _ => return Err(trap(op, "store of a value of the wrong type")),
                }
                return Ok(None);
            }
            "memref.dim" => {
                if int(1) != 0 {
                    return Err(trap(op, "dimension index out of bounds for rank-1 memref"));
                }
                match arg(0) {
                    RtValue::MemRef(h) => match self.buffers.get(&h).map(|s| &s.buffer) {
                        Some(Buffer::Freed) | None => {
                            return Err(trap(op, "dimension of a freed buffer"));
                        }
                        Some(buf) => RtValue::index(buf.len()),
                    },
                    _ => return Err(trap(op, "dimension of a non-memref")),
                }
            }
            "memref.get_global" => match op.attr("name") {
                Some(Attr::SymRef(name)) => match self.globals.get(name.as_str()) {
                    Some(&h) => RtValue::MemRef(h),
                    None => return Err(trap(op, "unknown global")),
                },
                _ => return Err(trap(op, "global reference without a name")),
            },
            "memref.alloc" | "memref.alloca" => {
                let Some(Type::MemRef { elem, len }) = out_ty else {
                    return Err(trap(op, "allocation without a memref result"));
                };
                let n: usize = match len {
                    Some(n) => usize::try_from(*n)
                        .map_err(|_| trap(op, "allocation length overflows usize"))?,
                    None => {
                        let raw = signed(&Type::Index, int(0));
                        if raw < 0 {
                            return Err(trap(op, "negative allocation length"));
                        }
                        usize::try_from(raw)
                            .map_err(|_| trap(op, "allocation length overflows usize"))?
                    }
                };
                if n.checked_mul(8)
                    .is_none_or(|bytes| bytes > isize::MAX as usize)
                {
                    return Err(trap(op, "allocation size exceeds address space limit"));
                }
                // Fresh memory holds no meaningful value: poison it.
                let buffer = match **elem {
                    Type::F64 => {
                        let mut v = Vec::new();
                        v.try_reserve_exact(n)
                            .map_err(|_| trap(op, "allocation failed (out of memory)"))?;
                        v.resize(n, f64::NAN);
                        Buffer::F64(v)
                    }
                    Type::Int(64) => {
                        let mut v = Vec::new();
                        v.try_reserve_exact(n)
                            .map_err(|_| trap(op, "allocation failed (out of memory)"))?;
                        v.resize(n, 0x5a5a_5a5a_5a5a_5a5a);
                        Buffer::I64(v)
                    }
                    _ => return Err(trap(op, "unsupported element type")),
                };
                let handle = self.add_buffer(buffer);
                if op.name == "memref.alloca" {
                    allocas.push(handle);
                } else {
                    call_allocs.push(handle);
                }
                RtValue::MemRef(handle)
            }
            "memref.dealloc" => {
                match arg(0) {
                    RtValue::MemRef(h) => match self.buffers.get(&h) {
                        Some(slot) if !slot.is_global && !matches!(slot.buffer, Buffer::Freed) => {
                            self.buffers.remove(&h);
                        }
                        Some(slot) if slot.is_global => {
                            return Err(trap(op, "dealloc of a global buffer"));
                        }
                        _ => {
                            return Err(trap(
                                op,
                                "double dealloc of a freed or unallocated buffer",
                            ));
                        }
                    },
                    _ => return Err(trap(op, "dealloc of something not allocated")),
                }
                return Ok(None);
            }
            other => return Err(trap(op, &format!("`{other}` cannot be interpreted"))),
        };
        Ok(Some(value))
    }
}

fn trap(op: &Op, msg: &str) -> InterpError {
    InterpError::Trap {
        op: op.name.clone(),
        msg: msg.to_string(),
    }
}
