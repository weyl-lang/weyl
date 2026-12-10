//! Structural and type verifier for the emitted MLIR subset.
//!
//! It checks what `mlir-opt --verify-each` would check for these dialects: every value is
//! defined once and before its uses (in the same block or an enclosing one), every
//! operation has the operand and result types its dialect prescribes, regions end in the
//! right terminator, and symbols resolve.

use std::collections::{BTreeMap, HashMap};

use thiserror::Error;

use crate::ir::{Attr, CmpI, Module, Op, Region, Type, ValueId};

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("invalid MLIR in `{func}`: `{op}`: {msg}")]
pub struct VerifyError {
    /// The function (or `<module>`) the offending operation is in.
    pub func: String,
    pub op: String,
    pub msg: String,
}

struct Verifier<'m> {
    globals: BTreeMap<&'m str, Type>,
    /// Types of the values in scope.
    scope: HashMap<ValueId, Type>,
    /// Every value defined so far in the current function, in scope or not.
    defined: HashMap<ValueId, ()>,
    func: String,
    returns: Vec<Type>,
}

type VResult = Result<(), VerifyError>;

impl<'m> Verifier<'m> {
    fn fail(&self, op: &Op, msg: impl Into<String>) -> VResult {
        Err(VerifyError {
            func: self.func.clone(),
            op: op.name.clone(),
            msg: msg.into(),
        })
    }

    fn define(&mut self, op: &Op, id: ValueId, ty: &Type) -> VResult {
        if self.defined.insert(id, ()).is_some() {
            return self.fail(op, format!("{id} is defined more than once"));
        }
        self.scope.insert(id, ty.clone());
        Ok(())
    }

    fn check_type(&self, op: &Op, ty: &Type) -> VResult {
        match ty {
            Type::Int(bits) if *bits == 0 || *bits > 128 => self.fail(
                op,
                format!("unsupported integer width `{ty}` (supported: 1..=128)"),
            ),
            Type::MemRef { elem, .. } => {
                if !matches!(**elem, Type::F64 | Type::Int(64)) {
                    return self.fail(
                        op,
                        format!("unsupported memref element type `{elem}` (supported: f64, i64)"),
                    );
                }
                self.check_type(op, elem)
            }
            _ => Ok(()),
        }
    }

    fn operand_types(&self, op: &Op) -> Result<Vec<Type>, VerifyError> {
        op.operands
            .iter()
            .map(|v| {
                self.scope.get(v).cloned().ok_or_else(|| VerifyError {
                    func: self.func.clone(),
                    op: op.name.clone(),
                    msg: format!("{v} is used where no definition dominates it"),
                })
            })
            .collect()
    }

    /// The operations of a region, in a scope that ends with the region.
    fn region(&mut self, parent: &Op, region: &Region, terminator: &str) -> VResult {
        let saved = self.scope.clone();
        for a in &region.args {
            self.check_type(parent, &a.ty)?;
            self.define(parent, a.id, &a.ty)?;
        }
        let Some((last, body)) = region.ops.split_last() else {
            return self.fail(parent, format!("region does not end in `{terminator}`"));
        };
        for op in body {
            if matches!(op.name.as_str(), "func.return" | "scf.yield") {
                return self.fail(op, "terminator in the middle of a block");
            }
            self.op(op)?;
        }
        if last.name != terminator {
            return self.fail(parent, format!("region does not end in `{terminator}`"));
        }
        self.op(last)?;
        self.scope = saved;
        Ok(())
    }

    fn op(&mut self, op: &Op) -> VResult {
        let ins = self.operand_types(op)?;
        let outs: Vec<Type> = op.results.iter().map(|r| r.ty.clone()).collect();
        for ty in &outs {
            self.check_type(op, ty)?;
        }
        let no_regions = |v: &Self| {
            if op.regions.is_empty() {
                Ok(())
            } else {
                v.fail(op, "takes no regions")
            }
        };
        let sig = |v: &Self, want_in: &[Type], want_out: &[Type]| {
            if ins.as_slice() != want_in || outs.as_slice() != want_out {
                let show = |t: &[Type]| {
                    t.iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                return v.fail(
                    op,
                    format!(
                        "has type ({}) -> ({}), expected ({}) -> ({})",
                        show(&ins),
                        show(&outs),
                        show(want_in),
                        show(want_out)
                    ),
                );
            }
            Ok(())
        };
        match op.name.as_str() {
            "arith.constant" => {
                no_regions(self)?;
                match (op.attr("value"), outs.as_slice()) {
                    (Some(Attr::Float(_)), [Type::F64]) if ins.is_empty() => {}
                    (Some(Attr::Int { value, ty }), [out])
                        if ins.is_empty() && ty == out && ty.is_int_like() =>
                    {
                        if let Type::Int(bits) = ty
                            && (*bits == 0 || *bits > 128)
                        {
                            return self.fail(
                                op,
                                format!("unsupported integer width `{ty}` (supported: 1..=128)"),
                            );
                        }
                        let fits = match ty {
                            Type::Int(1) => (0..=1).contains(value),
                            Type::Int(bits) if *bits < 128 => {
                                let min = -(1i128 << (bits - 1));
                                let max_u = (1u128 << bits) - 1;
                                *value >= min && (*value <= 0 || (*value as u128) <= max_u)
                            }
                            Type::Index => {
                                *value >= i128::from(i64::MIN)
                                    && (*value <= 0 || (*value as u128) <= u128::from(u64::MAX))
                            }
                            _ => true,
                        };
                        if !fits {
                            return self.fail(op, format!("{value} does not fit `{ty}`"));
                        }
                    }
                    _ => return self.fail(op, "needs a `value` attribute of its result type"),
                }
            }
            "arith.addf" | "arith.subf" | "arith.mulf" | "arith.divf" => {
                no_regions(self)?;
                sig(self, &[Type::F64, Type::F64], &[Type::F64])?;
            }
            "arith.negf" | "math.sqrt" | "math.absf" => {
                no_regions(self)?;
                sig(self, &[Type::F64], &[Type::F64])?;
            }
            "math.fma" => {
                no_regions(self)?;
                sig(self, &[Type::F64, Type::F64, Type::F64], &[Type::F64])?;
            }
            "arith.addi" | "arith.subi" | "arith.muli" | "arith.andi" | "arith.ori"
            | "arith.xori" | "arith.shli" | "arith.shrui" | "arith.remui" | "arith.divui" => {
                no_regions(self)?;
                match ins.as_slice() {
                    [a, b] if a == b && a.is_int_like() => {
                        if let Type::Int(bits) = a
                            && (*bits == 0 || *bits > 128)
                        {
                            return self.fail(
                                op,
                                format!("unsupported integer width `{a}` (supported: 1..=128)"),
                            );
                        }
                        sig(self, &[a.clone(), a.clone()], std::slice::from_ref(a))?
                    }
                    _ => return self.fail(op, "takes two integers of one type"),
                }
            }
            "math.ctpop" => {
                no_regions(self)?;
                match ins.as_slice() {
                    [a @ Type::Int(_)] => {
                        sig(self, std::slice::from_ref(a), std::slice::from_ref(a))?
                    }
                    _ => return self.fail(op, "takes one fixed-width integer"),
                }
            }
            "arith.cmpi" => {
                no_regions(self)?;
                let known = matches!(
                    op.attr("predicate"),
                    Some(Attr::Int { value, ty: Type::Int(64) }) if CmpI::from_code(*value).is_some()
                );
                if !known {
                    return self.fail(op, "needs a `predicate` between 0 and 9");
                }
                match ins.as_slice() {
                    [a, b] if a == b && a.is_int_like() => {
                        sig(self, &[a.clone(), a.clone()], &[Type::I1])?
                    }
                    _ => return self.fail(op, "compares two integers of one type"),
                }
            }
            "arith.select" => {
                no_regions(self)?;
                match ins.as_slice() {
                    [Type::Int(1), a, b] if a == b && !matches!(a, Type::MemRef { .. }) => {
                        sig(
                            self,
                            &[Type::I1, a.clone(), a.clone()],
                            std::slice::from_ref(a),
                        )?;
                    }
                    _ => return self.fail(op, "takes an `i1` and two scalars of one type"),
                }
            }
            "arith.index_cast" => {
                no_regions(self)?;
                let ok = matches!(
                    (ins.as_slice(), outs.as_slice()),
                    ([Type::Index], [Type::Int(_)]) | ([Type::Int(_)], [Type::Index])
                );
                if !ok {
                    return self.fail(op, "converts between `index` and a fixed-width integer");
                }
            }
            "arith.sitofp" => {
                no_regions(self)?;
                if !matches!(
                    (ins.as_slice(), outs.as_slice()),
                    ([Type::Int(_)], [Type::F64])
                ) {
                    return self.fail(op, "converts a fixed-width integer to `f64`");
                }
            }
            "arith.extui" | "arith.trunci" => {
                no_regions(self)?;
                let ok = match (ins.as_slice(), outs.as_slice()) {
                    ([Type::Int(a)], [Type::Int(b)]) => {
                        if op.name == "arith.extui" {
                            a < b
                        } else {
                            a > b
                        }
                    }
                    _ => false,
                };
                if !ok {
                    return self.fail(op, "changes the width of an integer in the wrong direction");
                }
            }
            "memref.load" => {
                no_regions(self)?;
                match ins.as_slice() {
                    [m @ Type::MemRef { elem, .. }, Type::Index] => {
                        sig(self, &[m.clone(), Type::Index], &[(**elem).clone()])?;
                    }
                    _ => return self.fail(op, "takes a memref and an index"),
                }
            }
            "memref.store" => {
                no_regions(self)?;
                match ins.as_slice() {
                    [v, Type::MemRef { elem, .. }, Type::Index]
                        if v == &**elem && outs.is_empty() => {}
                    _ => return self.fail(op, "takes a value, a memref of its type and an index"),
                }
            }
            "memref.dim" => {
                no_regions(self)?;
                if !matches!(
                    (ins.as_slice(), outs.as_slice()),
                    ([Type::MemRef { .. }, Type::Index], [Type::Index])
                ) {
                    return self.fail(op, "takes a memref and an index and returns an index");
                }
            }
            "memref.alloc" | "memref.alloca" => {
                no_regions(self)?;
                let segments = match op.attr("operandSegmentSizes") {
                    Some(Attr::ArrayI32(s)) => s.clone(),
                    _ => return self.fail(op, "needs `operandSegmentSizes`"),
                };
                let ok = match (ins.as_slice(), outs.as_slice()) {
                    ([Type::Index], [Type::MemRef { len: None, .. }]) => segments == [1, 0],
                    ([], [Type::MemRef { len: Some(_), .. }]) => segments == [0, 0],
                    _ => false,
                };
                if !ok {
                    return self.fail(op, "takes one size per dynamic dimension of its result");
                }
            }
            "memref.dealloc" => {
                no_regions(self)?;
                if !matches!(ins.as_slice(), [Type::MemRef { .. }]) || !outs.is_empty() {
                    return self.fail(op, "takes one memref");
                }
            }
            "memref.get_global" => {
                no_regions(self)?;
                let Some(Attr::SymRef(name)) = op.attr("name") else {
                    return self.fail(op, "needs a `name` symbol");
                };
                match self.globals.get(name.as_str()) {
                    Some(ty) if ins.is_empty() && outs.as_slice() == std::slice::from_ref(ty) => {}
                    Some(_) => {
                        return self.fail(op, format!("result type differs from global `@{name}`"));
                    }
                    None => return self.fail(op, format!("no global `@{name}`")),
                }
            }
            "scf.for" => {
                sig(self, &[Type::Index, Type::Index, Type::Index], &[])?;
                match op.regions.as_slice() {
                    [body] if body.args.len() == 1 && body.args[0].ty == Type::Index => {
                        self.region(op, body, "scf.yield")?;
                    }
                    _ => return self.fail(op, "needs one region with one `index` argument"),
                }
            }
            "scf.if" => {
                sig(self, &[Type::I1], &[])?;
                match op.regions.as_slice() {
                    [then, otherwise] if then.args.is_empty() && otherwise.args.is_empty() => {
                        self.region(op, then, "scf.yield")?;
                        if !otherwise.ops.is_empty() {
                            self.region(op, otherwise, "scf.yield")?;
                        }
                    }
                    _ => return self.fail(op, "needs a then and an else region without arguments"),
                }
            }
            "scf.yield" => {
                no_regions(self)?;
                sig(self, &[], &[])?;
            }
            "func.return" => {
                no_regions(self)?;
                let want = self.returns.clone();
                sig(self, &want, &[])?;
            }
            other => {
                return self.fail(
                    op,
                    format!("`{other}` is not an operation of the supported dialects"),
                );
            }
        }
        for r in &op.results {
            self.define(op, r.id, &r.ty)?;
        }
        Ok(())
    }
}

/// Check a module; the first violation is returned.
pub fn verify(module: &Module) -> Result<(), VerifyError> {
    let mut v = Verifier {
        globals: BTreeMap::new(),
        scope: HashMap::new(),
        defined: HashMap::new(),
        func: "<module>".to_string(),
        returns: Vec::new(),
    };
    let mut symbols: BTreeMap<&str, ()> = BTreeMap::new();
    // Symbols are visible throughout the module, whatever the order of definition.
    for op in &module.ops {
        if !matches!(op.name.as_str(), "func.func" | "memref.global") {
            return v.fail(op, "only functions and globals may appear at module level");
        }
        if !op.operands.is_empty() || !op.results.is_empty() {
            return v.fail(op, "takes no operands and has no results");
        }
        let Some(name) = op.str_attr("sym_name") else {
            return v.fail(op, "needs a `sym_name`");
        };
        if symbols.insert(name, ()).is_some() {
            return v.fail(op, format!("symbol `@{name}` is defined twice"));
        }
        if op.name == "memref.global" {
            let (Some(Attr::Type(ty)), Some(init)) = (op.attr("type"), op.attr("initial_value"))
            else {
                return v.fail(op, "needs `type` and `initial_value`");
            };
            let ok = match (ty, init) {
                (Type::MemRef { elem, len: Some(n) }, Attr::DenseInt { values, elem: e }) => {
                    **elem == *e && matches!(e, Type::Int(64)) && *n == values.len() as u64
                }
                (Type::MemRef { elem, len: Some(n) }, Attr::DenseFloat(values)) => {
                    **elem == Type::F64 && *n == values.len() as u64
                }
                _ => false,
            };
            if !ok || !op.regions.is_empty() {
                return v.fail(op, "initial value does not have the global's static type");
            }
            v.globals.insert(name, ty.clone());
        }
    }
    for op in &module.ops {
        if op.name != "func.func" {
            continue;
        }
        v.func = op.str_attr("sym_name").unwrap_or("?").to_string();
        let Some(Attr::FuncType { inputs, results }) = op.attr("function_type") else {
            return v.fail(op, "needs a `function_type`");
        };
        for ty in inputs.iter().chain(results) {
            v.check_type(op, ty)?;
        }
        let [body] = op.regions.as_slice() else {
            return v.fail(op, "needs exactly one region");
        };
        let arg_types: Vec<Type> = body.args.iter().map(|a| a.ty.clone()).collect();
        if &arg_types != inputs {
            return v.fail(op, "block arguments differ from the function type");
        }
        if results.iter().any(|t| matches!(t, Type::MemRef { .. })) {
            return v.fail(op, "returning a memref is not supported");
        }
        v.returns = results.clone();
        // SSA values are numbered per function: each body starts a fresh namespace.
        v.scope.clear();
        v.defined.clear();
        v.region(op, body, "func.return")?;
    }
    Ok(())
}
