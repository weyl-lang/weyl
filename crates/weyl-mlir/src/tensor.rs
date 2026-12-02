//! Staged row-major tensor contraction lowering.
use crate::ir::{Builder, Type, ValueId};
use weyl_tir::tensor::TensorProgram;

fn coordinates(
    b: &mut Builder,
    program: &TensorProgram,
    mut flat: ValueId,
    axes: &[usize],
    values: &mut [ValueId],
) {
    for a in axes.iter().rev() {
        let dim = b.index(program.axes[*a].dimension as i64);
        values[*a] = b.bin("arith.remui", flat, dim);
        flat = b.bin("arith.divui", flat, dim);
    }
}
fn index(
    b: &mut Builder,
    program: &TensorProgram,
    axes: &[usize],
    values: &[ValueId],
    offset: usize,
) -> ValueId {
    let mut index = b.index(0);
    for a in axes {
        let dim = b.index(program.axes[*a].dimension as i64);
        index = b.bin("arith.muli", index, dim);
        index = b.bin("arith.addi", index, values[*a]);
    }
    let offset = b.index(offset as i64);
    b.bin("arith.addi", index, offset)
}

/// Lower to `name(input, output, scratch)`. Intermediate results are laid out back to
/// back in `scratch`, which holds [`TensorProgram::scratch_len`] elements and is owned
/// by the caller, so an invocation performs no allocation.
pub(crate) fn lower(b: &mut Builder, program: &TensorProgram, name: &str) {
    let shapes = program.shapes().expect("validated tensor shapes");
    let vector = Type::dyn_memref(Type::F64);
    b.func(
        name,
        &[vector.clone(), vector.clone(), vector],
        &[],
        &[],
        |b, args| {
            let mut buffers = Vec::new();
            let mut offset = 0;
            for tensor in &program.inputs {
                buffers.push((args[0], offset));
                offset += program.elements(&tensor.axes).unwrap();
            }
            let mut scratch_offset = 0;
            let zero = b.index(0);
            let cell = b.alloca(Type::F64, 1);
            for (number, (step, shape)) in program.steps.iter().zip(&shapes).enumerate() {
                let (output, output_offset) = if number + 1 == shapes.len() {
                    (args[1], 0)
                } else {
                    let at = scratch_offset;
                    scratch_offset += shape.output_len;
                    (args[2], at)
                };
                b.for_n(shape.output_len as u64, |b, out| {
                    let mut values = vec![zero; program.axes.len()];
                    coordinates(b, program, out, &shape.output.axes, &mut values);
                    let initial = b.f64(0.);
                    b.store(initial, cell, zero);
                    b.for_n(shape.reduction_len as u64, |b, reduced| {
                        coordinates(b, program, reduced, &shape.reduction, &mut values);
                        let (left, left_offset) = buffers[step.left];
                        let (right, right_offset) = buffers[step.right];
                        let li = index(b, program, &shape.left.axes, &values, left_offset);
                        let ri = index(b, program, &shape.right.axes, &values, right_offset);
                        let a = b.load(left, li);
                        let c = b.load(right, ri);
                        let product = b.bin("arith.mulf", a, c);
                        let sum = b.load(cell, zero);
                        let sum = b.bin("arith.addf", sum, product);
                        b.store(sum, cell, zero);
                    });
                    let sum = b.load(cell, zero);
                    let at = b.index(output_offset as i64);
                    let at = b.bin("arith.addi", out, at);
                    b.store(sum, output, at);
                });
                buffers.push((output, output_offset));
            }
            debug_assert_eq!(Ok(scratch_offset), program.scratch_len());
            Vec::new()
        },
    );
}
