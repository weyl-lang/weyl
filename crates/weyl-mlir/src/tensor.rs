//! Staged row-major tensor contraction lowering.
use crate::ir::{Builder, Type, ValueId};
use weyl_tir::tensor::TensorProgram;

type Level = (u64, [i64; 3]);

/// Nested `scf.for` loops, each advancing the left, right and output element offsets
/// by its strides.
fn nest(
    b: &mut Builder,
    levels: &[Level],
    offsets: [ValueId; 3],
    body: &mut dyn FnMut(&mut Builder, [ValueId; 3]),
) {
    let Some((&(trips, strides), rest)) = levels.split_first() else {
        body(b, offsets);
        return;
    };
    b.for_n(trips, |b, iv| {
        let mut inner = offsets;
        for x in 0..3 {
            if strides[x] != 0 {
                let stride = b.index(strides[x]);
                let step = b.bin("arith.muli", iv, stride);
                inner[x] = b.bin("arith.addi", offsets[x], step);
            }
        }
        nest(b, rest, inner, body);
    });
}

/// Lower to `name(input, output, scratch)`. Intermediate results are laid out back to
/// back in `scratch`, which holds [`TensorProgram::scratch_len`] elements and is owned
/// by the caller, so an invocation performs no allocation. Each step follows the loop
/// order of its [`weyl_tir::tensor::StepSchedule`] with the lane axis innermost, summing
/// into the output element in the evaluator's reduction order.
pub(crate) fn lower(
    b: &mut Builder,
    program: &TensorProgram,
    name: &str,
    schedules: &[weyl_tir::tensor::StepSchedule],
) {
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
            for (number, ((step, shape), schedule)) in
                program.steps.iter().zip(&shapes).zip(schedules).enumerate()
            {
                let (output, output_offset) = if number + 1 == shapes.len() {
                    (args[1], 0)
                } else {
                    let at = scratch_offset;
                    scratch_offset += shape.output_len;
                    (args[2], at)
                };
                let strides = [
                    program.strides(&shape.left.axes),
                    program.strides(&shape.right.axes),
                    program.strides(&shape.output.axes),
                ];
                let level = |a: usize| -> Level {
                    (
                        program.axes[a].dimension as u64,
                        [0, 1, 2].map(|x| strides[x][a] as i64),
                    )
                };
                let outer: Vec<_> = schedule.outer.iter().map(|&a| level(a)).collect();
                let mut blocks = vec![(outer, Vec::<Level>::new(), [0i64; 3])];
                for tile in [schedule.row, schedule.lane].into_iter().flatten() {
                    let (dim, strides) = level(tile.axis);
                    let size = tile.size as u64;
                    let mut next = Vec::new();
                    for (mut outer, mut inner, offset) in blocks {
                        if dim % size != 0 {
                            let mut tail = inner.clone();
                            tail.push((dim % size, strides));
                            next.push((
                                outer.clone(),
                                tail,
                                [0, 1, 2]
                                    .map(|i| offset[i] + (dim - dim % size) as i64 * strides[i]),
                            ));
                        }
                        outer.push((dim / size, strides.map(|s| s * size as i64)));
                        inner.push((size, strides));
                        next.push((outer, inner, offset));
                    }
                    blocks = next;
                }
                let reduction: Vec<Level> = shape.reduction.iter().map(|&a| level(a)).collect();
                let (left, left_offset) = buffers[step.left];
                let (right, right_offset) = buffers[step.right];
                for (outer, lane, delta) in blocks {
                    let start = [0, 1, 2].map(|i| {
                        b.index([left_offset, right_offset, output_offset][i] as i64 + delta[i])
                    });
                    nest(b, &outer, start, &mut |b, offsets| {
                        nest(b, &lane, offsets, &mut |b, o| {
                            let zero = b.f64(0.);
                            b.store(zero, output, o[2]);
                        });
                        nest(b, &reduction, offsets, &mut |b, offsets| {
                            nest(b, &lane, offsets, &mut |b, o| {
                                let a = b.load(left, o[0]);
                                let c = b.load(right, o[1]);
                                let product = b.bin("arith.mulf", a, c);
                                let sum = b.load(output, o[2]);
                                let sum = b.bin("arith.addf", sum, product);
                                b.store(sum, output, o[2]);
                            });
                        });
                    });
                }
                buffers.push((output, output_offset));
            }
            debug_assert_eq!(Ok(scratch_offset), program.scratch_len());
            Vec::new()
        },
    );
}
