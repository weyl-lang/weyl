use anyhow::Result;
use std::fmt::Write;
use weyl_tir::{
    gpu::{Compute, GpuArtifact, LowPrecision},
    tensor::{StepShape, TensorProgram},
};

fn offset(p: &TensorProgram, shape: &StepShape, strides: &[usize], out: &str, red: &str) -> String {
    let mut terms = Vec::new();
    for (name, axes) in [(out, &shape.output.axes), (red, &shape.reduction)] {
        let flat = p.strides(axes);
        for &a in axes {
            if strides[a] != 0 && p.axes[a].dimension != 1 {
                terms.push(format!(
                    "(({name} // {}) % {}) * {}",
                    flat[a], p.axes[a].dimension, strides[a]
                ));
            }
        }
    }
    if terms.is_empty() {
        "0".to_owned()
    } else {
        terms.join(" + ")
    }
}

pub fn generate(artifact: &GpuArtifact) -> Result<String> {
    let p = &artifact.plan.program;
    let policy = artifact.plan.precision;
    let acc = match policy.compute() {
        Compute::FP32 => "float32",
        Compute::FP64 => "float64",
    };
    let input = policy.input().map(|v| match v {
        LowPrecision::FP16 => "float16",
        LowPrecision::BF16 => "bfloat16",
    });
    let mut src = String::from("import tilelang.language as T\nkernels = []\n");
    let shapes = p.shapes().map_err(anyhow::Error::msg)?;
    for (kernel, step) in artifact.launches.iter().enumerate() {
        let i = step.step;
        let shape = &shapes[i];
        let s = artifact.plan.schedules[i];
        let stride = shape.output.axes.last().map_or(1, |&a| p.axes[a].dimension);
        let depth = shape.reduction_len;
        let [rows, count, cols] = step
            .sector
            .as_ref()
            .map_or([shape.output_len / stride, depth, stride], |b| b.extent);
        let [r0, k0, c0] = step.sector.as_ref().map_or([0, 0, 0], |b| b.origin);
        let end = k0 + count;
        let m = s.block_m;
        let n = s.block_n;
        let k = s.block_k;
        let tiles = cols.div_ceil(n as usize);
        let blocks = step.grid[0];
        let threads = s.threads;
        let names = ["A", "B", "C", "D"];
        let mut args = Vec::new();
        for (&id, name) in step.arguments.iter().zip(names) {
            let len = if let Some(t) = p.inputs.get(id) {
                p.elements(&t.axes).map_err(anyhow::Error::msg)?
            } else {
                shapes[id - p.inputs.len()].output_len
            };
            args.push(format!("{name}: T.Tensor(({len},), \"float64\")"));
        }
        let load = |index: usize, offset: &str| {
            let access = format!("{}[{offset}]", names[index]);
            if step.arguments[index] < p.inputs.len()
                && let Some(dtype) = input
            {
                format!("T.cast(T.cast(T.cast({access}, \"float32\"), \"{dtype}\"), \"{acc}\")")
            } else if acc == "float32" {
                format!("T.cast({access}, \"float32\")")
            } else {
                access
            }
        };
        let output = names[args.len() - 1];
        let signature = args.join(", ");
        let groups = count.div_ceil(k as usize);
        if s.reduction == weyl_tir::gpu::Reduction::TensorCore {
            let dtype = input.unwrap();
            writeln!(
                src,
                r#"@T.prim_func
def weyl_step_{kernel}({signature}):
    with T.Kernel({blocks}, threads={threads}) as bx:
        row = (bx // {tiles}) * {m}
        col = (bx % {tiles}) * {n}
        lhs = T.alloc_shared(({m}, {k}), "{dtype}")
        rhs = T.alloc_shared(({k}, {n}), "{dtype}")
        frag = T.alloc_fragment(({m}, {n}), "float32")
        T.clear(frag)
        for ko in T.serial({groups}):
            for u, v in T.Parallel({m}, {k}):
                lhs[u, v] = T.if_then_else(row + u < {rows} and ko * {k} + v < {count}, T.cast(T.cast(A[({r0} + row + u) * {depth} + {k0} + ko * {k} + v], "float32"), "{dtype}"), T.cast(0, "{dtype}"))
            for u, v in T.Parallel({k}, {n}):
                rhs[u, v] = T.if_then_else(ko * {k} + u < {count} and col + v < {cols}, T.cast(T.cast(B[({k0} + ko * {k} + u) * {stride} + {c0} + col + v], "float32"), "{dtype}"), T.cast(0, "{dtype}"))
            T.gemm(lhs, rhs, frag)
        for u, v in T.Parallel({m}, {n}):
            if row + u < {rows} and col + v < {cols}:
                C[({r0} + row + u) * {stride} + {c0} + col + v] = T.cast(frag[u, v], "float64")
kernels.append(weyl_step_{kernel})"#
            )?;
            continue;
        }
        let lhs = offset(p, shape, &step.left_strides, "o", "k");
        let rhs = offset(p, shape, &step.right_strides, "o", "k");
        let product = if let Some(side) = step.fused_input {
            let nested = &shapes[i - 1];
            let inner = nested.reduction_len;
            let tile = artifact.plan.schedules[i - 1].block_k;
            let outer = inner.div_ceil(tile as usize);
            let index = if side == 0 { &lhs } else { &rhs };
            let a = offset(p, nested, &p.strides(&nested.left.axes), "pos", "r");
            let b = offset(p, nested, &p.strides(&nested.right.axes), "pos", "r");
            let x = load(side, &a);
            let y = load(side + 1, &b);
            let mul = if side == 0 {
                format!("tmp[0] * {}", load(2, &rhs))
            } else {
                format!("{} * tmp[0]", load(0, &lhs))
            };
            format!(
                r#"pos = {index}
                        tmp = T.alloc_local((1,), "{acc}")
                        tmp[0] = T.{acc}(0)
                        for ro in T.serial({outer}):
                            for ri in T.unroll({tile}):
                                r = ro * {tile} + ri
                                if r < {inner}:
                                    tmp[0] = tmp[0] + {x} * {y}
                        acc[0] = acc[0] + {mul}"#
            )
        } else {
            format!("acc[0] = acc[0] + {} * {}", load(0, &lhs), load(1, &rhs))
        };
        writeln!(
            src,
            r#"@T.prim_func
def weyl_step_{kernel}({signature}):
    with T.Kernel({blocks}, threads={threads}) as bx:
        tid = T.get_thread_binding()
        row = (bx // {tiles}) * {m} + tid // {n}
        col = (bx % {tiles}) * {n} + tid % {n}
        acc = T.alloc_local((1,), "{acc}")
        if row < {rows} and col < {cols}:
            o = ({r0} + row) * {stride} + {c0} + col
            acc[0] = T.{acc}(0)
            for ko in T.serial({groups}):
                for ki in T.unroll({k}):
                    k = {k0} + ko * {k} + ki
                    if k < {end}:
                        {product}
            {output}[o] = T.cast(acc[0], "float64")
kernels.append(weyl_step_{kernel})"#
        )?;
    }
    Ok(src)
}
