alias C = vec2<f64>;

struct Gate {
    bit: u32, control: u32, kind: u32, pad: u32, phase: C
}

struct Word {
    flip: u32, z: u32, phase: u32, pad: u32
}
@group(0) @binding(0) var<storage, read_write> state: array<C>;
@group(0) @binding(1) var<storage, read> gates: array<Gate>;
@group(0) @binding(2) var<storage, read> words: array<Word>;
@group(0) @binding(3) var<storage, read_write> partial: array<f64>;
@group(0) @binding(4) var<storage, read_write> result: array<f64>;
@group(0) @binding(5) var<storage, read> input_vec: array<C>;
@group(0) @binding(6) var<storage, read_write> output_vec: array<C>;
@group(0) @binding(7) var<storage, read> weights: array<f64>;
@group(0) @binding(8) var<storage, read> scale: array<f64>;
@group(0) @binding(9) var<storage, read> offsets: array<u32>;

fn cmul(a: C, b: C) -> C {
    return C(a.x * b.x - a.y * b.y, a.y * b.x + a.x * b.y);
}

fn rotate(a: C, phase: u32) -> C {
    switch phase % 4u {
        case 1u: {
            return C(-a.y, a.x);
        }
        case 2u: {
            return -a;
        }
        case 3u: {
            return C(a.y, -a.x);
        }
        default: {
            return a;
        }
    }
}

@compute @workgroup_size(128) fn apply(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
    let dim = arrayLength(&state) / ng.z;
    let i = id.x + id.y * ng.x * 128u;
    let first = offsets[id.z];
    let end = offsets[id.z + 1u];
    if (i >= dim / 2u || first == end) {
        return;
    }
    let bit = gates[first].bit;
    let lo = id.z * dim + ((i&(bit-1u))|((i&~(bit-1u))<<1u));
    let hi = lo|bit;
    var a = state[lo];
    var b = state[hi];
    for (var j = first; j<end; j++) {
        let g = gates[j];
        if (g.control != 0u && (lo&g.control) == 0u) {
            continue;
        }
        let old = a;
        switch g.kind {
            case 0u: {
                a = (a + b) * g.phase.x;
                b = (old - b) * g.phase.x;
            }
            case 1u: {
                b = rotate(b, 1u);
            }
            case 2u: {
                b = rotate(b, 3u);
            }
            case 3u: {
                a = b;
                b = old;
            }
            case 4u: {
                a = rotate(b, 3u);
                b = rotate(old, 1u);
            }
            case 5u: {
                b = -b;
            }
            case 6u: {
                a = cmul(a, C(g.phase.x, -g.phase.y));
                b = cmul(b, g.phase);
            }
            default: {
                a = cmul(a, g.phase);
                b = cmul(b, g.phase);
            }
        }
    }
    state[lo] = a;
    state[hi] = b;
}
var<workgroup> scratch: array<f64, 64>;

fn reduce(l: u32, x: f64) -> f64 {
    scratch[l] = x;
    workgroupBarrier();
    for (var d = 32u; d>0u; d /= 2u) {
        if (l<d) {
            scratch[l] += scratch[l + d];
        }
        workgroupBarrier();
    }
    return scratch[0];
}

@compute @workgroup_size(64) fn measure(@builtin(num_workgroups) ng: vec3<u32>, @builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
    let op = words[g.y];
    let dim = arrayLength(&state) / ng.z;
    let base = g.z * dim;
    var sum = f64(0);
    for (var i = g.x * 64u + l; i<dim; i += 4096u) {
        let phase = op.phase + 2u * (countOneBits(i&op.z) % 2u);
        sum += dot(state[base + (i ^ op.flip)], rotate(state[base + i], phase));
    }
    let x = reduce(l, sum);
    if (l == 0u) {
        partial[(g.z * ng.y + g.y) * 64u + g.x] = x;
    }
}

@compute @workgroup_size(64) fn finish(@builtin(num_workgroups) ng: vec3<u32>, @builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
    let i = g.z * ng.x + g.x;
    let x = reduce(l, partial[i * 64u + l]);
    if (l == 0u) {
        result[i] = x;
    }
}

@compute @workgroup_size(128) fn taylor(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
    let i = id.x + id.y * ng.x * 128u;
    if (i >= arrayLength(&state)) {
        return;
    }
    var h = C(0);
    for (var j = 0u; j<arrayLength(&words); j++) {
        let op = words[j];
        let k = i ^ op.flip;
        h += weights[j] * rotate(input_vec[k], op.phase + 2u * (countOneBits(k&op.z) % 2u));
    }
    let term = C(h.y, -h.x) * scale[0];
    output_vec[i] = term;
    state[i] += term;
}
