// Each node contracts a row of weighted products. Transposed incidence rows
// gather adjoints deterministically without floating-point atomics.
struct Node {
    front: u32, count: u32, back: u32, degree: u32, activation: u32
}

struct Term {
    a: u32, b: u32, weight: f32
}
@group(0) @binding(0) var<storage, read> nodes: array<Node>;
@group(0) @binding(1) var<storage, read> forward_terms: array<Term>;
@group(0) @binding(2) var<storage, read> backward_terms: array<Term>;
@group(0) @binding(3) var<storage, read_write> value: array<f32>;
@group(0) @binding(4) var<storage, read_write> derivative: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad: array<f32>;
@group(0) @binding(6) var<storage, read> level: array<u32>;
@group(0) @binding(7) var<storage, read_write> moments: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read> step: array<f32>;

fn sigmoid(x: f32) -> f32 {
    let e = exp(-abs(x));
    return select(e / (1.+e), 1./(1.+e), x >= 0.);
}

@compute @workgroup_size(64) fn forward(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&level)) {
        return;
    }
    let i = level[id.x];
    let n = nodes[i];
    var x = 0.;
    for (var k = 0u; k<n.count; k++) {
        let t = forward_terms[n.front + k];
        x += t.weight * value[t.a] * value[t.b];
    }
    var y = x;
    var d = 1.;
    switch n.activation {
        case 1u: {
            y = tanh(x);
            let e = exp(-2.*abs(x));
            d = 4.*e / ((1.+e) * (1.+e));
        }
        case 2u: {
            let s = sigmoid(x);
            y = x * s;
            d = s + x * s * sigmoid(-x);
        }
        case 3u: {
            y = sigmoid(x);
            d = y * sigmoid(-x);
        }
        default: {
        }
    }
    value[i] = y;
    derivative[i] = d;
}

@compute @workgroup_size(64) fn backward(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&level)) {
        return;
    }
    let i = level[id.x];
    let n = nodes[i];
    var x = 0.;
    for (var k = 0u; k<n.degree; k++) {
        let t = backward_terms[n.back + k];
        x += t.weight * grad[t.a] * value[t.b];
    }
    grad[i] = x * derivative[i];
}

@compute @workgroup_size(64) fn adam(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = id.x;
    if (k >= arrayLength(&moments)) {
        return;
    }
    let i = k + 1u;
    let g = grad[i];
    let old = moments[k];
    let m = .9 * old.x+.1 * g;
    let v = .999 * old.y+.001 * g * g;
    moments[k] = vec2<f32>(m, v);
    value[i] -= step[0] * (m * step[1]) / (sqrt(v * step[2]) + 1e-8);
}
