// One invocation computes an output channel for one atom of a species batch.
struct Layer {
    rows: u32, cols: u32, weights: u32, bias: u32, src: u32, dst: u32, stride: u32, activation: u32
}
@group(0) @binding(0) var<storage, read> params: array<f32>;
@group(0) @binding(1) var<storage, read_write> state: array<vec2<f32>>;  // activation, derivative
@group(0) @binding(2) var<storage, read_write> adjoint: array<f32>;
@group(0) @binding(3) var<storage, read> layer: Layer;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64) fn forward(@builtin(global_invocation_id) id: vec3<u32>) {
    let atom = id.x / layer.rows;
    let row = id.x % layer.rows;
    let base = atom * layer.stride;
    if (base >= arrayLength(&state)) {
        return;
    }
    var z = params[layer.bias + row];
    for (var c = 0u; c<layer.cols; c++) {
        z += params[layer.weights + row * layer.cols + c] * state[base + layer.src + c].x;
    }
    var y = z;
    var d = 1.;
    if (layer.activation == 1u) {
        y = tanh(z);
        let e = exp(-2.*abs(z));
        d = 4.*e / ((1.+e) * (1.+e));
    }
    if (layer.activation == 2u) {
        let e = exp(-abs(z));
        let s = select(e / (1.+e), 1./(1.+e), z >= 0.);
        y = z * s;
        d = s + z * e / ((1.+e) * (1.+e));
    }
    state[base + layer.dst + row] = vec2<f32>(y, d);
}

@compute @workgroup_size(64) fn backward(@builtin(global_invocation_id) id: vec3<u32>) {
    let atom = id.x / layer.cols;
    let col = id.x % layer.cols;
    let base = atom * layer.stride;
    if (base >= arrayLength(&state)) {
        return;
    }
    var g = 0.;
    for (var row = 0u; row<layer.rows; row++) {
        let dst = base + layer.dst + row;
        g += params[layer.weights + row * layer.cols + col] * select(adjoint[dst], 1., layer.activation == 0u) * state[dst].y;
    }
    adjoint[base + layer.src + col] = g;
}

@compute @workgroup_size(64) fn collect_results(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&output)) {
        return;
    }
    let width = layer.cols + 1u;
    let atom = id.x / width;
    let col = id.x % width;
    let base = atom * layer.stride;
    if (col == 0u) {
        output[id.x] = state[base + layer.stride-1u].x;
    } else {
        output[id.x] = adjoint[base + col-1u];
    }
}
