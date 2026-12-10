// One invocation per pair/triple and symmetry function. Positions have already
// been differenced in binary64, preserving translation invariance on conversion.
struct Geometry {
    a: vec4<f32>, b: vec4<f32>
}

struct Function {
    eta: f32, mu: f32, zeta: f32, lambda: f32, wide: u32, cutoff: f32
}

struct Contribution {
    left: vec4<f32>, right: vec4<f32>
}
@group(0) @binding(0) var<storage, read> geo: array<Geometry>;
@group(0) @binding(1) var<storage, read> functions: array<Function>;
@group(0) @binding(2) var<storage, read> jobs: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> out: array<Contribution>;

fn damped(f: Function, r: f32) -> vec2<f32> {
    let x = 3.141592653589793 * r / f.cutoff;
    let fc = (1.+cos(x))*.5;
    let df = -.5 * 3.141592653589793 / f.cutoff * sin(x);
    let delta = r - f.mu;
    let e = exp(-f.eta * delta * delta);
    return vec2<f32>(fc * e, e * (df-2.*f.eta * delta * fc));
}

@compute @workgroup_size(64) fn descriptor(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&jobs)) {
        return;
    }
    let job = jobs[id.x];
    let f = functions[job.y];
    let a = geo[job.x].a.xyz;
    let ra = length(a);
    let da = damped(f, ra);
    if (f.zeta == 0.) {
        out[id.x].left = vec4<f32>(da.y * a / ra, da.x);
        return;
    }
    let b = geo[job.x].b.xyz;
    let rb = length(b);
    let c = b - a;
    let rc = length(c);
    if (f.wide == 0u && rc >= f.cutoff) {
        return;
    }
    let db = damped(f, rb);
    var dc = vec2<f32>(1., 0.);
    if (f.wide == 0u) {
        dc = damped(f, rc);
    }
    let cos_theta = dot(a, b) / (ra * rb);
    let base = 1.+f.lambda * cos_theta;
    if (base <= 0.) {
        return;
    }
    let power = exp2(1.-f.zeta) * pow(base, f.zeta);
    let val = power * da.x * db.x * dc.x;
    let angular = val * f.zeta * f.lambda / base;
    let ab = angular * (b / (ra * rb) - cos_theta * a / (ra * ra));
    let ba = angular * (a / (ra * rb) - cos_theta * b / (rb * rb));
    let cross_term = power * da.x * db.x * dc.y * c / rc;
    out[id.x].left = vec4<f32>(ab + power * da.y * db.x * dc.x * a / ra - cross_term, val);
    out[id.x].right = vec4<f32>(ba + power * da.x * db.y * dc.x * b / rb + cross_term, 0.);
}
