// Double-double values are (leading, trailing) binary64 components.
alias DD = vec2<f64>;
// WGSL permits algebraic reassociation. The zero bit mask is a runtime
// storage input so the driver preserves each rounding point of TwoSum/TwoProd.
@group(0) @binding(10) var<storage, read> rounding_mask: array<u32>;

fn rounded(x: f64) -> f64 {
    return bitcast<f64>(bitcast<u64>(x) ^ u64(rounding_mask[0]));
}

fn add(a: DD, b: DD) -> DD {
    let s = rounded(a.x + b.x);
    let v = rounded(s - a.x);
    let t = rounded(rounded(b.x - v) + rounded(a.x - rounded(s - v))) + rounded(a.y + b.y);
    let h = rounded(s + t);
    return DD(h, rounded(t - rounded(h - s)));
}

fn high_part(x: f64) -> f64 {
    return bitcast<f64>(bitcast<u64>(x) & ~u64(0x7ffffffu));
}

fn product_error(a: f64, b: f64, p: f64) -> f64 {
    let ah = high_part(a);
    let al = rounded(a - ah);
    let bh = high_part(b);
    let bl = rounded(b - bh);
    let e = rounded(rounded(ah * bh) - p);
    return rounded(rounded(e + rounded(al * bh)) + rounded(ah * bl)) + rounded(al * bl);
}

fn mul(a: DD, b: DD) -> DD {
    let p = rounded(a.x * b.x);
    let e = rounded(product_error(a.x, b.x, p)) + rounded(rounded(a.x * b.y) + rounded(a.y * b.x));
    let h = rounded(p + e);
    return DD(h, rounded(e - rounded(h - p)));
}

fn divide_scalar(a: DD, b: f64) -> DD {
    let q = rounded(a.x / b);
    let rem = add(a, -mul(DD(q, 0), DD(b, 0)));
    return add(DD(q, 0), DD(rem.x / b, 0));
}
@group(0) @binding(0) var<storage, read> index: array<u32>;
@group(0) @binding(1) var<storage, read> layout_data: array<u32>;  // group count, then count and masks per coefficient
@group(0) @binding(11) var<storage, read> orbits: array<u32>;  // reps and lengths, shared across the parameter ray
@group(0) @binding(2) var<storage, read> weights: array<DD>;  // diagonal, roots, inverse roots, flip coefficients
@group(0) @binding(3) var<storage, read_write> v: array<DD>;
@group(0) @binding(4) var<storage, read_write> w: array<DD>;
@group(0) @binding(5) var<storage, read> page: array<DD>;
@group(0) @binding(6) var<storage, read_write> partial: array<DD>;
@group(0) @binding(7) var<storage, read_write> coeff: array<DD>;
@group(0) @binding(8) var<storage, read> args: array<u32>;  // columns or selected column
@group(0) @binding(9) var<storage, read_write> scale_max: array<f64>;
var<workgroup> scratch: array<DD, 64>;
var<workgroup> maxima: array<f64, 64>;

fn reduce(l: u32, x: DD) -> DD {
    scratch[l] = x;
    workgroupBarrier();
    for (var d = 32u; d>0u; d /= 2u) {
        if (l<d) {
            scratch[l] = add(scratch[l], scratch[l + d]);
        }
        workgroupBarrier();
    }
    return scratch[0];
}

@compute @workgroup_size(64) fn matvec(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let n = arrayLength(&v);
    if (i >= n) {
        return;
    }
    let rep = orbits[i];
    var sum = DD(0);
    var offset = 1u;
    var group = n + 512u;
    while (group<n + 512u + layout_data[0]) {
        let end = offset + 1u + layout_data[offset];
        offset++;
        var sub = DD(0);
        while (offset<end) {
            let mapped = index[rep ^ layout_data[offset]];
            offset++;
            if (mapped != 0xffffffffu) {
                let j = mapped&0x7fffffffu;
                let inv = weights[n + 256u + orbits[n + j]];
                var term = v[j];
                if (inv.x != f64(1)) {
                    term = mul(term, inv);
                }
                if ((mapped>>31u) != 0u) {
                    sub = add(sub, -term);
                } else {
                    sub = add(sub, term);
                }
            }
        }
        sum = add(sum, mul(sub, weights[group]));
        group++;
    }
    let root = weights[n + orbits[n + i]];
    if (root.x != f64(1)) {
        sum = mul(sum, root);
    }
    w[i] = add(mul(weights[i], v[i]), sum);
}

@compute @workgroup_size(64) fn dots(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
    let n = arrayLength(&w);
    let col = g.y + args[0];
    var s = DD(0);
    for (var i = g.x * 64u + l; i<n; i += 4096u) {
        s = add(s, mul(w[i], page[col * n + i]));
    }
    let value = reduce(l, s);
    if (l == 0u) {
        partial[g.y * 64u + g.x] = value;
    }
}

@compute @workgroup_size(64) fn dots_finish(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
    let value = reduce(l, partial[g.x * 64u + l]);
    if (l == 0u) {
        coeff[g.x] = value;
    }
}

@compute @workgroup_size(64) fn subtract(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let n = arrayLength(&w);
    if (i >= n) {
        return;
    }
    var s = DD(0);
    for (var c = 0u; c<args[0]; c++) {
        s = add(s, mul(page[c * n + i], coeff[c]));
    }
    w[i] = add(w[i], -s);
}

@compute @workgroup_size(64) fn norm_parts(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
    var m = f64(0);
    for (var i = g.x * 64u + l; i<arrayLength(&w); i += 4096u) {
        m = max(m, abs(w[i].x));
    }
    maxima[l] = m;
    workgroupBarrier();
    for (var d = 32u; d>0u; d /= 2u) {
        if (l<d) {
            maxima[l] = max(maxima[l], maxima[l + d]);
        }
        workgroupBarrier();
    }
    m = maxima[0];
    var s = DD(0);
    if (m>f64(0)) {
        for (var i = g.x * 64u + l; i<arrayLength(&w); i += 4096u) {
            let y = divide_scalar(w[i], m);
            s = add(s, mul(y, y));
        }
    }
    let value = reduce(l, s);
    if (l == 0u) {
        partial[g.x] = value;
        scale_max[g.x] = m;
    }
}

@compute @workgroup_size(64) fn norm_finish(@builtin(local_invocation_index) l: u32) {
    maxima[l] = scale_max[l];
    workgroupBarrier();
    for (var d = 32u; d>0u; d /= 2u) {
        if (l<d) {
            maxima[l] = max(maxima[l], maxima[l + d]);
        }
        workgroupBarrier();
    }
    let m = maxima[0];
    var ratio = DD(0);
    if (m>f64(0)) {
        ratio = divide_scalar(DD(scale_max[l], 0), m);
    }
    let s = reduce(l, mul(partial[l], mul(ratio, ratio)));
    if (l == 0u) {
        var b = DD(0);
        var inv = DD(0);
        if (m>f64(0)) {
            let q = rounded(sqrt(s.x));
            let residual = add(s, -mul(DD(q, 0), DD(q, 0)));
            b = mul(DD(m, 0), add(DD(q, 0), DD(residual.x / (f64(2) * q), 0)));
            let hi = rounded(f64(1) / b.x);
            let remainder = add(DD(1, 0), -mul(b, DD(hi, 0)));
            inv = add(DD(hi, 0), DD(remainder.x / b.x, 0));
        }
        coeff[0] = b;
        coeff[1] = inv;
    }
}

@compute @workgroup_size(64) fn normalize_vec(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x<arrayLength(&w)) {
        v[id.x] = mul(w[id.x], coeff[1]);
    }
}
