@group(0) @binding(0) var<storage, read> masks: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> keep: array<u32>;
@group(0) @binding(2) var<uniform> params: vec4<u32>;

@compute @workgroup_size(64)
fn maximal(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = params.x;
    let i = id.x;
    if i >= count { return; }
    let mask = masks[i];
    // Sorted distinct masks: a strict superset has a larger integer value.
    for (var j = i + 1u; j < count; j++) {
        if all((mask & masks[j]) == mask) {
            keep[i] = 0u;
            return;
        }
    }
    keep[i] = 1u;
}
