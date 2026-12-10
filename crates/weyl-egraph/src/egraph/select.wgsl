@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read_write> winners: array<u32>;
var<workgroup> best: array<u32, 64>;

// Compare length, factor sequence, then quarter turns. Zero is an idle lane.
fn cheaper(a: u32, b: u32) -> u32 {
    if a == 0u { return b; }
    if b == 0u { return a; }
    let x = data[a];
    let y = data[b];
    if data[x] != data[y] { return select(b, a, data[x] < data[y]); }
    for (var i = 0u; i < data[x]; i++) {
        let left = data[x + 2u + i];
        let right = data[y + 2u + i];
        if left != right { return select(b, a, left < right); }
    }
    return select(b, a, data[x + 1u] <= data[y + 1u]);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let start = data[group.x];
    var winner = 0u;
    for (var j = start + lane; j < data[group.x + 1u]; j += 64u) {
        winner = cheaper(winner, j);
    }
    best[lane] = winner;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if lane < stride { best[lane] = cheaper(best[lane], best[lane + stride]); }
        workgroupBarrier();
    }
    if lane == 0u { winners[group.x] = best[0] - start + 1u; }
}
