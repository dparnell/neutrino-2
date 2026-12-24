// Rotate activation rows for the output head (see `rotate_row`): y[r] = rot(x[first + r]), r < t.
struct Params { t: u32, first: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> sg: array<f32>;
@group(0) @binding(3) var<storage, read> q: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let r = wid.x;
    if (r >= p.t) { return; }
    let xb = (p.first + r) * BK * BN;
    for (var i = lid; i < BK * BN; i += THREADS) { v[i] = x[xb + i]; }
    workgroupBarrier();
    rotate_row(lid);
    for (var i = lid; i < BK * BN; i += THREADS) { y[r * BK * BN + i] = v[i] * ROT_GAIN; }
}
