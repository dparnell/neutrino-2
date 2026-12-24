// Rotate one activation row for the output head (see `rotate_row`).
struct Params { t: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> sg: array<f32>;
@group(0) @binding(3) var<storage, read> q: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
    if (p.t != 1u) { return; }
    for (var i = lid; i < BK * BN; i += THREADS) { v[i] = x[i]; }
    workgroupBarrier();
    rotate_row(lid);
    for (var i = lid; i < BK * BN; i += THREADS) { y[i] = v[i] * ROT_GAIN; }
}
