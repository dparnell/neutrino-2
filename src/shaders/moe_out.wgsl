// MoE output: mo[t] = sum_j weight[t, j] * y[t * k + j];  cur = resid + conv(mo).
const CHANNELS: u32 = 2304u;
struct Params { t: u32, k: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read> route: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> resid: array<f32>;
@group(0) @binding(5) var<storage, read_write> hist: array<f32>;
@group(0) @binding(6) var<storage, read_write> mo: array<f32>;
@group(0) @binding(7) var<storage, read_write> cur: array<f32>;
@group(0) @binding(8) var<storage, read> rows: array<vec4<u32>>;

fn input(t: u32, c: u32) -> f32 {
    var s = 0.0;
    for (var j = t * p.k; j < (t + 1u) * p.k; j++) { s += bitcast<f32>(route[j].y) * y[j * CHANNELS + c]; }
    return s;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_wg(wid, nwg) * 256u + lid;
    if (i >= p.t * CHANNELS) { return; }
    let t = i / CHANNELS;
    let c = i % CHANNELS;
    let m = input(t, c);
    mo[i] = m;
    cur[i] = resid[i] + conv4(t, c, w[c], m) * inverseSqrt(5.0);
}
