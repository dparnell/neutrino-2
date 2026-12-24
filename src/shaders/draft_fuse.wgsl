// Context features of the draft head: mix four hidden states of the main model per channel, for
// each (row, layer):  y[layer][r] = rmsnorm(sum_j rmsnorm(tap_j[r]) * mix[layer][j]) * norm[layer]
// taps: [3][stride][D] followed (as `last`) by the final hidden state [t][D].
struct Params { t: u32, stride: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> taps: array<f32>;
@group(0) @binding(2) var<storage, read> last: array<f32>;
@group(0) @binding(3) var<storage, read> mix_w: array<f32>;
@group(0) @binding(4) var<storage, read> norm: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
const D: u32 = 2304u;
var<workgroup> red: array<vec4<f32>, 256>;
var<workgroup> v: array<f32, 2304>;

fn row(r: u32, i: u32) -> vec4<f32> {
    let b = r * D + i;
    return vec4<f32>(taps[b], taps[p.stride * D + b], taps[2u * p.stride * D + b], last[b]);
}
fn reduce(lid: u32) {
    workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) {
        if (lid < k) { red[lid] += red[lid + k]; }
        workgroupBarrier();
    }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let id = linear_wg(wid, nwg);
    let r = id / 3u;
    let l = id % 3u;
    if (r >= p.t) { return; }
    var s = vec4<f32>(0.0);
    for (var i = lid; i < D; i += 256u) { let a = row(r, i); s += a * a; }
    red[lid] = s;
    reduce(lid);
    let inv = inverseSqrt(red[0] / f32(D) + p.eps);
    var m = 0.0;
    for (var i = lid; i < D; i += 256u) {
        let b = l * 4u * D + i;
        let a = dot(row(r, i) * inv, vec4<f32>(mix_w[b], mix_w[b + D], mix_w[b + 2u * D], mix_w[b + 3u * D]));
        v[i] = a;
        m += a * a;
    }
    workgroupBarrier();
    red[lid] = vec4<f32>(m);
    reduce(lid);
    let g = inverseSqrt(red[0].x / f32(D) + p.eps);
    for (var i = lid; i < D; i += 256u) { y[(l * p.stride + r) * D + i] = v[i] * g * norm[l * D + i]; }
}
