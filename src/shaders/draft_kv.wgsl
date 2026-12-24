// Keys (RMS-normalised per head, rotary positions) and values of the draft head, stored as packed
// f16 [seq][kv_head][cap][64] u32 at pos % cap. One workgroup per (row, k or v, head).
// norm: [128 key scales | 64 rotary frequencies]
struct Params { t: u32, cap: u32, x_stride: u32, x_off: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> norm: array<f32>;
@group(0) @binding(3) var<storage, read_write> kc: array<u32>;
@group(0) @binding(4) var<storage, read_write> vc: array<u32>;
@group(0) @binding(5) var<storage, read> rows: array<vec4<u32>>;
var<workgroup> v: array<f32, 128>;
var<workgroup> red: array<f32, 128>;

fn rotated(i: u32, pos: f32) -> f32 {
    let a = pos * norm[128u + i % 64u];
    if (i < 64u) { return v[i] * cos(a) - v[i + 64u] * sin(a); }
    return v[i] * cos(a) + v[i - 64u] * sin(a);
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let id = linear_wg(wid, nwg);
    let t = id / 16u;
    let hd = id % 16u;
    if (t >= p.t) { return; }
    let a = x[t * p.x_stride + p.x_off + hd * 128u + lid];
    red[lid] = a * a;
    workgroupBarrier();
    for (var k = 64u; k > 0u; k >>= 1u) {
        if (lid < k) { red[lid] += red[lid + k]; }
        workgroupBarrier();
    }
    let g = inverseSqrt(red[0] / 128.0 + p.eps);
    v[lid] = select(a, a * g * norm[lid], hd < 8u);
    workgroupBarrier();
    if (lid >= 64u) { return; }
    let pos = rows[t].x;
    let o = ((rows[t].y * 8u + hd % 8u) * p.cap + pos % p.cap) * 64u + lid;
    if (hd < 8u) {
        kc[o] = pack2x16float(vec2<f32>(rotated(2u * lid, f32(pos)), rotated(2u * lid + 1u, f32(pos))));
    } else {
        vc[o] = pack2x16float(vec2<f32>(v[2u * lid], v[2u * lid + 1u]));
    }
}
