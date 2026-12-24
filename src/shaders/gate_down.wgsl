// Message gates, first half: z = down [rms(h) | rms(m)] for gates first .. first + n. The mixing in
// `gate_mix` is y = (1 - tanh(F z)) h + tanh(G z) m. Sixteen workgroups per (token, gate), four of
// the 64 outputs each. down: [gate][64][4608] f16; gates are q, k, v, mlp.
struct Params { t: u32, first: u32, n: u32, h_stride: u32, stride: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> h: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> m: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> down: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> z: array<f32>;
// squared norms of h and m, and the products of four rows with h and with m
struct Sums { sq: vec2<f32>, h: vec4<f32>, m: vec4<f32> }
var<workgroup> red: array<Sums, 128>;

fn mul(b: u32, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
    let w = down[b];
    return dot(vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)), x0) + dot(vec4<f32>(unpack2x16float(w.z), unpack2x16float(w.w)), x1);
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let id = linear_wg(wid, nwg);
    if (id >= p.t * p.n * 16u) { return; }
    let row = (id % 16u) * 4u;
    let j = id / 16u % p.n;
    let t = id / 16u / p.n;
    let g = p.first + j;
    let hb = (j * p.h_stride + t * 2304u) / 4u;
    let mb = (g * p.stride + t * 2304u) / 4u;
    let wb = (g * 64u + row) * 576u;
    var s = Sums(vec2<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    for (var i = lid; i < 288u; i += 128u) {
        let h0 = h[hb + 2u * i];
        let h1 = h[hb + 2u * i + 1u];
        let m0 = m[mb + 2u * i];
        let m1 = m[mb + 2u * i + 1u];
        s.sq += vec2<f32>(dot(h0, h0) + dot(h1, h1), dot(m0, m0) + dot(m1, m1));
        let b = wb + i;
        s.h += vec4<f32>(mul(b, h0, h1), mul(b + 576u, h0, h1), mul(b + 1152u, h0, h1), mul(b + 1728u, h0, h1));
        let c = b + 288u;
        s.m += vec4<f32>(mul(c, m0, m1), mul(c + 576u, m0, m1), mul(c + 1152u, m0, m1), mul(c + 1728u, m0, m1));
    }
    red[lid] = s;
    workgroupBarrier();
    for (var k = 64u; k > 0u; k >>= 1u) {
        if (lid < k) {
            red[lid].sq += red[lid + k].sq;
            red[lid].h += red[lid + k].h;
            red[lid].m += red[lid + k].m;
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let inv = inverseSqrt(red[0].sq / 2304.0 + vec2<f32>(p.eps));
        let o = red[0].h * inv.x + red[0].m * inv.y;
        let zb = (t * 4u + g) * 64u + row;
        z[zb] = o.x;
        z[zb + 1u] = o.y;
        z[zb + 2u] = o.z;
        z[zb + 3u] = o.w;
    }
}
