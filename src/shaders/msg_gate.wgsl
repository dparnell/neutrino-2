// Gated mixing of a previous pass's message into this pass's input, one (token, gate) per workgroup:
//   z = down [rms(h) | rms(m)];  y = (1 - tanh(F z)) h + tanh(G z) m
// down: [gate][64][4608], fg: [gate][F 2304 | G 2304][64], both f16. Gates are q, k, v, mlp.
struct Params { t: u32, first: u32, n: u32, h_stride: u32, stride: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> h: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> m: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> down: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> fg: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> y: array<vec4<f32>>;
var<workgroup> red: array<vec2<f32>, 256>;
var<workgroup> z: array<vec4<f32>, 16>;

fn lo(w: vec4<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }
fn hi(w: vec4<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.z), unpack2x16float(w.w)); }

fn row_dot(b: u32) -> f32 {
    var s = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let w = fg[b + i];
        s += dot(lo(w), z[2u * i]) + dot(hi(w), z[2u * i + 1u]);
    }
    return tanh_s(s);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let id = linear_wg(wid, nwg);
    if (id >= p.t * p.n) { return; }
    let t = id / p.n;
    let j = id % p.n;
    let g = p.first + j;
    let hb = (j * p.h_stride + t * 2304u) / 4u;
    let mb = (g * p.stride + t * 2304u) / 4u;
    var s = vec2<f32>(0.0);
    for (var i = lid; i < 576u; i += 256u) { s += vec2<f32>(dot(h[hb + i], h[hb + i]), dot(m[mb + i], m[mb + i])); }
    red[lid] = s;
    workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) {
        if (lid < k) { red[lid] += red[lid + k]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(red[0] / 2304.0 + vec2<f32>(p.eps));
    workgroupBarrier();
    // 64 rows of 4608, four threads per row; the first two cover h, the others m
    let part = lid % 4u;
    let wb = (g * 64u + lid / 4u) * 576u + part * 144u;
    let xb = (part % 2u) * 288u;
    var acc = 0.0;
    if (part < 2u) {
        for (var i = 0u; i < 144u; i++) { let w = down[wb + i]; acc += dot(lo(w), h[hb + xb + 2u * i]) + dot(hi(w), h[hb + xb + 2u * i + 1u]); }
        acc *= inv.x;
    } else {
        for (var i = 0u; i < 144u; i++) { let w = down[wb + i]; acc += dot(lo(w), m[mb + xb + 2u * i]) + dot(hi(w), m[mb + xb + 2u * i + 1u]); }
        acc *= inv.y;
    }
    red[lid].x = acc;
    workgroupBarrier();
    if (lid < 16u) {
        let b = lid * 16u;
        z[lid] = vec4<f32>(red[b].x + red[b + 1u].x + red[b + 2u].x + red[b + 3u].x,
                           red[b + 4u].x + red[b + 5u].x + red[b + 6u].x + red[b + 7u].x,
                           red[b + 8u].x + red[b + 9u].x + red[b + 10u].x + red[b + 11u].x,
                           red[b + 12u].x + red[b + 13u].x + red[b + 14u].x + red[b + 15u].x);
    }
    workgroupBarrier();
    for (var i = lid; i < 576u; i += 256u) {
        var f: vec4<f32>;
        var c: vec4<f32>;
        for (var e = 0u; e < 4u; e++) {
            let b = (g * 4608u + i * 4u + e) * 8u;
            f[e] = row_dot(b);
            c[e] = row_dot(b + 2304u * 8u);
        }
        y[mb + i] = (1.0 - f) * h[hb + i] + c * m[mb + i];
    }
}
