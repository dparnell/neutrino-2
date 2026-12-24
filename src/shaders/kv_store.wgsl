// Short convolution of the projected keys and values, then normalisation (keys: L2 clip to thr;
// values: RMS norm) and storage at pos % cap. Layout: packed f16, [seq][kv_head][cap][64] u32; or with
// KV8 bytes, [seq][kv_head][cap][32] u32, then [seq][kv_head][cap] f32 scales (largest magnitude).
// One workgroup (64 threads x 2 channels) per (token, k or v, head).
const CHANNELS: u32 = 2048u;
struct Params { t: u32, seqs: u32, cap: u32, dynamic: u32, x_stride: u32, x_off: u32, thr: f32, eps: f32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> small: array<f32>;
@group(0) @binding(4) var<storage, read_write> hist: array<f32>;
@group(0) @binding(5) var<storage, read_write> kc: array<u32>;
@group(0) @binding(6) var<storage, read_write> vc: array<u32>;
@group(0) @binding(7) var<storage, read> rows: array<vec4<u32>>;
var<workgroup> red: array<vec2<f32>, 64>; // sum of squares, largest magnitude
var<workgroup> ys: array<vec2<f32>, 64>;

fn input(t: u32, c: u32) -> f32 { return x[t * p.x_stride + p.x_off + c]; }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let id = linear_wg(wid, nwg);
    if (id >= p.t * 16u) { return; }
    let t = id / 16u;
    let hd = id % 16u;
    let c = hd * 128u + lid * 2u;
    // dynamic taps: small[t][56 + head * 4 + lag], added to the static ones
    var dyn_taps = vec4<f32>(0.0);
    var gain = inverseSqrt(5.0);
    if (p.dynamic != 0u) {
        let b = t * 120u + 56u + hd * 4u;
        dyn_taps = vec4<f32>(small[b], small[b + 1u], small[b + 2u], small[b + 3u]);
        gain = 1.0 / 3.0;
    }
    let y = gain * vec2<f32>(conv4(t, c, w[c] + dyn_taps, input(t, c)), conv4(t, c + 1u, w[c + 1u] + dyn_taps, input(t, c + 1u)));
    red[lid] = vec2<f32>(dot(y, y), max(abs(y.x), abs(y.y)));
    ys[lid] = y;
    workgroupBarrier();
    for (var k = 32u; k > 0u; k >>= 1u) {
        if (lid < k) { red[lid] = vec2<f32>(red[lid].x + red[lid + k].x, max(red[lid].y, red[lid + k].y)); }
        workgroupBarrier();
    }
    let ss = red[0].x;
    let gain2 = select(inverseSqrt(ss / 128.0 + p.eps), min(p.thr / (sqrt(ss) + 1e-6), 1.0), hd < 8u);
    let slot = (rows[t].y * 8u + hd % 8u) * p.cap + rows[t].x % p.cap;
    if (KV8) {
        let top = max(red[0].y, 1e-20);
        if (lid < 32u) {
            let b = pack4x8snorm(vec4<f32>(ys[2u * lid], ys[2u * lid + 1u]) / top);
            if (hd < 8u) { kc[slot * 32u + lid] = b; } else { vc[slot * 32u + lid] = b; }
        }
        if (lid == 0u) {
            let s = bitcast<u32>(top * gain2);
            if (hd < 8u) { kc[256u * p.seqs * p.cap + slot] = s; } else { vc[256u * p.seqs * p.cap + slot] = s; }
        }
    } else if (hd < 8u) {
        kc[slot * 64u + lid] = pack2x16float(y * gain2);
    } else {
        vc[slot * 64u + lid] = pack2x16float(y * gain2);
    }
}
