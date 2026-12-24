// Attention of a single query token; one workgroup per (head, range of keys), so that a head's
// keys are spread over the GPU. Partial softmax sums are merged by gate_rot.
//   logit(k) = (q . k) * scale + rs . proj[:, dist]  (second term for dist < rel_extent)
// The query and relative states are scaled per dimension and L2-clipped here (see scaled_clip).
// proj: this token's projections [q 3072 | gate 3072 | rel 384 | ..]; scales: [q 3072 | rel 384]
struct Params { pos: u32, cap: u32, window: u32, rel_extent: u32, start: u32, splits: u32, split_len: u32,
                scale: f32, q_thr: f32, rel_thr: f32, tau: f32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> proj: array<f32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> kc: array<u32>;
@group(0) @binding(4) var<storage, read> vc: array<u32>;
@group(0) @binding(5) var<storage, read> profile: array<f32>;
@group(0) @binding(6) var<storage, read_write> part: array<f32>;
var<workgroup> qs: array<f32, 128>;
var<workgroup> rs: array<f32, 16>;
var<workgroup> red: array<vec2<f32>, 128>;
var<workgroup> sc: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let h = wid.x / p.splits;
    let split = wid.x % p.splits;
    let kvh = h / 3u;
    // scale and clip the query (x) and the relative states (y)
    let qi = h * 128u + lid;
    let a = proj[qi] * scales[qi];
    var r = 0.0;
    if (lid < 16u) { r = proj[6144u + h * 16u + lid] * scales[3072u + h * 16u + lid]; }
    red[lid] = vec2<f32>(a * a, r * r);
    workgroupBarrier();
    for (var k = 64u; k > 0u; k >>= 1u) {
        if (lid < k) { red[lid] += red[lid + k]; }
        workgroupBarrier();
    }
    let f = min(vec2<f32>(p.q_thr, p.rel_thr) / (sqrt(red[0]) + 1e-6), vec2<f32>(1.0)) * p.tau;
    qs[lid] = a * f.x * p.scale;
    if (lid < 16u) { rs[lid] = r * f.y; }
    workgroupBarrier();

    let k0 = p.start + split * p.split_len;
    let k1 = min(p.pos + 1u, k0 + p.split_len);
    let col = lid / 2u;
    let half = lid % 2u;
    var m = NEG_BIG;
    var l = 0.0;
    var acc = vec2<f32>(0.0);
    for (var kb = k0; kb < k1; kb += 128u) {
        let kp = kb + lid;
        var s = NEG_BIG;
        if (kp < k1 && (p.window == 0u || p.pos - kp < p.window)) {
            let b = (kvh * p.cap + kp % p.cap) * 64u;
            s = 0.0;
            for (var c = 0u; c < 64u; c++) { s += dot(vec2<f32>(qs[2u * c], qs[2u * c + 1u]), unpack2x16float(kc[b + c])); }
            let dist = p.pos - kp;
            if (dist < p.rel_extent) {
                for (var e = 0u; e < 16u; e++) { s += rs[e] * profile[e * p.rel_extent + dist]; }
            }
        }
        sc[lid] = s;
        workgroupBarrier();
        var top = m;
        for (var j = 0u; j < 128u; j++) { top = max(top, sc[j]); }
        let corr = exp(m - top);
        l *= corr;
        acc *= corr;
        // 64 value columns, two threads each: even and odd keys
        for (var j = half; j < 128u; j += 2u) {
            let sj = sc[j];
            if (sj > -1.0e38) {
                let e = exp(sj - top);
                l += e;
                acc += e * unpack2x16float(vc[(kvh * p.cap + (kb + j) % p.cap) * 64u + col]);
            }
        }
        m = top;
        workgroupBarrier();
    }
    red[lid] = acc;
    sc[lid] = l;
    workgroupBarrier();
    let o = wid.x * 130u;
    if (lid == 0u) {
        part[o] = m;
        part[o + 1u] = sc[0] + sc[1];
    }
    if (half == 0u) {
        let s = red[lid] + red[lid + 1u];
        part[o + 2u + col * 2u] = s.x;
        part[o + 3u + col * 2u] = s.y;
    }
}
