// Attention output: gate each token's row, then rotate it for the output projection (first workgroup
// of a token) or apply that projection's low-rank input matrix (`slices` more, eight rows each).
//   splits == 0: a = attention output [t][3072]
//   splits > 0 (short chunks): a = split partials [(t * 24 + head) * splits + s][130] = (m, l, acc[128]), merged
//     with the sink logit: M = max(sink, m_s); L = exp(sink - M) + sum l_s exp(m_s - M);
//     out = sum acc_s exp(m_s - M) / L
struct Params { t: u32, splits: u32, gate_stride: u32, gate_off: u32, small_stride: u32, slices: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> proj: array<f32>;
@group(0) @binding(3) var<storage, read> sg: array<f32>;
@group(0) @binding(4) var<storage, read> q: array<f32>;
@group(0) @binding(5) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> small: array<f32>;
@group(0) @binding(7) var<storage, read_write> y: array<f32>;
@group(0) @binding(8) var<storage, read_write> lora: array<f32>;

// softmax weight of each split, per head (at most 16 splits)
var<workgroup> part_w: array<f32, 384>;
var<workgroup> part_m: array<vec2<f32>, 192>;
var<workgroup> part_l: array<vec2<f32>, 192>;

fn split_weights(lid: u32, t: u32) {
    let h = lid / 8u;
    if (h < 24u) {
        // m and l of up to 16 splits, two per thread
        let s = lid % 8u;
        let b = (t * 24u + h) * p.splits * 130u;
        let s1 = min(s, p.splits - 1u);
        let s2 = min(s + 8u, p.splits - 1u);
        let m1 = a[b + s1 * 130u];
        let l1 = a[b + s1 * 130u + 1u];
        let m2 = a[b + s2 * 130u];
        let l2 = a[b + s2 * 130u + 1u];
        // out-of-range splits repeat the last one, which leaves the maximum unchanged
        part_m[lid] = vec2<f32>(m1, m2);
        part_l[lid] = vec2<f32>(select(0.0, l1, s < p.splits), select(0.0, l2, s + 8u < p.splits));
    }
    workgroupBarrier();
    if (h < 24u) {
        let sink = small[t * p.small_stride + h];
        var mx = sink;
        for (var s = 0u; s < 8u; s++) { let m = part_m[h * 8u + s]; mx = max(mx, max(m.x, m.y)); }
        var l = exp(sink - mx);
        for (var s = 0u; s < 8u; s++) { l += dot(part_l[h * 8u + s], exp(part_m[h * 8u + s] - mx)); }
        let e = exp(part_m[lid] - mx) / l;
        part_w[h * 16u + lid % 8u] = e.x;
        part_w[h * 16u + lid % 8u + 8u] = e.y;
    }
    workgroupBarrier();
}

fn merged(i: u32, t: u32) -> f32 {
    let h = i / 128u;
    let b = (t * 24u + h) * p.splits * 130u + 2u + i % 128u;
    var acc = 0.0;
    for (var s = 0u; s < p.splits; s += 4u) {
        let last = p.splits - 1u;
        let x0 = a[b + s * 130u];
        let x1 = a[b + min(s + 1u, last) * 130u];
        let x2 = a[b + min(s + 2u, last) * 130u];
        let x3 = a[b + min(s + 3u, last) * 130u];
        let w = h * 16u + s;
        acc += x0 * part_w[w];
        if (s + 1u <= last) { acc += x1 * part_w[w + 1u]; }
        if (s + 2u <= last) { acc += x2 * part_w[w + 2u]; }
        if (s + 3u <= last) { acc += x3 * part_w[w + 3u]; }
    }
    return acc;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let id = linear_wg(wid, nwg);
    let per = 1u + p.slices;
    if (id >= p.t * per) { return; }
    let t = id / per;
    let part = id % per;
    if (p.splits > 0u) { split_weights(lid, t); }
    for (var i = lid; i < 3072u; i += 256u) {
        var o = 0.0;
        if (p.splits > 0u) { o = merged(i, t); } else { o = a[t * 3072u + i]; }
        v[i] = o * sigmoid(proj[t * p.gate_stride + p.gate_off + i]);
    }
    workgroupBarrier();
    if (part > 0u) {
        let row = (part - 1u) * ROWS;
        dense(lid, row);
        if (lid < ROWS) { lora[t * 32u + row + lid] = z[lid]; }
        return;
    }
    rotate_row(lid);
    for (var i = lid; i < 3072u; i += 256u) { y[t * 3072u + i] = v[i] * ROT_GAIN; }
}
