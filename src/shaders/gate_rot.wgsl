// Attention output: gate each token's row, then rotate it for the output projection (first workgroup
// of a token) or apply that projection's low-rank input matrix (`slices` more, eight rows each).
//   splits == 0: a = attention output [t][3072]
//   splits > 0 (one token): a = split partials [head * splits + s][130] = (m, l, acc[128]), merged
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

fn merged(i: u32) -> f32 {
    let h = i / 128u;
    let base = h * p.splits * 130u;
    let sink = small[h];
    var mx = sink;
    for (var s = 0u; s < p.splits; s++) { mx = max(mx, a[base + s * 130u]); }
    var l = exp(sink - mx);
    var acc = 0.0;
    for (var s = 0u; s < p.splits; s++) {
        let b = base + s * 130u;
        let m = a[b];
        let ls = a[b + 1u];
        let x = a[b + 2u + i % 128u];
        let f = exp(m - mx);
        l += ls * f;
        acc += x * f;
    }
    return acc / l;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let id = linear_wg(wid, nwg);
    let per = 1u + p.slices;
    if (id >= p.t * per) { return; }
    let t = id / per;
    let part = id % per;
    for (var i = lid; i < 3072u; i += 256u) {
        var o = 0.0;
        if (p.splits > 0u) { o = merged(i); } else { o = a[t * 3072u + i]; }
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
