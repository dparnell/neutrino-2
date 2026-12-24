// Block attention residual: for each token, softmax-attend with learned queries over the
// unweighted-RMS-normalised stack [blocks[slot_0..nb-1], cur] and output the mix of normed values.
//   out[q][t][:] = sum_i softmax_i(<query_q, n_i> / sqrt(D)) * n_i,   n_i = rmsnorm(v_i)
// Up to 5 stack entries and 4 queries (3 with 5 entries).
struct Params { t: u32, d: u32, nb: u32, nq: u32, slots: u32, q_off: u32, slot_stride: u32, out_stride: u32, eps: f32, cur_off: u32, row0: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> blocks: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> cur: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;
// per stack entry: <query_q, v> for q = 0..3 and <v, v>
struct Sums { qv: vec4<f32>, vv: f32 }
var<workgroup> red: array<array<Sums, 128>, 5>;
var<workgroup> mix: array<vec4<f32>, 5>;

fn val(i: u32, t: u32, d: u32) -> vec4<f32> {
    let r = (t + p.row0) * p.d;
    if (i == p.nb) { return cur[(p.cur_off + r) / 4u + d]; }
    return blocks[(((p.slots >> (4u * i)) & 0xfu) * p.slot_stride + r) / 4u + d];
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let t = linear_wg(wid, nwg);
    if (t >= p.t) { return; }
    let n = p.nb + 1u;
    let d4 = p.d / 4u;
    for (var i = 0u; i < n; i++) {
        var qv = vec4<f32>(0.0);
        var vv = 0.0;
        for (var d = lid; d < d4; d += 128u) {
            let v = val(i, t, d);
            vv += dot(v, v);
            for (var q = 0u; q < p.nq; q++) { qv[q] += dot(queries[(p.q_off + q * p.d) / 4u + d], v); }
        }
        red[i][lid].qv = qv;
        red[i][lid].vv = vv;
    }
    workgroupBarrier();
    for (var k = 64u; k > 0u; k >>= 1u) {
        if (lid < k) {
            for (var i = 0u; i < n; i++) {
                red[i][lid].qv += red[i][lid + k].qv;
                red[i][lid].vv += red[i][lid + k].vv;
            }
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let scale = inverseSqrt(f32(p.d));
        var inv: array<f32, 5>;
        var s: array<vec4<f32>, 5>;
        var m = vec4<f32>(NEG_BIG);
        for (var i = 0u; i < n; i++) {
            inv[i] = inverseSqrt(red[i][0].vv / f32(p.d) + p.eps);
            s[i] = red[i][0].qv * inv[i] * scale;
            m = max(m, s[i]);
        }
        var z = vec4<f32>(0.0);
        for (var i = 0u; i < n; i++) { s[i] = exp(s[i] - m); z += s[i]; }
        for (var i = 0u; i < n; i++) { mix[i] = s[i] / z * inv[i]; }
    }
    workgroupBarrier();
    for (var d = lid; d < d4; d += 128u) {
        var acc: array<vec4<f32>, 4>;
        for (var i = 0u; i < n; i++) {
            let v = val(i, t, d);
            for (var q = 0u; q < p.nq; q++) { acc[q] += mix[i][q] * v; }
        }
        for (var q = 0u; q < p.nq; q++) { out[(q * p.out_stride + t * p.d) / 4u + d] = acc[q]; }
    }
}
