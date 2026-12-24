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
// per stack entry: <query_q, v> for q = 0..3, and <v, v>
var<workgroup> qv: array<array<vec4<f32>, 128>, 5>;
var<workgroup> vv: array<array<f32, 128>, 5>;
var<workgroup> mix: array<vec4<f32>, 5>;

// All stack entries at once, so that the loads overlap; absent blocks alias the first one.
fn stack(t: u32, d: u32) -> array<vec4<f32>, 5> {
    let r = (t + p.row0) * p.d;
    let s = vec4<u32>(p.slots, p.slots >> 4u, p.slots >> 8u, p.slots >> 12u) & vec4<u32>(0xfu);
    let b = (s * p.slot_stride + r) / 4u + d;
    let v0 = blocks[b.x];
    let v1 = blocks[b.y];
    let v2 = blocks[b.z];
    let v3 = blocks[b.w];
    return array<vec4<f32>, 5>(cur[(p.cur_off + r) / 4u + d], v0, v1, v2, v3);
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let t = linear_wg(wid, nwg);
    if (t >= p.t) { return; }
    let n = p.nb + 1u;
    let d4 = p.d / 4u;
    var a: array<vec4<f32>, 5>;
    var c: vec4<f32>;
    var e = 0.0;
    for (var d = lid; d < d4; d += 128u) {
        let v = stack(t, d);
        let qb = p.q_off / 4u + d;
        // rows past nq repeat the first query and are ignored below
        let last = p.nq - 1u;
        let q0 = queries[qb];
        let q1 = queries[qb + min(1u, last) * d4];
        let q2 = queries[qb + min(2u, last) * d4];
        let q3 = queries[qb + min(3u, last) * d4];
        for (var i = 0u; i < 5u; i++) { a[i] += vec4<f32>(dot(q0, v[i]), dot(q1, v[i]), dot(q2, v[i]), dot(q3, v[i])); }
        e += dot(v[0], v[0]);
        c += vec4<f32>(dot(v[1], v[1]), dot(v[2], v[2]), dot(v[3], v[3]), dot(v[4], v[4]));
    }
    for (var i = 0u; i < n; i++) { qv[i][lid] = a[i]; }
    vv[0][lid] = e;
    for (var i = 1u; i < n; i++) { vv[i][lid] = c[i - 1u]; }
    workgroupBarrier();
    for (var k = 64u; k > 0u; k >>= 1u) {
        if (lid < k) {
            for (var i = 0u; i < n; i++) {
                qv[i][lid] += qv[i][lid + k];
                vv[i][lid] += vv[i][lid + k];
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
            inv[i] = inverseSqrt(vv[i][0] / f32(p.d) + p.eps);
            s[i] = qv[i][0] * inv[i] * scale;
            m = max(m, s[i]);
        }
        var z = vec4<f32>(0.0);
        for (var i = 0u; i < n; i++) { s[i] = exp(s[i] - m); z += s[i]; }
        for (var i = 0u; i < n; i++) { mix[i] = s[i] / z * inv[i]; }
    }
    workgroupBarrier();
    for (var d = lid; d < d4; d += 128u) {
        let v = stack(t, d);
        for (var q = 0u; q < p.nq; q++) {
            var o = vec4<f32>(0.0);
            for (var i = 0u; i < n; i++) { o += mix[i][q] * v[i]; }
            out[(q * p.out_stride + t * p.d) / 4u + d] = o;
        }
    }
}
