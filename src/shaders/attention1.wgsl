// Attention of a few query tokens; one workgroup per (token, head, range of keys), so that a
// head's keys are spread over the GPU. Partial softmax sums are merged by gate_rot.
//   logit(k) = (q . k) * scale + rs . proj[:, dist]  (second term for dist < rel_extent)
// The query and relative states are scaled per dimension and L2-clipped here (see scaled_clip).
//   tau = 1 + alpha * log(max((pos + 1) / n_floor, 1))
// proj: [t] rows of projections [q 3072 | gate 3072 | rel 384 | ..]; scales: [q 3072 | rel 384]
struct Params { seqs: u32, cap: u32, window: u32, rel_extent: u32, max_splits: u32, splits: u32,
                scale: f32, q_thr: f32, rel_thr: f32, alpha: f32, n_floor: f32, t: u32, stride: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> proj: array<f32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> kc: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> vc: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> profile: array<f32>;
@group(0) @binding(6) var<storage, read_write> part: array<f32>;
@group(0) @binding(7) var<storage, read> rows: array<vec4<u32>>;
var<workgroup> qs: array<f32, 128>;
var<workgroup> rs: array<f32, 16>;
var<workgroup> red: array<vec2<f32>, 128>;
var<workgroup> av: array<vec4<f32>, 256>;
var<workgroup> sc: array<f32, 128>;
var<workgroup> vscale: array<f32, 128>;

fn dot8(k: vec4<u32>, d: u32) -> f32 {
    return dot(vec4<f32>(unpack2x16float(k.x), unpack2x16float(k.y)), vec4<f32>(qs[d], qs[d + 1u], qs[d + 2u], qs[d + 3u]))
         + dot(vec4<f32>(unpack2x16float(k.z), unpack2x16float(k.w)), vec4<f32>(qs[d + 4u], qs[d + 5u], qs[d + 6u], qs[d + 7u]));
}

fn dot16(k: vec4<u32>, d: u32) -> f32 {
    return dot(unpack4x8snorm(k.x), vec4<f32>(qs[d], qs[d + 1u], qs[d + 2u], qs[d + 3u]))
         + dot(unpack4x8snorm(k.y), vec4<f32>(qs[d + 4u], qs[d + 5u], qs[d + 6u], qs[d + 7u]))
         + dot(unpack4x8snorm(k.z), vec4<f32>(qs[d + 8u], qs[d + 9u], qs[d + 10u], qs[d + 11u]))
         + dot(unpack4x8snorm(k.w), vec4<f32>(qs[d + 12u], qs[d + 13u], qs[d + 14u], qs[d + 15u]));
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let id = linear_wg(wid, nwg);
    let row = id / (p.splits * 24u);
    if (row >= p.t) { return; }
    let pos = rows[row].x;
    let pb = row * p.stride;
    let h = id / p.splits % 24u;
    let split = id % p.splits;
    let kvh = rows[row].y * 8u + h / 3u;
    // scale and clip the query (x) and the relative states (y)
    let qi = h * 128u + lid;
    let a = proj[pb + qi] * scales[qi];
    var r = 0.0;
    if (lid < 16u) { r = proj[pb + 6144u + h * 16u + lid] * scales[3072u + h * 16u + lid]; }
    red[lid] = vec2<f32>(a * a, r * r);
    workgroupBarrier();
    for (var k = 64u; k > 0u; k >>= 1u) {
        if (lid < k) { red[lid] += red[lid + k]; }
        workgroupBarrier();
    }
    let f = min(vec2<f32>(p.q_thr, p.rel_thr) / (sqrt(red[0]) + 1e-6), vec2<f32>(1.0)) * (1.0 + p.alpha * log(max(f32(pos + 1u) / p.n_floor, 1.0)));
    qs[lid] = a * f.x * p.scale;
    if (lid < 16u) { rs[lid] = r * f.y; }
    workgroupBarrier();

    // the ranges depend only on the token's own position, so that its sums are always rounded alike;
    // `splits` is enough for every row, and the ranges beyond a row's last key are empty
    let start = select(0u, (max(pos + 1u, p.window) - p.window) / 128u * 128u, p.window > 0u);
    let span = pos + 1u - start;
    let n = min((span + 255u) / 256u, p.max_splits);
    let split_len = ((span + n - 1u) / n + 127u) / 128u * 128u;
    let k0 = start + split * split_len;
    let k1 = min(pos + 1u, k0 + split_len);
    let col = lid / 8u; // vec4 of packed value columns
    let sub_key = lid % 8u;
    var m = NEG_BIG;
    var l = 0.0;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    for (var kb = k0; kb < k1; kb += 128u) {
        let kp = kb + lid;
        var s = NEG_BIG;
        if (kp < k1 && (p.window == 0u || pos - kp < p.window)) {
            let slot = kvh * p.cap + kp % p.cap;
            s = 0.0;
            if (KV8) {
                let b = slot * 8u;
                for (var c = 0u; c < 8u; c += 4u) {
                    let k0 = kc[b + c + 0u];
                    let k1 = kc[b + c + 1u];
                    let k2 = kc[b + c + 2u];
                    let k3 = kc[b + c + 3u];
                    s += dot16(k0, 16u * c) + dot16(k1, 16u * c + 16u) + dot16(k2, 16u * c + 32u) + dot16(k3, 16u * c + 48u);
                }
                let sb = p.seqs * p.cap * 64u + slot / 4u;
                s *= bitcast<f32>(kc[sb][slot % 4u]);
                vscale[lid] = bitcast<f32>(vc[sb][slot % 4u]);
            } else {
                let b = slot * 16u;
                for (var c = 0u; c < 16u; c += 4u) {
                    let k0 = kc[b + c + 0u];
                    let k1 = kc[b + c + 1u];
                    let k2 = kc[b + c + 2u];
                    let k3 = kc[b + c + 3u];
                    s += dot8(k0, 8u * c + 0u) + dot8(k1, 8u * c + 8u) + dot8(k2, 8u * c + 16u) + dot8(k3, 8u * c + 24u);
                }
            }
            let dist = pos - kp;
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
        acc0 *= corr;
        acc1 *= corr;
        // 16 value columns, eight threads each: every eighth key
        for (var j = sub_key; j < 128u; j += 8u) {
            let sj = sc[j];
            if (sj > -1.0e38) {
                let e = exp(sj - top);
                l += e;
                let slot = kvh * p.cap + (kb + j) % p.cap;
                if (KV8) {
                    let x = vc[slot * 8u + col / 2u];
                    let y = select(x.xy, x.zw, col % 2u == 1u);
                    let es = e * vscale[j];
                    acc0 += es * unpack4x8snorm(y.x);
                    acc1 += es * unpack4x8snorm(y.y);
                } else {
                    let x = vc[slot * 16u + col];
                    acc0 += e * vec4<f32>(unpack2x16float(x.x), unpack2x16float(x.y));
                    acc1 += e * vec4<f32>(unpack2x16float(x.z), unpack2x16float(x.w));
                }
            }
        }
        m = top;
        workgroupBarrier();
    }
    av[2u * lid] = acc0;
    av[2u * lid + 1u] = acc1;
    sc[lid] = l;
    workgroupBarrier();
    let o = id * 130u;
    if (lid == 0u) {
        part[o] = m;
        part[o + 1u] = sc[0] + sc[1] + sc[2] + sc[3] + sc[4] + sc[5] + sc[6] + sc[7];
    }
    // sum the eight partial rows of each column
    if (lid < 32u) {
        let b = lid / 2u * 16u + lid % 2u;
        let s = av[b] + av[b + 2u] + av[b + 4u] + av[b + 6u] + av[b + 8u] + av[b + 10u] + av[b + 12u] + av[b + 14u];
        for (var e = 0u; e < 4u; e++) { part[o + 2u + lid * 4u + e] = s[e]; }
    }
}
