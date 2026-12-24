// Attention of the draft head: one query row over the keys at positions start..=pos, one
// workgroup per head. The query is RMS-normalised per head and rotated here.
// norm: [128 query scales | 64 rotary frequencies]
struct Params { pos: u32, start: u32, cap: u32, eps: f32, seq: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> norm: array<f32>;
@group(0) @binding(3) var<storage, read> kc: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> vc: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
var<workgroup> v: array<f32, 128>;
var<workgroup> qs: array<f32, 128>;
var<workgroup> red: array<f32, 128>;
var<workgroup> sc: array<f32, 128>;
var<workgroup> av: array<vec4<f32>, 256>;

fn dot8(k: vec4<u32>, d: u32) -> f32 {
    return dot(vec4<f32>(unpack2x16float(k.x), unpack2x16float(k.y)), vec4<f32>(qs[d], qs[d + 1u], qs[d + 2u], qs[d + 3u]))
         + dot(vec4<f32>(unpack2x16float(k.z), unpack2x16float(k.w)), vec4<f32>(qs[d + 4u], qs[d + 5u], qs[d + 6u], qs[d + 7u]));
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let h = wid.x;
    let kvh = p.seq * 8u + h / 3u;
    let a = x[h * 128u + lid];
    red[lid] = a * a;
    workgroupBarrier();
    for (var k = 64u; k > 0u; k >>= 1u) {
        if (lid < k) { red[lid] += red[lid + k]; }
        workgroupBarrier();
    }
    v[lid] = a * inverseSqrt(red[0] / 128.0 + p.eps) * norm[lid] * inverseSqrt(128.0);
    workgroupBarrier();
    let i = lid % 64u;
    let ang = f32(p.pos) * norm[128u + i];
    qs[lid] = select(v[i + 64u] * cos(ang) + v[i] * sin(ang), v[i] * cos(ang) - v[i + 64u] * sin(ang), lid < 64u);
    workgroupBarrier();

    let col = lid / 8u; // vec4 of packed value columns
    var m = NEG_BIG;
    var l = 0.0;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    for (var kb = p.start; kb <= p.pos; kb += 128u) {
        let kp = kb + lid;
        var s = NEG_BIG;
        if (kp <= p.pos) {
            let b = (kvh * p.cap + kp % p.cap) * 16u;
            s = 0.0;
            for (var c = 0u; c < 16u; c++) { s += dot8(kc[b + c], 8u * c); }
        }
        sc[lid] = s;
        workgroupBarrier();
        var top = m;
        for (var j = 0u; j < 128u; j++) { top = max(top, sc[j]); }
        let corr = exp(m - top);
        l *= corr;
        acc0 *= corr;
        acc1 *= corr;
        for (var j = lid % 8u; j < 128u; j += 8u) {
            let sj = sc[j];
            if (sj > -1.0e38) {
                let e = exp(sj - top);
                l += e;
                let w = vc[(kvh * p.cap + (kb + j) % p.cap) * 16u + col];
                acc0 += e * vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
                acc1 += e * vec4<f32>(unpack2x16float(w.z), unpack2x16float(w.w));
            }
        }
        m = top;
        workgroupBarrier();
    }
    av[2u * lid] = acc0;
    av[2u * lid + 1u] = acc1;
    sc[lid] = l;
    workgroupBarrier();
    if (lid < 32u) {
        let b = lid / 2u * 16u + lid % 2u;
        let z = sc[0] + sc[1] + sc[2] + sc[3] + sc[4] + sc[5] + sc[6] + sc[7];
        let s = (av[b] + av[b + 2u] + av[b + 4u] + av[b + 6u] + av[b + 8u] + av[b + 10u] + av[b + 12u] + av[b + 14u]) / z;
        for (var e = 0u; e < 4u; e++) { y[h * 128u + lid * 4u + e] = s[e]; }
    }
}
