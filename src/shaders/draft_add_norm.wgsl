// Residual update and the next normalisation of one row:  h += d;  y = rmsnorm(h) * w
struct Params { eps: f32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> d: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> h: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
    var v: array<f32, 9>;
    var s = 0.0;
    for (var i = 0u; i < 9u; i++) {
        let a = h[i * 256u + lid] + d[i * 256u + lid];
        h[i * 256u + lid] = a;
        v[i] = a;
        s += a * a;
    }
    red[lid] = s;
    workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) {
        if (lid < k) { red[lid] += red[lid + k]; }
        workgroupBarrier();
    }
    let g = inverseSqrt(red[0] / 2304.0 + p.eps);
    for (var i = 0u; i < 9u; i++) { y[i * 256u + lid] = v[i] * g * w[i * 256u + lid]; }
}
