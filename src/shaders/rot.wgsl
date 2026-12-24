// Rotate activations into the basis the quantised matrices are stored in:
//   y = (Q kron H_n / sqrt(n)) (sg * x),   row width k * n
// One workgroup per (row, output block): mix the k input blocks with Q, then a fast
// Walsh-Hadamard transform in workgroup memory. n is 128, 256 or 1024.
struct Params { t: u32, k: u32, n: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> sg: array<f32>;
@group(0) @binding(3) var<storage, read> q: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> v: array<f32, 1024>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let id = linear_wg(wid, nwg);
    if (id >= p.t * p.k) { return; }
    let a = id % p.k;
    let row = id / p.k * p.k * p.n;
    for (var i = lid; i < p.n; i += 256u) {
        var s = 0.0;
        for (var b = 0u; b < p.k; b++) { s += q[a * p.k + b] * sg[b * p.n + i] * x[row + b * p.n + i]; }
        v[i] = s;
    }
    workgroupBarrier();
    var h = 1u;
    if ((p.n & 0x555u) == 0u) {
        // odd power of two: one radix-2 stage first
        for (var j = lid; j < p.n / 2u; j += 256u) {
            let c = v[2u * j];
            let d = v[2u * j + 1u];
            v[2u * j] = c + d;
            v[2u * j + 1u] = c - d;
        }
        workgroupBarrier();
        h = 2u;
    }
    for (; h < p.n; h *= 4u) {
        for (var j = lid; j < p.n / 4u; j += 256u) {
            let i = j / h * h * 4u + j % h;
            let c0 = v[i];
            let c1 = v[i + h];
            let c2 = v[i + 2u * h];
            let c3 = v[i + 3u * h];
            let s0 = c0 + c1;
            let d0 = c0 - c1;
            let s1 = c2 + c3;
            let d1 = c2 - c3;
            v[i] = s0 + s1;
            v[i + h] = d0 + d1;
            v[i + 2u * h] = s0 - s1;
            v[i + 3u * h] = d0 - d1;
        }
        workgroupBarrier();
    }
    let g = inverseSqrt(f32(p.n));
    for (var i = lid; i < p.n; i += 256u) { y[row + a * p.n + i] = v[i] * g; }
}
