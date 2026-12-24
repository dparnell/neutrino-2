// Shared by the kernels that process one whole activation row per workgroup. The including shader
// is prefixed with `BK` blocks of `BN` values (the rotation's shape) and `THREADS`, and declares
// the storage buffers `sg`, `q` (rotation) and, for `dense`, `w` (f16 matrix, BK * BN columns).
var<workgroup> v: array<f32, BK * BN>;
var<workgroup> red: array<f32, THREADS>;

// Rotate `v` in place: (Q kron H_BN / sqrt(BN)) (sg * v).
fn rotate_row(lid: u32) {
    for (var i = lid; i < BN; i += THREADS) {
        var c: array<f32, BK>;
        for (var b = 0u; b < BK; b++) { c[b] = v[b * BN + i] * sg[b * BN + i]; }
        for (var a = 0u; a < BK; a++) {
            var s = 0.0;
            for (var b = 0u; b < BK; b++) { s += q[a * BK + b] * c[b]; }
            v[a * BN + i] = s;
        }
    }
    workgroupBarrier();
    var h = 1u;
    if ((BN & 0x555u) == 0u) {
        // odd power of two: one radix-2 stage first
        for (var j = lid; j < BK * BN / 2u; j += THREADS) {
            let c = v[2u * j];
            let d = v[2u * j + 1u];
            v[2u * j] = c + d;
            v[2u * j + 1u] = c - d;
        }
        workgroupBarrier();
        h = 2u;
    }
    for (; h < BN; h *= 4u) {
        for (var j = lid; j < BK * BN / 4u; j += THREADS) {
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
}
const ROT_GAIN: f32 = ROT_GAIN_VALUE;
