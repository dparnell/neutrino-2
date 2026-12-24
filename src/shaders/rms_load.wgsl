// v = rmsnorm(x[base..]) * norm[nb..]
fn load_normed(lid: u32, base: u32, nb: u32, eps: f32) {
    var s = 0.0;
    for (var i = lid; i < BK * BN; i += THREADS) { let a = x[base + i]; s += a * a; }
    red[lid] = s;
    workgroupBarrier();
    for (var k = THREADS / 2u; k > 0u; k >>= 1u) {
        if (lid < k) { red[lid] += red[lid + k]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(red[0] / f32(BK * BN) + eps);
    for (var i = lid; i < BK * BN; i += THREADS) { v[i] = x[base + i] * inv * norm[nb + i]; }
    workgroupBarrier();
}
