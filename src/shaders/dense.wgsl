// Dense f16 products of the row in `v`, spread over workgroups: each computes ROWS rows,
//   z[r] = w[row0 + r, :] . v   for r < ROWS,
// so that the weights are read by many shader cores at once. Row width is BK * BN.
const ROWS: u32 = 8u;
var<workgroup> z: array<f32, ROWS>;
fn dense(lid: u32, row0: u32) {
    let r = lid % ROWS;
    let wb = (row0 + r) * (BK * BN / 8u);
    var acc = 0.0;
    for (var i = lid / ROWS; i < BK * BN / 8u; i += THREADS / ROWS) {
        let m = w[wb + i];
        let k = i * 8u;
        acc += dot(vec4<f32>(unpack2x16float(m.x), unpack2x16float(m.y)), vec4<f32>(v[k], v[k + 1u], v[k + 2u], v[k + 3u]))
             + dot(vec4<f32>(unpack2x16float(m.z), unpack2x16float(m.w)), vec4<f32>(v[k + 4u], v[k + 5u], v[k + 6u], v[k + 7u]));
    }
    red[lid] = acc;
    workgroupBarrier();
    for (var k = THREADS / 2u; k >= ROWS; k >>= 1u) {
        if (lid < k) { red[lid] += red[lid + k]; }
        workgroupBarrier();
    }
    if (lid < ROWS) { z[lid] = red[lid]; }
}
