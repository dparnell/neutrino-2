// z[r] = w[row0 + r, :] . v for r < rows (rows <= 128), four threads per row.
var<workgroup> z: array<f32, 128>;
fn dense(lid: u32, row0: u32, rows: u32) {
    let part = lid % 4u;
    let len = BK * BN / 4u;
    for (var r0 = 0u; r0 < rows; r0 += THREADS / 4u) {
        let r = r0 + lid / 4u;
        var acc = 0.0;
        if (r < rows) {
            let wb = ((row0 + r) * BK * BN + part * len) / 8u;
            let vb = part * len;
            for (var i = 0u; i < len / 8u; i++) {
                let m = w[wb + i];
                let k = vb + i * 8u;
                acc += dot(vec4<f32>(unpack2x16float(m.x), unpack2x16float(m.y)), vec4<f32>(v[k], v[k + 1u], v[k + 2u], v[k + 3u]))
                     + dot(vec4<f32>(unpack2x16float(m.z), unpack2x16float(m.w)), vec4<f32>(v[k + 4u], v[k + 5u], v[k + 6u], v[k + 7u]));
            }
        }
        red[lid] = acc;
        workgroupBarrier();
        if (part == 0u && r < rows) { z[r] = red[lid] + red[lid + 1u] + red[lid + 2u] + red[lid + 3u]; }
        workgroupBarrier();
    }
}
