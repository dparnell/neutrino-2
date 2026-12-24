// MoE input: normalise each token's row, then rotate it (first workgroup of a token) or compute
// the router logits (the other 16, eight experts each).
struct Params { t: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> norm: array<f32>;
@group(0) @binding(3) var<storage, read> sg: array<f32>;
@group(0) @binding(4) var<storage, read> q: array<f32>;
@group(0) @binding(5) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
@group(0) @binding(7) var<storage, read_write> logits: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let id = linear_wg(wid, nwg);
    if (id >= p.t * 17u) { return; }
    let t = id / 17u;
    let part = id % 17u;
    load_normed(lid, t * 2304u, 0u, p.eps);
    if (part > 0u) {
        let row = (part - 1u) * ROWS;
        dense(lid, row);
        if (lid < ROWS) { logits[t * 128u + row + lid] = z[lid]; }
    } else {
        rotate_row(lid);
        for (var i = lid; i < 2304u; i += 256u) { y[t * 2304u + i] = v[i] * ROT_GAIN; }
    }
}
