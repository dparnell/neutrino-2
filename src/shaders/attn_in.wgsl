// Attention inputs: for each token and role (q, k, v; or one shared role), normalise the source
// row and rotate it for the quantised projections (first workgroups) or apply the role's small dense
// matrices to it, eight rows per workgroup.
//   small[t]: [sink logits 24 | low-rank z of q 32 | k conv taps 32 | v conv taps 32]
struct Params { t: u32, roles: u32, role_stride: u32, eps: f32, dq: u32, dkv: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> norm: array<f32>;
@group(0) @binding(3) var<storage, read> sg: array<f32>;
@group(0) @binding(4) var<storage, read> q: array<f32>;
@group(0) @binding(5) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
@group(0) @binding(7) var<storage, read_write> small: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    // per token: `roles` rotations, then `dq` dense slices for q and `dkv` for each of k and v
    let per = p.roles + p.dq + 2u * p.dkv;
    let id = linear_wg(wid, nwg);
    if (id >= p.t * per) { return; }
    let t = id / per;
    let part = id % per;
    var role = part;
    var row = 0u;
    if (part >= p.roles + p.dq) {
        let s = part - p.roles - p.dq;
        role = 1u + s / p.dkv;
        row = 24u + 32u * role + s % p.dkv * ROWS;
    } else if (part >= p.roles) {
        role = 0u;
        row = (part - p.roles) * ROWS;
    }
    load_normed(lid, role * p.role_stride + t * 2304u, role * 2304u, p.eps);
    if (part >= p.roles) {
        dense(lid, row);
        if (lid < ROWS) { small[t * 120u + row + lid] = z[lid]; }
        return;
    }
    rotate_row(lid);
    for (var i = lid; i < 2304u; i += 256u) { y[(t * p.roles + role) * 2304u + i] = v[i] * ROT_GAIN; }
}
