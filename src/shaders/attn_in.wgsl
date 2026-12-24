// Attention inputs: for each token and role (q, k, v; or one shared role), normalise the source
// row, apply the role's small dense matrices to it and rotate it for the quantised projections.
//   small[t]: [sink logits 24 | low-rank z of q 32 | k conv taps 32 | v conv taps 32]
struct Params { t: u32, roles: u32, role_stride: u32, eps: f32, rows_q: u32, rows_kv: u32 }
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
    let id = linear_wg(wid, nwg);
    if (id >= p.t * p.roles) { return; }
    let t = id / p.roles;
    let role = id % p.roles;
    load_normed(lid, role * p.role_stride + t * 2304u, role * 2304u, p.eps);
    let first = select(24u + 32u * role, 0u, role == 0u);
    let rows = select(p.rows_kv, p.rows_q, role == 0u);
    dense(lid, first, rows);
    if (lid < rows) { small[t * 120u + first + lid] = z[lid]; }
    rotate_row(lid);
    for (var i = lid; i < 2304u; i += 256u) { y[id * 2304u + i] = v[i] * ROT_GAIN; }
}
