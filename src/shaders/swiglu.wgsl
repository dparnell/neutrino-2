// Softcapped SwiGLU of one (token, expert) row per workgroup, rotated for the down matrix:
//   v[j] = cap_g(g) * sigmoid(g) * cap_u(u), g = h[j], u = h[1152 + j], cap_c(x) = tanh(x / c) * c
struct Params { rows: u32, gate_cap: f32, up_cap: f32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read> sg: array<f32>;
@group(0) @binding(3) var<storage, read> q: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let r = linear_wg(wid, nwg);
    if (r >= p.rows) { return; }
    for (var i = lid; i < 1152u; i += 128u) {
        let g = h[r * 2304u + i];
        let u = h[r * 2304u + 1152u + i];
        v[i] = tanh_s(g / p.gate_cap) * p.gate_cap * sigmoid(g) * tanh_s(u / p.up_cap) * p.up_cap;
    }
    workgroupBarrier();
    rotate_row(lid);
    for (var i = lid; i < 1152u; i += 128u) { y[r * 1152u + i] = v[i] * ROT_GAIN; }
}
