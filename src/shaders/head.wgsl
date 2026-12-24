// logits[r][token] = cap * tanh(rows[r][row_of[token]] / cap): undo the head's row permutation.
struct Params { n: u32, cap: f32, t: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> rows: array<f32>;
@group(0) @binding(2) var<storage, read> row_of: array<u32>;
@group(0) @binding(3) var<storage, read_write> logits: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_wg(wid, nwg) * 256u + lid;
    if (i < p.n * p.t) {
        let r = i / p.n * p.n;
        logits[i] = p.cap * tanh_s(rows[r + row_of[i - r]] / p.cap);
    }
}
