// SwiGLU of one row: y[i] = up[i] * silu(gate[i]), x = [gate n | up n]
struct Params { n: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < p.n) { y[i] = x[p.n + i] * x[i] * sigmoid(x[i]); }
}
