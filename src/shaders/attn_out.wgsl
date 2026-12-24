// After the output projection: resid = conv(o) + cur. At the start of a residual block, cur is
// stored in the block's slot instead and the residual starts from conv(o) alone.
const CHANNELS: u32 = 2304u;
struct Params { t: u32, boundary: u32, slot_off: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> o: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> cur: array<f32>;
@group(0) @binding(4) var<storage, read_write> hist: array<f32>;
@group(0) @binding(5) var<storage, read_write> blocks: array<f32>;
@group(0) @binding(6) var<storage, read_write> resid: array<f32>;
@group(0) @binding(7) var<storage, read> rows: array<vec4<u32>>;

fn input(t: u32, c: u32) -> f32 { return o[t * CHANNELS + c]; }

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_wg(wid, nwg) * 256u + lid;
    if (i >= p.t * CHANNELS) { return; }
    let t = i / CHANNELS;
    let c = i % CHANNELS;
    let y = conv4(t, c, w[c], input(t, c)) * inverseSqrt(5.0);
    if (p.boundary != 0u) {
        blocks[p.slot_off + i] = cur[i];
        resid[i] = y;
    } else {
        resid[i] = cur[i] + y;
    }
}
