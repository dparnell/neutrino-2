// Message gates, second half: y = (1 - tanh(F z)) h + tanh(G z) m, element-wise over n gates.
// fg: [gate][F 2304 | G 2304][64] f16; z: [t][gate][64] from `gate_down`.
struct Params { t: u32, first: u32, n: u32, h_stride: u32, stride: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read> m: array<f32>;
@group(0) @binding(3) var<storage, read> fg: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> z: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let i = linear_wg(wid, nwg) * 128u + lid;
    if (i >= p.t * p.n * 2304u) { return; }
    let c = i % 2304u;
    let j = i / 2304u % p.n;
    let t = i / 2304u / p.n;
    let g = p.first + j;
    let b = (g * 4608u + c) * 8u;
    let zb = (t * 4u + g) * 16u;
    var s = vec2<f32>(0.0);
    for (var e = 0u; e < 8u; e++) {
        let f = fg[b + e];
        let k = fg[b + 2304u * 8u + e];
        let z0 = z[zb + 2u * e];
        let z1 = z[zb + 2u * e + 1u];
        s += vec2<f32>(dot(vec4<f32>(unpack2x16float(f.x), unpack2x16float(f.y)), z0) + dot(vec4<f32>(unpack2x16float(f.z), unpack2x16float(f.w)), z1),
                       dot(vec4<f32>(unpack2x16float(k.x), unpack2x16float(k.y)), z0) + dot(vec4<f32>(unpack2x16float(k.z), unpack2x16float(k.w)), z1));
    }
    let r = t * 2304u + c;
    y[g * p.stride + r] = (1.0 - tanh_s(s.x)) * h[j * p.h_stride + r] + tanh_s(s.y) * m[g * p.stride + r];
}
