// MoE input for one token per workgroup: normalise, route, rotate.
// Router: scores = sigmoid(W x); pick the top k of scores + bias; weights are the selected scores
// normalised to sum to route_scale.
struct Params { t: u32, k: u32, route_scale: f32, eps: f32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> norm: array<f32>;
@group(0) @binding(3) var<storage, read> sg: array<f32>;
@group(0) @binding(4) var<storage, read> q: array<f32>;
@group(0) @binding(5) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
@group(0) @binding(7) var<storage, read_write> route: array<vec2<u32>>; // (expert, weight bits)
var<workgroup> ri: array<u32, 128>;
var<workgroup> sel: array<vec2<f32>, 16>; // (expert, score)

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let t = linear_wg(wid, nwg);
    if (t >= p.t) { return; }
    load_normed(lid, t * 2304u, 0u, p.eps);
    dense(lid, 0u, 128u);
    // norm holds the router bias after the 2304 norm weights
    var score = 0.0;
    var key = NEG_BIG;
    if (lid < 128u) {
        score = sigmoid(z[lid]);
        key = score + norm[2304u + lid];
    }
    for (var j = 0u; j < p.k; j++) {
        red[lid] = key;
        if (lid < 128u) { ri[lid] = lid; }
        workgroupBarrier();
        for (var s = 64u; s > 0u; s >>= 1u) {
            if (lid < s) {
                let a = red[lid];
                let b = red[lid + s];
                // ties -> lower index
                if (b > a || (b == a && ri[lid + s] < ri[lid])) { red[lid] = b; ri[lid] = ri[lid + s]; }
            }
            workgroupBarrier();
        }
        if (lid == ri[0]) {
            key = NEG_BIG;
            sel[j] = vec2<f32>(f32(lid), score);
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        var sum = 0.0;
        for (var j = 0u; j < p.k; j++) { sum += sel[j].y; }
        for (var j = 0u; j < p.k; j++) {
            route[t * p.k + j] = vec2<u32>(u32(sel[j].x), bitcast<u32>(sel[j].y / (sum + 1e-20) * p.route_scale));
        }
    }
    rotate_row(lid);
    for (var i = lid; i < 2304u; i += 256u) { y[t * 2304u + i] = v[i] * ROT_GAIN; }
}
