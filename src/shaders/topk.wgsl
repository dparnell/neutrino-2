// Sigmoid top-k router: scores = sigmoid(logits); pick the top k of scores + bias; the weights are
// the selected scores normalised to sum to route_scale. One workgroup per token.
struct Params { t: u32, k: u32, route_scale: f32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> route: array<vec2<u32>>; // (expert, weight bits)
var<workgroup> key: array<f32, 128>;
var<workgroup> sel: array<vec2<f32>, 128>; // by rank: (expert, score)

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let t = linear_wg(wid, nwg);
    if (t >= p.t) { return; }
    let score = sigmoid(logits[t * 128u + lid]);
    let mine = score + bias[lid];
    key[lid] = mine;
    workgroupBarrier();
    // rank = number of better experts; ties go to the lower index
    var rank = 0u;
    for (var j = 0u; j < 128u; j++) {
        let o = key[j];
        rank += select(0u, 1u, o > mine || (o == mine && j < lid));
    }
    sel[rank] = vec2<f32>(f32(lid), score);
    workgroupBarrier();
    if (lid < p.k) {
        var sum = 0.0;
        for (var j = 0u; j < p.k; j++) { sum += sel[j].y; }
        route[t * p.k + lid] = vec2<u32>(u32(sel[lid].x), bitcast<u32>(sel[lid].y / (sum + 1e-20) * p.route_scale));
    }
}
