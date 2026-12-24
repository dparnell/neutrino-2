// Group the (token, expert) assignments of a prefill chunk by expert, on the GPU:
//   sorted: assignment indices ordered by expert
//   jobs:   (expert, start in sorted, count <= batch, 0)
//   args:   indirect dispatch size, jobs * blocks workgroups
// A single workgroup. The order within an expert is arbitrary and does not affect results.
struct Params { n: u32, batch: u32, blocks: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> route: array<vec2<u32>>; // (expert, weight)
@group(0) @binding(2) var<storage, read_write> sorted: array<u32>;
@group(0) @binding(3) var<storage, read_write> jobs: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> args: array<u32>;
var<workgroup> next: array<atomic<u32>, 128>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lid: u32) {
    atomicStore(&next[lid], 0u);
    workgroupBarrier();
    for (var i = lid; i < p.n; i += 128u) { atomicAdd(&next[route[i].x], 1u); }
    workgroupBarrier();
    if (lid == 0u) {
        var start = 0u;
        var nj = 0u;
        for (var e = 0u; e < 128u; e++) {
            let c = atomicLoad(&next[e]);
            atomicStore(&next[e], start);
            for (var o = 0u; o < c; o += p.batch) {
                jobs[nj] = vec4<u32>(e, start + o, min(p.batch, c - o), 0u);
                nj++;
            }
            start += c;
        }
        args[0] = nj * p.blocks;
        args[1] = 1u;
        args[2] = 1u;
    }
    workgroupBarrier();
    for (var i = lid; i < p.n; i += 128u) { sorted[atomicAdd(&next[route[i].x], 1u)] = i; }
}
