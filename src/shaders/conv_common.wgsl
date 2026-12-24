// Causal depthwise short convolution with residual:
//   y[t] = (sum_lag taps[lag] * x[t - lag] + x[t]) * gain
// rows[t] = (position, sequence slot, first row of the same sequence, 0). Rows before the chunk come
// from `hist`, [slot][HIST][channel], a ring of the last HIST inputs keyed by position % HIST.
// Short chunks store their inputs there themselves (those slots are not read); longer ones use
// conv_hist. Because the ring outlasts a short chunk, dropping its last rows needs no undo.
fn hist_row(pos: u32, slot: u32) -> u32 { return (slot * HIST + pos % HIST) * CHANNELS; }
fn conv4(t: u32, c: u32, taps: vec4<f32>, cur: f32) -> f32 {
    let r0 = rows[t];
    var acc = taps.x * cur + cur;
    for (var lag = 1u; lag < 4u; lag++) {
        var r = 0.0;
        if (t >= r0.z + lag) { r = input(t - lag, c); } else if (r0.x >= lag) { r = hist[hist_row(r0.x - lag, r0.y) + c]; }
        acc += taps[lag] * r;
    }
    if (p.t <= SHORT) { hist[hist_row(r0.x, r0.y) + c] = cur; }
    return acc;
}
