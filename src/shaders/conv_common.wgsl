// Causal depthwise short convolution with residual, over rows starting at position pos0:
//   y[t] = (sum_lag taps[lag] * x[t - lag] + x[t]) * gain
// Rows before the chunk come from `hist`, a ring of the last HIST inputs keyed by position % HIST.
// Short chunks store their inputs there themselves (those slots are not read); longer ones use
// conv_hist. Because the ring outlasts a short chunk, dropping its last rows needs no undo.
fn past(t: i32, c: u32) -> f32 {
    let pos = i32(p.pos0) + t;
    if (pos < 0) { return 0.0; }
    return hist[(u32(pos) % HIST) * CHANNELS + c];
}
fn conv4(t: u32, c: u32, taps: vec4<f32>, cur: f32) -> f32 {
    var acc = taps.x * cur + cur;
    for (var lag = 1u; lag < 4u; lag++) {
        var r = 0.0;
        if (lag <= t) { r = input(t - lag, c); } else { r = past(i32(t) - i32(lag), c); }
        acc += taps[lag] * r;
    }
    if (p.t <= SHORT) { hist[((p.pos0 + t) % HIST) * CHANNELS + c] = cur; }
    return acc;
}
