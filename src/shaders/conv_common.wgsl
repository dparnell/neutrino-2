// Causal depthwise short convolution with residual, over rows starting at position pos0:
//   y[t] = (sum_lag taps[lag] * x[t - lag] + x[t]) * gain
// Rows before the chunk come from `hist`, a ring of the last 4 inputs keyed by position % 4. A
// single-row chunk stores its input there itself (its slot is not read); longer chunks use conv_hist.
fn past(t: i32, c: u32) -> f32 {
    let pos = i32(p.pos0) + t;
    if (pos < 0) { return 0.0; }
    return hist[(u32(pos) % 4u) * CHANNELS + c];
}
fn conv4(t: u32, c: u32, taps: vec4<f32>, cur: f32) -> f32 {
    var acc = taps.x * cur + cur;
    for (var lag = 1u; lag < 4u; lag++) {
        var r = 0.0;
        if (lag <= t) { r = input(t - lag, c); } else { r = past(i32(t) - i32(lag), c); }
        acc += taps[lag] * r;
    }
    if (p.t == 1u) { hist[(p.pos0 % 4u) * CHANNELS + c] = cur; }
    return acc;
}
