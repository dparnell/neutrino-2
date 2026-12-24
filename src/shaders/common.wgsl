// Shared helpers (prepended to every kernel).
fn f16_lo(w: u32) -> f32 { return unpack2x16float(w).x; }
fn f16_hi(w: u32) -> f32 { return unpack2x16float(w).y; }
fn linear_wg(wid: vec3<u32>, nwg: vec3<u32>) -> u32 { return wid.x + wid.y * nwg.x; }
const NEG_BIG: f32 = -3.0e38;
const POS_BIG: f32 = 3.0e38;
fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn tanh_s(x: f32) -> f32 { let c = clamp(x, -15.0, 15.0); let e = exp(2.0 * c); return (e - 1.0) / (e + 1.0); }
