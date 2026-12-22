// The frozen d = 2 decoder, re-implemented in plain JavaScript:
// z (2 numbers) -> Linear(2, 32) -> ReLU -> Linear(32, 64) -> sigmoid -> 64 pixels in (0, 1).
function decode(D, z) {
  const h = D.b1.map((b, j) => Math.max(0, b + D.w1[j][0] * z[0] + D.w1[j][1] * z[1]));
  return D.b2.map((b, i) => {
    let s = b;
    for (let j = 0; j < h.length; j++) s += D.w2[i][j] * h[j];
    return 1 / (1 + Math.exp(-s));
  });
}

// Largest gap between this decoder and PyTorch's outputs saved in data.js (the probes).
function maxProbeError(data) {
  let worst = 0;
  for (const p of data.probes) {
    decode(data.decoder, p.z).forEach((v, i) => { worst = Math.max(worst, Math.abs(v - p.out[i])); });
  }
  return worst;
}

if (typeof module !== "undefined") module.exports = { decode, maxProbeError };
