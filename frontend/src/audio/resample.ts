/**
 * Windowed-sinc resampler (16 taps per side, Blackman window) used to convert Iris's 24 kHz PCM to the browser's
 * actual output rate. Each phrase chunk is converted independently; phrases begin and end with short fades from the
 * server, so chunk edges carry no discontinuity. ~2-4 ms for a 3 s phrase on a laptop.
 */
const HALF = 16;

export function resample(input: Float32Array, inRate: number, outRate: number): Float32Array {
  if (inRate === outRate) return input;
  const ratio = inRate / outRate;
  const outLen = Math.floor(input.length / ratio);
  const out = new Float32Array(outLen);
  const cutoff = Math.min(1, outRate / inRate) * 0.97;
  const n = input.length;
  for (let j = 0; j < outLen; j++) {
    const t = j * ratio;
    const c = Math.floor(t);
    const frac = t - c;
    let acc = 0;
    let wsum = 0;
    for (let k = -HALF + 1; k <= HALF; k++) {
      const idx = c + k;
      const x = k - frac;
      const arg = Math.PI * x * cutoff;
      const sinc = x === 0 ? 1 : Math.sin(arg) / arg;
      const w = 0.42 + 0.5 * Math.cos((Math.PI * x) / HALF) + 0.08 * Math.cos((2 * Math.PI * x) / HALF);
      const h = sinc * (Math.abs(x) < HALF ? w : 0);
      wsum += h;
      if (idx >= 0 && idx < n) acc += input[idx] * h;
    }
    out[j] = wsum ? acc / wsum : 0;
  }
  return out;
}

export function int16ToFloat(buf: ArrayBuffer, byteOffset: number): Float32Array {
  const pcm = new Int16Array(buf, byteOffset, (buf.byteLength - byteOffset) >> 1);
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) out[i] = pcm[i] / 32768;
  return out;
}
