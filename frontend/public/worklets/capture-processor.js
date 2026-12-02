/*
 * IRIS capture worklet: microphone (context rate, e.g. 48 kHz) -> anti-aliased 16 kHz mono int16 frames of 20 ms.
 * Resampling: 48-tap windowed-sinc low-pass (cutoff 7.2 kHz) followed by fractional decimation with linear
 * interpolation of the filtered signal. Each frame is posted with the context time of its last sample so the main
 * thread can stamp it on the performance clock. Also posts the input RMS level (~30 Hz) for the orb.
 */
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.outRate = 16000;
    this.ratio = sampleRate / this.outRate;
    this.passthrough = Math.abs(this.ratio - 1) < 1e-6;
    const taps = 48;
    const fc = 7200 / sampleRate;
    this.taps = new Float32Array(taps);
    let sum = 0;
    for (let i = 0; i < taps; i++) {
      const m = i - (taps - 1) / 2;
      const sinc = m === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * m) / (Math.PI * m);
      const w = 0.42 - 0.5 * Math.cos((2 * Math.PI * i) / (taps - 1)) + 0.08 * Math.cos((4 * Math.PI * i) / (taps - 1));
      this.taps[i] = sinc * w;
      sum += this.taps[i];
    }
    for (let i = 0; i < taps; i++) this.taps[i] /= sum;
    this.hist = new Float32Array(taps);
    this.hpos = 0;
    this.prev = 0;          // last filtered sample of the previous block
    this.pos = 0;           // fractional read position (relative to prev)
    this.frame = new Int16Array(320);
    this.fi = 0;
    this.levelAcc = 0;
    this.levelN = 0;
    this.enabled = true;
    this.port.onmessage = (e) => {
      if (e.data && e.data.type === "enabled") this.enabled = !!e.data.value;
    };
  }

  emit(sample, tCtx) {
    const s = Math.max(-1, Math.min(1, sample));
    this.frame[this.fi++] = s < 0 ? s * 32768 : s * 32767;
    if (this.fi === 320) {
      if (this.enabled) {
        const out = this.frame;
        this.port.postMessage({ type: "frame", pcm: out, t: tCtx }, [out.buffer]);
        this.frame = new Int16Array(320);
      }
      this.fi = 0;
    }
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || !input[0]) return true;
    const ch = input[0];
    const n = ch.length;
    const t0 = currentTime;
    for (let i = 0; i < n; i++) {
      this.levelAcc += ch[i] * ch[i];
    }
    this.levelN += n;
    if (this.levelN >= sampleRate / 30) {
      this.port.postMessage({ type: "level", rms: Math.sqrt(this.levelAcc / this.levelN) });
      this.levelAcc = 0;
      this.levelN = 0;
    }
    if (this.passthrough) {
      for (let i = 0; i < n; i++) this.emit(ch[i], t0 + (i + 1) / sampleRate);
      return true;
    }
    // filter the block
    const taps = this.taps, L = taps.length, hist = this.hist;
    const y = new Float32Array(n + 1);
    y[0] = this.prev;
    for (let i = 0; i < n; i++) {
      hist[this.hpos] = ch[i];
      this.hpos = (this.hpos + 1) % L;
      let acc = 0;
      let k = this.hpos;
      for (let j = 0; j < L; j++) {
        acc += taps[j] * hist[k];
        k = k + 1 === L ? 0 : k + 1;
      }
      y[i + 1] = acc;
    }
    // decimate: output samples at pos, pos + ratio, ... within [0, n]
    let p = this.pos;
    while (p <= n - 1e-9) {
      const i0 = Math.floor(p);
      const f = p - i0;
      const v = i0 + 1 <= n ? y[i0] + (y[i0 + 1] - y[i0]) * f : y[i0];
      this.emit(v, t0 + p / sampleRate);
      p += this.ratio;
    }
    this.pos = p - n;
    this.prev = y[n];
    return true;
  }
}

registerProcessor("iris-capture", CaptureProcessor);
