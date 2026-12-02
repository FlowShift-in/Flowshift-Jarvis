/*
 * IRIS playback worklet: one persistent output pipeline for all of Iris's speech.
 *
 * - Ordered queue of PCM chunks (already resampled to the context rate on the main thread), each tagged with its
 *   generation id and sequence number. Only the RELEASED generation is accepted; anything else is dropped.
 * - Chunks are played back-to-back with no gaps; out-of-order chunks wait for their predecessor (bounded).
 * - cancel(gen): 6 ms fade-out, then the queue is cleared -> silence within one render quantum + fade.
 * - Reports: started (context time of the first audible sample), progress (played samples, buffered samples),
 *   drained (all audio of a finished generation played), underrun, stopped, and output RMS for the orb.
 */
class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.active = -1;
    this.queue = [];             // {seq, data, off}
    this.waiting = new Map();    // seq -> data (arrived early)
    this.nextSeq = 0;
    this.done = false;
    this.started = false;
    this.played = 0;
    this.buffered = 0;
    this.inUnderrun = false;
    this.fade = 0;               // >0 while fading out (samples remaining)
    this.fadeLen = Math.round(sampleRate * 0.006);
    this.pendingStop = false;
    this.levelAcc = 0;
    this.levelN = 0;
    this.progressN = 0;
    this.maxBuffered = sampleRate * 60;
    this.port.onmessage = (e) => this.onMessage(e.data);
  }

  reset(gen) {
    this.active = gen;
    this.queue = [];
    this.waiting.clear();
    this.nextSeq = 0;
    this.done = false;
    this.started = false;
    this.played = 0;
    this.buffered = 0;
    this.inUnderrun = false;
  }

  onMessage(m) {
    if (m.type === "release") {
      this.fade = 0;
      this.pendingStop = false;
      this.reset(m.gen);
    } else if (m.type === "chunk") {
      if (m.gen !== this.active || this.pendingStop) return;           // stale / unreleased: dropped
      if (this.buffered + m.data.length > this.maxBuffered) {
        this.port.postMessage({ type: "overflow", gen: m.gen });
        return;
      }
      this.waiting.set(m.seq, m.data);
      while (this.waiting.has(this.nextSeq)) {
        const d = this.waiting.get(this.nextSeq);
        this.waiting.delete(this.nextSeq);
        this.queue.push({ seq: this.nextSeq, data: d, off: 0 });
        this.buffered += d.length;
        this.nextSeq++;
      }
    } else if (m.type === "done") {
      if (m.gen === this.active) this.done = true;
    } else if (m.type === "cancel") {
      if (m.gen === this.active || m.gen === -1) {
        if (this.started && this.buffered > 0) {
          this.fade = this.fadeLen;
          this.pendingStop = true;
        } else {
          const g = this.active;
          this.reset(-1);
          this.port.postMessage({ type: "stopped", gen: g, t: currentTime });
        }
      }
    }
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    const ch0 = out[0];
    const n = ch0.length;
    let wrote = 0;
    for (let i = 0; i < n; i++) {
      let v = 0;
      if (this.queue.length) {
        const c = this.queue[0];
        v = c.data[c.off++];
        this.buffered--;
        this.played++;
        if (!this.started) {
          this.started = true;
          this.port.postMessage({ type: "started", gen: this.active, t: currentTime + i / sampleRate });
        }
        if (this.inUnderrun) this.inUnderrun = false;
        if (c.off >= c.data.length) this.queue.shift();
        if (this.fade > 0) {
          v *= this.fade / this.fadeLen;
          this.fade--;
          if (this.fade === 0) {
            const g = this.active;
            this.reset(-1);
            this.pendingStop = false;
            this.port.postMessage({ type: "stopped", gen: g, t: currentTime + i / sampleRate });
          }
        }
        wrote++;
      } else if (this.started && !this.done && !this.inUnderrun && this.active >= 0) {
        this.inUnderrun = true;
        this.port.postMessage({ type: "underrun", gen: this.active });
      }
      for (let c = 0; c < out.length; c++) out[c][i] = v;
      this.levelAcc += v * v;
    }
    this.levelN += n;
    if (this.levelN >= sampleRate / 30) {
      this.port.postMessage({ type: "level", rms: Math.sqrt(this.levelAcc / this.levelN) });
      this.levelAcc = 0;
      this.levelN = 0;
    }
    this.progressN += n;
    if (this.active >= 0 && this.progressN >= sampleRate / 10) {
      this.progressN = 0;
      this.port.postMessage({ type: "progress", gen: this.active, played: this.played, buffered: this.buffered });
    }
    if (this.active >= 0 && this.done && this.queue.length === 0 && this.waiting.size === 0) {
      const g = this.active;
      const played = this.played;
      this.reset(-1);
      this.port.postMessage({ type: "drained", gen: g, played });
    }
    return true;
  }
}

registerProcessor("iris-playback", PlaybackProcessor);
