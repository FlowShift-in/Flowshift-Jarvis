/**
 * AudioEngine: microphone capture (AudioWorklet -> 16 kHz int16 20 ms frames) and Iris's persistent playback
 * pipeline (AudioWorklet), sharing one low-latency AudioContext.
 *
 * Clocks: frames and playback events are stamped on the client epoch-ms clock (performance.timeOrigin + now()).
 * Context times are converted with AudioContext.getOutputTimestamp():
 *   - audible time of a sample = its presentation time on the output device (includes the browser's output
 *     latency estimate),
 *   - capture time of a frame  = time the worklet processed it (hardware input latency is not exposed by browsers
 *     and is therefore NOT included).
 */
import { int16ToFloat, resample } from "./resample";

export type PlaybackEvent =
  | { type: "started"; gen: number; audibleMs: number }
  | { type: "progress"; gen: number; played24: number; bufferedMs: number }
  | { type: "drained"; gen: number; played24: number }
  | { type: "stopped"; gen: number; stoppedMs: number }
  | { type: "underrun"; gen: number }
  | { type: "overflow"; gen: number };

export interface AudioEngineOptions {
  micDeviceId?: string;
  speakerDeviceId?: string;
  autoGainControl: boolean;
  onFrame: (frame: ArrayBuffer) => void;
  onPlayback: (e: PlaybackEvent) => void;
}

export class MicrophoneError extends Error {
  constructor(public kind: "denied" | "notfound" | "busy" | "unsupported" | "other", message: string) {
    super(message);
  }
}

const HEADER_BYTES = 16;

export class AudioEngine {
  ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private capture: AudioWorkletNode | null = null;
  private playback: AudioWorkletNode | null = null;
  private sink: GainNode | null = null;
  private opts: AudioEngineOptions;
  private releasedGen = -1;
  private sendEnabled = false;
  micLevel = 0;
  outLevel = 0;
  bufferedMs = 0;

  constructor(opts: AudioEngineOptions) {
    this.opts = opts;
  }

  /** Device / processing options applied on the next start(). */
  configure(patch: Partial<Pick<AudioEngineOptions, "micDeviceId" | "speakerDeviceId" | "autoGainControl">>) {
    this.opts = { ...this.opts, ...patch };
  }

  static supported(): boolean {
    return typeof window !== "undefined" && !!navigator.mediaDevices?.getUserMedia && typeof AudioWorkletNode !== "undefined";
  }

  epochNow(): number {
    return performance.timeOrigin + performance.now();
  }

  /** Converts a context time to client epoch ms of presentation at the output. */
  private ctxToEpoch(t: number): number {
    const ctx = this.ctx!;
    const ts = ctx.getOutputTimestamp();
    if (ts.contextTime === undefined || ts.performanceTime === undefined || ts.performanceTime === 0) {
      return this.epochNow() + (t - ctx.currentTime) * 1000 + (ctx.outputLatency || ctx.baseLatency || 0) * 1000;
    }
    return performance.timeOrigin + ts.performanceTime + (t - ts.contextTime) * 1000;
  }

  async start(): Promise<void> {
    if (!AudioEngine.supported()) throw new MicrophoneError("unsupported", "This browser does not support AudioWorklet microphone capture.");
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          deviceId: this.opts.micDeviceId ? { exact: this.opts.micDeviceId } : undefined,
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: this.opts.autoGainControl,
        },
      });
    } catch (e) {
      const name = (e as DOMException)?.name;
      if (name === "NotAllowedError" || name === "SecurityError")
        throw new MicrophoneError("denied", "Microphone access was denied. Allow the microphone for this site in the browser's address bar, then start again.");
      if (name === "NotFoundError" || name === "OverconstrainedError")
        throw new MicrophoneError("notfound", "No microphone was found (or the selected one is unavailable).");
      if (name === "NotReadableError") throw new MicrophoneError("busy", "The microphone is in use by another application.");
      throw new MicrophoneError("other", `Could not open the microphone: ${String(e)}`);
    }
    this.stream = stream;
    if (!this.ctx || this.ctx.state === "closed") {
      this.ctx = new AudioContext({ latencyHint: "interactive" });
      await this.ctx.audioWorklet.addModule("/worklets/capture-processor.js");
      await this.ctx.audioWorklet.addModule("/worklets/playback-processor.js");
      this.playback = new AudioWorkletNode(this.ctx, "iris-playback", { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [2] });
      this.playback.port.onmessage = (e) => this.onPlaybackMessage(e.data);
      this.playback.connect(this.ctx.destination);
      this.sink = this.ctx.createGain();
      this.sink.gain.value = 0;
      this.sink.connect(this.ctx.destination);
    }
    await this.setSpeaker(this.opts.speakerDeviceId);
    if (this.ctx.state !== "running") await this.ctx.resume();
    this.source = this.ctx.createMediaStreamSource(stream);
    this.capture = new AudioWorkletNode(this.ctx, "iris-capture", { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1, channelCountMode: "explicit" });
    this.capture.port.onmessage = (e) => this.onCaptureMessage(e.data);
    this.source.connect(this.capture);
    this.capture.connect(this.sink!);           // keeps the node pulled; its output is silent
  }

  private onCaptureMessage(m: { type: string; pcm?: Int16Array; t?: number; rms?: number }) {
    if (m.type === "level") {
      this.micLevel = m.rms ?? 0;
      return;
    }
    if (m.type !== "frame" || !this.sendEnabled || !m.pcm) return;
    const ctx = this.ctx!;
    // processing time of the frame's last sample, minus 20 ms -> capture time of its first sample
    const endEpoch = this.ctxToEpoch(m.t!) - (ctx.outputLatency || 0) * 1000;
    const buf = new ArrayBuffer(8 + m.pcm.byteLength);
    new DataView(buf).setFloat64(0, endEpoch - 20, true);
    new Int16Array(buf, 8).set(m.pcm);
    this.opts.onFrame(buf);
  }

  private onPlaybackMessage(m: { type: string; gen: number; t?: number; played?: number; buffered?: number; rms?: number }) {
    const rate = this.ctx?.sampleRate ?? 48000;
    switch (m.type) {
      case "level":
        this.outLevel = m.rms ?? 0;
        break;
      case "started":
        this.opts.onPlayback({ type: "started", gen: m.gen, audibleMs: this.ctxToEpoch(m.t!) });
        break;
      case "progress":
        this.bufferedMs = ((m.buffered ?? 0) / rate) * 1000;
        this.opts.onPlayback({ type: "progress", gen: m.gen, played24: Math.round(((m.played ?? 0) * 24000) / rate), bufferedMs: this.bufferedMs });
        break;
      case "drained":
        this.bufferedMs = 0;
        this.opts.onPlayback({ type: "drained", gen: m.gen, played24: Math.round(((m.played ?? 0) * 24000) / rate) });
        break;
      case "stopped":
        this.bufferedMs = 0;
        this.opts.onPlayback({ type: "stopped", gen: m.gen, stoppedMs: this.ctxToEpoch(m.t!) });
        break;
      case "underrun":
      case "overflow":
        this.opts.onPlayback({ type: m.type, gen: m.gen } as PlaybackEvent);
        break;
    }
  }

  setSending(enabled: boolean) {
    this.sendEnabled = enabled;
    this.stream?.getAudioTracks().forEach((t) => (t.enabled = enabled));
    this.capture?.port.postMessage({ type: "enabled", value: enabled });
    if (!enabled) this.micLevel = 0;
  }

  /** A validated generation becomes the only one whose audio may play. */
  release(gen: number) {
    this.releasedGen = gen;
    this.playback?.port.postMessage({ type: "release", gen });
  }

  /** Binary frame from the server: 16-byte header + int16 PCM at 24 kHz. Returns false if dropped. */
  enqueue(buf: ArrayBuffer): boolean {
    const dv = new DataView(buf);
    if (buf.byteLength < HEADER_BYTES || dv.getUint8(0) !== 1) return false;
    const gen = dv.getUint32(4, true);
    const seq = dv.getUint32(8, true);
    const rate = dv.getUint32(12, true);
    if (gen !== this.releasedGen || !this.ctx || !this.playback) return false;
    const pcm = resample(int16ToFloat(buf, HEADER_BYTES), rate, this.ctx.sampleRate);
    this.playback.port.postMessage({ type: "chunk", gen, seq, data: pcm }, [pcm.buffer]);
    return true;
  }

  done(gen: number) {
    if (gen === this.releasedGen) this.playback?.port.postMessage({ type: "done", gen });
  }

  cancel(gen: number) {
    if (gen === this.releasedGen) this.releasedGen = -1;
    this.playback?.port.postMessage({ type: "cancel", gen });
  }

  cancelAll() {
    this.releasedGen = -1;
    this.playback?.port.postMessage({ type: "cancel", gen: -1 });
  }

  async setSpeaker(deviceId?: string) {
    const ctx = this.ctx as (AudioContext & { setSinkId?: (id: string) => Promise<void> }) | null;
    if (ctx?.setSinkId && deviceId !== undefined) {
      try {
        await ctx.setSinkId(deviceId || "");
      } catch {
        /* unsupported device: keep default output */
      }
    }
  }

  static speakerSelectionSupported(): boolean {
    return typeof AudioContext !== "undefined" && "setSinkId" in AudioContext.prototype;
  }

  /** Releases the microphone and silences playback. The context is kept for a quick restart. */
  stop() {
    this.setSending(false);
    this.cancelAll();
    try {
      this.source?.disconnect();
      this.capture?.disconnect();
    } catch {
      /* already disconnected */
    }
    this.capture?.port.close();
    this.capture = null;
    this.source = null;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.micLevel = 0;
  }

  async dispose() {
    this.stop();
    await this.ctx?.close();
    this.ctx = null;
  }
}
