/**
 * useIris: the client-side controller. Owns the WebSocket, the AudioEngine and all assistant UI state.
 * Fast-changing signals (audio levels) live in refs read by the orb's render loop, not in React state.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AudioEngine, MicrophoneError, type PlaybackEvent } from "../audio/AudioEngine";
import { IrisSocket, type ConnectionState } from "../services/socket";
import { updateToolPanel, type ToolEvent, type ToolPanel } from "../tool-calling/tool";
import type { ChatMessage, Flags, IrisState, MetricsSummary, ServerEvent, SystemStatus } from "../types/protocol";
import { sessionConfig, type UiSettings } from "./useSettings";

export interface LiveTranscript { turnId: number; stable: string; unstable: string; prefix: string }
export interface Notice { id: number; kind: "error" | "info"; text: string }

const WS_URL = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;
let msgId = 0;

export function useIris(settings: UiSettings) {
  const [connection, setConnection] = useState<ConnectionState>("connecting");
  const [system, setSystem] = useState<SystemStatus | null>(null);
  const [serverState, setServerState] = useState<IrisState>("READY");
  const [flags, setFlags] = useState<Flags>({ user_speaking: false, stt: false, llm: false, tts: false, speculating: false });
  const [sessionActive, setSessionActive] = useState(false);
  const [starting, setStarting] = useState(false);
  const [muted, setMuted] = useState(false);
  const [live, setLive] = useState<LiveTranscript | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [metrics, setMetrics] = useState<MetricsSummary | null>(null);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [toolPanel, setToolPanel] = useState<ToolPanel | null>(null);
  const [clientStats, setClientStats] = useState({ underruns: 0, droppedChunks: 0, bufferedMs: 0, rttMs: null as number | null });

  const socketRef = useRef<IrisSocket | null>(null);
  const audioRef = useRef<AudioEngine | null>(null);
  const endEventMs = useRef(new Map<number, number>());
  const genTurn = useRef(new Map<number, number>());
  const audibleGens = useRef(new Set<number>());
  const sessionActiveRef = useRef(false);
  const mutedRef = useRef(false);
  const settingsRef = useRef(settings);
  settingsRef.current = settings;

  const notify = useCallback((kind: Notice["kind"], text: string) => setNotice({ id: ++msgId, kind, text }), []);
  const dismissTool = useCallback(() => setToolPanel(null), []);

  // -------------------------------------------------------------- playback -> server reports
  const onPlayback = useCallback((e: PlaybackEvent) => {
    const s = socketRef.current;
    if (!s) return;
    switch (e.type) {
      case "started": {
        audibleGens.current.add(e.gen);
        const turn = genTurn.current.get(e.gen);
        s.send({ type: "playback.started", gen_id: e.gen, audible_ms: e.audibleMs, end_event_ms: turn !== undefined ? endEventMs.current.get(turn) ?? null : null });
        break;
      }
      case "progress":
        s.send({ type: "playback.progress", gen_id: e.gen, played_samples: e.played24, buffered_ms: e.bufferedMs });
        break;
      case "drained":
        s.send({ type: "playback.ended", gen_id: e.gen, played_samples: e.played24, buffered_ms: 0 });
        break;
      case "stopped":
        s.send({ type: "playback.stopped", gen_id: e.gen, stopped_ms: e.stoppedMs });
        break;
      case "underrun":
        s.send({ type: "playback.underrun", gen_id: e.gen });
        setClientStats((c) => ({ ...c, underruns: c.underruns + 1 }));
        break;
      case "overflow":
        setClientStats((c) => ({ ...c, droppedChunks: c.droppedChunks + 1 }));
        break;
    }
  }, []);

  // -------------------------------------------------------------- server events
  const onEvent = useCallback((ev: ServerEvent) => {
    const audio = audioRef.current;
    switch (ev.type) {
      case "system.status":
        setSystem(ev as unknown as SystemStatus);
        break;
      case "session.ready":
        sessionActiveRef.current = true;
        setSessionActive(true);
        setStarting(false);
        audio?.setSending(!mutedRef.current);
        break;
      case "state":
        setServerState(ev.state as IrisState);
        setFlags(ev.flags as Flags);
        break;
      case "speech.started":
        if (ev.merged_into_previous) {
          // the previous utterance continues: drop its unanswered bubbles, keep its text as the live prefix
          setMessages((m) => {
            const out = [...m];
            while (out.length && (out[out.length - 1].status === "streaming" || out[out.length - 1].role === "assistant" && !audibleGens.current.has(out[out.length - 1].genId!)))
              out.pop();
            if (out.length && out[out.length - 1].role === "user") out.pop();
            return out;
          });
        }
        setLive({ turnId: ev.turn_id!, stable: "", unstable: "", prefix: (ev.prefix_text as string) || "" });
        break;
      case "speech.aborted":
        setLive(null);
        break;
      case "stt.partial":
        setLive((l) => ({ turnId: ev.turn_id!, stable: ev.stable as string, unstable: ev.unstable as string, prefix: l && l.turnId === ev.turn_id ? l.prefix : "" }));
        break;
      case "speech.ended":
        endEventMs.current.set(ev.turn_id!, performance.timeOrigin + performance.now());
        break;
      case "stt.final":
        setLive(null);
        if (!ev.ignored && ev.text)
          setMessages((m) => [...m, { id: `u${ev.turn_id}-${++msgId}`, role: "user", text: ev.text as string, turnId: ev.turn_id!, status: "final", language: ev.language as string }]);
        break;
      case "playback.release":
        genTurn.current.set(ev.gen_id!, ev.turn_id!);
        audio?.release(ev.gen_id!);
        setMessages((m) => [...m, { id: `a${ev.gen_id}`, role: "assistant", text: "", turnId: ev.turn_id!, genId: ev.gen_id!, status: "streaming" }]);
        break;
      case "llm.delta":
        setMessages((m) => m.map((x) => (x.genId === ev.gen_id && x.role === "assistant" ? { ...x, text: x.text + (ev.delta as string) } : x)));
        break;
      case "llm.completed":
        setMessages((m) => m.map((x) => (x.genId === ev.gen_id && x.status === "streaming" ? { ...x, text: ev.text as string, status: ev.failed ? "error" : "final" } : x)));
        break;
      case "tts.done":
        audio?.done(ev.gen_id!);
        break;
      case "playback.cancel":
        audio?.cancel(ev.gen_id!);
        setToolPanel((panel) => panel?.gen_id === ev.gen_id && panel?.status === "loading" ? null : panel);
        if (!audibleGens.current.has(ev.gen_id!)) setMessages((m) => m.filter((x) => x.genId !== ev.gen_id));
        break;
      case "tool.started":
      case "tool.completed":
      case "tool.failed":
        if (sessionActiveRef.current) setToolPanel((panel) => updateToolPanel(panel, ev as unknown as ToolEvent));
        break;
      case "response.interrupted":
        setMessages((m) => m.map((x) => (x.genId === ev.gen_id ? { ...x, text: (ev.heard as string) || "", status: "interrupted" } : x)));
        break;
      case "metrics.update":
        setMetrics(ev.summary as MetricsSummary);
        break;
      case "conversation.cleared":
        setMessages([]);
        setLive(null);
        setMetrics(null);
        setToolPanel(null);
        break;
      case "error": {
        const code = ev.code as string;
        if (code === "not_ready" || code === "busy") {
          setStarting(false);
          sessionActiveRef.current = false;
          setSessionActive(false);
          audio?.stop();
        }
        notify("error", String(ev.message ?? "Unknown error"));
        break;
      }
    }
  }, [notify]);

  const onBinary = useCallback((buf: ArrayBuffer) => {
    const ok = audioRef.current?.enqueue(buf);
    if (ok === false) setClientStats((c) => ({ ...c, droppedChunks: c.droppedChunks + 1 }));
  }, []);

  // -------------------------------------------------------------- lifecycle
  useEffect(() => {
    const sock = new IrisSocket(WS_URL, onEvent, onBinary, (s, detail) => {
      setConnection(s);
      if (s !== "open" && sessionActiveRef.current) {
        // the server ends the session when the socket drops: stop audio locally too
        sessionActiveRef.current = false;
        setSessionActive(false);
        audioRef.current?.stop();
        setLive(null);
        setToolPanel((panel) => panel?.status === "loading" ? null : panel);
        notify("error", "Connection to Iris was lost. The session was stopped.");
      }
      if (s === "failed" && detail) notify("error", detail);
    });
    socketRef.current = sock;
    sock.connect();
    audioRef.current = new AudioEngine({
      autoGainControl: settingsRef.current.autoGainControl,
      onFrame: (f) => sock.sendBinary(f),
      onPlayback,
    });
    const t = window.setInterval(() => {
      setClientStats((c) => ({ ...c, bufferedMs: audioRef.current?.bufferedMs ?? 0, rttMs: sock.rttMs }));
    }, 500);
    return () => {
      window.clearInterval(t);
      sock.close();
      audioRef.current?.dispose();
    };
  }, [onEvent, onBinary, onPlayback, notify]);

  // push setting changes to a running session
  useEffect(() => {
    if (sessionActiveRef.current) socketRef.current?.send({ type: "session.update", config: sessionConfig(settings) });
  }, [settings.voice, settings.speed, settings.language, settings.vad_sensitivity, settings.speculative]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    audioRef.current?.setSpeaker(settings.speakerDeviceId);
  }, [settings.speakerDeviceId]);

  // -------------------------------------------------------------- controls
  const start = useCallback(async () => {
    const sock = socketRef.current;
    if (!sock?.isOpen) {
      notify("error", "Not connected to the Iris backend.");
      return;
    }
    setStarting(true);
    const s = settingsRef.current;
    const audio = audioRef.current!;
    audio.configure({ micDeviceId: s.micDeviceId || undefined, speakerDeviceId: s.speakerDeviceId || undefined, autoGainControl: s.autoGainControl });
    try {
      await audio.start();
    } catch (e) {
      setStarting(false);
      notify("error", e instanceof MicrophoneError ? e.message : `Audio could not start: ${String(e)}`);
      return;
    }
    mutedRef.current = false;
    setMuted(false);
    sock.send({ type: "session.start", config: sessionConfig(s) });
  }, [notify]);

  const stop = useCallback(() => {
    socketRef.current?.send({ type: "session.stop" });
    sessionActiveRef.current = false;
    setSessionActive(false);
    setStarting(false);
    audioRef.current?.stop();
    setLive(null);
    setToolPanel((panel) => panel?.status === "loading" ? null : panel);
    setMessages((m) => m.map((x) => (x.status === "streaming" ? { ...x, status: "interrupted" } : x)));
  }, []);

  const toggleMute = useCallback(() => {
    const next = !mutedRef.current;
    mutedRef.current = next;
    setMuted(next);
    audioRef.current?.setSending(!next && sessionActiveRef.current);
    socketRef.current?.send({ type: next ? "microphone.mute" : "microphone.unmute" });
    if (next) setLive(null);
  }, []);

  const clearConversation = useCallback(() => {
    socketRef.current?.send({ type: "conversation.clear" });
    setMessages([]);
    setLive(null);
  }, []);

  const retryConnection = useCallback(() => socketRef.current?.retry(), []);
  const retryLlm = useCallback(() => socketRef.current?.send({ type: "system.retry_llm" }), []);

  // the state shown to the user (client knows connection + mute instantly)
  const displayState: IrisState = useMemo(() => {
    if (connection !== "open") return connection === "failed" ? "ERROR" : "OFFLINE";
    if (!system) return "INITIALIZING";
    if (!system.finished && !system.ready) return "INITIALIZING";
    if (!system.ready) return "ERROR";
    if (!sessionActive) return "READY";
    if (muted && serverState !== "SPEAKING") return "MUTED";
    return serverState;
  }, [connection, system, sessionActive, muted, serverState]);

  return {
    connection, system, displayState, flags, sessionActive, starting, muted, live, messages, metrics, notice, toolPanel, dismissTool,
    clientStats, audioRef, start, stop, toggleMute, clearConversation, retryConnection, retryLlm,
    dismissNotice: () => setNotice(null),
  };
}
