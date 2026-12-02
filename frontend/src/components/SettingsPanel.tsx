import { AnimatePresence, motion } from "framer-motion";
import { Trash2, X } from "lucide-react";
import { useEffect, useState } from "react";
import { AudioEngine } from "../audio/AudioEngine";
import type { UiSettings } from "../hooks/useSettings";

export function SettingsPanel({ open, onClose, settings, update, onClear, sessionActive }: {
  open: boolean; onClose: () => void; settings: UiSettings; update: (p: Partial<UiSettings>) => void; onClear: () => void; sessionActive: boolean;
}) {
  const [mics, setMics] = useState<MediaDeviceInfo[]>([]);
  const [speakers, setSpeakers] = useState<MediaDeviceInfo[]>([]);
  useEffect(() => {
    if (!open || !navigator.mediaDevices?.enumerateDevices) return;
    navigator.mediaDevices.enumerateDevices().then((d) => {
      setMics(d.filter((x) => x.kind === "audioinput" && x.deviceId !== "default" && x.deviceId !== "communications"));
      setSpeakers(d.filter((x) => x.kind === "audiooutput" && x.deviceId !== "default" && x.deviceId !== "communications"));
    }).catch(() => undefined);
  }, [open, sessionActive]);
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);

  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div className="fixed inset-0 z-40 bg-void/50" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose} />
          <motion.aside role="dialog" aria-label="Settings"
            initial={{ x: 40, opacity: 0 }} animate={{ x: 0, opacity: 1 }} exit={{ x: 40, opacity: 0 }} transition={{ type: "spring", stiffness: 380, damping: 38 }}
            className="glass scroll-thin fixed inset-y-0 right-0 z-50 w-full max-w-[400px] overflow-y-auto rounded-none px-6 py-6 sm:inset-y-3 sm:right-3 sm:rounded-3xl">
            <div className="mb-6 flex items-center justify-between">
              <h2 className="font-display text-[15px] font-light tracking-[0.3em] text-ink">SETTINGS</h2>
              <button onClick={onClose} aria-label="Close settings" className="text-mute hover:text-ink"><X size={18} /></button>
            </div>

            <Section title="Audio devices">
              <Field label="Microphone" hint={sessionActive ? "Applies when the session restarts" : mics.length ? undefined : "Device names appear after microphone access is granted"}>
                <Select value={settings.micDeviceId} onChange={(v) => update({ micDeviceId: v })}
                  options={[["", "System default"], ...mics.map((m, i) => [m.deviceId, m.label || `Microphone ${i + 1}`] as [string, string])]} />
              </Field>
              <Field label="Speaker" hint={AudioEngine.speakerSelectionSupported() ? undefined : "Speaker selection is not supported in this browser"}>
                <Select value={settings.speakerDeviceId} disabled={!AudioEngine.speakerSelectionSupported()} onChange={(v) => update({ speakerDeviceId: v })}
                  options={[["", "System default"], ...speakers.map((m, i) => [m.deviceId, m.label || `Speaker ${i + 1}`] as [string, string])]} />
              </Field>
              <Toggle label="Automatic gain control" checked={settings.autoGainControl} onChange={(v) => update({ autoGainControl: v })} hint="Applies when the session restarts" />
            </Section>

            <Section title="Voice">
              <Field label="Iris's voice">
                <Segmented value={settings.voice} onChange={(v) => update({ voice: v as UiSettings["voice"] })} options={[["af_heart", "Heart · American"], ["bf_isabella", "Isabella · British"]]} />
              </Field>
              <Field label={`Speaking speed · ${settings.speed.toFixed(2)}×`}>
                <input type="range" min={0.8} max={1.25} step={0.05} value={settings.speed} onChange={(e) => update({ speed: Number(e.target.value) })} className="w-full" aria-label="Speaking speed" />
              </Field>
            </Section>

            <Section title="Listening">
              <Field label="Input language" hint="Iris always replies in English">
                <Segmented value={settings.language} onChange={(v) => update({ language: v as UiSettings["language"] })} options={[["auto", "Auto (English · Hindi · Hinglish)"], ["en", "English"]]} />
              </Field>
              <Field label="Voice detection sensitivity">
                <Segmented value={settings.vad_sensitivity} onChange={(v) => update({ vad_sensitivity: v as UiSettings["vad_sensitivity"] })} options={[["low", "Low"], ["medium", "Medium"], ["high", "High"]]} />
              </Field>
              <Toggle label="Speculative processing" hint="Starts thinking during pauses; unverified replies are never played" checked={settings.speculative} onChange={(v) => update({ speculative: v })} />
            </Section>

            <Section title="Interface">
              <Toggle label="Diagnostics panel" checked={settings.diagnostics} onChange={(v) => update({ diagnostics: v })} />
            </Section>

            <button onClick={onClear} className="mt-2 flex w-full items-center justify-center gap-2 rounded-2xl border border-err/25 py-2.5 text-[13px] text-err/90 transition hover:bg-err/10">
              <Trash2 size={14} /> Clear conversation
            </button>
            <p className="mt-5 text-[11px] leading-relaxed text-mute/70">
              Speech recognition and voice synthesis run locally on this computer. Microphone audio is never sent to Gemini or stored; the text of what you say is sent to Google Gemini to generate replies.
            </p>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="mb-6">
      <h3 className="mb-3 text-[10px] tracking-[0.22em] text-mute uppercase">{title}</h3>
      <div className="space-y-4">{children}</div>
    </section>
  );
}

function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1.5 block text-[13px] text-ink/90">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-[11px] text-mute/70">{hint}</span>}
    </label>
  );
}

function Select({ value, onChange, options, disabled }: { value: string; onChange: (v: string) => void; options: [string, string][]; disabled?: boolean }) {
  return (
    <select value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)}
      className="w-full rounded-xl border hairline bg-deep px-3 py-2 text-[13px] text-ink outline-none disabled:opacity-40">
      {options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
    </select>
  );
}

function Segmented({ value, onChange, options }: { value: string; onChange: (v: string) => void; options: [string, string][] }) {
  return (
    <div className="flex rounded-xl border hairline bg-deep p-0.5" role="radiogroup">
      {options.map(([v, l]) => (
        <button key={v} type="button" role="radio" aria-checked={value === v} onClick={() => onChange(v)}
          className={`flex-1 rounded-[10px] px-2 py-1.5 text-[12px] transition ${value === v ? "bg-surface text-cyan-2 shadow-[inset_0_0_0_1px_rgb(0_217_255/0.25)]" : "text-mute hover:text-ink"}`}>
          {l}
        </button>
      ))}
    </div>
  );
}

function Toggle({ label, hint, checked, onChange }: { label: string; hint?: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <div className="flex items-start justify-between gap-4">
      <div>
        <div className="text-[13px] text-ink/90">{label}</div>
        {hint && <div className="mt-0.5 text-[11px] text-mute/70">{hint}</div>}
      </div>
      <button role="switch" aria-checked={checked} aria-label={label} onClick={() => onChange(!checked)}
        className={`relative mt-0.5 h-5 w-9 shrink-0 rounded-full transition ${checked ? "bg-cyan/80" : "bg-surface"}`}>
        <span className={`absolute top-0.5 h-4 w-4 rounded-full bg-ink transition-all ${checked ? "left-[18px]" : "left-0.5"}`} />
      </button>
    </div>
  );
}
