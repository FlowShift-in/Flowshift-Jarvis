import { useCallback, useState } from "react";
import type { SessionConfig } from "../types/protocol";

export interface UiSettings extends SessionConfig {
  micDeviceId: string;
  speakerDeviceId: string;
  autoGainControl: boolean;
  diagnostics: boolean;
}

const KEY = "iris.settings.v1";
export const DEFAULTS: UiSettings = {
  voice: "af_heart",
  speed: 1.0,
  language: "auto",
  vad_sensitivity: "medium",
  speculative: true,
  micDeviceId: "",
  speakerDeviceId: "",
  autoGainControl: true,
  diagnostics: false,
};

function load(): UiSettings {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? { ...DEFAULTS, ...JSON.parse(raw) } : DEFAULTS;
  } catch {
    return DEFAULTS;
  }
}

export function useSettings() {
  const [settings, setSettings] = useState<UiSettings>(load);
  const update = useCallback((patch: Partial<UiSettings>) => {
    setSettings((s) => {
      const next = { ...s, ...patch };
      try {
        localStorage.setItem(KEY, JSON.stringify(next));
      } catch {
        /* storage unavailable: settings still apply for this visit */
      }
      return next;
    });
  }, []);
  return { settings, update };
}

export function sessionConfig(s: UiSettings): SessionConfig {
  return { voice: s.voice, speed: s.speed, language: s.language, vad_sensitivity: s.vad_sensitivity, speculative: s.speculative };
}
