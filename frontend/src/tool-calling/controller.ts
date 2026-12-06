import type { ToolEvent, ToolPanel } from "./schema";

export function updateToolPanel(panel: ToolPanel | null, event: ToolEvent): ToolPanel | null {
  if (event.type === "tool.started") return { ...event, status: "loading" };
  if (panel?.gen_id !== event.gen_id || panel.status !== "loading") return panel;
  if (event.type === "tool.failed") return { ...event, status: "error" };
  return { ...event, status: "complete" };
}
