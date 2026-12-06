export type ToolName = "weather" | "news" | "youtube";

export interface ForecastDay { date: string; code: number; high: number; low: number }

export interface Weather {
  location: string;
  local_time: string;
  temperature: number;
  feels_like: number;
  humidity: number;
  wind_speed: number;
  code: number;
  is_day: boolean;
  forecast: ForecastDay[];
}

export interface Article { title: string; url: string; publisher: string; date: string | null }
export interface News { source: "gdelt" | "google"; articles: Article[] }
export interface YouTube { url: string; opened: boolean }

export type ToolPayload =
  | { tool: "weather"; data: Weather }
  | { tool: "news"; data: News }
  | { tool: "youtube"; data: YouTube };

export interface ToolRequest { gen_id: number; tool: ToolName; query: string }

export type ToolEvent = ToolRequest & (
  | { type: "tool.started" }
  | { type: "tool.failed"; message: string }
  | ({ type: "tool.completed" } & ToolPayload)
);

export type ToolPanel = ToolRequest & (
  | { status: "loading" }
  | { status: "error"; message: string }
  | ({ status: "complete" } & ToolPayload)
);
