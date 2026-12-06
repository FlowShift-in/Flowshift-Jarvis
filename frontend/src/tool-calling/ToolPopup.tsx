import {
  ArrowUpRight, Cloud, CloudDrizzle, CloudFog, CloudLightning, CloudMoon, CloudRain,
  CloudSnow, CloudSun, Droplets, LoaderCircle, Moon, Newspaper, Play, Sun, Thermometer, Wind, X,
} from "lucide-react";
import { useEffect } from "react";
import type { News, ToolName, ToolPanel, Weather, YouTube } from "./schema";
import "./tool-popup.css";

const tools = {
  weather: { label: "Weather", icon: CloudSun, loading: "Getting current conditions…" },
  news: { label: "News", icon: Newspaper, loading: "Finding recent headlines…" },
  youtube: { label: "YouTube search", icon: Play, loading: "Preparing your search…" },
} satisfies Record<ToolName, { label: string; icon: typeof Sun; loading: string }>;

const weekday = new Intl.DateTimeFormat(undefined, { weekday: "short", timeZone: "UTC" });
const indexedDate = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" });

function condition(code: number, isDay = true) {
  if (code === 0) return { label: "Clear skies", icon: isDay ? Sun : Moon };
  if (code === 1 || code === 2) return { label: code === 1 ? "Mostly clear" : "Partly cloudy", icon: isDay ? CloudSun : CloudMoon };
  if (code === 3) return { label: "Overcast", icon: Cloud };
  if (code === 45 || code === 48) return { label: "Fog", icon: CloudFog };
  if (code >= 95) return { label: "Thunderstorms", icon: CloudLightning };
  if ((code >= 71 && code <= 77) || code === 85 || code === 86) return { label: "Snow", icon: CloudSnow };
  if (code >= 51 && code <= 57) return { label: "Drizzle", icon: CloudDrizzle };
  return { label: code >= 80 ? "Rain showers" : "Rain", icon: CloudRain };
}

function WeatherReport({ weather }: { weather: Weather }) {
  const { label, icon: WeatherIcon } = condition(weather.code, weather.is_day);
  const currentTime = weather.local_time.split("T")[1];
  return (
    <>
      <div className="tool-weather-current" data-day={weather.is_day}>
        <h3>{weather.location}</h3>
        <div className="tool-weather-reading">
          <div className="tool-temperature">{Math.round(weather.temperature)}<span>°C</span></div>
          <WeatherIcon className="tool-weather-icon" aria-hidden="true" strokeWidth={1.15} />
        </div>
        <p>{label}{currentTime && <span> · {currentTime} local</span>}</p>
      </div>
      <dl className="tool-weather-metrics">
        <div><dt><Thermometer aria-hidden="true" /> Feels like</dt><dd>{Math.round(weather.feels_like)}°C</dd></div>
        <div><dt><Droplets aria-hidden="true" /> Humidity</dt><dd>{Math.round(weather.humidity)}%</dd></div>
        <div><dt><Wind aria-hidden="true" /> Wind</dt><dd>{Math.round(weather.wind_speed)} km/h</dd></div>
      </dl>
      {weather.forecast.length > 0 && (
        <section className="tool-forecast" aria-label="Daily forecast">
          <h3>Daily forecast</h3>
          <ul>
            {weather.forecast.map((day) => {
              const { label, icon: DayIcon } = condition(day.code);
              return (
                <li key={day.date}>
                  <span>{day.date === weather.local_time.slice(0, 10) ? "Today" : weekday.format(new Date(day.date))}</span>
                  <DayIcon role="img" aria-label={label} size={20} />
                  <span aria-label={`High ${Math.round(day.high)} degrees, low ${Math.round(day.low)} degrees`}>
                    {Math.round(day.high)}° <span>{Math.round(day.low)}°</span>
                  </span>
                </li>
              );
            })}
          </ul>
        </section>
      )}
      <a className="tool-credit" href="https://open-meteo.com/" target="_blank" rel="noreferrer">Weather data by Open-Meteo <ArrowUpRight size={13} aria-hidden="true" /></a>
    </>
  );
}

function NewsReport({ news, query }: { news: News; query: string }) {
  const gdelt = news.source === "gdelt";
  return (
    <div className="tool-news">
      <h3>{query || "Latest headlines"}</h3>
      {news.articles.length === 0 ? (
        <p className="tool-message">No recent headlines found. Try a broader topic.</p>
      ) : (
        <ul>
          {news.articles.map((article) => (
            <li key={article.url}>
              <a href={article.url} target="_blank" rel="noreferrer">
                <div>
                  <p className="tool-news-source">{article.publisher}{article.date && (
                    <> · <time dateTime={article.date} title={gdelt ? "Indexed by GDELT" : "Published"}>{indexedDate.format(new Date(article.date))}</time></>
                  )}</p>
                  <p className="tool-news-title">{article.title}</p>
                </div>
                <ArrowUpRight size={18} aria-hidden="true" />
              </a>
            </li>
          ))}
        </ul>
      )}
      <a className="tool-credit" href={gdelt ? "https://www.gdeltproject.org/" : "https://news.google.com/"} target="_blank" rel="noreferrer">
        {gdelt ? "Headlines indexed by GDELT" : "Headlines via Google News"} <ArrowUpRight size={13} aria-hidden="true" />
      </a>
    </div>
  );
}

function YouTubeReport({ result, query }: { result: YouTube; query: string }) {
  return (
    <div className="tool-youtube">
      <h3>{query || "YouTube"}</h3>
      <p className="tool-message">{result.opened ? "Opened in your default browser." : "Your search is ready."}</p>
      <a href={result.url} target="_blank" rel="noreferrer">Open search results <ArrowUpRight size={16} aria-hidden="true" /></a>
    </div>
  );
}

export function ToolPopup({ panel, onClose }: { panel: ToolPanel; onClose: () => void }) {
  const { label, icon: ToolIcon, loading } = tools[panel.tool];
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.defaultPrevented) onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <section className="tool-popup" data-tool={panel.tool} aria-labelledby="tool-popup-title">
      <header className="tool-popup-header">
        <ToolIcon size={20} aria-hidden="true" />
        <h2 id="tool-popup-title">{label}</h2>
        <button type="button" aria-label={`Close ${label.toLowerCase()}`} onClick={onClose}><X size={20} aria-hidden="true" /></button>
      </header>
      <div className="tool-popup-body scroll-thin">
        <div className="sr-only" role="status">{panel.status === "complete" ? `${label} results ready.` : ""}</div>
        {panel.status === "loading" && <p className="tool-message" role="status"><LoaderCircle size={18} aria-hidden="true" />{loading}</p>}
        {panel.status === "error" && <p className="tool-message" role="alert">{panel.message}</p>}
        {panel.status === "complete" && panel.tool === "weather" && <WeatherReport weather={panel.data} />}
        {panel.status === "complete" && panel.tool === "news" && <NewsReport news={panel.data} query={panel.query} />}
        {panel.status === "complete" && panel.tool === "youtube" && <YouTubeReport result={panel.data} query={panel.query} />}
      </div>
    </section>
  );
}
