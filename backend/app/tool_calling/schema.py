from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

ToolName = Literal["weather", "youtube", "news"]


class ToolCall(BaseModel):
    name: ToolName
    query: str = Field(max_length=160)


TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "name": "weather",
        "description": "Get current weather conditions and a 5-day forecast for a city or location, and display the weather report popup.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "City name, optionally with region or country (e.g. 'Mumbai', 'London, UK'). Use an empty string if no city was specified.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "news",
        "description": "Fetch recent news headlines or news reports for a topic or general top headlines, and display the news report popup.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "News topic or keywords in English (e.g. 'space', 'artificial intelligence'), or an empty string for general top headlines.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "youtube",
        "description": "Search YouTube for videos and open or display the YouTube search popup.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "YouTube search query (e.g. 'Python tutorial', 'lofi beats').",
                },
            },
            "required": ["query"],
        },
    },
)


def parse_tool_call(name: str | None, args: dict[str, Any] | None) -> ToolCall | None:
    """Validate and normalize a function call payload into a ToolCall."""
    if name not in ("weather", "youtube", "news"):
        return None
    raw_query = (args or {}).get("query", "")
    query = str(raw_query if raw_query is not None else "").strip()[:160]
    return ToolCall(name=name, query=query)


class ForecastDay(BaseModel):
    date: str
    code: int
    high: float
    low: float


class Weather(BaseModel):
    location: str
    local_time: str
    temperature: float
    feels_like: float
    humidity: float
    wind_speed: float
    code: int
    is_day: bool
    forecast: list[ForecastDay]


class Article(BaseModel):
    title: str
    url: str
    publisher: str
    date: str | None = None


class News(BaseModel):
    source: Literal["gdelt", "google"]
    articles: list[Article]


class YouTube(BaseModel):
    url: str
    opened: bool


@dataclass(frozen=True)
class ToolResult:
    speech: str
    data: Weather | News | YouTube
