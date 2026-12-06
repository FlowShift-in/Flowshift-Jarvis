from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

ToolName = Literal["weather", "youtube", "news"]


class ToolCall(BaseModel):
    name: ToolName
    query: str = Field(max_length=160)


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
