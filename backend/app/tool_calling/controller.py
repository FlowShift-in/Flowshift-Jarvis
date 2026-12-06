import asyncio
import logging
import webbrowser
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from urllib.parse import urlencode, urlsplit
from xml.etree import ElementTree

import httpx

from .schema import Article, ForecastDay, News, ToolCall, ToolResult, Weather, YouTube

log = logging.getLogger("iris.tools")


class ToolError(Exception):
    """A tool failure with a user-facing description."""


async def _geocode(client: httpx.AsyncClient, location: str) -> list[dict]:
    geocoding = await client.get("https://geocoding-api.open-meteo.com/v1/search",
                                 params={"name": location, "count": 1, "language": "en"})
    geocoding.raise_for_status()
    return geocoding.json().get("results") or []


async def _weather(client: httpx.AsyncClient, location: str) -> ToolResult:
    places = await _geocode(client, location)
    if not places and "," not in location:
        # Speech recognition may omit the comma that separates a place and its region.
        words = location.split()
        for split in range(len(words) - 1, max(0, len(words) - 4), -1):
            city = " ".join(words[:split]).removesuffix(" in")
            qualifier = " ".join(words[split:])
            places = await _geocode(client, f"{city}, {qualifier}")
            if places:
                break
    if not places:
        raise ToolError(f"I couldn't find {location}. Try saying the city and country.")
    place = places[0]
    response = await client.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "timezone": "auto",
        "forecast_days": 5,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code,is_day",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min",
    })
    response.raise_for_status()
    payload = response.json()
    current, daily = payload["current"], payload["daily"]
    weather = Weather(
        location=", ".join(dict.fromkeys(part for part in (place["name"], place.get("admin1"), place.get("country")) if part)),
        local_time=current["time"],
        temperature=current["temperature_2m"],
        feels_like=current["apparent_temperature"],
        humidity=current["relative_humidity_2m"],
        wind_speed=current["wind_speed_10m"],
        code=current["weather_code"],
        is_day=bool(current["is_day"]),
        forecast=[
            ForecastDay(date=date, code=code, high=high, low=low)
            for date, code, high, low in zip(daily["time"], daily["weather_code"],
                                            daily["temperature_2m_max"], daily["temperature_2m_min"], strict=True)
            if None not in (code, high, low)
        ],
    )
    return ToolResult(f"It's {round(weather.temperature)} degrees Celsius in {place['name']}.", weather)


async def _gdelt(client: httpx.AsyncClient, topic: str) -> list[Article]:
    keyword = " ".join("".join(char if char.isalnum() else " " for char in topic).split())
    # GDELT rejects phrases shorter than three characters. Common acronyms still work as plain terms.
    term = (f'"{keyword}"' if " " in keyword else keyword) or "(world OR business OR science OR technology OR sports)"
    response = await client.get("https://api.gdeltproject.org/api/v2/doc/doc", params={
        "query": f"{term} sourcelang:eng",
        "mode": "artlist",
        "format": "json",
        "maxrecords": 25,
        "timespan": "1week",
        "sort": "hybridrel" if keyword else "datedesc",
    }, timeout=3.5)
    response.raise_for_status()
    articles: list[Article] = []
    for raw in response.json().get("articles") or []:
        url = raw.get("url", "")
        title = unescape(raw.get("title") or "").strip()
        try:
            indexed_at = datetime.strptime(raw.get("seendate", ""), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        except ValueError:
            indexed_at = None
        if article := _article(title, url, "", indexed_at):
            articles.append(article)
    return articles


async def _google_news(client: httpx.AsyncClient, topic: str) -> list[Article]:
    params = {"hl": "en", "gl": "US", "ceid": "US:en"}
    endpoint = "https://news.google.com/rss"
    if topic:
        endpoint += "/search"
        params["q"] = f"{topic} when:7d"
    response = await client.get(endpoint, params=params, follow_redirects=True)
    response.raise_for_status()
    articles: list[Article] = []
    try:
        feed = ElementTree.fromstring(response.content)
    except ElementTree.ParseError as exc:
        raise ToolError("The news feed is temporarily unavailable. Please try again.") from exc
    for item in feed.findall("./channel/item"):
        publisher = item.findtext("source", "").strip()
        title = item.findtext("title", "").strip()
        if publisher:
            title = title.removesuffix(f" - {publisher}")
        try:
            published_at = parsedate_to_datetime(item.findtext("pubDate", ""))
        except ValueError:
            published_at = None
        if article := _article(title, item.findtext("link", "").strip(), publisher, published_at):
            articles.append(article)
    return articles


def _article(title: str, url: str, publisher: str, date: datetime | None) -> Article | None:
    try:
        address = urlsplit(url)
    except ValueError:
        return None
    if not title or address.scheme not in ("http", "https") or not address.hostname:
        return None
    return Article(title=title, url=url, publisher=publisher or address.hostname.removeprefix("www."),
                   date=date.isoformat() if date else None)


async def _news(client: httpx.AsyncClient, topic: str) -> ToolResult:
    try:
        async with asyncio.timeout(4):
            candidates = await _gdelt(client, topic)
    except (TimeoutError, httpx.HTTPError, ValueError, TypeError, AttributeError):
        candidates = []
    if candidates:
        source = "gdelt"
    else:
        source = "google"
        candidates = await _google_news(client, topic)
    articles: list[Article] = []
    seen: set[str] = set()
    for article in candidates:
        keys = {article.title.casefold(), article.url}
        if keys & seen:
            continue
        seen.update(keys)
        articles.append(article)
        if len(articles) == 8:
            break
    speech = "I found these headlines." if articles else "I couldn't find any recent headlines for that search."
    return ToolResult(speech, News(source=source, articles=articles))


async def _youtube(query: str, open_browser: bool) -> ToolResult:
    cleaned = query.strip()
    url = ("https://www.google.com/search?" + urlencode({"q": f"site:youtube.com {cleaned}"})
           if cleaned else "https://www.youtube.com/")
    opened = False
    if open_browser:
        try:
            opened = await asyncio.to_thread(webbrowser.open, url, new=2)
        except (OSError, webbrowser.Error):
            log.warning("Could not open the default browser")
    if cleaned:
        speech = "I opened the search results in your browser." if opened else "Your YouTube search is ready to open."
    else:
        speech = "I opened YouTube in your browser." if opened else "YouTube is ready to open."
    return ToolResult(speech, YouTube(url=url, opened=opened))


async def run_tool(call: ToolCall, *, open_browser: bool) -> ToolResult:
    if call.name == "weather" and not call.query:
        raise ToolError("Which city? Try saying weather in, followed by the city name.")
    try:
        async with asyncio.timeout(9):
            if call.name == "youtube":
                return await _youtube(call.query, open_browser)
            async with httpx.AsyncClient(timeout=7) as client:
                if call.name == "weather":
                    return await _weather(client, call.query)
                return await _news(client, call.query)
    except ToolError:
        raise
    except (TimeoutError, httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        log.warning("%s tool request failed: %s", call.name, type(exc).__name__)
        name = "YouTube" if call.name == "youtube" else call.name
        raise ToolError(f"I couldn't load the {name} results. Please try again.") from exc
