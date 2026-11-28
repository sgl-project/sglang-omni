# SPDX-License-Identifier: Apache-2.0
"""Example tools for the backend that completes Realtime-Venus delegated tasks; none of them needs a key."""

from collections.abc import Mapping
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WIKIPEDIA_API_URL = "https://{language}.wikipedia.org/w/api.php"
# note (cuzmi): The figures a question asks for, such as a height, sit in the article's lead section, past the one-paragraph summary.
WIKIPEDIA_EXTRACT_CHARS = 1500
# Wikimedia asks API clients to identify themselves and answers an anonymous one with 403.
WIKIPEDIA_HEADERS = {
    "User-Agent": "sglang-omni-example/1.0 (https://github.com/sgl-project/sglang-omni)"
}
REQUEST_TIMEOUT_S = 10.0
# The WMO weather interpretation codes Open-Meteo reports, as words the model can speak.
WEATHER_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "slight snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


def get_weather(arguments: Mapping[str, object]) -> dict[str, object]:
    """The current weather and today's range in the city the arguments name, from the Open-Meteo public API; an unknown city or a failed request raises, which the tool runner answers to the model as an error."""
    city = arguments.get("city")
    if not isinstance(city, str) or not city.strip():
        raise ValueError("city must be a non-empty string")
    else:
        pass
    # note (cuzmi): The geocoder finds a Chinese place name only when asked in Chinese.
    language = "zh" if any("一" <= character <= "鿿" for character in city) else "en"
    with httpx.Client(timeout=REQUEST_TIMEOUT_S) as client:
        places = client.get(
            GEOCODING_URL,
            params={"name": city.strip(), "count": 1, "language": language},
        )
        places.raise_for_status()
        found = places.json().get("results") or []
        if not found:
            raise ValueError(f"no place called {city!r} was found")
        else:
            place = found[0]
        forecast = client.get(
            FORECAST_URL,
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto",
                "forecast_days": 1,
            },
        )
        forecast.raise_for_status()
        weather = forecast.json()
    current, today = weather["current"], weather["daily"]
    return {
        "city": place["name"],
        "country": place.get("country"),
        "local_time": current["time"],
        "weather": WEATHER_CODES.get(current["weather_code"], "unknown"),
        "temperature_c": current["temperature_2m"],
        "relative_humidity_percent": current["relative_humidity_2m"],
        "wind_speed_kmh": current["wind_speed_10m"],
        "today_low_c": today["temperature_2m_min"][0],
        "today_high_c": today["temperature_2m_max"][0],
        "today_precipitation_probability_percent": today[
            "precipitation_probability_max"
        ][0],
    }


async def search_wikipedia(arguments: Mapping[str, object]) -> dict[str, object]:
    """The title and lead section of the Wikipedia article matching the query in the arguments, from the language edition the arguments name (en unless given); no match or a failed request raises, which the tool runner answers to the model as an error."""
    query = arguments.get("query")
    language = arguments.get("language", "en")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    elif not isinstance(language, str) or not language.replace("-", "").isalpha():
        raise ValueError("language must be a Wikipedia language code such as en")
    else:
        pass
    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT_S, headers=WIKIPEDIA_HEADERS
    ) as client:
        search = await client.get(
            WIKIPEDIA_API_URL.format(language=language),
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query.strip(),
                "gsrlimit": 1,
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "exchars": WIKIPEDIA_EXTRACT_CHARS,
                "format": "json",
                "formatversion": 2,
            },
        )
        search.raise_for_status()
    pages = search.json().get("query", {}).get("pages", [])
    if not pages:
        raise ValueError(f"no article matches {query!r}")
    else:
        return {"title": pages[0]["title"], "lead": pages[0]["extract"]}


def get_current_time(arguments: Mapping[str, object]) -> dict[str, object]:
    """The date, weekday and time now in the IANA time zone the arguments name; an unknown zone raises, which the tool runner answers to the model as an error."""
    timezone = arguments.get("timezone")
    if not isinstance(timezone, str) or not timezone.strip():
        raise ValueError("timezone must be an IANA time zone such as Asia/Shanghai")
    else:
        pass
    try:
        zone = ZoneInfo(timezone.strip())
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise ValueError(f"unknown time zone {timezone!r}") from error
    now = datetime.now(zone)
    return {
        "timezone": timezone.strip(),
        "date": now.strftime("%Y-%m-%d"),
        "weekday": now.strftime("%A"),
        "time": now.strftime("%H:%M"),
    }
