import asyncio
import base64
from urllib.parse import parse_qs, urlparse
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner
import requests

load_dotenv()

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


def _decode_bing_url(href: str) -> str:
    """Extract the target URL from a Bing redirect link when present."""
    parsed = urlparse(href)
    encoded = parse_qs(parsed.query).get("u", [None])[0]
    if encoded and encoded.startswith("a1"):
        payload = encoded[2:]
        payload += "=" * (-len(payload) % 4)
        try:
            return base64.urlsafe_b64decode(payload).decode("utf-8")
        except Exception:
            return href
    return href


def web_search(query: str, max_results: int = 5) -> dict:
    """Search the web for flight routes, airlines, and pricing information."""
    try:
        response = requests.get(
            "https://www.bing.com/search",
            params={"q": query},
            headers={"User-Agent": USER_AGENT},
            timeout=15,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        return {"query": query, "results": [], "error": str(exc)}

    soup = BeautifulSoup(response.text, "html.parser")
    results = []
    for item in soup.select("li.b_algo"):
        link = item.select_one("h2 a")
        if not link:
            continue
        snippet_el = item.select_one(".b_caption p") or item.select_one("p")
        results.append(
            {
                "title": link.get_text(" ", strip=True),
                "url": _decode_bing_url(link.get("href", "")),
                "snippet": snippet_el.get_text(" ", strip=True) if snippet_el else "",
            }
        )
        if len(results) >= max_results:
            break

    return {"query": query, "results": results}


flight_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="flightAgent",
    description="Tell me the optimal route of flight",
    instruction=(
        "You are a helpful flight search assistant. Use web_search to look up "
        "flight options, airlines, and prices, then give concise, practical advice."
    ),
    tools=[web_search],
)


async def main() -> None:
    runner = InMemoryRunner(agent=flight_agent)
    await runner.run_debug("Find me a flight to Paris under 500$")


if __name__ == "__main__":
    asyncio.run(main())
