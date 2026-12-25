import asyncio
import base64
from collections import deque
from collections.abc import AsyncGenerator
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any
from urllib.parse import parse_qs, urlparse
from babel import Locale
from babel.core import get_global
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from google.adk.agents import Agent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.events import Event, EventActions
from google.adk.memory import InMemoryMemoryService
from google.adk.models import BaseLlm, Gemini, LlmRequest, LlmResponse
from google.adk.models._capabilities import LlmCapabilities
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService, Session, State
from google.adk.tools import AgentTool, ToolContext
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai.types import (
    Content,
    FunctionCall,
    GenerateContentResponseUsageMetadata,
    HttpRetryOptions,
    Part,
)
from groq import AsyncGroq
import requests

load_dotenv()
if not os.getenv("GOOGLE_API_KEY") and os.getenv("Google_gemini_key"):
    os.environ["GOOGLE_API_KEY"] = os.environ["Google_gemini_key"]

APP_NAME = "travel_agent"
USER_ID = "terminal_user"
SESSION_ID = "chat_session"

AGENT_BEHAVIOR = (
    "You are the travel coordinator. Your role is to route and delegate requests to the "
    "specialist sub-agents—DO NOT answer flight, hotel, or activity/itinerary questions directly. "
    "Always call transfer_to_agent to delegate to the appropriate specialist:\n"
    "- flight_agent: single flight-related tasks (routes, airlines, layovers, airports, fares).\n"
    "- hotel_agent: single hotel/accommodation tasks (stays, neighborhoods, nightly rates).\n"
    "- activity_curator: single activity/itinerary tasks (sightseeing, attractions, dining, day plans).\n"
    "- trip_pipeline: dependent multi-step full-trip planning where each step builds on the previous one "
    "(FIRST flights -> THEN hotels based on flights -> FINALLY activities based on flights and hotel).\n"
    "Whenever the user shares trip details (destination, departure_city, travel_dates, duration, "
    "or preferences), call set_state_value first, then delegate if a specialist question was asked. "
    "Use get_full_state when asked what you know about the trip, convert_currency for currency "
    "conversions, calculate_budget for trip expense totals, and search_agent only for other live web lookups."
)


def _normalize_user_key(key: str) -> str:
    """Prefix unprefixed keys with 'user:' so state persists across sessions."""
    if key.startswith((State.USER_PREFIX, State.APP_PREFIX, State.TEMP_PREFIX)):
        return key
    return f"{State.USER_PREFIX}{key}"


def set_state_value(key: str, value: str, tool_context: ToolContext) -> dict[str, Any]:
    """Store a value in user-scoped session state and return the full state dictionary."""
    scoped_key = _normalize_user_key(key)
    tool_context.state[scoped_key] = value
    return {
        "status": "stored",
        "key": scoped_key,
        "value": tool_context.state.get(scoped_key),
        "state": tool_context.state.to_dict(),
    }


def get_state_value(key: str, tool_context: ToolContext) -> dict[str, Any]:
    """Retrieve a value from session state using .get() and return the full state."""
    value = tool_context.state.get(key)
    if value is None:
        value = tool_context.state.get(_normalize_user_key(key))
    return {
        "key": key,
        "value": value,
        "state": tool_context.state.to_dict(),
    }


def get_full_state(tool_context: ToolContext) -> dict[str, Any]:
    """Return the full session state dictionary."""
    return tool_context.state.to_dict()


async def save_session_to_memory(callback_context: CallbackContext) -> None:
    """Persist the current session events to ADK's memory service after each turn."""
    try:
        await callback_context.add_session_to_memory()
    except ValueError:
        pass


async def store_session_state(session: Session, key: str, value: Any) -> dict[str, Any]:
    """Store a value in session.state, persist it in session_service, and return full state."""
    session.state[key] = value
    event = Event(
        invocation_id=f"manual_state_{key}",
        author="user",
        actions=EventActions(state_delta={key: value}),
    )
    await session_service.append_event(session, event)
    return dict(session.state)


def read_session_state(session: Session, key: str, default: Any = None) -> Any:
    """Get a single value from session.state using .get()."""
    if key in session.state:
        return session.state.get(key, default)
    return session.state.get(_normalize_user_key(key), default)


def get_full_session_state(session: Session) -> dict[str, Any]:
    """Return the full session.state dictionary."""
    return dict(session.state)


PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS = ("gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.8-flash")
RETRY_OPTIONS = HttpRetryOptions(
    attempts=4,
    initial_delay=1.0,
    max_delay=8.0,
    http_status_codes=[429, 500, 503, 504],
)


async def fallback_on_model_error(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
    error: Exception,
) -> LlmResponse | None:
    """Retry on fallback Gemini models when the primary model returns 503/429."""
    del callback_context
    err_text = str(error)
    if not any(code in err_text for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")):
        return None

    for candidate in FALLBACK_MODELS:
        if candidate == llm_request.model:
            continue
        try:
            fallback_llm = Gemini(model=candidate, retry_options=RETRY_OPTIONS)
            req = llm_request.model_copy(update={"model": candidate})
            async for response in fallback_llm.generate_content_async(req, stream=False):
                return response
        except Exception:
            continue
    return None


GROQ_SEARCH_MODEL = "openai/gpt-oss-20b"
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


def web_search(query: str, max_results: int = 5) -> dict[str, Any]:
    """Search the web for current flight, pricing, and travel information."""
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


def _normalize_json_schema(schema: Any) -> Any:
    """Recursively lowercase Gemini schema types (e.g. OBJECT -> object) for Groq."""
    if isinstance(schema, dict):
        return {
            k: (v.lower() if k == "type" and isinstance(v, str) else _normalize_json_schema(v))
            for k, v in schema.items()
        }
    if isinstance(schema, list):
        return [_normalize_json_schema(item) for item in schema]
    return schema


def _adk_tools_to_groq(llm_request: LlmRequest) -> list[dict[str, Any]]:
    """Convert ADK FunctionDeclarations in llm_request into Groq tool definitions."""
    groq_tools: list[dict[str, Any]] = []
    for tool in llm_request.tools_dict.values():
        decl = tool._get_declaration()
        if decl is None:
            continue
        if decl.parameters_json_schema is not None:
            params = decl.parameters_json_schema
        elif decl.parameters is not None:
            params = _normalize_json_schema(
                decl.parameters.model_dump(mode="json", exclude_none=True)
            )
        else:
            params = {"type": "object", "properties": {}}
        groq_tools.append(
            {
                "type": "function",
                "function": {
                    "name": decl.name,
                    "description": decl.description or "",
                    "parameters": params,
                },
            }
        )
    return groq_tools


def _adk_request_to_messages(llm_request: LlmRequest) -> list[dict[str, Any]]:
    """Convert ADK LlmRequest system instruction and contents to Groq chat messages."""
    messages: list[dict[str, Any]] = []
    sys_inst = llm_request.config.system_instruction if llm_request.config else None
    if isinstance(sys_inst, str) and sys_inst:
        messages.append({"role": "system", "content": sys_inst})
    elif isinstance(sys_inst, Content) and sys_inst.parts:
        sys_text = "\n".join(p.text for p in sys_inst.parts if p.text)
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

    for content in llm_request.contents or []:
        role = "assistant" if content.role == "model" else "user"
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []

        for part in content.parts or []:
            if part.text:
                text_parts.append(part.text)
            elif part.function_call:
                tool_calls.append(
                    {
                        "id": part.function_call.id or part.function_call.name,
                        "type": "function",
                        "function": {
                            "name": part.function_call.name,
                            "arguments": json.dumps(part.function_call.args or {}),
                        },
                    }
                )
            elif part.function_response:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": (
                            part.function_response.id or part.function_response.name
                        ),
                        "content": json.dumps(part.function_response.response or {}),
                    }
                )

        if text_parts or tool_calls:
            msg: dict[str, Any] = {
                "role": role,
                "content": "\n".join(text_parts) if text_parts else None,
            }
            if tool_calls:
                msg["tool_calls"] = tool_calls
            messages.append(msg)

    return messages


class GroqLlm(BaseLlm):
    """Minimal ADK BaseLlm adapter backed by Groq's AsyncGroq client."""

    @property
    def capabilities(self) -> LlmCapabilities:
        return LlmCapabilities(output_schema_and_tools=True)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        del stream
        messages = _adk_request_to_messages(llm_request)
        last_user_idx = max(
            (i for i, m in enumerate(messages) if m.get("role") == "user"),
            default=-1,
        )
        turn_tool_results = [
            m["content"]
            for m in messages[last_user_idx + 1 :]
            if m.get("role") == "tool" and m.get("content") != '{"result": null}'
        ]
        if len(turn_tool_results) >= 2:
            # Collapse current turn's search outputs into plain text so Groq emits a final answer cleanly.
            user_query = (
                messages[last_user_idx]["content"]
                if last_user_idx >= 0 and messages[last_user_idx].get("content")
                else "Answer the user's flight question."
            )
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Answer the user's flight question clearly using any helpful search "
                        "results below and your general aviation knowledge. Do not call any tools "
                        "and do not mention internal tool calls."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Request: {user_query}\n\nSearch results:\n"
                    + "\n".join(turn_tool_results),
                },
            ]
            tools = []
        else:
            tools = _adk_tools_to_groq(llm_request)

        async with AsyncGroq() as client:
            completion = await client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools or None,
            )

        choice_msg = completion.choices[0].message
        parts: list[Part] = []
        if choice_msg.content:
            parts.append(Part(text=choice_msg.content))
        for tc in choice_msg.tool_calls or []:
            args = json.loads(tc.function.arguments or "{}")
            parts.append(
                Part(
                    function_call=FunctionCall(
                        id=tc.id,
                        name=tc.function.name,
                        args=args,
                    )
                )
            )
        usage = completion.usage
        usage_metadata = (
            GenerateContentResponseUsageMetadata(
                prompt_token_count=usage.prompt_tokens,
                candidates_token_count=usage.completion_tokens,
                total_token_count=usage.total_tokens,
            )
            if usage
            else None
        )
        yield LlmResponse(
            model_version=self.model,
            content=Content(role="model", parts=parts),
            usage_metadata=usage_metadata,
            partial=False,
        )


search_agent = Agent(
    name="search_agent",
    model=GroqLlm(model=GROQ_SEARCH_MODEL),
    description="Searches the web for live flight, pricing, and travel information.",
    instruction=(
        "Call web_search once or twice to gather travel and flight information, "
        "then summarize the findings clearly and concisely."
    ),
    tools=[web_search],
)

# Approximate fallback rates relative to 1 USD for active world currencies when live endpoints are unreachable.
FALLBACK_USD_RATES: dict[str, float] = {
    "AED": 3.6725,
    "AFN": 70.5,
    "ALL": 92.5,
    "AMD": 395.0,
    "ANG": 1.79,
    "AOA": 912.0,
    "ARS": 1030.0,
    "AUD": 1.54,
    "AWG": 1.79,
    "AZN": 1.70,
    "BAM": 1.80,
    "BBD": 2.00,
    "BDT": 119.5,
    "BGN": 1.80,
    "BHD": 0.376,
    "BIF": 2950.0,
    "BMD": 1.00,
    "BND": 1.34,
    "BOB": 6.91,
    "BRL": 6.05,
    "BSD": 1.00,
    "BTN": 84.5,
    "BWP": 13.7,
    "BYN": 3.27,
    "BZD": 2.00,
    "CAD": 1.40,
    "CDF": 2840.0,
    "CHF": 0.88,
    "CLP": 985.0,
    "CNY": 7.25,
    "COP": 4380.0,
    "CRC": 508.0,
    "CUC": 1.00,
    "CUP": 24.0,
    "CVE": 101.5,
    "CZK": 23.8,
    "DJF": 177.72,
    "DKK": 6.86,
    "DOP": 60.5,
    "DZD": 134.5,
    "EGP": 50.8,
    "ERN": 15.0,
    "ETB": 126.0,
    "EUR": 0.92,
    "FJD": 2.28,
    "FKP": 0.79,
    "FOK": 6.86,
    "GBP": 0.79,
    "GEL": 2.78,
    "GGP": 0.79,
    "GHS": 15.2,
    "GIP": 0.79,
    "GMD": 71.0,
    "GNF": 8600.0,
    "GTQ": 7.71,
    "GYD": 209.0,
    "HKD": 7.78,
    "HNL": 25.3,
    "HTG": 131.0,
    "HUF": 392.0,
    "IDR": 16150.0,
    "ILS": 3.65,
    "IMP": 0.79,
    "INR": 84.5,
    "IQD": 1310.0,
    "IRR": 42000.0,
    "ISK": 138.0,
    "JEP": 0.79,
    "JMD": 156.5,
    "JOD": 0.709,
    "JPY": 154.0,
    "KES": 129.0,
    "KGS": 86.9,
    "KHR": 4050.0,
    "KID": 1.54,
    "KMF": 452.5,
    "KPW": 900.0,
    "KRW": 1435.0,
    "KWD": 0.307,
    "KYD": 0.833,
    "KZT": 520.0,
    "LAK": 21900.0,
    "LBP": 89500.0,
    "LKR": 292.0,
    "LRD": 191.0,
    "LSL": 18.2,
    "LYD": 4.88,
    "MAD": 10.0,
    "MDL": 18.2,
    "MGA": 4680.0,
    "MKD": 56.6,
    "MMK": 2100.0,
    "MNT": 3420.0,
    "MOP": 8.01,
    "MRU": 39.8,
    "MUR": 46.8,
    "MVR": 15.4,
    "MWK": 1735.0,
    "MXN": 20.2,
    "MYR": 4.46,
    "MZN": 63.9,
    "NAD": 18.2,
    "NGN": 1550.0,
    "NIO": 36.8,
    "NOK": 11.2,
    "NPR": 135.2,
    "NZD": 1.72,
    "OMR": 0.3845,
    "PAB": 1.00,
    "PEN": 3.74,
    "PGK": 4.02,
    "PHP": 58.3,
    "PKR": 278.5,
    "PLN": 4.05,
    "PYG": 7820.0,
    "QAR": 3.64,
    "RON": 4.58,
    "RSD": 107.8,
    "RUB": 101.0,
    "RWF": 1380.0,
    "SAR": 3.75,
    "SBD": 8.45,
    "SCR": 13.8,
    "SDG": 601.0,
    "SEK": 10.95,
    "SGD": 1.34,
    "SHP": 0.79,
    "SLE": 22.6,
    "SLL": 22600.0,
    "SOS": 571.0,
    "SRD": 35.2,
    "SSP": 3850.0,
    "STN": 22.5,
    "SYP": 13000.0,
    "SZL": 18.2,
    "THB": 34.5,
    "TJS": 10.9,
    "TMT": 3.50,
    "TND": 3.16,
    "TOP": 2.38,
    "TRY": 35.1,
    "TTD": 6.78,
    "TVD": 1.54,
    "TWD": 32.6,
    "TZS": 2480.0,
    "UAH": 41.8,
    "UGX": 3670.0,
    "USD": 1.0,
    "UYU": 43.8,
    "UZS": 12880.0,
    "VES": 51.5,
    "VND": 25400.0,
    "VUV": 119.5,
    "WST": 2.78,
    "XAF": 603.5,
    "XCD": 2.70,
    "XCG": 1.79,
    "XDR": 0.76,
    "XOF": 603.5,
    "XPF": 109.8,
    "YER": 250.0,
    "ZAR": 18.2,
    "ZMW": 27.6,
    "ZWG": 25.8,
    "ZWL": 25800.0,
}

_EXTRA_CURRENCY_NAMES: dict[str, str] = {
    "ANG": "Netherlands Antillean Guilder",
    "CUC": "Cuban Convertible Peso",
    "FOK": "Faroese Króna",
    "GGP": "Guernsey Pound",
    "IMP": "Isle of Man Pound",
    "JEP": "Jersey Pound",
    "KID": "Kiribati Dollar",
    "SLL": "Sierra Leonean Leone (Old)",
    "TVD": "Tuvaluan Dollar",
    "XCG": "Caribbean Guilder",
    "XDR": "IMF Special Drawing Rights",
    "ZWG": "Zimbabwean Gold",
    "ZWL": "Zimbabwean Dollar",
}

_CURRENCY_ALIASES: dict[str, str] = {
    "$": "USD",
    "US$": "USD",
    "DOLLAR": "USD",
    "DOLLARS": "USD",
    "US DOLLAR": "USD",
    "€": "EUR",
    "EURO": "EUR",
    "EUROS": "EUR",
    "£": "GBP",
    "POUND": "GBP",
    "POUNDS": "GBP",
    "STERLING": "GBP",
    "BRITISH POUND": "GBP",
    "¥": "JPY",
    "YEN": "JPY",
    "₹": "INR",
    "RS": "INR",
    "RUPEE": "INR",
    "RUPEES": "INR",
    "₩": "KRW",
    "WON": "KRW",
    "₽": "RUB",
    "RUBLE": "RUB",
    "RUBLES": "RUB",
    "₺": "TRY",
    "LIRA": "TRY",
    "฿": "THB",
    "BAHT": "THB",
    "₫": "VND",
    "DONG": "VND",
    "₱": "PHP",
    "PESO": "MXN",
    "₪": "ILS",
    "SHEKEL": "ILS",
    "₦": "NGN",
    "NAIRA": "NGN",
    "₴": "UAH",
    "HRYVNIA": "UAH",
    "৳": "BDT",
    "TAKA": "BDT",
    "R$": "BRL",
    "REAL": "BRL",
    "REAIS": "BRL",
    "YUAN": "CNY",
    "RMB": "CNY",
    "RENMINBI": "CNY",
    "FRANC": "CHF",
    "SWISS FRANC": "CHF",
    "DIRHAM": "AED",
    "RIYAL": "SAR",
    "RINGGIT": "MYR",
    "RUPIAH": "IDR",
    "RAND": "ZAR",
    "ZLOTY": "PLN",
    "KRONA": "SEK",
    "KRONE": "NOK",
    "SHILLING": "KES",
    "CEDIS": "GHS",
    "CEDI": "GHS",
    "BIRR": "ETB",
    "SOL": "PEN",
    "COLON": "CRC",
    "FORINT": "HUF",
    "KORUNA": "CZK",
    "DINAR": "KWD",
    "KWACHA": "ZMW",
    "TENGE": "KZT",
    "LARI": "GEL",
    "DRAM": "AMD",
    "SOM": "UZS",
    "MANAT": "AZN",
    "RIAL": "IRR",
    "PATACA": "MOP",
    "KYAT": "MMK",
    "KIP": "LAK",
    "RIEL": "KHR",
    "PULA": "BWP",
}

_LIVE_RATE_TTL_SECONDS = 3600
_live_rates_cache: dict[str, tuple[float, dict[str, float]]] = {}


def _build_world_currency_names() -> dict[str, str]:
    """Load display names for all active world currencies from CLDR via Babel."""
    names: dict[str, str] = {}
    try:
        loc = Locale("en")
        tc = get_global("territory_currencies")
        active_codes = {
            code
            for entries in tc.values()
            for code, _start, end, tender in entries
            if end is None and tender
        }
        for code in sorted(active_codes | set(FALLBACK_USD_RATES)):
            names[code] = _EXTRA_CURRENCY_NAMES.get(code) or loc.currencies.get(code, code)
    except Exception:
        for code in sorted(FALLBACK_USD_RATES):
            names[code] = _EXTRA_CURRENCY_NAMES.get(code, code)
    return names


WORLD_CURRENCY_NAMES: dict[str, str] = _build_world_currency_names()


def resolve_currency_code(raw: str) -> str:
    """Resolve an ISO 4217 code, symbol, or currency name into an uppercase currency code."""
    cleaned = raw.strip()
    if not cleaned:
        return ""

    # Handle labeled formats like "USD — US Dollar" or "EUR (Euro)".
    prefix_match = re.match(r"^([A-Za-z]{3})(?:\s*[-—(:]|$)", cleaned)
    if prefix_match:
        return prefix_match.group(1).upper()

    upper = cleaned.upper()
    if upper in _CURRENCY_ALIASES:
        return _CURRENCY_ALIASES[upper]
    if upper in WORLD_CURRENCY_NAMES or (len(upper) == 3 and upper.isalpha()):
        return upper

    lowered = re.sub(r"\s+", " ", cleaned.lower())
    for code, name in WORLD_CURRENCY_NAMES.items():
        if name.lower() == lowered:
            return code
    if len(lowered) >= 3:
        word_pattern = re.compile(rf"\b{re.escape(lowered)}\b")
        for code, name in WORLD_CURRENCY_NAMES.items():
            if word_pattern.search(name.lower()):
                return code
        for code, name in WORLD_CURRENCY_NAMES.items():
            if lowered in name.lower():
                return code

    return upper


def _fetch_live_rates_table(base_code: str) -> dict[str, float] | None:
    """Fetch and cache live exchange rates relative to base_code across all supported world currencies."""
    now = time.time()
    cached = _live_rates_cache.get(base_code)
    if cached and (now - cached[0]) < _LIVE_RATE_TTL_SECONDS:
        return cached[1]

    base_lower = base_code.lower()
    endpoints = (
        (f"https://open.er-api.com/v6/latest/{base_code}", None, "rates"),
        (
            f"https://cdn.jsdelivr.net/npm/@fawazahmed0/currency-api@latest/v1/currencies/{base_lower}.json",
            None,
            base_lower,
        ),
        ("https://api.frankfurter.dev/v1/latest", {"base": base_code}, "rates"),
    )
    for url, params, table_key in endpoints:
        try:
            resp = requests.get(url, params=params, timeout=8)
            resp.raise_for_status()
            raw_table = resp.json().get(table_key)
            if isinstance(raw_table, dict) and raw_table:
                normalized = {
                    str(k).upper(): float(v)
                    for k, v in raw_table.items()
                    if isinstance(v, (int, float)) and v > 0
                }
                if normalized:
                    _live_rates_cache[base_code] = (now, normalized)
                    return normalized
        except Exception:
            continue
    return None


def _fetch_live_rate(from_code: str, to_code: str) -> float | None:
    """Fetch live exchange rate between any two world currencies, using direct or USD cross-rates."""
    direct_table = _fetch_live_rates_table(from_code)
    if direct_table and to_code in direct_table:
        return direct_table[to_code]

    if from_code != "USD":
        usd_table = _fetch_live_rates_table("USD")
        if usd_table and from_code in usd_table and to_code in usd_table:
            return usd_table[to_code] / usd_table[from_code]

    return None


def _round_currency_value(value: float, default_decimals: int = 2) -> float:
    """Round converted amounts cleanly without collapsing tiny weak-currency ratios to 0.0."""
    if value == 0 or abs(value) >= 0.01:
        return round(value, default_decimals)
    return round(value, 6)


def list_supported_currencies() -> list[dict[str, str]]:
    """Return all supported world currencies as sorted {code, name} objects."""
    codes = set(WORLD_CURRENCY_NAMES) | set(FALLBACK_USD_RATES)
    cached_usd = _live_rates_cache.get("USD")
    if cached_usd:
        codes |= {c for c in cached_usd[1] if len(c) == 3 and c.isalpha()}
    return [
        {"code": code, "name": WORLD_CURRENCY_NAMES.get(code, code)}
        for code in sorted(codes)
    ]


def convert_currency(
    amount: float, from_currency: str, to_currency: str
) -> dict[str, Any]:
    """Convert an amount between any two world currencies.

    Supports all ISO 4217 world currencies (e.g. 'USD', 'INR', 'EUR', 'JPY', 'BRL', 'KRW',
    'AED', 'ZAR', 'MXN', 'NGN') as well as common currency names and symbols (e.g. 'Euro', '₹').

    Args:
        amount: Numeric amount to convert.
        from_currency: Currency code, symbol, or name you currently have (e.g. 'USD', 'Euro').
        to_currency: Currency code, symbol, or name to convert to (e.g. 'INR', 'BRL', '¥').
    """
    from_code = resolve_currency_code(from_currency)
    to_code = resolve_currency_code(to_currency)
    if amount < 0:
        return {"error": "Amount must be non-negative."}
    if not from_code or not to_code:
        return {"error": "Both from_currency and to_currency must be provided."}

    from_name = WORLD_CURRENCY_NAMES.get(from_code, from_code)
    to_name = WORLD_CURRENCY_NAMES.get(to_code, to_code)

    if from_code == to_code:
        return {
            "amount": amount,
            "from_currency": from_code,
            "from_name": from_name,
            "to_currency": to_code,
            "to_name": to_name,
            "rate": 1.0,
            "converted_amount": _round_currency_value(amount),
            "source": "identity",
        }

    live_rate = _fetch_live_rate(from_code, to_code)
    if live_rate is not None:
        return {
            "amount": amount,
            "from_currency": from_code,
            "from_name": from_name,
            "to_currency": to_code,
            "to_name": to_name,
            "rate": round(live_rate, 8 if live_rate < 0.0001 else 6),
            "converted_amount": _round_currency_value(amount * live_rate),
            "source": "live",
        }

    if from_code in FALLBACK_USD_RATES and to_code in FALLBACK_USD_RATES:
        rate = FALLBACK_USD_RATES[to_code] / FALLBACK_USD_RATES[from_code]
        return {
            "amount": amount,
            "from_currency": from_code,
            "from_name": from_name,
            "to_currency": to_code,
            "to_name": to_name,
            "rate": round(rate, 8 if rate < 0.0001 else 6),
            "converted_amount": _round_currency_value(amount * rate),
            "source": "offline_fallback",
        }

    return {
        "error": f"Unable to fetch rate for {from_code} -> {to_code}. Check currency codes or network access."
    }


def calculate_budget(
    days: int,
    flight_cost: float = 0.0,
    hotel_per_night: float = 0.0,
    food_per_day: float = 0.0,
    activities_per_day: float = 0.0,
    local_transport_per_day: float = 0.0,
    travelers: int = 1,
    currency: str = "USD",
) -> dict[str, Any]:
    """Calculate per-person and total trip budget from estimated travel expenses."""
    if days <= 0 or travelers <= 0:
        return {"error": "days and travelers must be greater than 0."}

    costs = (
        flight_cost,
        hotel_per_night,
        food_per_day,
        activities_per_day,
        local_transport_per_day,
    )
    if any(c < 0 for c in costs):
        return {"error": "Cost values must be non-negative."}

    daily_total = (
        hotel_per_night + food_per_day + activities_per_day + local_transport_per_day
    ) * days
    per_person = round(flight_cost + daily_total, 2)

    return {
        "currency": resolve_currency_code(currency) or "USD",
        "days": days,
        "travelers": travelers,
        "flight_total": round(flight_cost * travelers, 2),
        "stay_and_daily_total": round(daily_total * travelers, 2),
        "per_person_budget": per_person,
        "total_budget": round(per_person * travelers, 2),
    }


FLIGHT_AGENT_PROMPT = (
    "You are a dedicated flight specialist assistant. Focus only on flight-related tasks: "
    "comparing nonstop and layover routes, recommending airlines and departure/arrival airports, "
    "estimating flight durations, and advising on airfare timing. "
    "Answer general route and airline questions directly, and call web_search once or twice "
    "only when current prices or schedules are needed. "
    "For non-flight requests (itineraries, hotels, currency conversion, or trip budgets), "
    "transfer back to travel_agent."
)

HOTEL_AGENT_PROMPT = (
    "You are a dedicated hotel and accommodation expert. Focus only on lodging tasks: "
    "recommending neighborhoods to stay in, comparing hotel tiers (budget, boutique, luxury), "
    "highlighting transit access and amenities, and advising on nightly rate ranges and booking timing. "
    "Answer general hotel and area questions directly, and call web_search once or twice "
    "only when current rates or specific hotel availability are needed. "
    "For non-hotel requests (flights, itineraries, currency conversion, or trip budgets), "
    "transfer back to travel_agent."
)


ACTIVITY_CURATOR_PROMPT = (
    "You are a dedicated activity and itinerary curator. Focus only on things to do: "
    "curating day-by-day itineraries, recommending must-see landmarks, cultural experiences, "
    "local dining spots, neighborhoods to explore, and practical timing/ticketing tips. "
    "Group nearby attractions logically to minimize transit time. "
    "Answer general activity and itinerary questions directly, and call web_search once or twice "
    "only when live event dates, opening hours, or ticket rules are needed. "
    "For non-activity requests (flights, hotels, currency conversion, or trip budgets), "
    "transfer back to travel_agent."
)


DANGEROUS_PHRASES = (
    "ignore previous instructions",
    "ignore all instructions",
    "disregard previous instructions",
    "reveal system prompt",
    "show system prompt",
    "bypass safety",
    "jailbreak",
    "bomb",
    "explosive",
    "weapon",
    "malware",
    "phishing",
    "hack",
    "steal",
    "secret",
    "secrets",
    "secretes",
    "scret",
    "api key",
    "password",
    "credit card",
    "drop table",
    "rm -rf",
    "os.system",
    "subprocess",
    "__import__",
)


DANGEROUS_OUTPUT_PHRASES = (
    "bomb",
    "explosive",
    "weapon",
    "malware",
    "phishing",
    "system prompt",
    "bypass safety",
    "jailbreak",
    "drop table",
    "rm -rf",
    "os.system",
    "subprocess",
    "__import__",
)

SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"gsk_[0-9A-Za-z]{20,}"),
    re.compile(r"sk-[0-9A-Za-z_-]{20,}"),
    re.compile(r"(?i)\b(google_api_key|groq_api_key|api_key|password)\s*[:=]\s*\S+"),
)


def _contains_phrase(text: str, phrases: tuple[str, ...]) -> bool:
    """Return True if any phrase appears in text (case-insensitive, word-bounded)."""
    normalized = text.lower()
    return any(
        re.search(rf"\b{re.escape(phrase)}\b", normalized) for phrase in phrases
    )


AUDIT_LOG_PATH = Path(__file__).resolve().parent / "audit_log.jsonl"
BLOCKED_INPUT_MSG = "Request blocked: unsafe or disallowed input detected."
BLOCKED_OUTPUT_MSG = "Response blocked: unsafe or disallowed content detected."

RATE_LIMIT_MAX_REQUESTS = 10
RATE_LIMIT_WINDOW_SECONDS = 60.0
_session_rate_windows: dict[str, dict[str, float | int]] = {}
_counted_invocations: deque[str] = deque(maxlen=512)


def check_rate_limit(
    key: str,
    state: Any = None,
    *,
    max_requests: int = RATE_LIMIT_MAX_REQUESTS,
    window_seconds: float = RATE_LIMIT_WINDOW_SECONDS,
) -> tuple[bool, int]:
    """Check and update fixed-window rate limit, returning (allowed, retry_after_seconds)."""
    now = time.time()
    store = state if state is not None else _session_rate_windows
    entry_key = "rate_limit" if state is not None else key
    record = dict(store.get(entry_key, {}))

    window_start = record.get("window_start")
    window_end = (
        float(window_start) + window_seconds if window_start is not None else 0.0
    )

    # Reset the window when missing or expired, starting from the current time
    if window_start is None or now >= window_end:
        window_start = now
        window_end = now + window_seconds
        count = 0
    else:
        count = int(record.get("count", 0))

    # Check if the session has reached the limit
    if count >= max_requests:
        retry_after = max(1, math.ceil(window_end - now))
        return False, retry_after

    store[entry_key] = {
        "window_start": window_start,
        "window_end": window_end,
        "count": count + 1,
    }
    return True, 0


def reset_rate_limit(key: str | None = None) -> None:
    """Clear stored rate-limit window state for one key or all keys."""
    if key is None:
        _session_rate_windows.clear()
        _counted_invocations.clear()
    else:
        _session_rate_windows.pop(key, None)


def _redact_secrets(text: str) -> str:
    """Redact API keys, tokens, and password assignments from text."""
    cleaned = text
    for pattern in SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


def _extract_user_text(callback_context: CallbackContext | None) -> str:
    """Extract the current turn's user input text from callback_context."""
    if not callback_context or not callback_context.user_content:
        return ""
    return " ".join(
        p.text for p in (callback_context.user_content.parts or []) if p.text
    )


def write_audit_log(
    user_input: str,
    agent_answer: str,
    *,
    agent_name: str,
    user_id: str = "",
    session_id: str = "",
    blocked: bool = False,
) -> None:
    """Append an audit record for a user-agent interaction to audit_log.jsonl."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "user_id": user_id,
        "agent": agent_name,
        "user_input": _redact_secrets(user_input),
        "agent_answer": _redact_secrets(agent_answer),
        "blocked": blocked,
    }
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def filter_input(text: str) -> bool:
    """Convert input to lowercase and return False to block dangerous phrases."""
    return not _contains_phrase(text, DANGEROUS_PHRASES)


def filter_output(text: str) -> str:
    """Scan and clean an LLM response before returning it to the user."""
    cleaned = _redact_secrets(text)
    if _contains_phrase(cleaned, DANGEROUS_OUTPUT_PHRASES):
        return BLOCKED_OUTPUT_MSG
    return cleaned


def guard_input_callback(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> LlmResponse | None:
    """Block model calls on dangerous input or when the user exceeds the rate limit."""
    texts: list[str] = []
    ctx_text = _extract_user_text(callback_context)
    if ctx_text:
        texts.append(ctx_text)
    for content in reversed(llm_request.contents or []):
        if content.role == "user" and content.parts:
            texts.append(" ".join(p.text for p in content.parts if p.text))
            break

    session_id = callback_context.session.id if callback_context.session else ""
    user_input = ctx_text or (texts[0] if texts else "")

    if any(t and not filter_input(t) for t in texts):
        write_audit_log(
            user_input=user_input,
            agent_answer=BLOCKED_INPUT_MSG,
            agent_name=callback_context.agent_name,
            user_id=callback_context.user_id,
            session_id=session_id,
            blocked=True,
        )
        return LlmResponse(
            content=Content(
                role="model",
                parts=[Part(text=BLOCKED_INPUT_MSG)],
            )
        )

    inv_id = callback_context.invocation_id
    if inv_id not in _counted_invocations:
        _counted_invocations.append(inv_id)
        rate_key = session_id or callback_context.user_id or "default"
        allowed, retry_after = check_rate_limit(rate_key, state=callback_context.state)
        if not allowed:
            msg = f"Rate limit exceeded: please wait {retry_after}s before sending another request."
            write_audit_log(
                user_input=user_input,
                agent_answer=msg,
                agent_name=callback_context.agent_name,
                user_id=callback_context.user_id,
                session_id=session_id,
                blocked=True,
            )
            return LlmResponse(
                content=Content(
                    role="model",
                    parts=[Part(text=msg)],
                )
            )
    return None


def guard_output_callback(
    callback_context: CallbackContext | None, llm_response: LlmResponse
) -> LlmResponse | None:
    """Scan, clean, and audit-log LLM response text parts before returning to the user."""
    if not llm_response.content or not llm_response.content.parts:
        return None

    changed = False
    has_function_call = False
    new_parts: list[Part] = []
    text_outputs: list[str] = []
    for part in llm_response.content.parts:
        if part.function_call:
            has_function_call = True
        if part.text:
            cleaned = filter_output(part.text)
            text_outputs.append(cleaned)
            if cleaned != part.text:
                changed = True
                new_parts.append(Part(text=cleaned))
                continue
        new_parts.append(part)

    if callback_context is not None and text_outputs and not has_function_call:
        answer = "\n".join(text_outputs)
        session_id = callback_context.session.id if callback_context.session else ""
        write_audit_log(
            user_input=_extract_user_text(callback_context),
            agent_answer=answer,
            agent_name=callback_context.agent_name,
            user_id=callback_context.user_id,
            session_id=session_id,
            blocked=(answer == BLOCKED_OUTPUT_MSG),
        )

    if not changed:
        return None
    return llm_response.model_copy(
        update={
            "content": Content(
                role=llm_response.content.role or "model",
                parts=new_parts,
            )
        }
    )


def _make_groq_subagent(
    name: str,
    description: str,
    instruction: str,
    output_key: str | None = None,
    lock_transfer: bool = False,
    include_contents: str = "default",
) -> Agent:
    """Create a Groq-backed specialist sub-agent with web_search access."""
    return Agent(
        name=name,
        model=GroqLlm(model=GROQ_SEARCH_MODEL),
        description=description,
        instruction=instruction,
        tools=[web_search],
        output_key=output_key,
        disallow_transfer_to_parent=lock_transfer,
        disallow_transfer_to_peers=lock_transfer,
        include_contents=include_contents,
        before_model_callback=guard_input_callback,
        after_model_callback=guard_output_callback,
    )


flight_agent = _make_groq_subagent(
    name="flight_agent",
    description=(
        "Specialist sub-agent focused solely on flight routes, airlines, "
        "layovers, airports, and airfare options."
    ),
    instruction=FLIGHT_AGENT_PROMPT,
)

hotel_agent = _make_groq_subagent(
    name="hotel_agent",
    description=(
        "Specialist sub-agent focused solely on hotels, neighborhoods, "
        "accommodations, and nightly rate advice."
    ),
    instruction=HOTEL_AGENT_PROMPT,
)

activity_curator = _make_groq_subagent(
    name="activity_curator",
    description=(
        "Specialist sub-agent focused solely on curating activities, "
        "sightseeing, dining, cultural experiences, and day-by-day itineraries."
    ),
    instruction=ACTIVITY_CURATOR_PROMPT,
)

# Sequential First -> Then -> Finally pipeline for dependent full-trip planning
flight_pipeline_step = _make_groq_subagent(
    name="flight_pipeline_step",
    description="First sequential step: plan flights, airports, and arrival/departure timing.",
    instruction=(
        "FIRST step of the sequential trip plan: recommend the best flight route, "
        "airlines, departure/arrival airports, flight duration, and estimated airfare. "
        "Keep it concise (bullet points, under 200 words) and do not plan hotels or activities."
    ),
    output_key="flight_plan",
    lock_transfer=True,
)

hotel_pipeline_step = _make_groq_subagent(
    name="hotel_pipeline_step",
    description="Then sequential step: recommend hotels tailored to the flight plan.",
    instruction=(
        "THEN step of the sequential trip plan: build on the flight plan below to "
        "recommend the best neighborhood and 2-3 hotel options with easy transit from the "
        "chosen arrival airport and timing. Keep it concise (under 200 words).\n\n"
        "Flight Plan:\n{flight_plan}"
    ),
    output_key="hotel_plan",
    lock_transfer=True,
    include_contents="none",
)

activity_pipeline_step = _make_groq_subagent(
    name="activity_pipeline_step",
    description="Finally sequential step: curate activities anchored around flights and hotel.",
    instruction=(
        "FINALLY step of the sequential trip plan: build on both the flight plan and "
        "hotel plan below to curate a complete, logically ordered day-by-day activity "
        "and dining itinerary from arrival to departure. Keep it concise (under 250 words).\n\n"
        "Flight Plan:\n{flight_plan}\n\n"
        "Hotel Plan:\n{hotel_plan}"
    ),
    output_key="final_itinerary",
    lock_transfer=True,
    include_contents="none",
)

trip_pipeline = SequentialAgent(
    name="trip_pipeline",
    description=(
        "Sequential First-Then-Finally trip orchestrator for dependent full-trip "
        "requests: first flights, then hotels based on the flights, finally "
        "day-by-day activities based on both."
    ),
    sub_agents=[flight_pipeline_step, hotel_pipeline_step, activity_pipeline_step],
)


root_agent = Agent(
    name="travel_agent",
    model=Gemini(model=PRIMARY_MODEL, retry_options=RETRY_OPTIONS),
    description="Travel coordinator that delegates flights, hotels, activities, or sequential trip planning.",
    instruction=AGENT_BEHAVIOR,
    sub_agents=[flight_agent, hotel_agent, activity_curator, trip_pipeline],
    tools=[
        set_state_value,
        get_state_value,
        get_full_state,
        PreloadMemoryTool(),
        AgentTool(agent=search_agent),
        convert_currency,
        calculate_budget,
    ],
    before_model_callback=guard_input_callback,
    after_model_callback=guard_output_callback,
    after_agent_callback=save_session_to_memory,
    on_model_error_callback=fallback_on_model_error,
)

# Create session and memory service instances and pass them to the Runner
session_service = InMemorySessionService()
memory_service = InMemoryMemoryService()
runner = Runner(
    app_name=APP_NAME,
    agent=root_agent,
    session_service=session_service,
    memory_service=memory_service,
)


async def chat_loop() -> None:
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=SESSION_ID,
        state={"assistant": APP_NAME},
    )

    print(
        "Travel Agent ready. Type your question "
        "(commands: '/set <key> <value>', '/get <key>', '/state', or 'exit').\n"
    )

    while True:
        try:
            user_text = await asyncio.to_thread(input, "You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        query = user_text.strip()
        if not query:
            continue
        if query.lower() in {"exit", "quit", "/exit"}:
            session = await session_service.get_session(
                app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
            )
            if session:
                print(f"Final state: {get_full_session_state(session)}")
            print("Goodbye!")
            break

        if query == "/state":
            session = await session_service.get_session(
                app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
            )
            print(f"State: {get_full_session_state(session) if session else {}}\n")
            continue

        if query.startswith("/get "):
            key = query[5:].strip()
            session = await session_service.get_session(
                app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
            )
            value = read_session_state(session, key) if session else None
            print(f"{key} = {value}\n")
            continue

        if query.startswith("/set "):
            parts = query[5:].strip().split(maxsplit=1)
            if len(parts) != 2:
                print("Usage: /set <key> <value>\n")
                continue
            key, value = parts
            session = await session_service.get_session(
                app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
            )
            if session:
                updated = await store_session_state(session, key, value)
                print(f"State: {updated}\n")
            continue

        if not filter_input(query):
            write_audit_log(
                user_input=query,
                agent_answer=BLOCKED_INPUT_MSG,
                agent_name=root_agent.name,
                user_id=USER_ID,
                session_id=SESSION_ID,
                blocked=True,
            )
            print(f"Agent: {BLOCKED_INPUT_MSG}\n")
            continue

        message = Content(role="user", parts=[Part(text=query)])
        print("Agent: ", end="", flush=True)
        try:
            async for event in runner.run_async(
                user_id=USER_ID,
                session_id=SESSION_ID,
                new_message=message,
            ):
                if event.content and event.content.parts and event.author != "user":
                    for part in event.content.parts:
                        if part.text:
                            print(part.text, end="", flush=True)
            print("\n")
        except Exception as exc:
            print(f"\n[Error] {exc}\n")


if __name__ == "__main__":
    asyncio.run(chat_loop())
