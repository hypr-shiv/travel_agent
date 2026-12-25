"""FastAPI web UI server for the travel_agent ADK project."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
import uuid

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google.genai.types import Content, Part
from pydantic import BaseModel, Field
import uvicorn

import agent

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Travel Agent UI")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatRequest(BaseModel):
    message: str
    user_id: str = "web_user"
    session_id: str = "web_session"


class StateUpdateRequest(BaseModel):
    user_id: str = "web_user"
    session_id: str = "web_session"
    updates: dict[str, Any] = Field(default_factory=dict)


class CurrencyRequest(BaseModel):
    amount: float
    from_currency: str
    to_currency: str


class BudgetRequest(BaseModel):
    days: int
    flight_cost: float = 0.0
    hotel_per_night: float = 0.0
    food_per_day: float = 0.0
    activities_per_day: float = 0.0
    local_transport_per_day: float = 0.0
    travelers: int = 1
    currency: str = "USD"


class NewSessionRequest(BaseModel):
    user_id: str = "web_user"


async def _ensure_session(user_id: str, session_id: str):
    """Return an existing session or create a new one in session_service."""
    session = await agent.session_service.get_session(
        app_name=agent.APP_NAME,
        user_id=user_id,
        session_id=session_id,
    )
    if session is None:
        session = await agent.session_service.create_session(
            app_name=agent.APP_NAME,
            user_id=user_id,
            session_id=session_id,
            state={"assistant": agent.APP_NAME},
        )
    return session


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
async def get_state(
    user_id: str = Query(default="web_user"),
    session_id: str = Query(default="web_session"),
) -> dict[str, Any]:
    session = await _ensure_session(user_id, session_id)
    return {
        "session_id": session.id,
        "state": agent.get_full_session_state(session),
        "rate_limit_config": {
            "max_requests": agent.RATE_LIMIT_MAX_REQUESTS,
            "window_seconds": agent.RATE_LIMIT_WINDOW_SECONDS,
        },
    }


@app.post("/api/state")
async def update_state(payload: StateUpdateRequest) -> dict[str, Any]:
    session = await _ensure_session(payload.user_id, payload.session_id)
    for raw_key, value in payload.updates.items():
        if value is None or str(value).strip() == "":
            continue
        scoped_key = agent._normalize_user_key(raw_key.strip())
        await agent.store_session_state(session, scoped_key, str(value).strip())
    updated = await _ensure_session(payload.user_id, payload.session_id)
    return {"state": agent.get_full_session_state(updated)}


@app.post("/api/session/new")
async def create_new_session(payload: NewSessionRequest) -> dict[str, Any]:
    new_id = f"web_{uuid.uuid4().hex[:8]}"
    session = await _ensure_session(payload.user_id, new_id)
    return {
        "session_id": session.id,
        "state": agent.get_full_session_state(session),
    }


@app.post("/api/chat")
async def chat(payload: ChatRequest) -> dict[str, Any]:
    query = payload.message.strip()
    if not query:
        return {"responses": [], "state": {}}

    await _ensure_session(payload.user_id, payload.session_id)
    message = Content(role="user", parts=[Part(text=query)])

    responses: list[dict[str, str]] = []
    async for event in agent.runner.run_async(
        user_id=payload.user_id,
        session_id=payload.session_id,
        new_message=message,
    ):
        if event.content and event.content.parts and event.author != "user":
            text = "\n".join(p.text for p in event.content.parts if p.text).strip()
            if text:
                if responses and responses[-1]["author"] == event.author:
                    responses[-1]["text"] += f"\n{text}"
                else:
                    responses.append({"author": event.author, "text": text})

    updated_session = await _ensure_session(payload.user_id, payload.session_id)
    return {
        "responses": responses,
        "state": agent.get_full_session_state(updated_session),
    }


@app.get("/api/currencies")
async def list_currencies_endpoint() -> dict[str, Any]:
    currencies = agent.list_supported_currencies()
    return {"count": len(currencies), "currencies": currencies}


@app.post("/api/convert-currency")
async def convert_currency_endpoint(payload: CurrencyRequest) -> dict[str, Any]:
    return agent.convert_currency(
        amount=payload.amount,
        from_currency=payload.from_currency,
        to_currency=payload.to_currency,
    )


@app.post("/api/calculate-budget")
async def calculate_budget_endpoint(payload: BudgetRequest) -> dict[str, Any]:
    return agent.calculate_budget(
        days=payload.days,
        flight_cost=payload.flight_cost,
        hotel_per_night=payload.hotel_per_night,
        food_per_day=payload.food_per_day,
        activities_per_day=payload.activities_per_day,
        local_transport_per_day=payload.local_transport_per_day,
        travelers=payload.travelers,
        currency=payload.currency,
    )


@app.get("/api/audit-log")
async def get_audit_log(limit: int = Query(default=15, ge=1, le=100)) -> dict[str, Any]:
    if not agent.AUDIT_LOG_PATH.exists():
        return {"entries": []}
    lines = agent.AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines()
    entries: list[dict[str, Any]] = []
    for line in reversed(lines[-limit:]):
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return {"entries": entries}


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8001")),
    )
