import asyncio
from typing import Any
from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.events import Event, EventActions
from google.adk.memory import InMemoryMemoryService
from google.adk.models import Gemini, LlmRequest, LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService, Session, State
from google.adk.tools import ToolContext
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai.types import Content, HttpRetryOptions, Part

load_dotenv()

APP_NAME = "travel_agent"
USER_ID = "terminal_user"
SESSION_ID = "chat_session"

AGENT_BEHAVIOR = (
    "You are a helpful travel assistant. Help users plan trips, "
    "compare flight routes and layovers, and suggest practical itineraries. "
    "Whenever the user mentions any trip details (such as destination, "
    "departure_city, travel_dates, duration, or preferences), ALWAYS call "
    "set_state_value immediately to save them before replying. "
    "Whenever the user asks what you know about their trip or past plans, "
    "ALWAYS call get_full_state and check any preloaded memory before answering."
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


root_agent = Agent(
    name="travel_agent",
    model=Gemini(model=PRIMARY_MODEL, retry_options=RETRY_OPTIONS),
    description=AGENT_BEHAVIOR,
    instruction=AGENT_BEHAVIOR,
    tools=[
        set_state_value,
        get_state_value,
        get_full_state,
        PreloadMemoryTool(),
    ],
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
