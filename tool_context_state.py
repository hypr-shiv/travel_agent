import asyncio
from typing import Any
from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.models import Gemini
from google.adk.runners import InMemoryRunner
from google.adk.tools import ToolContext
from google.genai.types import HttpRetryOptions

load_dotenv()


def save_travel_preference(
    preference_name: str, value: str, tool_context: ToolContext
) -> dict[str, Any]:
    """Store a user travel preference in session state via ToolContext."""
    key = preference_name.strip().lower()
    prefs = dict(tool_context.state.get("travel_preferences", {}))
    prefs[key] = value.strip()
    tool_context.state["travel_preferences"] = prefs
    return {"status": "saved", "preference": {key: prefs[key]}, "all_preferences": prefs}


def get_travel_preferences(
    tool_context: ToolContext, preference_name: str = ""
) -> dict[str, Any]:
    """Read one or all user travel preferences from session state via ToolContext."""
    prefs = tool_context.state.get("travel_preferences", {})
    key = preference_name.strip().lower()
    if key:
        return {"preference": key, "value": prefs.get(key)}
    return {"travel_preferences": prefs}


root_agent = Agent(
    name="travel_preference_agent",
    model=Gemini(
        model="gemini-3.5-flash-lite",
        retry_options=HttpRetryOptions(attempts=4, initial_delay=1.0, max_delay=8.0),
    ),
    description="Stores and recalls user travel preferences across a conversation.",
    instruction=(
        "You manage user travel preferences. Call save_travel_preference whenever "
        "the user shares preferences or trip details (such as destination, budget, "
        "seat, airline, meal, or hotel), and call get_travel_preferences when asked "
        "what is saved."
    ),
    tools=[save_travel_preference, get_travel_preferences],
)


def collect_stored_preferences(session: Any) -> dict[str, str]:
    """Collect the stored travel_preferences dictionary from a session."""
    if not session or not session.state:
        return {}
    return dict(session.state.get("travel_preferences", {}))


async def main() -> dict[str, str]:
    runner = InMemoryRunner(agent=root_agent, app_name="travel_preferences_app")
    await runner.run_debug(
        [
            "Remember my travel preferences: destination Tokyo, budget $4000, window seat, vegetarian meal, and budget hotels.",
            "What destination, budget, and travel preferences have I saved?",
        ],
        user_id="user1",
        session_id="pref_session",
    )

    session = await runner.session_service.get_session(
        app_name=runner.app_name, user_id="user1", session_id="pref_session"
    )
    stored = collect_stored_preferences(session)
    print("\nCollected preferences:", stored)
    return stored


if __name__ == "__main__":
    asyncio.run(main())
