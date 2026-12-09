import asyncio
from google.adk.agents import LlmAgent
from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai.types import content ,Part
from dotenv import load_dotenv

load_dotenv()

flight_agent = Agent(
    model="gemini-3.5-flash-lite",
    name="flightAgent",
    description="Tell me the optimal route of flight",
    instruction="You are a helpful flight route assistant. Answer questions about flight routes and layovers clearly and concisely.",
)

async def main():
    runner=InMemoryRunner(agent=flight_agent)
    event=await runner.run_debug("now hom many layover are there in New York and Tokyo?")


if __name__=="__main__":
    asyncio.run(main())
