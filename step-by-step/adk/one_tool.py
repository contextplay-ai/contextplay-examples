"""Google ADK, level 3: one agent, one tool. Change the answer without running the tool again."""

import asyncio
import logging
import os

import litellm
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner

from contextplay import Edit, Experiment

TIMES = {"orbit": "Orbit opens at 10:30 in Hall B."}


def get_opening_time(exhibit: str) -> str:
    """Return today's opening time and hall for one exhibit."""
    print(f"  tool: get_opening_time({exhibit})")
    return TIMES.get(exhibit.lower(), "No exhibit has that name.")


litellm.suppress_debug_info = True  # hide its help texts
logging.getLogger("LiteLLM").setLevel(logging.ERROR)  # hide its notes about event loops
model = LiteLlm(os.environ.get("MODEL", "anthropic/claude-opus-5-6"))

INSTRUCTION = "You run a museum help desk. Look up times with your tool. Reply in one sentence."
RELEASE = {"desk": {"instruction": INSTRUCTION}}


def render(step, recipe, inputs):
    inputs.append_instructions([recipe["instruction"]])
    return inputs


def infer(step, request):
    async def ask():
        async for response in model.generate_content_async(request):
            return response

    return asyncio.run(ask())


def text(response):
    return "".join(part.text for part in response.content.parts if part.text and not part.thought)


def workflow(question, invoke):
    async def through_contextplay(callback_context, llm_request):
        return await asyncio.to_thread(invoke, "desk", llm_request)

    agent = LlmAgent(
        name="desk",
        model=model,
        tools=[get_opening_time],
        before_model_callback=through_contextplay,
    )
    events = asyncio.run(InMemoryRunner(agent).run_debug(question, quiet=True))
    return text(events[-1])


experiment = Experiment(RELEASE, render, infer, workflow)
first = experiment.run("workflow", entry="When does Orbit open today?")["candidate"]
print("app       ", first["result"])


def plain(request):
    """Keep what each turn said and which tools it called. Drop the hidden reasoning."""
    for turn in request.contents:
        turn.parts = [part for part in turn.parts if not part.thought]
    return request


last_call = first["calls"][-1]
saved = {"step": "desk", "inputs": plain(last_call["inputs"])}
edit = Edit("desk", "instruction", INSTRUCTION + " Name the hall before the time.")
for arm, run in experiment.run("prompt", edit, snapshot=saved, compare=True).items():
    print(f"{arm:10} {text(run['result'])}")
