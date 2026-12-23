"""Google ADK, level 1: one prompt. Change its instruction and read both answers."""

import asyncio
import logging
import os

import litellm
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner

from contextplay import Edit, Experiment

litellm.suppress_debug_info = True  # hide its help texts
logging.getLogger("LiteLLM").setLevel(logging.ERROR)  # hide its notes about event loops
model = LiteLlm(os.environ.get("MODEL", "anthropic/claude-opus-5-6"))

INSTRUCTION = "You run a museum help desk. Orbit opens at 10:30 in Hall B. Reply in one sentence."
RELEASE = {"reply": {"instruction": INSTRUCTION}}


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
        return await asyncio.to_thread(invoke, "reply", llm_request)

    agent = LlmAgent(name="reply", model=model, before_model_callback=through_contextplay)
    events = asyncio.run(InMemoryRunner(agent).run_debug(question, quiet=True))
    return text(events[-1])


experiment = Experiment(RELEASE, render, infer, workflow)
first = experiment.run("workflow", entry="When does Orbit open?")["candidate"]
print("app       ", first["result"])

edit = Edit("reply", "instruction", INSTRUCTION + " Start with 'Today:'.")
saved = {"step": "reply", "inputs": first["calls"][0]["inputs"]}
for arm, run in experiment.run("prompt", edit, snapshot=saved, compare=True).items():
    print(f"{arm:10} {text(run['result'])}")
