"""Google ADK, level 2: local RAG. Search a small guide, then answer from the pages found."""

import asyncio
import logging
import os
import re

import litellm
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner

from contextplay import Edit, Experiment

GUIDE = {
    "hours": "The museum opens at 10:00 and closes at 17:00. Orbit opens at 10:30 in Hall B.",
    "bags": "Backpacks go in the free lockers by the main entrance. Handbags may stay with you.",
    "tickets": "An adult ticket costs 12 euros. A child ticket costs 5 euros.",
    "food": "The cafe in Hall A serves lunch from 12:00. No food in the exhibit halls.",
    "access": "Every hall has a step-free entrance. The help desk lends wheelchairs for free.",
}


def words(text):
    return {word.rstrip("s") for word in re.findall(r"[a-z]+", text.lower())}


def search(question):
    """Return the two pages that share the most words with the question."""

    def shared(name):
        return len(words(question) & words(GUIDE[name]))

    best = sorted(GUIDE, key=shared, reverse=True)[:2]
    return [f"[{name}] {GUIDE[name]}" for name in best]


litellm.suppress_debug_info = True  # hide its help texts
logging.getLogger("LiteLLM").setLevel(logging.ERROR)  # hide its notes about event loops
model = LiteLlm(os.environ.get("MODEL", "anthropic/claude-opus-5-6"))

INSTRUCTION = "You run a museum help desk. Answer from the guide pages only. Reply in one sentence."
RELEASE = {"answer": {"instruction": INSTRUCTION}}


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
        return await asyncio.to_thread(invoke, "answer", llm_request)

    pages = "\n".join(search(question))
    message = f"Guide pages:\n{pages}\n\nQuestion: {question}"
    agent = LlmAgent(name="answer", model=model, before_model_callback=through_contextplay)
    events = asyncio.run(InMemoryRunner(agent).run_debug(message, quiet=True))
    return text(events[-1])


experiment = Experiment(RELEASE, render, infer, workflow)
first = experiment.run("workflow", entry="Can I take my backpack into Orbit?")["candidate"]
saved = {"step": "answer", "inputs": first["calls"][0]["inputs"]}
print(saved["inputs"].contents[0].parts[0].text)
print("app       ", first["result"])

edit = Edit("answer", "instruction", INSTRUCTION + " End with the name of the page you used.")
for arm, run in experiment.run("prompt", edit, snapshot=saved, compare=True).items():
    print(f"{arm:10} {text(run['result'])}")
