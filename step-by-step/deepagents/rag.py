"""Deep Agents, level 2: local RAG. Search a small guide, then answer from the pages found."""

import os
import re

from deepagents import create_deep_agent
from langchain.agents.middleware import wrap_model_call
from langchain.chat_models import init_chat_model
from langchain_core.utils.function_calling import convert_to_openai_tool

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


model = init_chat_model(os.environ.get("MODEL", "anthropic:claude-opus-5-6"))

INSTRUCTION = "You run a museum help desk. Answer from the guide pages only. Reply in one sentence."
RELEASE = {"answer": {"instruction": INSTRUCTION}}


def render(step, recipe, inputs):
    system = {"role": "system", "content": recipe["instruction"]}
    return {"messages": [system, *inputs["messages"]], "tools": inputs["tools"]}


def infer(step, request):
    return model.bind_tools(request["tools"]).invoke(request["messages"])


def workflow(question, invoke):
    @wrap_model_call
    def through_contextplay(request, handler):
        tools = [convert_to_openai_tool(each) for each in request.tools]
        return invoke("answer", {"messages": request.messages, "tools": tools})

    pages = "\n".join(search(question))
    content = f"Guide pages:\n{pages}\n\nQuestion: {question}"
    agent = create_deep_agent(model, middleware=[through_contextplay])
    state = agent.invoke({"messages": [{"role": "user", "content": content}]})
    return state["messages"][-1].text


experiment = Experiment(RELEASE, render, infer, workflow)
first = experiment.run("workflow", entry="Can I take my backpack into Orbit?")["candidate"]
saved = {"step": "answer", "inputs": first["calls"][0]["inputs"]}
print(saved["inputs"]["messages"][0].text)
print("app       ", first["result"])

edit = Edit("answer", "instruction", INSTRUCTION + " End with the name of the page you used.")
for arm, run in experiment.run("prompt", edit, snapshot=saved, compare=True).items():
    print(f"{arm:10} {run['result'].text}")
