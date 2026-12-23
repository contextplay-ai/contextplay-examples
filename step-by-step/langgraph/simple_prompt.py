"""LangGraph, level 1: one prompt. Change its instruction and read both answers."""

import os

from langchain.chat_models import init_chat_model
from langgraph.graph import START, StateGraph
from typing_extensions import TypedDict

from contextplay import Edit, Experiment

model = init_chat_model(os.environ.get("MODEL", "anthropic:claude-opus-5-6"))

INSTRUCTION = "You run a museum help desk. Orbit opens at 10:30 in Hall B. Reply in one sentence."
RELEASE = {"reply": {"instruction": INSTRUCTION}}


def render(step, recipe, inputs):
    return [
        {"role": "system", "content": recipe["instruction"]},
        {"role": "user", "content": inputs},
    ]


def infer(step, request):
    return model.invoke(request).text


class State(TypedDict):
    question: str
    answer: str


def workflow(question, invoke):
    def reply(state):
        return {"answer": invoke("reply", state["question"])}

    graph = StateGraph(State)
    graph.add_node("reply", reply)
    graph.add_edge(START, "reply")
    return graph.compile().invoke({"question": question})["answer"]


experiment = Experiment(RELEASE, render, infer, workflow)
first = experiment.run("workflow", entry="When does Orbit open?")["candidate"]
print("app       ", first["result"])

edit = Edit("reply", "instruction", INSTRUCTION + " Start with 'Today:'.")
saved = first["calls"][0]
for arm, run in experiment.run("prompt", edit, snapshot=saved, compare=True).items():
    print(f"{arm:10} {run['result']}")
