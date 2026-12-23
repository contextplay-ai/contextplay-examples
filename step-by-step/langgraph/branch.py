"""LangGraph, extra: a branch. See whether your edit was reached before you compare answers."""

import os

from langchain.chat_models import init_chat_model
from langgraph.graph import START, StateGraph
from typing_extensions import TypedDict

from contextplay import Edit, Experiment

model = init_chat_model(os.environ.get("MODEL", "anthropic:claude-opus-5-6"))

RELEASE = {
    "route": {"instruction": "Which desk should answer? Reply with one word: hours or tickets."},
    "hours": {"instruction": "Orbit opens at 10:30 in Hall B. Reply in one sentence."},
    "tickets": {"instruction": "An adult ticket costs 12 euros. Reply in one sentence."},
}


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
    def pick(state):
        choice = invoke("route", state["question"]).lower()
        return "tickets" if "tickets" in choice else "hours"

    def hours(state):
        return {"answer": invoke("hours", state["question"])}

    def tickets(state):
        return {"answer": invoke("tickets", state["question"])}

    graph = StateGraph(State)
    graph.add_node("hours", hours)
    graph.add_node("tickets", tickets)
    graph.add_conditional_edges(START, pick, ["hours", "tickets"])
    return graph.compile().invoke({"question": question})["answer"]


edit = Edit("tickets", "instruction", RELEASE["tickets"]["instruction"] + " Start with 'Today:'.")
experiment = Experiment(RELEASE, render, infer, workflow)
for question in ("What does an adult ticket cost?", "When does Orbit open?"):
    print(question)
    for arm, run in experiment.run("workflow", edit, entry=question, compare=True).items():
        steps = " > ".join(call["step"] for call in run["calls"])
        print(f"  {arm:10}{steps}, reached the edited step: {run['visited']}")
        print(f"  {'':10}{run['result']}")
