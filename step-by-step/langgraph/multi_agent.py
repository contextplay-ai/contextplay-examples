"""LangGraph, level 5: a team of three agents. Edit one and see the effect on the last."""

import os

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

from contextplay import Edit, Experiment

EXHIBITS = {"orbit": "Orbit opens at 10:30 in Hall B."}
PRICES = {"adult": "An adult ticket costs 12 euros.", "child": "A child ticket costs 5 euros."}
BAGS = {"backpack": "Backpacks go in the free lockers by the main entrance."}


@tool
def get_exhibit(name: str) -> str:
    """Return the opening time and hall of one exhibit."""
    return EXHIBITS.get(name.lower(), "No exhibit has that name.")


@tool
def get_bag_rule(bag: str) -> str:
    """Return the museum rule for one kind of bag, such as backpack."""
    return BAGS.get(bag.lower(), "Small bags may stay with you.")


@tool
def get_ticket_price(visitor: str) -> str:
    """Return the ticket price for one visitor type: adult or child."""
    return PRICES.get(visitor.lower(), "Use adult or child.")


@tool
def add_up(prices: list[int]) -> int:
    """Add a list of ticket prices in euros."""
    return sum(prices)


TOOLS = {"scout": [get_exhibit, get_bag_rule], "cashier": [get_ticket_price, add_up]}
name = os.environ.get("MODEL", "anthropic:claude-opus-5-6")
model = init_chat_model(name, reasoning_effort="medium")

RELEASE = {
    "scout": {"instruction": "Look up the time, the hall and the bag rule. Use two sentences."},
    "cashier": {"instruction": "Look up each ticket price and add them up. Use one sentence."},
    "host": {"instruction": "Write one friendly reply from the notes. Leave no fact out."},
}


def render(step, recipe, inputs):
    return [{"role": "system", "content": recipe["instruction"]}, *inputs]


def infer(step, request):
    tools = TOOLS.get(step)
    return (model.bind_tools(tools) if tools else model).invoke(request)


def run_agent(step, text, invoke):
    """One agent is a small graph: the model asks for tools until it can answer."""

    def think(state):
        return {"messages": [invoke(step, state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("think", think)
    graph.add_node("tools", ToolNode(TOOLS[step]))
    graph.add_edge(START, "think")
    graph.add_conditional_edges("think", tools_condition)
    graph.add_edge("tools", "think")
    state = graph.compile().invoke({"messages": [{"role": "user", "content": text}]})
    return state["messages"][-1].text


class Visit(TypedDict):
    question: str
    facts: str
    price: str
    reply: str


def workflow(question, invoke):
    def scout(state):
        return {"facts": run_agent("scout", state["question"], invoke)}

    def cashier(state):
        return {"price": run_agent("cashier", state["question"], invoke)}

    def host(state):
        notes = f"Question: {state['question']}\nScout: {state['facts']}\nCashier: {state['price']}"
        return {"reply": invoke("host", [{"role": "user", "content": notes}]).text}

    team = StateGraph(Visit)
    team.add_node("scout", scout)
    team.add_node("cashier", cashier)
    team.add_node("host", host)
    team.add_edge(START, "scout")
    team.add_edge("scout", "cashier")
    team.add_edge("cashier", "host")
    return team.compile().invoke({"question": question})["reply"]


question = "Two adults, one child, one backpack: when can we see Orbit, and what do we pay?"
edit = Edit("cashier", "instruction", RELEASE["cashier"]["instruction"] + " Show the sum.")
experiment = Experiment(RELEASE, render, infer, workflow)
for arm, run in experiment.run("workflow", edit, entry=question, compare=True).items():
    print(f"{arm}: {len(run['calls'])} model calls")
    for step in RELEASE:
        last = [call for call in run["calls"] if call["step"] == step][-1]
        print(f"  {step:8}{last['response'].text}")
