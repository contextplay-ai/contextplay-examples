"""LangGraph, level 4: one agent that reasons over several tools. Compare whole runs."""

import os

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from contextplay import Edit, Experiment

EXHIBITS = {"orbit": "Orbit opens at 10:30 in Hall B."}
PRICES = {"adult": "An adult ticket costs 12 euros.", "child": "A child ticket costs 5 euros."}
BAGS = {"backpack": "Backpacks go in the free lockers by the main entrance."}


@tool
def get_exhibit(name: str) -> str:
    """Return the opening time and hall of one exhibit."""
    return EXHIBITS.get(name.lower(), "No exhibit has that name.")


@tool
def get_ticket_price(visitor: str) -> str:
    """Return the ticket price for one visitor type: adult or child."""
    return PRICES.get(visitor.lower(), "Use adult or child.")


@tool
def get_bag_rule(bag: str) -> str:
    """Return the museum rule for one kind of bag, such as backpack."""
    return BAGS.get(bag.lower(), "Small bags may stay with you.")


TOOLS = [get_exhibit, get_ticket_price, get_bag_rule]
name = os.environ.get("MODEL", "anthropic:claude-opus-5-6")
model = init_chat_model(name, reasoning_effort="medium").bind_tools(TOOLS)

INSTRUCTION = "You plan museum visits. Look up every fact with a tool. Use at most three sentences."
RELEASE = {"planner": {"instruction": INSTRUCTION}}


def render(step, recipe, inputs):
    return [{"role": "system", "content": recipe["instruction"]}, *inputs]


def infer(step, request):
    return model.invoke(request)


def workflow(question, invoke):
    def planner(state):
        return {"messages": [invoke("planner", state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("planner", planner)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", tools_condition)
    graph.add_edge("tools", "planner")
    state = graph.compile().invoke({"messages": [{"role": "user", "content": question}]})
    return state["messages"][-1].text


question = "Two adults, one child, one backpack: when can we see Orbit, and what do we pay?"
edit = Edit("planner", "instruction", INSTRUCTION + " Check the rule for any bag first.")
experiment = Experiment(RELEASE, render, infer, workflow)
for arm, run in experiment.run("workflow", edit, entry=question, compare=True).items():
    tools = [t["name"] for call in run["calls"] for t in call["response"].tool_calls]
    print(f"{arm}: {len(run['calls'])} model calls")
    print("  tools ", ", ".join(tools))
    print("  answer", run["result"])
