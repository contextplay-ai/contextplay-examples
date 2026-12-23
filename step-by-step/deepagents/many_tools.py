"""Deep Agents, level 4: one agent that reasons over several tools. Compare whole runs."""

import os

from deepagents import create_deep_agent
from langchain.agents.middleware import wrap_model_call
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool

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
model = init_chat_model(name, reasoning_effort="medium")

INSTRUCTION = "You plan museum visits. Look up every fact with a tool. Use at most three sentences."
RELEASE = {"planner": {"instruction": INSTRUCTION}}


def render(step, recipe, inputs):
    system = {"role": "system", "content": recipe["instruction"]}
    return {"messages": [system, *inputs["messages"]], "tools": inputs["tools"]}


def infer(step, request):
    return model.bind_tools(request["tools"]).invoke(request["messages"])


def workflow(question, invoke):
    @wrap_model_call
    def through_contextplay(request, handler):
        tools = [convert_to_openai_tool(each) for each in request.tools]
        return invoke("planner", {"messages": request.messages, "tools": tools})

    agent = create_deep_agent(model, TOOLS, middleware=[through_contextplay])
    state = agent.invoke({"messages": [{"role": "user", "content": question}]})
    return state["messages"][-1].text


question = "Two adults, one child, one backpack: when can we see Orbit, and what do we pay?"
edit = Edit("planner", "instruction", INSTRUCTION + " Check the rule for any bag first.")
experiment = Experiment(RELEASE, render, infer, workflow)
for arm, run in experiment.run("workflow", edit, entry=question, compare=True).items():
    tools = [t["name"] for call in run["calls"] for t in call["response"].tool_calls]
    print(f"{arm}: {len(run['calls'])} model calls")
    print("  tools ", ", ".join(tools))
    print("  answer", run["result"])
