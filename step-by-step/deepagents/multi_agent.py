"""Deep Agents, level 5: a host with two subagents. Edit one and see the effect on the host."""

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


name = os.environ.get("MODEL", "anthropic:claude-opus-5-6")
model = init_chat_model(name, reasoning_effort="medium")

RELEASE = {
    "scout": {"instruction": "Look up the time, the hall and the bag rule. Use two sentences."},
    "cashier": {"instruction": "Look up each ticket price and add them up. Use one sentence."},
    "host": {
        "instruction": (
            "Ask the scout and the cashier, then write one friendly reply. Leave no fact out."
        )
    },
}


def render(step, recipe, inputs):
    system = {"role": "system", "content": recipe["instruction"]}
    return {"messages": [system, *inputs["messages"]], "tools": inputs["tools"]}


def infer(step, request):
    return model.bind_tools(request["tools"]).invoke(request["messages"])


def through_contextplay(step, invoke):
    """Return a middleware that sends one agent's model calls through ContextPlay."""

    @wrap_model_call
    def call(request, handler):
        tools = [convert_to_openai_tool(each) for each in request.tools]
        return invoke(step, {"messages": request.messages, "tools": tools})

    return call


def workflow(question, invoke):
    scout = {
        "name": "scout",
        "description": "Knows opening times, halls and bag rules.",
        "tools": [get_exhibit, get_bag_rule],
        "middleware": [through_contextplay("scout", invoke)],
    }
    cashier = {
        "name": "cashier",
        "description": "Knows ticket prices and adds them up.",
        "tools": [get_ticket_price, add_up],
        "middleware": [through_contextplay("cashier", invoke)],
    }
    host = create_deep_agent(
        model, subagents=[scout, cashier], middleware=[through_contextplay("host", invoke)]
    )
    state = host.invoke({"messages": [{"role": "user", "content": question}]})
    return state["messages"][-1].text


question = "Two adults, one child, one backpack: when can we see Orbit, and what do we pay?"
edit = Edit("cashier", "instruction", RELEASE["cashier"]["instruction"] + " Show the sum.")
experiment = Experiment(RELEASE, render, infer, workflow)
for arm, run in experiment.run("workflow", edit, entry=question, compare=True).items():
    print(f"{arm}: {len(run['calls'])} model calls")
    for step in RELEASE:
        said = [call["response"].text for call in run["calls"] if call["step"] == step]
        print(f"  {step:8}{said[-1] if said else 'no saved call'}")
