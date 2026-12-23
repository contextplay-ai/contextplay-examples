"""LangChain, level 5: a host who asks two other agents. Edit one and see the effect on the host."""

import os

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain.chat_models import init_chat_model
from langchain.tools import tool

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
    "host": {
        "instruction": (
            "Ask the scout and the cashier, then write one friendly reply. Leave no fact out."
        )
    },
    "scout": {"instruction": "Look up the time, the hall and the bag rule. Use two sentences."},
    "cashier": {"instruction": "Look up each ticket price and add them up. Use one sentence."},
}


def render(step, recipe, inputs):
    system = {"role": "system", "content": recipe["instruction"]}
    return {"messages": [system, *inputs["messages"]], "tools": inputs["tools"]}


def infer(step, request):
    return model.bind_tools(request["tools"]).invoke(request["messages"])


def run_agent(step, tools, text, invoke):
    """Run one agent until it answers, and return its final text only."""

    @wrap_model_call
    def through_contextplay(request, handler):
        tool_data = model.bind_tools(request.tools).kwargs["tools"]
        return invoke(step, {"messages": request.messages, "tools": tool_data})

    agent = create_agent(model, tools, middleware=[through_contextplay])
    state = agent.invoke({"messages": [{"role": "user", "content": text}]})
    return state["messages"][-1].text


def workflow(question, invoke):
    @tool
    def ask_scout(request: str) -> str:
        """Ask the scout about opening times, halls and bag rules."""
        return run_agent("scout", [get_exhibit, get_bag_rule], request, invoke)

    @tool
    def ask_cashier(request: str) -> str:
        """Ask the cashier what a group of visitors pays."""
        return run_agent("cashier", [get_ticket_price, add_up], request, invoke)

    return run_agent("host", [ask_scout, ask_cashier], question, invoke)


question = "Two adults, one child, one backpack: when can we see Orbit, and what do we pay?"
edit = Edit("cashier", "instruction", RELEASE["cashier"]["instruction"] + " Show the sum.")
experiment = Experiment(RELEASE, render, infer, workflow)
for arm, run in experiment.run("workflow", edit, entry=question, compare=True).items():
    print(f"{arm}: {len(run['calls'])} model calls")
    for step in RELEASE:
        said = [call["response"].text for call in run["calls"] if call["step"] == step]
        print(f"  {step:8}{said[-1] if said else 'was not asked'}")
