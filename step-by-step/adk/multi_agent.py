"""Google ADK, level 5: a host with two specialists. Edit one and see the effect on the host."""

import asyncio
import logging
import os

import litellm
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner

from contextplay import Edit, Experiment

EXHIBITS = {"orbit": "Orbit opens at 10:30 in Hall B."}
PRICES = {"adult": "An adult ticket costs 12 euros.", "child": "A child ticket costs 5 euros."}
BAGS = {"backpack": "Backpacks go in the free lockers by the main entrance."}


def get_exhibit(name: str) -> str:
    """Return the opening time and hall of one exhibit."""
    return EXHIBITS.get(name.lower(), "No exhibit has that name.")


def get_bag_rule(bag: str) -> str:
    """Return the museum rule for one kind of bag, such as backpack."""
    return BAGS.get(bag.lower(), "Small bags may stay with you.")


def get_ticket_price(visitor: str) -> str:
    """Return the ticket price for one visitor type: adult or child."""
    return PRICES.get(visitor.lower(), "Use adult or child.")


def add_up(prices: list[int]) -> int:
    """Add a list of ticket prices in euros."""
    return sum(prices)


TOOLS = {"scout": [get_exhibit, get_bag_rule], "cashier": [get_ticket_price, add_up]}
litellm.suppress_debug_info = True  # hide its help texts
logging.getLogger("LiteLLM").setLevel(logging.ERROR)  # hide its notes about event loops
model = LiteLlm(os.environ.get("MODEL", "anthropic/claude-opus-5-6"), reasoning_effort="medium")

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
    inputs.append_instructions([recipe["instruction"]])
    return inputs


def infer(step, request):
    async def ask():
        async for response in model.generate_content_async(request):
            return response

    return asyncio.run(ask())


def text(response):
    return "".join(part.text for part in response.content.parts if part.text and not part.thought)


def specialist(name, description, hook):
    return LlmAgent(
        name=name,
        description=description,
        model=model,
        tools=TOOLS[name],
        mode="single_turn",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        before_model_callback=hook,
    )


def workflow(question, invoke):
    async def through_contextplay(callback_context, llm_request):
        return await asyncio.to_thread(invoke, callback_context.agent_name, llm_request)

    scout = specialist("scout", "Knows opening times, halls and bag rules.", through_contextplay)
    cashier = specialist("cashier", "Knows ticket prices and totals.", through_contextplay)
    host = LlmAgent(
        name="host",
        model=model,
        sub_agents=[scout, cashier],
        before_model_callback=through_contextplay,
    )
    events = asyncio.run(InMemoryRunner(host).run_debug(question, quiet=True))
    return text(events[-1])


question = "Two adults, one child, one backpack: when can we see Orbit, and what do we pay?"
edit = Edit("cashier", "instruction", RELEASE["cashier"]["instruction"] + " Show the sum.")
experiment = Experiment(RELEASE, render, infer, workflow)
for arm, run in experiment.run("workflow", edit, entry=question, compare=True).items():
    print(f"{arm}: {len(run['calls'])} model calls")
    last = {call["step"]: text(call["response"]) for call in run["calls"]}
    for step in RELEASE:
        print(f"  {step:8}{last.get(step, 'was not asked')}")
