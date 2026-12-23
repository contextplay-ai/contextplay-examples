"""Plain Python, level 4: one agent that reasons over several tools. Compare whole runs."""

import os

import anthropic

from contextplay import Edit, Experiment

EXHIBITS = {"orbit": "Orbit opens at 10:30 in Hall B."}
PRICES = {"adult": "An adult ticket costs 12 euros.", "child": "A child ticket costs 5 euros."}
BAGS = {"backpack": "Backpacks go in the free lockers by the main entrance."}


def get_exhibit(name):
    """Return the opening time and hall of one exhibit."""
    return EXHIBITS.get(name.lower(), "No exhibit has that name.")


def get_ticket_price(visitor):
    """Return the ticket price for one visitor type: adult or child."""
    return PRICES.get(visitor.lower(), "Use adult or child.")


def get_bag_rule(bag):
    """Return the museum rule for one kind of bag, such as backpack."""
    return BAGS.get(bag.lower(), "Small bags may stay with you.")


def describe(function, **arguments):
    """Tell the model what a function is called, what it does and what it takes."""
    schema = {"type": "object", "properties": arguments, "required": list(arguments)}
    return {"name": function.__name__, "description": function.__doc__, "input_schema": schema}


TEXT = {"type": "string"}
TOOLS = [
    describe(get_exhibit, name=TEXT),
    describe(get_ticket_price, visitor=TEXT),
    describe(get_bag_rule, bag=TEXT),
]
FUNCTIONS = {
    "get_exhibit": get_exhibit,
    "get_ticket_price": get_ticket_price,
    "get_bag_rule": get_bag_rule,
}


def run_tool(call):
    result = FUNCTIONS[call["name"]](**call["input"])
    return {"type": "tool_result", "tool_use_id": call["id"], "content": result}


INSTRUCTION = "You plan museum visits. Look up every fact with a tool. Use at most three sentences."
RELEASE = {"planner": {"instruction": INSTRUCTION}}

client = anthropic.Anthropic()
MODEL = os.environ.get("MODEL", "claude-opus-5-6")


def render(step, recipe, inputs):
    return {"system": recipe["instruction"], "tools": TOOLS, "messages": inputs}


def infer(step, request):
    response = client.messages.create(
        model=MODEL, max_tokens=16000, output_config={"effort": "medium"}, **request
    )
    return [block.to_dict() for block in response.content]


def text_of(blocks):
    return "".join(block["text"] for block in blocks if block["type"] == "text")


def workflow(question, invoke):
    messages = [{"role": "user", "content": question}]
    while True:
        reply = invoke("planner", messages)
        messages.append({"role": "assistant", "content": reply})
        calls = [block for block in reply if block["type"] == "tool_use"]
        if not calls:
            return text_of(reply)
        messages.append({"role": "user", "content": [run_tool(call) for call in calls]})


question = "Two adults, one child, one backpack: when can we see Orbit, and what do we pay?"
edit = Edit("planner", "instruction", INSTRUCTION + " Check the rule for any bag first.")
experiment = Experiment(RELEASE, render, infer, workflow)
for arm, run in experiment.run("workflow", edit, entry=question, compare=True).items():
    blocks = [block for call in run["calls"] for block in call["response"]]
    tools = [block["name"] for block in blocks if block["type"] == "tool_use"]
    print(f"{arm}: {len(run['calls'])} model calls")
    print("  tools ", ", ".join(tools))
    print("  answer", run["result"])
