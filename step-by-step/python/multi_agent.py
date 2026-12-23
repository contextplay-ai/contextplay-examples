"""Plain Python, level 5: a team of three agents. Edit one and see the effect on the last."""

import os

import anthropic

from contextplay import Edit, Experiment

EXHIBITS = {"orbit": "Orbit opens at 10:30 in Hall B."}
PRICES = {"adult": "An adult ticket costs 12 euros.", "child": "A child ticket costs 5 euros."}
BAGS = {"backpack": "Backpacks go in the free lockers by the main entrance."}


def get_exhibit(name):
    """Return the opening time and hall of one exhibit."""
    return EXHIBITS.get(name.lower(), "No exhibit has that name.")


def get_bag_rule(bag):
    """Return the museum rule for one kind of bag, such as backpack."""
    return BAGS.get(bag.lower(), "Small bags may stay with you.")


def get_ticket_price(visitor):
    """Return the ticket price for one visitor type: adult or child."""
    return PRICES.get(visitor.lower(), "Use adult or child.")


def add_up(prices):
    """Add a list of ticket prices in euros."""
    return str(sum(prices))


def describe(function, **arguments):
    """Tell the model what a function is called, what it does and what it takes."""
    schema = {"type": "object", "properties": arguments, "required": list(arguments)}
    return {"name": function.__name__, "description": function.__doc__, "input_schema": schema}


TEXT = {"type": "string"}
NUMBERS = {"type": "array", "items": {"type": "integer"}}
TOOLS = {
    "scout": [describe(get_exhibit, name=TEXT), describe(get_bag_rule, bag=TEXT)],
    "cashier": [describe(get_ticket_price, visitor=TEXT), describe(add_up, prices=NUMBERS)],
}
FUNCTIONS = {
    "get_exhibit": get_exhibit,
    "get_bag_rule": get_bag_rule,
    "get_ticket_price": get_ticket_price,
    "add_up": add_up,
}


def run_tool(call):
    result = FUNCTIONS[call["name"]](**call["input"])
    return {"type": "tool_result", "tool_use_id": call["id"], "content": result}


RELEASE = {
    "scout": {"instruction": "Look up the time, the hall and the bag rule. Use two sentences."},
    "cashier": {"instruction": "Look up each ticket price and add them up. Use one sentence."},
    "host": {"instruction": "Write one friendly reply from the notes. Leave no fact out."},
}

client = anthropic.Anthropic()
MODEL = os.environ.get("MODEL", "claude-opus-5-6")


def render(step, recipe, inputs):
    request = {"system": recipe["instruction"], "messages": inputs}
    if step in TOOLS:
        request["tools"] = TOOLS[step]
    return request


def infer(step, request):
    response = client.messages.create(
        model=MODEL, max_tokens=16000, output_config={"effort": "medium"}, **request
    )
    return [block.to_dict() for block in response.content]


def text_of(blocks):
    return "".join(block["text"] for block in blocks if block["type"] == "text")


def run_agent(step, text, invoke):
    """One agent is a loop: the model asks for tools until it can answer."""
    messages = [{"role": "user", "content": text}]
    while True:
        reply = invoke(step, messages)
        messages.append({"role": "assistant", "content": reply})
        calls = [block for block in reply if block["type"] == "tool_use"]
        if not calls:
            return text_of(reply)
        messages.append({"role": "user", "content": [run_tool(call) for call in calls]})


def workflow(question, invoke):
    facts = run_agent("scout", question, invoke)
    price = run_agent("cashier", question, invoke)
    notes = f"Question: {question}\nScout: {facts}\nCashier: {price}"
    return run_agent("host", notes, invoke)


question = "Two adults, one child, one backpack: when can we see Orbit, and what do we pay?"
edit = Edit("cashier", "instruction", RELEASE["cashier"]["instruction"] + " Show the sum.")
experiment = Experiment(RELEASE, render, infer, workflow)
for arm, run in experiment.run("workflow", edit, entry=question, compare=True).items():
    print(f"{arm}: {len(run['calls'])} model calls")
    for step in RELEASE:
        last = [call for call in run["calls"] if call["step"] == step][-1]
        print(f"  {step:8}{text_of(last['response'])}")
