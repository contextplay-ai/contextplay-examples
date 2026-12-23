"""Plain Python, level 3: one agent, one tool. Change the answer without running the tool again."""

import os

import anthropic

from contextplay import Edit, Experiment

TIMES = {"orbit": "Orbit opens at 10:30 in Hall B."}


def get_opening_time(exhibit):
    print(f"  tool: get_opening_time({exhibit})")
    return TIMES.get(exhibit.lower(), "No exhibit has that name.")


TOOLS = [
    {
        "name": "get_opening_time",
        "description": "Return today's opening time and hall for one exhibit.",
        "input_schema": {
            "type": "object",
            "properties": {"exhibit": {"type": "string"}},
            "required": ["exhibit"],
        },
    }
]


def run_tool(call):
    result = get_opening_time(**call["input"])
    return {"type": "tool_result", "tool_use_id": call["id"], "content": result}


INSTRUCTION = "You run a museum help desk. Look up times with your tool. Reply in one sentence."
RELEASE = {"desk": {"instruction": INSTRUCTION}}

client = anthropic.Anthropic()
MODEL = os.environ.get("MODEL", "claude-opus-5-6")


def render(step, recipe, inputs):
    return {"system": recipe["instruction"], "tools": TOOLS, "messages": inputs}


def infer(step, request):
    response = client.messages.create(model=MODEL, max_tokens=16000, **request)
    return [block.to_dict() for block in response.content]


def text_of(blocks):
    return "".join(block["text"] for block in blocks if block["type"] == "text")


def workflow(question, invoke):
    messages = [{"role": "user", "content": question}]
    while True:
        reply = invoke("desk", messages)
        messages.append({"role": "assistant", "content": reply})
        calls = [block for block in reply if block["type"] == "tool_use"]
        if not calls:
            return text_of(reply)
        messages.append({"role": "user", "content": [run_tool(call) for call in calls]})


experiment = Experiment(RELEASE, render, infer, workflow)
first = experiment.run("workflow", entry="When does Orbit open today?")["candidate"]
print("app       ", first["result"])


def plain(messages):
    """Keep what each turn said and which tools it called. Drop the hidden reasoning."""
    hidden = ("thinking", "redacted_thinking")
    turns = []
    for turn in messages:
        if turn["role"] == "assistant":
            turn = {**turn, "content": [b for b in turn["content"] if b["type"] not in hidden]}
        turns.append(turn)
    return turns


last_call = first["calls"][-1]
saved = {"step": "desk", "inputs": plain(last_call["inputs"])}
edit = Edit("desk", "instruction", INSTRUCTION + " Name the hall before the time.")
for arm, run in experiment.run("prompt", edit, snapshot=saved, compare=True).items():
    print(f"{arm:10} {text_of(run['result'])}")
