"""Guide: save one model call to a file, replay it later, and see a changed file refused."""

import json
import os
from pathlib import Path

import anthropic

from contextplay import Edit, Experiment

client = anthropic.Anthropic()
MODEL = os.environ.get("MODEL", "claude-opus-5-6")

GUIDE = (
    "The museum opens at 10:00 and closes at 17:00. Orbit opens at 10:30 in Hall B. "
    "The cafe in Hall A serves lunch from 12:00."
)

RELEASE = {
    "find": {"instruction": "Look up the time and the hall. Use one sentence."},
    "answer": {"instruction": "Write one friendly reply from the notes. Leave no fact out."},
}


def render(step, recipe, inputs):
    return {
        "system": recipe["instruction"],
        "messages": [{"role": "user", "content": inputs}],
    }


def infer(step, request):
    reply = client.messages.create(model=MODEL, max_tokens=16000, **request)
    return "".join(block.text for block in reply.content if block.type == "text")


def workflow(question, invoke):
    fact = invoke("find", f"Guide: {GUIDE}\nQuestion: {question}")
    return invoke("answer", f"Question: {question}\nNotes: {fact}")


experiment = Experiment(RELEASE, render, infer, workflow)
file = Path("saved_call.json")
if not file.exists():
    first = experiment.run("workflow", entry="When does Orbit open?")["candidate"]
    file.write_text(json.dumps(first["calls"][-1], indent=2))
    print("saved     ", file)

saved = json.loads(file.read_text())
edit = Edit("answer", "instruction", RELEASE["answer"]["instruction"] + " Start with 'Today:'.")
for arm, run in experiment.run("prompt", edit, snapshot=saved, compare=True).items():
    print(f"{arm:10} {run['result']}")

saved["inputs"] += " Orbit is closed today."
try:
    experiment.run("prompt", edit, snapshot=saved)
except ValueError as error:
    print("refused   ", error)
