"""Guide: replay one saved call with an edit and read the result field by field."""

import json
import os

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
first = experiment.run("workflow", entry="When does Orbit open?")["candidate"]
saved = first["calls"][-1]
print(json.dumps(saved, indent=2))

edit = Edit("answer", "instruction", RELEASE["answer"]["instruction"] + " Start with 'Today:'.")
report = experiment.run("prompt", edit, snapshot=saved, compare=True)
for arm, run in report.items():
    print(arm)
    print("  scope   ", run["scope"])
    print("  calls   ", [call["step"] for call in run["calls"]])
    print("  system  ", run["calls"][0]["request"]["system"])
    print("  result  ", run["result"])
    print("  visited ", run["visited"])

baseline, candidate = report["baseline"], report["candidate"]
print("same input:   ", baseline["calls"][0]["inputs"] == candidate["calls"][0]["inputs"])
print("same revision:", baseline["revision"] == candidate["revision"])
