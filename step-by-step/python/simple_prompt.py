"""Plain Python, level 1: one prompt. Change its instruction and read both answers."""

import os

import anthropic

from contextplay import Edit, Experiment

INSTRUCTION = "You run a museum help desk. Orbit opens at 10:30 in Hall B. Reply in one sentence."
RELEASE = {"reply": {"instruction": INSTRUCTION}}

client = anthropic.Anthropic()
MODEL = os.environ.get("MODEL", "claude-opus-5-6")


def render(step, recipe, inputs):
    return {"system": recipe["instruction"], "messages": [{"role": "user", "content": inputs}]}


def infer(step, request):
    response = client.messages.create(model=MODEL, max_tokens=16000, **request)
    return "".join(block.text for block in response.content if block.type == "text")


def workflow(question, invoke):
    return invoke("reply", question)


experiment = Experiment(RELEASE, render, infer, workflow)
first = experiment.run("workflow", entry="When does Orbit open?")["candidate"]
print("app       ", first["result"])

edit = Edit("reply", "instruction", INSTRUCTION + " Start with 'Today:'.")
saved = first["calls"][0]
for arm, run in experiment.run("prompt", edit, snapshot=saved, compare=True).items():
    print(f"{arm:10} {run['result']}")
