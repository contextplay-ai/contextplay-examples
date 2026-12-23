"""Plain Python, level 2: local RAG. Search a small guide, then answer from the pages found."""

import os
import re

import anthropic

from contextplay import Edit, Experiment

GUIDE = {
    "hours": "The museum opens at 10:00 and closes at 17:00. Orbit opens at 10:30 in Hall B.",
    "bags": "Backpacks go in the free lockers by the main entrance. Handbags may stay with you.",
    "tickets": "An adult ticket costs 12 euros. A child ticket costs 5 euros.",
    "food": "The cafe in Hall A serves lunch from 12:00. No food in the exhibit halls.",
    "access": "Every hall has a step-free entrance. The help desk lends wheelchairs for free.",
}


def words(text):
    return {word.rstrip("s") for word in re.findall(r"[a-z]+", text.lower())}


def search(question):
    """Return the two pages that share the most words with the question."""

    def shared(name):
        return len(words(question) & words(GUIDE[name]))

    best = sorted(GUIDE, key=shared, reverse=True)[:2]
    return [f"[{name}] {GUIDE[name]}" for name in best]


INSTRUCTION = "You run a museum help desk. Answer from the guide pages only. Reply in one sentence."
RELEASE = {"answer": {"instruction": INSTRUCTION}}

client = anthropic.Anthropic()
MODEL = os.environ.get("MODEL", "claude-opus-5-6")


def render(step, recipe, inputs):
    pages = "\n".join(inputs["pages"])
    content = f"Guide pages:\n{pages}\n\nQuestion: {inputs['question']}"
    return {"system": recipe["instruction"], "messages": [{"role": "user", "content": content}]}


def infer(step, request):
    response = client.messages.create(model=MODEL, max_tokens=16000, **request)
    return "".join(block.text for block in response.content if block.type == "text")


def workflow(question, invoke):
    pages = search(question)
    return invoke("answer", {"question": question, "pages": pages})


experiment = Experiment(RELEASE, render, infer, workflow)
first = experiment.run("workflow", entry="Can I take my backpack into Orbit?")["candidate"]
saved = first["calls"][0]
print("pages", *saved["inputs"]["pages"], sep="\n  ")
print("app       ", first["result"])

edit = Edit("answer", "instruction", INSTRUCTION + " End with the name of the page you used.")
for arm, run in experiment.run("prompt", edit, snapshot=saved, compare=True).items():
    print(f"{arm:10} {run['result']}")
