"""Guide: replay a whole workflow with an edit, without sending anything twice."""

import os

import anthropic

from contextplay import Edit, Experiment

client = anthropic.Anthropic()
MODEL = os.environ.get("MODEL", "claude-opus-5-6")

RELEASE = {
    "route": {"instruction": "Which desk should answer? Reply with one word: hours or tickets."},
    "hours": {"instruction": "Orbit opens at 10:30 in Hall B. Reply in one sentence."},
    "tickets": {"instruction": "An adult ticket costs 12 euros. Reply in one sentence."},
}


def render(step, recipe, inputs):
    return {
        "system": recipe["instruction"],
        "messages": [{"role": "user", "content": inputs}],
    }


def infer(step, request):
    reply = client.messages.create(model=MODEL, max_tokens=16000, **request)
    return "".join(block.text for block in reply.content if block.type == "text")


def send_mail(text):
    raise NotImplementedError("connect your mail service here")


def workflow(question, invoke, send=send_mail):
    choice = invoke("route", question).lower()
    desk = "tickets" if "tickets" in choice else "hours"
    reply = invoke(desk, question)
    send(reply)
    return reply


outbox = []


def rehearsal(question, invoke):
    return workflow(question, invoke, send=outbox.append)


experiment = Experiment(RELEASE, render, infer, rehearsal)
question = "What does an adult ticket cost?"
edit = Edit("tickets", "instruction", RELEASE["tickets"]["instruction"] + " Start with 'Today:'.")
for arm, run in experiment.run("workflow", edit, entry=question, compare=True).items():
    print(arm)
    print("  steps   ", " > ".join(call["step"] for call in run["calls"]))
    print("  visited ", run["visited"])
    print("  result  ", run["result"])
print("mails kept in the outbox:", len(outbox))
