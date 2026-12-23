"""Playbook: a museum help desk that makes two model calls. Every play imports it."""

import os

import anthropic

from contextplay import Experiment

client = anthropic.Anthropic()
MODEL = os.environ.get("MODEL", "claude-opus-5-6")

GUIDE = (
    "The museum opens at 10:00 and closes at 17:00. Orbit opens at 10:30 in Hall B. "
    "The cafe in Hall A serves lunch from 12:00."
)

RELEASE = {
    "find": {"instruction": "Look up the time and the hall. Use one sentence."},
    "answer": {"instruction": "Greet the visitor. Then answer from the notes in one sentence."},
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
