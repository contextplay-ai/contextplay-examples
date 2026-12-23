"""Play 5: test a revised edit on the same questions and write the record."""

from pathlib import Path

from contextplay import Edit
from desk import RELEASE, experiment

QUESTIONS = [
    "When does Orbit open?",
    "When can I have lunch?",
    "When does Orbit open tomorrow?",
]
SENTENCE = "Name the day the visitor asks about. If they name none, say 'today'."

current = RELEASE["answer"]["instruction"]
edit = Edit("answer", "instruction", f"{current} {SENTENCE}")

record = f"# Decision\n\nStep: {edit.step}\nAdded: {SENTENCE}\n"
for question in QUESTIONS:
    runs = experiment.run("workflow", edit, entry=question, compare=True)
    record += f"\n{question}\n"
    record += f"- before: {runs['baseline']['result']}\n"
    record += f"- after: {runs['candidate']['result']}\n"
record += "\nDecision:\nReason:\n"

Path("decision.md").write_text(record)
print(record)
