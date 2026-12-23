"""Play 4: compare the same edit on more questions."""

from contextplay import Edit
from desk import RELEASE, experiment

QUESTIONS = [
    "When does Orbit open?",
    "When can I have lunch?",
    "When does Orbit open tomorrow?",
]

current = RELEASE["answer"]["instruction"]
edit = Edit("answer", "instruction", current + " Say 'today' next to the time.")
for question in QUESTIONS:
    runs = experiment.run("workflow", edit, entry=question, compare=True)
    print(question)
    for arm, run in runs.items():
        print(f"  {arm:10} {run['result']}")
