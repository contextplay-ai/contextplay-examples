"""Play 2: compare one edit on one saved call."""

from contextplay import Edit
from desk import RELEASE, experiment

first = experiment.run("workflow", entry="When does Orbit open?")["candidate"]
saved = first["calls"][-1]

current = RELEASE["answer"]["instruction"]
edit = Edit("answer", "instruction", current + " Say 'today' next to the time.")
for arm, run in experiment.run("prompt", edit, snapshot=saved, compare=True).items():
    print(f"{arm:10} {run['result']}")
