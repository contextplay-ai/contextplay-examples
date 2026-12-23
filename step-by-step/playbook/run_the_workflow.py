"""Play 3: compare the same edit on the whole app."""

from contextplay import Edit
from desk import RELEASE, experiment

current = RELEASE["answer"]["instruction"]
edit = Edit("answer", "instruction", current + " Say 'today' next to the time.")
runs = experiment.run("workflow", edit, entry="When does Orbit open?", compare=True)
for arm, run in runs.items():
    print(arm)
    print("  steps  ", " > ".join(call["step"] for call in run["calls"]))
    print("  visited", run["visited"])
    print("  result ", run["result"])
