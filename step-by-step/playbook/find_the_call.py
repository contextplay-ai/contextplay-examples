"""Play 1: print every model call of one run."""

from desk import RELEASE, experiment

first = experiment.run("workflow", entry="When does Orbit open?")["candidate"]
for call in first["calls"]:
    print(call["step"])
    print("  told to ", RELEASE[call["step"]]["instruction"])
    print("  answered", call["response"])
print("The visitor reads:", first["result"])
