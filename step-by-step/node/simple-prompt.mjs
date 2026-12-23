import { execFileSync } from "node:child_process";

import { Experiment } from "contextplay";

const INSTRUCTION =
  "You run a museum help desk. Orbit opens at 10:30 in Hall B. Reply in one sentence.";
const RELEASE = { reply: { instruction: INSTRUCTION } };

function render(step, recipe, inputs) {
  return { system: recipe.instruction, messages: [{ role: "user", content: inputs }] };
}

function infer(step, request) {
  const input = JSON.stringify(request);
  const reply = execFileSync(process.execPath, ["ask.mjs"], { input, encoding: "utf8" });
  return JSON.parse(reply).find((block) => block.type === "text").text;
}

function workflow(question, invoke) {
  return invoke("reply", question);
}

const experiment = new Experiment(RELEASE, render, infer, workflow);
const question = "When does Orbit open?";
const first = experiment.run("workflow", undefined, { entry: question }).candidate;
console.log("app       ", first.result);

const value = INSTRUCTION + " Start with 'Today:'.";
const edit = { step: "reply", field: "instruction", value };
const saved = first.calls[0];
const arms = experiment.run("prompt", edit, { snapshot: saved, compare: true });
for (const [arm, run] of Object.entries(arms)) {
  console.log(arm.padEnd(10), run.result);
}
