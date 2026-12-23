import { execFileSync } from "node:child_process";

import { Experiment } from "contextplay";

const GUIDE = {
  hours: "The museum opens at 10:00 and closes at 17:00. Orbit opens at 10:30 in Hall B.",
  bags: "Backpacks go in the free lockers by the main entrance. Handbags may stay with you.",
  tickets: "An adult ticket costs 12 euros. A child ticket costs 5 euros.",
  food: "The cafe in Hall A serves lunch from 12:00. No food in the exhibit halls.",
  access: "Every hall has a step-free entrance. The help desk lends wheelchairs for free.",
};

function words(text) {
  const found = text.toLowerCase().match(/[a-z]+/g) ?? [];
  return new Set(found.map((word) => word.replace(/s+$/, "")));
}

/** Return the two pages that share the most words with the question. */
function search(question) {
  const asked = words(question);
  const shared = (name) => [...words(GUIDE[name])].filter((word) => asked.has(word)).length;
  const best = Object.keys(GUIDE).sort((a, b) => shared(b) - shared(a));
  return best.slice(0, 2).map((name) => `[${name}] ${GUIDE[name]}`);
}

const INSTRUCTION =
  "You run a museum help desk. Answer from the guide pages only. Reply in one sentence.";
const RELEASE = { answer: { instruction: INSTRUCTION } };

function render(step, recipe, inputs) {
  const pages = inputs.pages.join("\n");
  const content = `Guide pages:\n${pages}\n\nQuestion: ${inputs.question}`;
  return { system: recipe.instruction, messages: [{ role: "user", content }] };
}

function infer(step, request) {
  const input = JSON.stringify(request);
  const reply = execFileSync(process.execPath, ["ask.mjs"], { input, encoding: "utf8" });
  return JSON.parse(reply).find((block) => block.type === "text").text;
}

function workflow(question, invoke) {
  const pages = search(question);
  return invoke("answer", { question, pages });
}

const experiment = new Experiment(RELEASE, render, infer, workflow);
const question = "Can I take my backpack into Orbit?";
const first = experiment.run("workflow", undefined, { entry: question }).candidate;
const saved = first.calls[0];
console.log(["pages", ...saved.inputs.pages].join("\n  "));
console.log("app       ", first.result);

const value = INSTRUCTION + " End with the name of the page you used.";
const edit = { step: "answer", field: "instruction", value };
const arms = experiment.run("prompt", edit, { snapshot: saved, compare: true });
for (const [arm, run] of Object.entries(arms)) {
  console.log(arm.padEnd(10), run.result);
}
