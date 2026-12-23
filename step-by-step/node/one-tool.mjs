import { execFileSync } from "node:child_process";

import { Experiment } from "contextplay";

const TIMES = { orbit: "Orbit opens at 10:30 in Hall B." };

function getOpeningTime({ exhibit }) {
  console.log(`  tool: get_opening_time(${exhibit})`);
  return TIMES[exhibit.toLowerCase()] ?? "No exhibit has that name.";
}

const TOOLS = [
  {
    name: "get_opening_time",
    description: "Return today's opening time and hall for one exhibit.",
    input_schema: {
      type: "object",
      properties: { exhibit: { type: "string" } },
      required: ["exhibit"],
    },
  },
];

const INSTRUCTION =
  "You run a museum help desk. Look up times with your tool. Reply in one sentence.";
const RELEASE = { desk: { instruction: INSTRUCTION } };

function render(step, recipe, inputs) {
  return { system: recipe.instruction, tools: TOOLS, messages: inputs };
}

function infer(step, request) {
  const input = JSON.stringify(request);
  return JSON.parse(execFileSync(process.execPath, ["ask.mjs"], { input, encoding: "utf8" }));
}

const text = (reply) => reply.find((block) => block.type === "text").text;

function workflow(question, invoke) {
  const messages = [{ role: "user", content: question }];
  for (let turn = 0; turn < 10; turn++) {
    const reply = invoke("desk", messages);
    const uses = reply.filter((block) => block.type === "tool_use");
    if (uses.length === 0) return text(reply);
    const results = uses.map((use) => ({
      type: "tool_result",
      tool_use_id: use.id,
      content: getOpeningTime(use.input),
    }));
    messages.push({ role: "assistant", content: reply }, { role: "user", content: results });
  }
  throw new Error("The agent did not finish in 10 turns.");
}

const experiment = new Experiment(RELEASE, render, infer, workflow);
const question = "When does Orbit open today?";
const first = experiment.run("workflow", undefined, { entry: question }).candidate;
console.log("app       ", first.result);

/** Keep what each turn said and which tools it called. Drop the hidden reasoning. */
function plain(messages) {
  const hidden = ["thinking", "redacted_thinking"];
  const spoken = (blocks) => blocks.filter((block) => !hidden.includes(block.type));
  return messages.map((turn) =>
    turn.role === "assistant" ? { ...turn, content: spoken(turn.content) } : turn,
  );
}

const lastCall = first.calls.at(-1);
const saved = { step: "desk", inputs: plain(lastCall.inputs) };
const value = INSTRUCTION + " Name the hall before the time.";
const edit = { step: "desk", field: "instruction", value };
const arms = experiment.run("prompt", edit, { snapshot: saved, compare: true });
for (const [arm, run] of Object.entries(arms)) {
  console.log(arm.padEnd(10), text(run.result));
}
