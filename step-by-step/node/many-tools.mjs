import { execFileSync } from "node:child_process";

import { Experiment } from "contextplay";

const EXHIBITS = { orbit: "Orbit opens at 10:30 in Hall B." };
const PRICES = { adult: "An adult ticket costs 12 euros.", child: "A child ticket costs 5 euros." };
const BAGS = { backpack: "Backpacks go in the free lockers by the main entrance." };

const FUNCTIONS = {
  get_exhibit: ({ name }) => EXHIBITS[name.toLowerCase()] ?? "No exhibit has that name.",
  get_ticket_price: ({ visitor }) => PRICES[visitor.toLowerCase()] ?? "Use adult or child.",
  get_bag_rule: ({ bag }) => BAGS[bag.toLowerCase()] ?? "Small bags may stay with you.",
};

/** The input of a tool that needs one piece of text. */
function needs(name) {
  return { type: "object", properties: { [name]: { type: "string" } }, required: [name] };
}

const TOOLS = [
  {
    name: "get_exhibit",
    description: "Return the opening time and hall of one exhibit.",
    input_schema: needs("name"),
  },
  {
    name: "get_ticket_price",
    description: "Return the ticket price for one visitor type: adult or child.",
    input_schema: needs("visitor"),
  },
  {
    name: "get_bag_rule",
    description: "Return the museum rule for one kind of bag, such as backpack.",
    input_schema: needs("bag"),
  },
];

const INSTRUCTION =
  "You plan museum visits. Look up every fact with a tool. Use at most three sentences.";
const RELEASE = { planner: { instruction: INSTRUCTION } };

function render(step, recipe, inputs) {
  return {
    system: recipe.instruction,
    output_config: { effort: "medium" },
    tools: TOOLS,
    messages: inputs,
  };
}

function infer(step, request) {
  const input = JSON.stringify(request);
  return JSON.parse(execFileSync(process.execPath, ["ask.mjs"], { input, encoding: "utf8" }));
}

const text = (reply) => reply.find((block) => block.type === "text").text;
const toolUses = (reply) => reply.filter((block) => block.type === "tool_use");

function workflow(question, invoke) {
  const messages = [{ role: "user", content: question }];
  for (let turn = 0; turn < 10; turn++) {
    const reply = invoke("planner", messages);
    const uses = toolUses(reply);
    if (uses.length === 0) return text(reply);
    const results = uses.map((use) => ({
      type: "tool_result",
      tool_use_id: use.id,
      content: FUNCTIONS[use.name](use.input),
    }));
    messages.push({ role: "assistant", content: reply }, { role: "user", content: results });
  }
  throw new Error("The agent did not finish in 10 turns.");
}

const question =
  "Two adults, one child, one backpack: when can we see Orbit, and what do we pay?";
const value = INSTRUCTION + " Check the rule for any bag first.";
const edit = { step: "planner", field: "instruction", value };
const experiment = new Experiment(RELEASE, render, infer, workflow);
const arms = experiment.run("workflow", edit, { entry: question, compare: true });
for (const [arm, run] of Object.entries(arms)) {
  const uses = run.calls.flatMap((call) => toolUses(call.response));
  console.log(`${arm}: ${run.calls.length} model calls`);
  console.log("  tools ", uses.map((use) => use.name).join(", "));
  console.log("  answer", run.result);
}
