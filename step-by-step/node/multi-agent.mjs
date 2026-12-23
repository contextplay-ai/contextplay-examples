import { execFileSync } from "node:child_process";

import { Experiment } from "contextplay";

const EXHIBITS = { orbit: "Orbit opens at 10:30 in Hall B." };
const PRICES = { adult: "An adult ticket costs 12 euros.", child: "A child ticket costs 5 euros." };
const BAGS = { backpack: "Backpacks go in the free lockers by the main entrance." };

const FUNCTIONS = {
  get_exhibit: ({ name }) => EXHIBITS[name.toLowerCase()] ?? "No exhibit has that name.",
  get_bag_rule: ({ bag }) => BAGS[bag.toLowerCase()] ?? "Small bags may stay with you.",
  get_ticket_price: ({ visitor }) => PRICES[visitor.toLowerCase()] ?? "Use adult or child.",
  add_up: ({ prices }) => String(prices.reduce((sum, price) => sum + price, 0)),
};

/** The input of a tool that needs one value: text, unless you name another type. */
function needs(name, type = { type: "string" }) {
  return { type: "object", properties: { [name]: type }, required: [name] };
}

const TOOLS = {
  scout: [
    {
      name: "get_exhibit",
      description: "Return the opening time and hall of one exhibit.",
      input_schema: needs("name"),
    },
    {
      name: "get_bag_rule",
      description: "Return the museum rule for one kind of bag, such as backpack.",
      input_schema: needs("bag"),
    },
  ],
  cashier: [
    {
      name: "get_ticket_price",
      description: "Return the ticket price for one visitor type: adult or child.",
      input_schema: needs("visitor"),
    },
    {
      name: "add_up",
      description: "Add a list of ticket prices in euros.",
      input_schema: needs("prices", { type: "array", items: { type: "integer" } }),
    },
  ],
};

const RELEASE = {
  scout: { instruction: "Look up the time, the hall and the bag rule. Use two sentences." },
  cashier: { instruction: "Look up each ticket price and add them up. Use one sentence." },
  host: { instruction: "Write one friendly reply from the notes. Leave no fact out." },
};

function render(step, recipe, inputs) {
  const request = {
    system: recipe.instruction,
    output_config: { effort: "medium" },
    messages: inputs,
  };
  if (TOOLS[step]) request.tools = TOOLS[step];
  return request;
}

function infer(step, request) {
  const input = JSON.stringify(request);
  return JSON.parse(execFileSync(process.execPath, ["ask.mjs"], { input, encoding: "utf8" }));
}

const text = (reply) => reply.find((block) => block.type === "text").text;

/** One agent is a small loop: the model asks for tools until it can answer. */
function runAgent(step, question, invoke) {
  const messages = [{ role: "user", content: question }];
  for (let turn = 0; turn < 10; turn++) {
    const reply = invoke(step, messages);
    const uses = reply.filter((block) => block.type === "tool_use");
    if (uses.length === 0) return text(reply);
    const results = uses.map((use) => ({
      type: "tool_result",
      tool_use_id: use.id,
      content: FUNCTIONS[use.name](use.input),
    }));
    messages.push({ role: "assistant", content: reply }, { role: "user", content: results });
  }
  throw new Error(`The ${step} did not finish in 10 turns.`);
}

function workflow(question, invoke) {
  const facts = runAgent("scout", question, invoke);
  const price = runAgent("cashier", question, invoke);
  const notes = `Question: ${question}\nScout: ${facts}\nCashier: ${price}`;
  return text(invoke("host", [{ role: "user", content: notes }]));
}

const question =
  "Two adults, one child, one backpack: when can we see Orbit, and what do we pay?";
const value = RELEASE.cashier.instruction + " Show the sum.";
const edit = { step: "cashier", field: "instruction", value };
const experiment = new Experiment(RELEASE, render, infer, workflow);
const arms = experiment.run("workflow", edit, { entry: question, compare: true });
for (const [arm, run] of Object.entries(arms)) {
  console.log(`${arm}: ${run.calls.length} model calls`);
  for (const step of Object.keys(RELEASE)) {
    const last = run.calls.findLast((call) => call.step === step);
    console.log(`  ${step.padEnd(8)}${text(last.response)}`);
  }
}
