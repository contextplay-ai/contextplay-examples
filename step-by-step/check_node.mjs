// Check the Node.js examples offline against the scripted stand-in, standin.py. Needs python3.
//     npm install --prefix node
//     node check_node.mjs --pages ../../contextplay-docs
//     node check_node.mjs simple-prompt --quickstarts ../../contextplay-tutorials/quickstarts
// --pages also compares the handbook pages in that folder with the files, and --quickstarts the
// Node.js quickstart, which uses the first level. The packages come from node/node_modules or, if
// that folder does not exist, from the one named in NODE_PATH.

import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { once } from "node:events";
import * as fs from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const FILES = join(import.meta.dirname, "node");
const LEVELS = ["simple-prompt", "rag", "one-tool", "many-tools", "multi-agent"];
const lines = (path) => fs.readFileSync(path, "utf8").split("\n").filter((line) => line.trim());
const sent = (log) => lines(log).map((line) => JSON.parse(line));

/** Run one example. ContextPlay must record exactly the requests the stand-in received. */
async function drive(example, log) {
  const { Experiment } = await import(pathToFileURL(createRequire(example).resolve("contextplay")));
  const run = Experiment.prototype.run;
  const recorded = [];
  Experiment.prototype.run = function (scope, edit, options) {
    const arms = run.call(this, scope, edit, options);
    const requests = Object.values(arms).map((arm) => arm.calls.map((call) => call.request));
    recorded.push(...requests.flat());
    if (scope === "prompt") assert(requests.every((calls) => calls.length === 1), "calls per arm");
    if (edit) {
      const added = edit.value.replace(this.release[edit.step][edit.field], "");
      const reached = requests.map((calls) => calls.some(({ system }) => system.includes(added)));
      assert.deepEqual(reached, [false, true], "the edit must reach the candidate only");
    }
    return arms;
  };
  await import(pathToFileURL(example));
  // ask.mjs adds the model and max_tokens, so ContextPlay never sees them.
  const received = sent(log).map(({ body: { model, max_tokens, ...request } }) => request);
  assert(received.length, "the example never called the model");
  assert.deepEqual(received, recorded, "a model call was made outside ContextPlay");
}

/** The page's js blocks, in order, are ask.mjs and the example. Its text block is the output. */
function comparePage(page, level, output) {
  const shown = { js: [], text: [] };
  for (const [, kind, body] of fs.readFileSync(page, "utf8").matchAll(/^```(\w+)\n(.*?)^```$/gms)) {
    shown[kind]?.push(...body.split("\n").filter((line) => line.trim()));
  }
  const js = ["ask", level].flatMap((name) => lines(join(FILES, `${name}.mjs`)));
  assert.deepEqual({ page, ...shown }, { page, js, text: output.trimEnd().split("\n") });
}

/** Run one level in a temporary folder that holds what a reader's folder holds. */
async function check(level, { pages, quickstarts }) {
  const packages = [join(FILES, "node_modules"), process.env.NODE_PATH ?? ""].find(fs.existsSync);
  assert(packages, "run npm install in the node folder first");
  const folder = fs.mkdtempSync(join(tmpdir(), "contextplay-node-"));
  const [example, log] = [join(folder, `${level}.mjs`), join(folder, "requests.jsonl")];
  fs.writeFileSync(log, "");
  const serve = [join(import.meta.dirname, "standin.py"), "0", log];
  const standin = spawn("python3", serve, { stdio: ["ignore", "pipe", "inherit"] });
  try {
    fs.copyFileSync(join(FILES, "ask.mjs"), join(folder, "ask.mjs"));
    fs.copyFileSync(join(FILES, `${level}.mjs`), example);
    fs.symlinkSync(resolve(packages), join(folder, "node_modules"));
    const env = { PATH: process.env.PATH, HOME: folder, ANTHROPIC_API_KEY: "offline" };
    env.ANTHROPIC_BASE_URL = String(await once(standin.stdout, "data")).trim();
    const args = [import.meta.filename, "--drive", example, log];
    const options = { cwd: folder, env, encoding: "utf8", timeout: 60_000 };
    const { status, stdout, stderr } = spawnSync(process.execPath, args, options);
    const refused = sent(log).flatMap((line) => line.error ?? []);
    assert(status === 0 && !refused.length, [level, stdout, stderr, ...refused].join("\n"));
    if (pages) comparePage(join(pages, `example-node-${level}.md`), level, stdout);
    if (quickstarts && level === "simple-prompt") {
      comparePage(join(quickstarts, "node.md"), level, stdout);
    }
    console.log(`ok node/${level}.mjs, ${sent(log).length} model calls`);
  } finally {
    standin.kill();
    fs.rmSync(folder, { recursive: true });
  }
}

const folder = { type: "string" };
const options = { pages: folder, quickstarts: folder, drive: { type: "boolean" } };
const { values, positionals } = parseArgs({ options, allowPositionals: true });
if (values.drive) await drive(...positionals);
else for (const level of positionals.length ? positionals : LEVELS) await check(level, values);
