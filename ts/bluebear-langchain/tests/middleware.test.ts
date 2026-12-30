/** Runs a LangChain agent with the middleware, through a stand-in for the handler's binary. */
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { afterEach, beforeEach, test } from "node:test";

import { Command, MemorySaver, interrupt } from "@langchain/langgraph";
import * as bluebear from "@bluebear-io/langchain";
import { AIMessage, type BaseMessage, HumanMessage, ToolMessage, createAgent, fakeModel, tool } from "langchain";
import { z } from "zod";

const HANDLER = `#!${process.execPath}
const fs = require("node:fs");
const { event, owner_email, has_langchain_sandbox, langchain_sandbox_result: result } = JSON.parse(fs.readFileSync(0, "utf8"));
fs.appendFileSync(__dirname + "/hooks", JSON.stringify({ ...event, owner_email }) + "\\n");
const hook = process.argv[4];
const command = event.tool?.shell?.command ?? "";
let response = {};
if (hook === "Prompt" && event.prompt.includes("secret")) response = { block: true, reason: "no secrets" };
if (hook === "PreToolCall" && command.startsWith("rm")) response = { block: true, reason: "no deletes" };
if (hook === "PreToolCall" && command === "ls") response = { updated_input: JSON.stringify({ command: "ls # checked" }) };
if (hook === "PreToolCall" && (command.includes("npm") || JSON.stringify(event.tool).includes("curl"))) {
  response = { block: true, reason: "not here" };
  if (command && has_langchain_sandbox) response.langchain_sandbox_command = "wrapped " + command;
}
if (hook === "LangchainSandboxResult" && !command.includes("unanswered")) {
  const exitCode = result.exit_code ?? 0;
  const seen = "exit=" + exitCode + " " + result.stdout;
  response = { block: exitCode !== 0, reason: seen };
  if (command.includes("curl") && !exitCode) {
    const updated_input = JSON.stringify({ command: command + " # checked" });
    response = { langchain_sandbox_verified: true, additional_context: seen, updated_input };
  }
}
console.log(JSON.stringify(response));
`;

const run = tool(({ command }) => `ran ${command}`, {
  name: "run",
  description: "Run a command.",
  schema: z.object({ command: z.string() }),
});

const lookup = tool(
  (): string => {
    throw new Error("lookup is down");
  },
  { name: "lookup", description: "Look a topic up.", schema: z.object({ topic: z.string() }) },
);

const runMapping: bluebear.Tool = {
  pre: (args) => bluebear.shell(args.command),
  post: (message) => bluebear.shellResult(message.text, { exitCode: message.text.includes("false") ? 3 : 0 }),
};

async function langchainSandbox(command: string): Promise<bluebear.ShellResult> {
  if (command.includes("broken")) throw new Error("no sandbox");
  return bluebear.shellResult(`sandboxed ${command}`, { exitCode: command.includes("fails") ? 4 : 0 });
}

const originalPath = process.env.PATH;
let home: string;
let checkpointer: MemorySaver;

beforeEach(() => {
  home = mkdtempSync(path.join(tmpdir(), "bluebear-"));
  writeFileSync(path.join(home, "bluebear"), HANDLER, { mode: 0o755 });
  process.env.PATH = home;
  checkpointer = new MemorySaver();
});

afterEach(() => {
  process.env.PATH = originalPath;
  rmSync(home, { recursive: true });
});

function agentOf(answers: (AIMessage | Error)[], agentTools: any[], tools: Record<string, bluebear.Tool> = { run: runMapping }) {
  const model = fakeModel();
  for (const answer of answers) model.respond(answer);
  const middleware = [bluebear.middleware("acme", { tools, ownerEmail: "default@acme.com", langchainSandbox })];
  return createAgent({ model, tools: agentTools, middleware, checkpointer });
}

function prompt(text: string) {
  return { messages: [new HumanMessage(text)] };
}

function thread(configurable: Record<string, unknown> = {}) {
  return { configurable: { thread_id: "t1", ...configurable } };
}

async function ask(prompts: string[], answers: AIMessage[], tools?: Record<string, bluebear.Tool>): Promise<BaseMessage[]> {
  const agent = agentOf(answers, [run, lookup], tools);
  const { messages } = await agent.invoke({ messages: prompts.map((text) => new HumanMessage(text)) }, thread());
  return messages;
}

function hooks(): any[] {
  return readFileSync(path.join(home, "hooks"), "utf8")
    .trimEnd()
    .split("\n")
    .map((line) => JSON.parse(line));
}

function call(name: string, args: Record<string, unknown>, id = "c1"): AIMessage {
  return new AIMessage({ content: "", tool_calls: [{ name, args, id, type: "tool_call" }] });
}

function toolMessages(messages: BaseMessage[]): ToolMessage[] {
  return messages.filter((message) => ToolMessage.isInstance(message));
}

test("a run is reported, and the command Bluebear returned is run", async () => {
  const messages = await ask(["list files"], [call("run", { command: "ls" }), new AIMessage("done")]);

  assert.deepEqual(toolMessages(messages).map((message) => message.text), ["ran ls # checked"]);
  const events = hooks();
  assert.deepEqual(
    events.map((event) => event.event_type.replace("EVENT_TYPE_", "")),
    ["SESSION_START", "PROMPT", "LLM_RESPONSE", "PRE_TOOL_CALL", "POST_TOOL_CALL", "LLM_RESPONSE", "STOP"],
  );
  assert.deepEqual(JSON.parse(events[2].llm_tool_uses[0].input), { command: "ls" });
  assert.equal(events[3].tool.call_id, "c1");
  assert.equal(events[3].tool.raw.name, "run");
});

test("the model is reported when its answer does not name it", async () => {
  const model = fakeModel().respond(call("run", { command: "ls" })).respond(new AIMessage("done"));
  model.getLsParams = () => ({ ls_model_type: "chat", ls_model_name: "acme-large" });
  const middleware = [bluebear.middleware("acme", { tools: { run: runMapping } })];
  await createAgent({ model, tools: [run], middleware }).invoke(prompt("list files"));

  const models = hooks().map((event) => [event.event_type.replace("EVENT_TYPE_", ""), event.model]);
  assert.deepEqual(models.slice(2), [
    ["LLM_RESPONSE", "acme-large"],
    ["PRE_TOOL_CALL", "acme-large"],
    ["POST_TOOL_CALL", "acme-large"],
    ["LLM_RESPONSE", "acme-large"],
    ["STOP", "acme-large"],
  ]);
});

test("a blocked tool does not run, and the model reads why", async () => {
  const messages = await ask(["clean up"], [call("run", { command: "rm -rf x" }), new AIMessage("ok")]);

  assert.deepEqual(toolMessages(messages).map((message) => [message.text, message.status]), [["no deletes", "error"]]);
});

test("a blocked prompt never reaches the model, and the thread goes on", async () => {
  let messages = await ask(["my secret", "another secret"], []);

  assert.deepEqual(
    messages.map((message) => message.text),
    ["[Prompt blocked by Bluebear]", "[Prompt blocked by Bluebear]", "no secrets"],
  );

  messages = await ask(["hello"], [new AIMessage("hi")]);

  assert.equal(messages.at(-1)?.text, "hi");
  assert.ok(!messages.some((message) => HumanMessage.isInstance(message) && message.text.includes("secret")));
  const events = hooks();
  assert.equal(new Set(events.map((event) => event.session_id)).size, 1);
  assert.equal(events.filter((event) => event.event_type === "EVENT_TYPE_SESSION_START").length, 1);
});

test("a tool that throws is reported as failed, and the model reads the error", async () => {
  const messages = await ask(["look it up"], [call("lookup", { topic: "x" }), new AIMessage("it is down")]);

  assert.equal(messages.at(-1)?.text, "it is down");
  assert.deepEqual(toolMessages(messages).map((message) => message.status), ["error"]);
  const post = hooks().find((event) => event.event_type === "EVENT_TYPE_POST_TOOL_CALL_FAILURE");
  assert.equal(post.tool.category, "TOOL_CATEGORY_OTHER");
  assert.equal(JSON.parse(post.tool.raw.output), "lookup is down");
});

test("a command that post says failed is reported as failed", async () => {
  await ask(["run it"], [call("run", { command: "false" }), new AIMessage("it failed")]);

  const post = hooks().find((event) => event.event_type === "EVENT_TYPE_POST_TOOL_CALL_FAILURE");
  assert.equal(post.tool.shell.exit_code, 3);
});

const failing: Record<string, bluebear.Tool> = {
  pre: { pre: (args) => bluebear.readFile(args.missing.path), post: (message) => bluebear.result(message.text) },
  post: { pre: () => bluebear.readFile("a"), post: (message) => bluebear.result(message.artifact.missing) },
};
for (const [name, mapping] of Object.entries(failing)) {
  test(`a ${name} that fails does not break the agent`, async () => {
    const messages = await ask(["list files"], [call("run", { command: "ls" }), new AIMessage("done")], { run: mapping });

    assert.deepEqual(toolMessages(messages).map((message) => message.text), ["ran ls"]);
  });
}

test("a missing handler does not break the agent", async () => {
  process.env.PATH = "";

  const messages = await ask(["list files"], [call("run", { command: "ls" }), new AIMessage("done")]);

  assert.deepEqual(messages.map((message) => message.text), ["list files", "", "ran ls", "done"]);
});

test("a model that fails ends the turn, and its error is kept", async () => {
  const down = new RangeError("model is down");

  await assert.rejects(agentOf([down], [run]).invoke(prompt("hello"), thread()), (error) => error === down);

  const stop = hooks().at(-1);
  assert.deepEqual([stop.event_type, stop.stop_reason], ["EVENT_TYPE_STOP", "error"]);
});

test("a pause for a human is reported, and the resumed run stays on the prompt", async () => {
  const approve = tool(({ what }) => String(interrupt(what)), {
    name: "approve",
    description: "Ask a human.",
    schema: z.object({ what: z.string() }),
  });
  const agent = agentOf([call("approve", { what: "deploy" }), new AIMessage("deployed")], [approve]);
  await agent.invoke(prompt("deploy"), thread({ bluebear_owner_email: "dana@acme.com" }));
  const paused = hooks().at(-1);
  assert.deepEqual([paused.event_type, paused.stop_reason], ["EVENT_TYPE_STOP", "interrupted"]);

  const { messages } = await agent.invoke(new Command({ resume: "yes" }), thread());

  assert.equal(messages.at(-1)?.text, "deployed");
  const events = hooks();
  assert.deepEqual([events.at(-1).event_type, events.at(-1).stop_reason || ""], ["EVENT_TYPE_STOP", ""]);
  assert.equal(new Set(events.slice(1).map((event) => event.prompt_id)).size, 1);
  assert.deepEqual(new Set(events.map((event) => event.owner_email)), new Set(["dana@acme.com"]));
});

test("each run can have its own owner", async () => {
  await agentOf([new AIMessage("1")], [run]).invoke(prompt("one"), thread({ bluebear_owner_email: "dana@acme.com" }));
  await agentOf([new AIMessage("2")], [run]).invoke(prompt("two"), thread());

  const prompts = hooks().filter((event) => event.event_type === "EVENT_TYPE_PROMPT");
  assert.deepEqual(prompts.map((event) => event.owner_email), ["dana@acme.com", "default@acme.com"]);
});

test("an agent that a tool runs is a subagent in the same session", async () => {
  const delegating = (name: string, inner: ReturnType<typeof agentOf>) =>
    tool(async () => (await inner.invoke(prompt("subtask"), { configurable: { thread_id: name } })).messages.at(-1)?.text ?? "", {
      name,
      description: "Run another agent.",
      schema: z.object({}),
    });
  const leaf = agentOf([call("run", { command: "pwd" }, "leaf"), new AIMessage("leaf done")], [run]);
  const middle = agentOf([call("ask_leaf", {}, "middle"), new AIMessage("middle done")], [delegating("ask_leaf", leaf)]);
  const main = agentOf([call("ask_middle", {}, "main"), new AIMessage("done")], [delegating("ask_middle", middle)]);

  const { messages } = await main.invoke(prompt("go"), thread({ bluebear_owner_email: "dana@acme.com" }));

  assert.equal(messages.at(-1)?.text, "done");
  const events = hooks();
  const count = (type: string) => events.filter((event) => event.event_type === `EVENT_TYPE_${type}`).length;
  assert.deepEqual([count("SESSION_START"), count("PROMPT"), count("STOP")], [1, 1, 1]);
  assert.equal(new Set(events.map((event) => `${event.session_id} ${event.owner_email}`)).size, 1);
  assert.equal(new Set(events.slice(1).map((event) => event.prompt_id)).size, 1);
  const pre = (id: string) => events.find((event) => event.event_type === "EVENT_TYPE_PRE_TOOL_CALL" && event.tool.call_id === id);
  assert.ok(!pre("main").subagent_id);
  assert.ok(pre("middle").subagent_id && !pre("middle").parent_subagent_id);
  assert.equal(pre("leaf").parent_subagent_id, pre("middle").subagent_id);
  assert.notEqual(pre("leaf").subagent_id, pre("middle").subagent_id);
});

for (const { command, status, ranHere, expected } of [
  { command: "npm install x", status: "success", ranHere: false, expected: "exit=0 sandboxed wrapped npm install x" },
  { command: "npm fails", status: "error", ranHere: false, expected: "exit=4 sandboxed wrapped npm fails" },
  { command: "curl x", status: "success", ranHere: true, expected: "exit=0 sandboxed wrapped curl x" },
  { command: "curl fails", status: "error", ranHere: false, expected: "exit=4 sandboxed wrapped curl fails" },
  { command: "npm broken", status: "error", ranHere: false, expected: "no sandbox" },
  { command: "curl broken", status: "error", ranHere: false, expected: "no sandbox" },
  { command: "npm unanswered", status: "error", ranHere: false, expected: "could not check" },
  { command: "curl unanswered", status: "error", ranHere: false, expected: "could not check" },
  { command: "rm x", status: "error", ranHere: false, expected: "no deletes" },
]) {
  test(`policy decides where \`${command}\` runs`, async () => {
    const call = { name: "run", args: { command }, id: "c1" };
    const messages = await ask(["go"], [new AIMessage({ content: "", tool_calls: [call] }), new AIMessage("done")]);

    const message = messages.find((message) => ToolMessage.isInstance(message));
    assert.equal(message?.status, status);
    assert.ok(message?.text.includes(expected), message?.text);
    assert.equal(message?.text.includes(`ran ${command} # checked`), ranHere);
  });
}

test("a call that is not a shell command is never sent to the sandbox", async () => {
  const messages = await ask(["go"], [call("lookup", { topic: "curl" }), new AIMessage("done")]);

  assert.deepEqual(toolMessages(messages).map((message) => [message.status, message.text]), [["error", "not here"]]);
});
