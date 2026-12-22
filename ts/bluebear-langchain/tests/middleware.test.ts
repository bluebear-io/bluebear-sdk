/** Runs a LangChain agent with the middleware, through a stand-in for the handler's binary. */
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { afterEach, beforeEach, test } from "node:test";

import { MemorySaver } from "@langchain/langgraph";
import * as bluebear from "bluebear-langchain";
import { AIMessage, type BaseMessage, HumanMessage, ToolMessage, createAgent, fakeModel, tool } from "langchain";
import { z } from "zod";

const HANDLER = `#!${process.execPath}
const fs = require("node:fs");
const { event } = JSON.parse(fs.readFileSync(0, "utf8"));
fs.appendFileSync(__dirname + "/hooks", JSON.stringify(event) + "\\n");
const hook = process.argv[4];
const command = event.tool?.shell?.command ?? "";
let response = {};
if (hook === "Prompt" && event.prompt.includes("secret")) response = { block: true, reason: "no secrets" };
if (hook === "PreToolCall" && command.startsWith("rm")) response = { block: true, reason: "no deletes" };
if (hook === "PreToolCall" && command === "ls") response = { updated_input: JSON.stringify({ command: "ls # checked" }) };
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

async function ask(prompts: string[], answers: AIMessage[], tools: Record<string, bluebear.Tool> = { run: runMapping }): Promise<BaseMessage[]> {
  const model = fakeModel();
  for (const answer of answers) model.respond(answer);
  const agent = createAgent({ model, tools: [run, lookup], middleware: [bluebear.middleware("acme", { tools })], checkpointer });
  const { messages } = await agent.invoke(
    { messages: prompts.map((prompt) => new HumanMessage(prompt)) },
    { configurable: { thread_id: "t1" } },
  );
  return messages;
}

function hooks(): any[] {
  return readFileSync(path.join(home, "hooks"), "utf8")
    .trimEnd()
    .split("\n")
    .map((line) => JSON.parse(line));
}

function call(name: string, args: Record<string, unknown>): AIMessage {
  return new AIMessage({ content: "", tool_calls: [{ name, args, id: "c1", type: "tool_call" }] });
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
