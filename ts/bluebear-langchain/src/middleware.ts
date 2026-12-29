import { AsyncLocalStorage } from "node:async_hooks";
import { randomUUID } from "node:crypto";

import { isGraphBubbleUp, isGraphInterrupt } from "@langchain/langgraph";
import { type LLMResponseOptions, type LLMToolUse, type PreTool, type Session, type ToolCall, resumeSession, startSession } from "@bluebear-io/sdk";
import {
  AIMessage,
  type BaseMessage,
  HumanMessage,
  MiddlewareError,
  ToolInvocationError,
  ToolMessage,
  type ToolCallRequest,
  createMiddleware,
} from "langchain";
import { z } from "zod";

import { Action } from "./actions.js";
import { type Result, type ShellResult, result } from "./results.js";

/** Describes a tool to Bluebear, before and after each call. */
interface ToolOf<R extends ShellResult | Result> {
  /** Gets the arguments the model sent and returns what the call will do. */
  pre: (args: Record<string, any>) => Action<R>;
  /** Gets the message the tool returned, with its `artifact`, and returns how the call ended. */
  post: (message: ToolMessage) => R;
}

/**
 * Describes a tool to Bluebear, before and after each call. `post` returns the result type of
 * `pre`'s action: `shellResult(...)` for `shell(...)`, and `result(...)` for any other.
 *
 * `post` does not run when the tool threw, which is reported as a failure with the error's text,
 * when the call was blocked, or when the tool returned a LangGraph `Command`, which has no output.
 */
export type Tool = ToolOf<ShellResult> | ToolOf<Result>;

export interface MiddlewareOptions {
  /** What each call of a tool does, `pre`, and how it ended, `post`, by the tool's name. */
  tools: Record<string, Tool>;
  /** The process's directory when not given. */
  cwd?: string;
  agentVersion?: string;
  /**
   * The member a background agent runs for. To set it for one run, pass
   * `{ configurable: { bluebear_owner_email: ... } }` as the run's config.
   */
  ownerEmail?: string;
  /**
   * Runs a shell command in a LangChain sandbox and returns its result. The middleware calls it for a
   * command that policy sends to a sandbox, and gives the model its output. The tool then runs too
   * only if policy asks to verify the command and its exit code in the sandbox is 0. Without
   * `langchainSandbox`, or when it throws, such a command is blocked.
   */
  langchainSandbox?: (command: string) => Promise<ShellResult>;
}

const RAN_IN_SANDBOX =
  "Bluebear ran this command in a remote LangChain sandbox. It did not run on this machine, so nothing here changed.";
const FAILED_IN_SANDBOX =
  "Bluebear tried this command in a remote LangChain sandbox and it failed there, so it did not run on this machine.";
const VERIFIED_IN_SANDBOX =
  "Bluebear tried this command in a remote LangChain sandbox first. It succeeded there, so it then ran on this machine.";

type Post = (message: ToolMessage) => ShellResult | Result;
type RequestedCall = ToolCallRequest["toolCall"];

// Kept in the checkpoint, so all the runs of a thread are one Bluebear session. LangChain keeps
// state whose name starts with an underscore out of the agent's input and output.
const stateSchema = z.object({
  _bluebearRun: z
    .object({
      agent: z.string(),
      agentVersion: z.string().optional(),
      ownerEmail: z.string().optional(),
      sessionId: z.string(),
      promptId: z.string(),
      promptBlocked: z.boolean(),
      subagentId: z.string().optional(),
      parentSubagentId: z.string().optional(),
    })
    .optional(),
});

type State = z.infer<typeof stateSchema> & { messages: BaseMessage[] };
/** Who and what a run's events are reported as. */
type Run = NonNullable<State["_bluebearRun"]>;

/** The run whose tool is executing. An agent that starts inside the tool is its subagent. */
const outerRun = new AsyncLocalStorage<Run>();

/**
 * Reports an agent's prompts, LLM turns and tool calls to Bluebear, and applies its decisions.
 *
 *     import * as bluebear from "@bluebear-io/langchain";
 *
 *     bluebear.middleware("my-agent", {
 *       tools: {
 *         run: {
 *           pre: (args) => bluebear.shell(args.command),
 *           post: (message) => bluebear.shellResult(message.text, { exitCode: message.artifact }),
 *         },
 *         read: {
 *           pre: (args) => bluebear.readFile(args.path),
 *           post: (message) => bluebear.result(message.text),
 *         },
 *       },
 *     });
 *
 * `agent` is the name the console shows. A tool that is not in `tools` is reported by name, input
 * and output only, so no policy on commands, files or URLs applies to it. Put the middleware last in
 * `middleware: [...]`: it then checks the arguments the tool gets.
 *
 * An agent that a tool runs, with a middleware of its own, is reported as a subagent in the session
 * of the agent that called the tool.
 */
export function middleware(agent: string, options: MiddlewareOptions) {
  if (!agent) throw new Error("agent is required");
  const { tools, cwd = process.cwd(), agentVersion, ownerEmail, langchainSandbox } = options;
  const unmapped = new Set<string>();
  let warnedOfModel = false;

  // A run that was paused before the agent had this middleware has no session: the handler rejects
  // its hooks, which lets the agent go on.
  const unknownRun: Run = { agent, agentVersion, ownerEmail, sessionId: "", promptId: "", promptBlocked: false };

  function session(state: State, run = state._bluebearRun ?? unknownRun): Session {
    return resumeSession(run.agent, cwd, run.sessionId, { ...run, model: modelOf(state.messages) });
  }

  async function stop(state: State, reason: string | undefined): Promise<void> {
    if (reason === undefined) return;
    const run = state._bluebearRun ?? unknownRun;
    // A subagent's stop would end the main agent's prompt.
    if (!run.promptBlocked && !run.subagentId) await session(state, run).stop(reason);
  }

  async function nameModel(message: AIMessage, model: unknown, configurable: Record<string, unknown> = {}): Promise<void> {
    let reason = "its client does not have it";
    try {
      const name = await requestedModel(model, configurable);
      if (name) {
        message.response_metadata = { ...message.response_metadata, model_name: name };
        return;
      }
    } catch (error) {
      reason = errorName(error);
    }
    if (!warnedOfModel) console.warn(`Bluebear does not get the model's name: ${reason}`);
    warnedOfModel = true;
  }

  async function ask(preTool: PreTool, { name, args, id }: RequestedCall): Promise<[ToolCall, Post]> {
    const tool = Object.hasOwn(tools, name) ? tools[name] : undefined;
    if (!tool) {
      if (!unmapped.has(name)) {
        unmapped.add(name);
        console.warn(`The tool ${name} is not in \`tools\`, so Bluebear gets only its name, input and output`);
      }
      return [await preTool.other(name, args, { callId: id }), plainResult];
    }
    try {
      const action = tool.pre({ ...args });
      if (!(action instanceof Action)) throw new TypeError("pre must return an action, such as bluebear.shell(...)");
      return [await action.ask(preTool, name, args, id), checked(tool.post, action.resultKind, name)];
    } catch (error) {
      // Without the error's text, which can quote the arguments.
      console.error(`\`pre\` of the tool ${name} failed, so Bluebear gets only its name, input and output: ${errorName(error)}`);
      return [await preTool.other(name, args, { callId: id }), plainResult];
    }
  }

  /** The answer to a blocked call, or a note to add to the tool's result when the tool may run after all. */
  async function blocked(toolCall: RequestedCall, call: ToolCall): Promise<ToolMessage | string> {
    const reason = call.reason || "Blocked by Bluebear";
    const isRun = call.langchainSandboxMode === "LANGCHAIN_SANDBOX_MODE_RUN";
    const isVerify = call.langchainSandboxMode === "LANGCHAIN_SANDBOX_MODE_VERIFY";
    if (!langchainSandbox || (!isRun && !isVerify) || !call.command) return toolMessage(toolCall, reason, "error");
    try {
      const { exitCode, stdout, stderr } = await langchainSandbox(call.command);
      const output = `exit=${exitCode}\n${stdout}${stderr}`;
      if (isRun) return toolMessage(toolCall, `${RAN_IN_SANDBOX}\n\n${output}`, exitCode ? "error" : "success");
      if (exitCode !== 0) return toolMessage(toolCall, `${FAILED_IN_SANDBOX}\n\n${output}`, "error");
      return `${VERIFIED_IN_SANDBOX} Its output in the sandbox:\n\n${output}`;
    } catch (error) {
      // Without the error's text in the log, which can quote the command.
      console.error(`The LangChain sandbox failed, so the command is blocked: ${errorName(error)}`);
      const detail = error instanceof Error ? error.message : String(error);
      return toolMessage(toolCall, `${reason}\n\nThe LangChain sandbox could not run the command: ${detail}`, "error");
    }
  }

  return createMiddleware({
    name: "Bluebear",
    stateSchema,

    beforeAgent: {
      canJumpTo: ["end"],
      hook: async (state, runtime) => {
        const outer = outerRun.getStore();
        // One session has one agent name and one owner, so a subagent takes the main agent's.
        if (outer) return { _bluebearRun: { ...outer, subagentId: randomUUID(), parentSubagentId: outer.subagentId } };
        const identity = { agentVersion, ownerEmail: runOwner(runtime.configurable) ?? ownerEmail };
        const previous = state._bluebearRun;
        // A subagent's session belongs to another agent.
        const current =
          previous && !previous.subagentId ? session(state, { ...previous, ...identity }) : await startSession(agent, cwd, identity);
        const messages: BaseMessage[] = [];
        let blockReason: string | undefined;
        for (const message of newPrompts(state.messages)) {
          const decision = await current.prompt(message.text);
          if (decision.notice) console.warn(`Bluebear: ${decision.notice}`);
          if (decision.blocked) {
            // The thread keeps its messages, so the blocked text must not stay for the next run to send.
            messages.push(withText(message, "[Prompt blocked by Bluebear]"));
            blockReason ??= decision.reason || "Prompt blocked by Bluebear";
          } else if (decision.text !== message.text) {
            messages.push(withText(message, decision.text));
          }
        }
        const promptBlocked = blockReason !== undefined;
        const update = { _bluebearRun: { agent, ...identity, sessionId: current.id, promptId: current.promptId, promptBlocked } };
        if (blockReason === undefined) return { ...update, messages };
        return { ...update, messages: [...messages, new AIMessage(blockReason)], jumpTo: "end" as const };
      },
    },

    afterModel: async (state) => {
      const message = state.messages.findLast((item) => AIMessage.isInstance(item));
      if (!message) return;
      const current = session(state);
      const thinking = thinkingOf(message);
      if (thinking) await current.llmThinking(thinking);
      await current.llmResponse(message.text, { toolUses: toolUsesOf(message), ...usageOf(message) });
    },

    afterAgent: async (state) => {
      await stop(state, "");
    },

    wrapModelCall: async (request, handler) => {
      try {
        const message = await handler(request);
        if (AIMessage.isInstance(message) && !modelOf([message])) await nameModel(message, request.model, request.runtime.configurable);
        return message;
      } catch (error) {
        // An outer middleware can still retry. The run then goes on, on the same prompt, to its own stop.
        await stop(request.state, stopReason(error, request.runtime.signal));
        throw error;
      }
    },

    wrapToolCall: async (request, handler) => {
      const [call, post] = await ask(session(request.state).preTool, request.toolCall);
      const answer = call.blocked ? await blocked(request.toolCall, call) : "";
      if (typeof answer !== "string") return answer;
      let output: Awaited<ReturnType<typeof handler>>;
      try {
        output = await outerRun.run(request.state._bluebearRun ?? unknownRun, async () =>
          handler({ ...request, toolCall: { ...request.toolCall, args: call.input } }),
        );
      } catch (error) {
        const { signal } = request.runtime;
        const isPause = isGraphBubbleUp(error); // for a human, not a failure
        if (!isPause) await call.finished("", { error });
        // The model reads any other error, and the run goes on.
        if (!isPause && !signal?.aborted) throw recoverable(error, request.toolCall);
        await stop(request.state, stopReason(error, signal));
        throw error;
      }
      if (!ToolMessage.isInstance(output)) {
        await call.finished();
        return output;
      }
      return withContext(withContext(output, await finish(call, output, post)), answer);
    },
  });
}

/** Undefined when the run goes on, such as in another graph. */
function stopReason(error: unknown, signal: AbortSignal | undefined): string | undefined {
  if (isGraphInterrupt(error) || signal?.aborted) return "interrupted";
  return isGraphBubbleUp(error) ? undefined : "error";
}

function runOwner(configurable: Record<string, unknown> | undefined): string | undefined {
  const owner = configurable?.bluebear_owner_email;
  return owner ? String(owner) : undefined;
}

function finish(call: ToolCall, message: ToolMessage, post: Post): Promise<string> {
  if (message.status === "error") return call.finished("", { error: message.text });
  const outcome = post(message);
  if (outcome.kind === "shell") return call.finished(outcome.stdout, { stderr: outcome.stderr, exitCode: outcome.exitCode });
  return call.finished(outcome.output, { error: outcome.error });
}

function plainResult(message: ToolMessage): Result {
  return result(message.text);
}

function checked(post: Post, kind: "shell" | "other", name: string): Post {
  return (message) => {
    try {
      const outcome = post(message);
      if (outcome?.kind !== kind) throw new TypeError(`post must return ${kind === "shell" ? "shellResult" : "result"}(...)`);
      return outcome;
    } catch (error) {
      // Without the error's text, which can quote the output.
      console.error(`\`post\` of the tool ${name} failed, so its output is reported as a success: ${errorName(error)}`);
      return plainResult(message);
    }
  };
}

/**
 * LangChain turns a tool's error into a message for the model, but ends the run on an error that
 * comes through a middleware, unless it is a ToolInvocationError. An outer middleware, such as one
 * that retries, still catches it. The text is the one LangChain writes when there is no middleware.
 */
function recoverable(error: unknown, toolCall: RequestedCall): unknown {
  if (ToolInvocationError.isInstance(error) || MiddlewareError.isInstance(error)) return error;
  const invocationError = new ToolInvocationError(error, toolCall);
  invocationError.message = `${error}\n Please fix your mistakes.`;
  invocationError.cause = error;
  return invocationError;
}

function toolMessage(toolCall: RequestedCall, content: string, status: "success" | "error"): ToolMessage {
  return new ToolMessage({
    content,
    tool_call_id: toolCall.id ?? "",
    name: toolCall.name,
    status,
  });
}

function withContext(message: ToolMessage, context: string): ToolMessage {
  if (!context) return message;
  const { content, id, name, tool_call_id, status, artifact, metadata, additional_kwargs, response_metadata } = message;
  return new ToolMessage({
    content: typeof content === "string" ? `${content}\n\n${context}` : [...content, { type: "text", text: context }],
    id,
    name,
    tool_call_id,
    status,
    artifact,
    metadata,
    additional_kwargs,
    response_metadata,
  });
}

function newPrompts(messages: BaseMessage[]): HumanMessage[] {
  const last = messages.findLastIndex((message) => AIMessage.isInstance(message) || ToolMessage.isInstance(message));
  return messages.slice(last + 1).filter((message) => HumanMessage.isInstance(message));
}

/** Replaces the message's text and keeps its other content, such as images, and its id. */
function withText(message: HumanMessage, text: string): HumanMessage {
  const { content, id, name, additional_kwargs, response_metadata } = message;
  const others = typeof content === "string" ? [] : content.filter((block) => block.type !== "text");
  return new HumanMessage({
    content: others.length ? [{ type: "text", text }, ...others] : text,
    id,
    name,
    additional_kwargs,
    response_metadata,
  });
}

function modelOf(messages: BaseMessage[]): string {
  const metadata = messages.findLast((message) => AIMessage.isInstance(message))?.response_metadata as Record<string, unknown> | undefined;
  return String(metadata?.model_name || metadata?.model || "");
}

/** Gets the name from the model's client, as some providers' answers, such as Bedrock's, do not have it. */
async function requestedModel(model: any, configurable: Record<string, unknown>): Promise<string | undefined> {
  if (!model._getModelInstance) return model.getLsParams?.({}).ls_model_name;
  // `initChatModel` returns a wrapper, which keeps a client for each `configurable` it gets. The
  // thread's ID, for one, would add a client for each thread.
  const choice = Object.fromEntries(Object.entries(configurable).filter(([key]) => /(^|_)(model|modelProvider)$/.test(key)));
  const client = await model._getModelInstance({ configurable: choice });
  return client.getLsParams?.({}).ls_model_name;
}

function thinkingOf(message: AIMessage): string {
  return message.contentBlocks.flatMap((block) => (block.type === "reasoning" ? [block.reasoning] : [])).join("\n");
}

function toolUsesOf(message: AIMessage): LLMToolUse[] {
  return (message.tool_calls ?? []).map(({ id, name, args }) => ({ callId: id ?? "", name, input: JSON.stringify(args) }));
}

function usageOf(message: AIMessage): LLMResponseOptions {
  const usage = message.usage_metadata;
  if (!usage) return {};
  const cacheReadTokens = usage.input_token_details?.cache_read ?? 0;
  const cacheCreationTokens = usage.input_token_details?.cache_creation ?? 0;
  return {
    // LangChain counts the cached tokens as input too; Bluebear counts them apart.
    inputTokens: Math.max(usage.input_tokens - cacheReadTokens - cacheCreationTokens, 0),
    outputTokens: usage.output_tokens,
    cacheReadTokens,
    cacheCreationTokens,
  };
}

function errorName(error: unknown): string {
  return error instanceof Error ? error.name : typeof error;
}
