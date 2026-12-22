import { isGraphBubbleUp } from "@langchain/langgraph";
import { type LLMResponseOptions, type LLMToolUse, type PreTool, type Session, type ToolCall, resumeSession, startSession } from "bluebear-sdk";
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
  /** The member a background agent runs for. */
  ownerEmail?: string;
}

type Post = (message: ToolMessage) => ShellResult | Result;
type RequestedCall = ToolCallRequest["toolCall"];

// Kept in the checkpoint, so all the runs of a thread are one Bluebear session. LangChain keeps
// state whose name starts with an underscore out of the agent's input and output.
const stateSchema = z.object({
  _bluebearSessionId: z.string().optional(),
  _bluebearPromptBlocked: z.boolean().optional(),
});

type State = z.infer<typeof stateSchema> & { messages: BaseMessage[] };

/**
 * Reports an agent's prompts, LLM turns and tool calls to Bluebear, and applies its decisions.
 *
 *     import * as bluebear from "bluebear-langchain";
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
 */
export function middleware(agent: string, options: MiddlewareOptions) {
  if (!agent) throw new Error("agent is required");
  const { tools, cwd = process.cwd(), agentVersion, ownerEmail } = options;
  const unmapped = new Set<string>();

  function session(state: State): Session {
    return resumeSession(agent, cwd, state._bluebearSessionId ?? "", { agentVersion, ownerEmail, model: modelOf(state.messages) });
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

  return createMiddleware({
    name: "Bluebear",
    stateSchema,

    beforeAgent: {
      canJumpTo: ["end"],
      hook: async (state) => {
        const current = state._bluebearSessionId ? session(state) : await startSession(agent, cwd, { agentVersion, ownerEmail });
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
        const update = { _bluebearSessionId: current.id, _bluebearPromptBlocked: blockReason !== undefined };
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
      if (!state._bluebearPromptBlocked) await session(state).stop();
    },

    wrapToolCall: async (request, handler) => {
      const [call, post] = await ask(session(request.state).preTool, request.toolCall);
      if (call.blocked) return blockedMessage(request.toolCall, call.reason);
      let output: Awaited<ReturnType<typeof handler>>;
      try {
        output = await handler({ ...request, toolCall: { ...request.toolCall, args: call.input } });
      } catch (error) {
        if (isGraphBubbleUp(error)) throw error; // a pause for a human, not a failure
        await call.finished("", { error });
        throw request.runtime.signal?.aborted ? error : recoverable(error, request.toolCall);
      }
      if (!ToolMessage.isInstance(output)) {
        await call.finished();
        return output;
      }
      return withContext(output, await finish(call, output, post));
    },
  });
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

function blockedMessage(toolCall: RequestedCall, reason: string): ToolMessage {
  return new ToolMessage({
    content: reason || "Blocked by Bluebear",
    tool_call_id: toolCall.id ?? "",
    name: toolCall.name,
    status: "error",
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
