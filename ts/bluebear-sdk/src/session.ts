import { randomUUID } from "node:crypto";
import path from "node:path";

import { SessionContext } from "./context.js";
import type { Event, EventType, NativeHookResponse } from "./generated/types.js";
import { PreTool } from "./tools.js";
import { send } from "./transport.js";

export interface SessionOptions {
  agentVersion?: string;
  /** The member a background agent runs for. */
  ownerEmail?: string;
  model?: string;
}

export interface StartSessionOptions extends SessionOptions {
  /** Generated when not given. */
  sessionId?: string;
}

export interface ResumeSessionOptions extends SessionOptions {
  /** The session's `promptId` after its last prompt. When not given, the handler uses the session's open prompt. */
  promptId?: string;
  /** For a subagent, any unique id. The session id and `agent` are then the main agent's. */
  subagentId?: string;
  /** The subagent that started this one, if any. */
  parentSubagentId?: string;
  /**
   * Set when the agent runs each call's `langchainSandboxCommand` in a LangChain sandbox and reports it
   * with `langchainSandboxFinished`. Without it, such calls are only blocked.
   */
  hasLangchainSandbox?: boolean;
}

export interface PromptDecision {
  blocked: boolean;
  reason: string;
  /** The prompt to send to the model: the user's, or Bluebear's version of it. */
  text: string;
  /** Shown to the user when not empty. */
  notice: string;
}

/** A tool call the model's turn made. */
export interface LLMToolUse {
  callId: string;
  name: string;
  /** The input the model wrote for the call, as JSON. */
  input: string;
}

export interface LLMResponseOptions {
  toolUses?: readonly LLMToolUse[];
  inputTokens?: number;
  outputTokens?: number;
  cacheReadTokens?: number;
  cacheCreationTokens?: number;
}

/**
 * Starts a conversation and reports it to the Bluebear handler on this machine.
 *
 * `agent` is the name the console shows.
 */
export async function startSession(agent: string, cwd: string, options: StartSessionOptions = {}): Promise<Session> {
  const context = sessionContext(agent, cwd, options.sessionId ?? randomUUID(), options);
  await send("EVENT_TYPE_SESSION_START", context.hook("EVENT_TYPE_SESSION_START"));
  return new Session(context);
}

/** Returns a session that was already started, here or in another process. */
export function resumeSession(agent: string, cwd: string, sessionId: string, options: ResumeSessionOptions = {}): Session {
  return new Session(sessionContext(agent, cwd, sessionId, options));
}

function sessionContext(agent: string, cwd: string, sessionId: string, options: ResumeSessionOptions): SessionContext {
  if (!agent) throw new Error("agent is required");
  const { agentVersion = "", ownerEmail = "", model = "", promptId, subagentId, parentSubagentId, hasLangchainSandbox } = options;
  return new SessionContext(
    agent,
    agentVersion,
    ownerEmail,
    sessionId,
    path.resolve(cwd),
    model,
    promptId,
    subagentId,
    parentSubagentId,
    hasLangchainSandbox,
  );
}

export class Session {
  readonly id: string;
  readonly preTool: PreTool;
  readonly #context: SessionContext;

  /** @internal */
  constructor(context: SessionContext) {
    this.#context = context;
    this.id = context.sessionId;
    this.preTool = new PreTool(context);
  }

  /** The id of the last prompt, which what follows is reported under. */
  get promptId(): string {
    return this.#context.promptId;
  }

  async end(): Promise<void> {
    await this.#send("EVENT_TYPE_SESSION_END");
  }

  /** Reports that the agent finished answering the prompt, or why it stopped before that. */
  async stop(reason = ""): Promise<void> {
    await this.#send("EVENT_TYPE_STOP", { stop_reason: reason });
  }

  async prompt(text: string): Promise<PromptDecision> {
    this.#context.promptId = randomUUID();
    const response = await this.#send("EVENT_TYPE_PROMPT", { prompt: text });
    const rewritten = response.updated_prompt;
    if (!rewritten) return promptDecision(text, response);
    const second = await this.#send("EVENT_TYPE_PROMPT", { prompt: rewritten });
    return promptDecision(rewritten, { ...second, notice: response.notice || second.notice });
  }

  async llmThinking(text: string): Promise<void> {
    await this.#send("EVENT_TYPE_LLM_THINKING", { llm_thinking: text });
  }

  async llmResponse(text: string, options: LLMResponseOptions = {}): Promise<void> {
    const { toolUses = [], inputTokens, outputTokens, cacheReadTokens, cacheCreationTokens } = options;
    await this.#send("EVENT_TYPE_LLM_RESPONSE", {
      llm_response: text,
      llm_tool_uses: toolUses.map(({ callId, name, input }) => ({ call_id: callId, name, input })),
      input_tokens: inputTokens,
      output_tokens: outputTokens,
      cache_read_tokens: cacheReadTokens,
      cache_creation_tokens: cacheCreationTokens,
    });
  }

  #send(eventType: EventType, fields: Event = {}): Promise<NativeHookResponse> {
    return send(eventType, this.#context.hook(eventType, fields));
  }
}

function promptDecision(text: string, response: NativeHookResponse): PromptDecision {
  return { blocked: response.block ?? false, reason: response.reason ?? "", text, notice: response.notice ?? "" };
}
