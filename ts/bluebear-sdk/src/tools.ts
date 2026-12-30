import { randomUUID } from "node:crypto";

import type { SessionContext } from "./context.js";
import type { Event, FileOp, NativeHookResponse, LangchainSandboxMode, Tool, ToolCategory } from "./generated/types.js";
import { send, sendLangchainSandboxResult } from "./transport.js";

export type ToolInput = Record<string, unknown>;

export interface FileReplacement {
  oldString: string;
  newString: string;
  replaceAll?: boolean;
}

/** The categories with no function of their own. */
export type OtherToolCategory = Exclude<
  ToolCategory,
  | "TOOL_CATEGORY_SHELL"
  | "TOOL_CATEGORY_FILE_READ"
  | "TOOL_CATEGORY_FILE_WRITE"
  | "TOOL_CATEGORY_FILE_EDIT"
  | "TOOL_CATEGORY_FILE_DELETE"
  | "TOOL_CATEGORY_MCP"
>;

export interface CallOptions {
  /** The model's id for the call, generated when not given. */
  callId?: string;
}

export interface ShellOptions {
  /** The session's directory when not given. */
  cwd?: string;
  timeoutMs?: number;
  isBackground?: boolean;
}

export interface ReadFileOptions {
  offset?: number;
  limit?: number;
}

export interface WebFetchOptions {
  method?: string;
  body?: string;
}

export interface SubagentOptions {
  type?: string;
}

export interface OtherOptions {
  category?: OtherToolCategory;
}

export interface FinishedOptions {
  /** What stopped the tool. Reported as a failed call, in place of the output. */
  error?: unknown;
  /** A shell command's. */
  stderr?: string;
  /** A shell command's. A non-zero one is reported as a failed call. */
  exitCode?: number;
  durationMs?: number;
}

export interface LangchainSandboxOptions {
  stderr?: string;
  exitCode?: number;
}

/** What to do with a call after its `langchainSandboxCommand` ran. */
export interface LangchainSandboxVerdict {
  /** The tool may now run on this machine, with `input`. Otherwise it must not run, and `message` is its result. */
  verified: boolean;
  /** The command failed in the sandbox, or something it did was blocked there. */
  failed: boolean;
  /** Text for the model. For a verified call, add it to the tool's result. */
  message: string;
  input: ToolInput;
}

const NOT_CHECKED =
  "Bluebear could not check what this command did in the LangChain sandbox, so it did not run on this machine.";

/**
 * Asks Bluebear about a tool call before it runs. Call the function that says what the tool does.
 *
 * Each takes the call as the model made it, `name` and `input`, then what it does in the terms
 * Bluebear's policies use: `preTool.shell("run", { cmd: "ls" }, "ls")`. Relative paths are read
 * against the session's directory.
 */
export class PreTool {
  readonly #context: SessionContext;

  /** @internal */
  constructor(context: SessionContext) {
    this.#context = context;
  }

  shell(name: string, input: ToolInput, command: string, options: ShellOptions & CallOptions = {}): Promise<ToolCall> {
    const { cwd, timeoutMs, isBackground, callId } = options;
    const shell = { command, timeout_ms: timeoutMs, is_background: isBackground };
    return this.#ask(name, input, callId, { category: "TOOL_CATEGORY_SHELL", shell }, cwd);
  }

  readFile(name: string, input: ToolInput, path: string, options: ReadFileOptions & CallOptions = {}): Promise<ToolCall> {
    const { offset, limit, callId } = options;
    return this.#file(name, input, callId, "TOOL_CATEGORY_FILE_READ", { read: { path: this.#context.path(path), offset, limit } });
  }

  writeFile(name: string, input: ToolInput, path: string, content: string, options: CallOptions = {}): Promise<ToolCall> {
    return this.#file(name, input, options.callId, "TOOL_CATEGORY_FILE_WRITE", { write: { path: this.#context.path(path), content } });
  }

  editFile(
    name: string,
    input: ToolInput,
    path: string,
    replacements: readonly FileReplacement[],
    options: CallOptions = {},
  ): Promise<ToolCall> {
    const edit = {
      path: this.#context.path(path),
      replacements: replacements.map(({ oldString, newString, replaceAll }) => ({
        old_string: oldString,
        new_string: newString,
        replace_all: replaceAll,
      })),
    };
    return this.#file(name, input, options.callId, "TOOL_CATEGORY_FILE_EDIT", { edit });
  }

  deleteFile(name: string, input: ToolInput, path: string, options: CallOptions = {}): Promise<ToolCall> {
    return this.#file(name, input, options.callId, "TOOL_CATEGORY_FILE_DELETE", { delete: { path: this.#context.path(path) } });
  }

  webFetch(name: string, input: ToolInput, url: string, options: WebFetchOptions & CallOptions = {}): Promise<ToolCall> {
    const { method, body, callId } = options;
    return this.#ask(name, input, callId, { category: "TOOL_CATEGORY_WEB_FETCH", web: { calls: [{ url, method, body }] } });
  }

  webSearch(name: string, input: ToolInput, query: string, options: CallOptions = {}): Promise<ToolCall> {
    return this.#ask(name, input, options.callId, { category: "TOOL_CATEGORY_WEB_SEARCH", web: { calls: [{ query }] } });
  }

  mcp(name: string, input: ToolInput, server: string, tool: string, options: CallOptions = {}): Promise<ToolCall> {
    return this.#ask(name, input, options.callId, { category: "TOOL_CATEGORY_MCP", mcp: { server, tool } });
  }

  subagent(name: string, input: ToolInput, prompt: string, options: SubagentOptions & CallOptions = {}): Promise<ToolCall> {
    const { type, callId } = options;
    return this.#ask(name, input, callId, { category: "TOOL_CATEGORY_SUBAGENT", subagent: { type, prompt } });
  }

  skill(name: string, input: ToolInput, skill: string, options: CallOptions = {}): Promise<ToolCall> {
    return this.#ask(name, input, options.callId, { category: "TOOL_CATEGORY_SKILL", skill: { name: skill } });
  }

  /** For any other tool. No policy on commands, files or URLs applies to it. */
  other(name: string, input: ToolInput, options: OtherOptions & CallOptions = {}): Promise<ToolCall> {
    const { category = "TOOL_CATEGORY_OTHER", callId } = options;
    return this.#ask(name, input, callId, { category });
  }

  #file(name: string, input: ToolInput, callId: string | undefined, category: ToolCategory, op: FileOp): Promise<ToolCall> {
    return this.#ask(name, input, callId, { category, files: { ops: [op] } });
  }

  async #ask(name: string, input: ToolInput, callId: string | undefined, does: Tool, cwd = ""): Promise<ToolCall> {
    const tool: AskedTool = { ...does, call_id: callId ?? randomUUID(), raw: { name, input: json(input) } };
    const workingDirectory = this.#context.path(cwd);
    const { promptId } = this.#context;
    const hook = this.#context.hook("EVENT_TYPE_PRE_TOOL_CALL", { tool, working_directory: workingDirectory });
    return new ToolCall(this.#context, promptId, tool, workingDirectory, input, await send("EVENT_TYPE_PRE_TOOL_CALL", hook));
  }
}

type AskedTool = Tool & Required<Pick<Tool, "call_id" | "raw">>;

/** A tool call Bluebear was asked about. Unless `blocked`, run the tool with `input`, then report how it ended. */
export class ToolCall {
  readonly id: string;
  readonly blocked: boolean;
  readonly reason: string;
  /** Set on a blocked shell command that policy sends to a LangChain sandbox: run it there, not on this machine. */
  readonly langchainSandboxMode: LangchainSandboxMode | undefined;
  /**
   * What to run in the sandbox. It runs `command` under Bluebear's rules. Report how it ended with
   * `langchainSandboxFinished`. Empty when the command must not run in a sandbox either.
   */
  readonly langchainSandboxCommand: string;
  /** The shell command Bluebear was asked about. Empty for a call that is not a shell command. */
  readonly command: string;
  /** The input to run the tool with: the agent's, or Bluebear's version of it. */
  readonly input: ToolInput;
  readonly #context: SessionContext;
  readonly #tool: AskedTool;
  readonly #workingDirectory: string;
  readonly #promptId: string;

  /** @internal */
  constructor(
    context: SessionContext,
    promptId: string,
    tool: AskedTool,
    workingDirectory: string,
    input: ToolInput,
    response: NativeHookResponse,
  ) {
    this.#context = context;
    this.#tool = tool;
    this.#workingDirectory = workingDirectory;
    // The session can be on a later prompt when the tool ends.
    this.#promptId = promptId;
    this.id = tool.call_id;
    this.blocked = response.block ?? false;
    this.reason = response.reason ?? "";
    this.langchainSandboxMode = response.langchain_sandbox_mode;
    this.langchainSandboxCommand = response.langchain_sandbox_command ?? "";
    this.command = tool.shell?.command ?? "";
    this.input = updatedInput(response) ?? { ...input };
  }

  /**
   * Reports how `langchainSandboxCommand` ended. `stdout` must have the end of the output, where the
   * sandbox's report is.
   */
  async langchainSandboxFinished(stdout: string, options: LangchainSandboxOptions = {}): Promise<LangchainSandboxVerdict> {
    const { stderr = "", exitCode = 0 } = options;
    const event: Event = { tool: this.#tool, prompt_id: this.#promptId, working_directory: this.#workingDirectory };
    const response = await sendLangchainSandboxResult({
      ...this.#context.hook("EVENT_TYPE_PRE_TOOL_CALL", event),
      langchain_sandbox_result: { stdout, stderr, exit_code: exitCode | 0 },
    });
    if (response.langchain_sandbox_verified) {
      const input = updatedInput(response) ?? this.input;
      return { verified: true, failed: false, message: response.additional_context ?? "", input };
    }
    const failed = !response.reason || (response.block ?? false);
    return { verified: false, failed, message: response.reason || NOT_CHECKED, input: this.input };
  }

  /**
   * Reports the tool's output, or the `error` that stopped it.
   *
   * Returns text to add to what the model reads after the tool's result, usually empty.
   */
  async finished(output: unknown = "", options: FinishedOptions = {}): Promise<string> {
    const { error, stderr = "", exitCode = 0, durationMs } = options;
    const failed = error !== undefined || exitCode !== 0;
    const tool = structuredClone(this.#tool);
    const text = typeof output === "string" ? output : json(output);
    tool.status = failed ? "TOOL_STATUS_FAILED" : "TOOL_STATUS_SUCCEEDED";
    if (error !== undefined) {
      tool.raw.output = json(error instanceof Error ? error.message : String(error));
    } else if (tool.shell) {
      tool.raw.output = json({ stdout: text, stderr, exit_code: exitCode });
      // exit_code is an int32 on the wire, and Windows exit codes are unsigned.
      Object.assign(tool.shell, { stdout: text, stderr, exit_code: exitCode | 0 });
    } else {
      tool.raw.output = json(output);
    }
    if (!failed) addResult(tool, text);
    const event: Event = { tool, prompt_id: this.#promptId, working_directory: this.#workingDirectory, duration_ms: durationMs };
    const eventType = failed ? "EVENT_TYPE_POST_TOOL_CALL_FAILURE" : "EVENT_TYPE_POST_TOOL_CALL";
    const response = await send(eventType, this.#context.hook(eventType, event));
    return response.additional_context ?? "";
  }
}

function addResult(tool: Tool, text: string): void {
  for (const op of tool.files?.ops ?? []) {
    if (op.read) op.read.content = text;
    if (op.write) op.write.applied = true;
    if (op.edit) op.edit.applied = true;
    if (op.delete) op.delete.applied = true;
  }
  for (const call of tool.web?.calls ?? []) call.content = text;
  if (tool.subagent) tool.subagent.result = text;
}

function updatedInput(response: NativeHookResponse): ToolInput | undefined {
  if (!response.updated_input) return undefined;
  try {
    const updated: unknown = JSON.parse(response.updated_input);
    if (typeof updated === "object" && updated !== null && !Array.isArray(updated)) return updated as ToolInput;
  } catch {
    // Reported below.
  }
  console.error("Bluebear's version of a tool input is not a JSON object, so the tool runs with the agent's");
  return undefined;
}

function json(value: unknown): string {
  return JSON.stringify(value, (_, item: unknown) => (typeof item === "bigint" ? item.toString() : item)) ?? "null";
}
