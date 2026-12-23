/** What a tool call does, in the terms Bluebear's policies use, whatever the agent's tool is called. */
import type {
  FileReplacement,
  OtherOptions,
  PreTool,
  ReadFileOptions,
  ShellOptions,
  SubagentOptions,
  ToolCall,
  ToolInput,
  WebFetchOptions,
} from "@bluebear-io/sdk";

import type { Result, ShellResult } from "./results.js";

type Ask = (preTool: PreTool, name: string, input: ToolInput, callId: string | undefined) => Promise<ToolCall>;

/** What a tool call does. `R` is what the tool's `post` must return for it. */
export class Action<R extends ShellResult | Result> {
  /** @internal */
  constructor(
    readonly ask: Ask,
    readonly resultKind: R["kind"],
  ) {}
}

export function shell(command: string, options: ShellOptions = {}): Action<ShellResult> {
  return new Action((preTool, name, input, callId) => preTool.shell(name, input, command, { ...options, callId }), "shell");
}

export function readFile(path: string, options: ReadFileOptions = {}): Action<Result> {
  return new Action((preTool, name, input, callId) => preTool.readFile(name, input, path, { ...options, callId }), "other");
}

export function writeFile(path: string, content: string): Action<Result> {
  return new Action((preTool, name, input, callId) => preTool.writeFile(name, input, path, content, { callId }), "other");
}

export function editFile(path: string, replacements: readonly FileReplacement[]): Action<Result> {
  return new Action((preTool, name, input, callId) => preTool.editFile(name, input, path, replacements, { callId }), "other");
}

export function deleteFile(path: string): Action<Result> {
  return new Action((preTool, name, input, callId) => preTool.deleteFile(name, input, path, { callId }), "other");
}

export function webFetch(url: string, options: WebFetchOptions = {}): Action<Result> {
  return new Action((preTool, name, input, callId) => preTool.webFetch(name, input, url, { ...options, callId }), "other");
}

export function webSearch(query: string): Action<Result> {
  return new Action((preTool, name, input, callId) => preTool.webSearch(name, input, query, { callId }), "other");
}

export function mcp(server: string, tool: string): Action<Result> {
  return new Action((preTool, name, input, callId) => preTool.mcp(name, input, server, tool, { callId }), "other");
}

export function subagent(prompt: string, options: SubagentOptions = {}): Action<Result> {
  return new Action((preTool, name, input, callId) => preTool.subagent(name, input, prompt, { ...options, callId }), "other");
}

export function skill(skill: string): Action<Result> {
  return new Action((preTool, name, input, callId) => preTool.skill(name, input, skill, { callId }), "other");
}

/** For any other tool. No policy on commands, files or URLs applies to it. */
export function other(options: OtherOptions = {}): Action<Result> {
  return new Action((preTool, name, input, callId) => preTool.other(name, input, { ...options, callId }), "other");
}
