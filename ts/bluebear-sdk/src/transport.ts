/**
 * Runs `bluebear hook native <event>` for each hook.
 *
 * Any failure is logged and answered with an empty response, which lets the agent go on: Bluebear
 * must never break the agent it watches.
 */
import { spawn } from "node:child_process";

import type { EventType, NativeHook, NativeHookResponse } from "./generated/types.js";

const BINARY = "bluebear";

// A prompt or a tool call can wait for a human's approval, for which the handler allows 11 minutes.
const DECISION_TIMEOUT_MS = 12 * 60 * 1000;
const REPORT_TIMEOUT_MS = 30 * 1000;

const HOOKS: Record<EventType, { name: string; timeoutMs: number }> = {
  EVENT_TYPE_SESSION_START: { name: "SessionStart", timeoutMs: REPORT_TIMEOUT_MS },
  EVENT_TYPE_SESSION_END: { name: "SessionEnd", timeoutMs: REPORT_TIMEOUT_MS },
  EVENT_TYPE_PROMPT: { name: "Prompt", timeoutMs: DECISION_TIMEOUT_MS },
  EVENT_TYPE_PRE_TOOL_CALL: { name: "PreToolCall", timeoutMs: DECISION_TIMEOUT_MS },
  EVENT_TYPE_POST_TOOL_CALL: { name: "PostToolCall", timeoutMs: REPORT_TIMEOUT_MS },
  EVENT_TYPE_POST_TOOL_CALL_FAILURE: { name: "PostToolCallFailure", timeoutMs: REPORT_TIMEOUT_MS },
  EVENT_TYPE_STOP: { name: "Stop", timeoutMs: REPORT_TIMEOUT_MS },
  EVENT_TYPE_LLM_THINKING: { name: "LLMThinking", timeoutMs: REPORT_TIMEOUT_MS },
  EVENT_TYPE_LLM_RESPONSE: { name: "LLMResponse", timeoutMs: REPORT_TIMEOUT_MS },
};

export function send(eventType: EventType, hook: NativeHook): Promise<NativeHookResponse> {
  const { name, timeoutMs } = HOOKS[eventType];
  return ask(name, timeoutMs, hook);
}

/** Its event is the one of the tool call's pre hook. */
export function sendLangchainSandboxResult(hook: NativeHook): Promise<NativeHookResponse> {
  return ask("LangchainSandboxResult", DECISION_TIMEOUT_MS, hook);
}

async function ask(name: string, timeoutMs: number, hook: NativeHook): Promise<NativeHookResponse> {
  try {
    const answer: unknown = JSON.parse(await run(name, JSON.stringify(withoutDefaults(hook)), timeoutMs));
    if (typeof answer !== "object" || answer === null || Array.isArray(answer)) {
      throw new Error("the Bluebear handler did not answer with a JSON object");
    }
    return answer;
  } catch (error) {
    // A JSON error quotes the handler's answer, which can quote the prompt.
    const reason = error instanceof SyntaxError ? "the Bluebear handler did not answer with JSON" : error;
    console.error(`Bluebear did not check ${name}: ${reason}`);
    return {};
  }
}

function run(hookName: string, input: string, timeoutMs: number): Promise<string> {
  return new Promise((resolve, reject) => {
    const handler = spawn(BINARY, ["hook", "native", hookName], {
      stdio: ["pipe", "pipe", "ignore"],
      windowsHide: true,
    });
    // spawn's own timeout keeps the process alive when the handler is not installed.
    const timer = setTimeout(() => handler.kill("SIGKILL"), timeoutMs);
    const chunks: Buffer[] = [];
    handler.stdout.on("data", (chunk: Buffer) => chunks.push(chunk));
    handler.on("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
    handler.on("close", (code, signal) => {
      clearTimeout(timer);
      if (code === 0) resolve(Buffer.concat(chunks).toString("utf8"));
      else reject(new Error(`the Bluebear handler exited with ${code ?? signal}`));
    });
    // A handler that exits before it reads its input breaks the pipe; "close" reports it.
    handler.stdin.on("error", () => {});
    handler.stdin.end(input);
  });
}

function withoutDefaults(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(withoutDefaults);
  // The handler rejects a hook with a lone surrogate, which JavaScript strings can hold.
  if (typeof value === "string") return value.toWellFormed();
  if (typeof value !== "object" || value === null) return value;
  return Object.fromEntries(
    Object.entries(value)
      .filter(([, item]) => (Array.isArray(item) ? item.length > 0 : Boolean(item)))
      .map(([key, item]) => [key, withoutDefaults(item)]),
  );
}
